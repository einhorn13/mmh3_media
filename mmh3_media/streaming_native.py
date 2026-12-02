"""Frame-by-frame decode with ComfyUI's stock H3 video VAE (``comfy/ldm/minimax/vae.py``).

``VAE.decode`` preallocates the whole float32 ``[B,3,T,H,W]`` result before the stock
``MiniMaxH3VideoVAE.decode`` writes into it (~6 GB for 241 frames of 1080p). These
iterators run the same private steps in the same order and yield finalized frames instead:
the causal decoder keeps one 7-token window plus the 5-frame blend tail carried into the
next window; the Sol (noncausal) decoder already emits one 5-latent block at a time.
The private API is checked up front. A stock VAE that no longer matches is reported and
left to the ordinary decode; a window of the wrong shape stops the stream with an error.
"""
from __future__ import annotations

import logging

import torch

from .errors import MMH3ResourceError

# Stock defaults (clip_length=17, token_drop=3) and the values derived from them.
TEMPORAL_CONTRACT = {'vae_ratio': 16, 'vae_ratio_t': 4, 'clip_length': 17, 'token_drop': 3,
                     'tokens_chunk_size': 5, 'token_overlap': 2, 'frame_pre_padding': 3,
                     'frame_overlap': 5}
CAUSAL_METHODS = ('_adaptive_decode', 'blend', '_finalize_pixels', '_decode_temporal_chunks',
                  'decode_output_shape')
SOL_METHODS = ('post_quant_conv', '_finalize_pixels', 'decode_output_shape')


def contract_gaps(model):
    """Names of the stock attributes this module relies on that are missing or changed."""
    gaps = [f'{k}={getattr(model, k, None)!r}' for k, v in TEMPORAL_CONTRACT.items()
            if getattr(model, k, None) != v]
    for name in ('latents_mean', 'latents_std'):
        value = getattr(model, name, None)
        if not isinstance(value, torch.Tensor) or value.numel() != 24:
            gaps.append(name)
    noncausal = getattr(model, 'noncausal', None)
    decoder = getattr(model, 'decoder', None)
    if noncausal not in (True, False):
        gaps.append('noncausal')
    if decoder is None:
        gaps.append('decoder')
    if noncausal:
        methods = SOL_METHODS
        if (not callable(getattr(decoder, 'iter_decode', None))
                or getattr(decoder, 'block', None) != 5 or getattr(decoder, 'frames_to_trim', None) != 3):
            gaps.append('decoder.iter_decode/block/frames_to_trim')
    else:
        methods = CAUSAL_METHODS
        still = getattr(model, 'still_frame', 'missing')
        if still is not None and not (isinstance(still, int) and 0 <= still < 4):
            gaps.append('still_frame')
    return gaps + [m for m in methods if not callable(getattr(model, m, None))]


def native_kind(model):
    """'native' (causal ViT decoder), 'native_sol' (noncausal) or None."""
    if type(model).__name__ != 'MiniMaxH3VideoVAE':
        return None
    gaps = contract_gaps(model)
    if gaps:
        logging.getLogger(__name__).warning(
            'Stock H3 VAE does not match the streaming contract (%s); using ordinary decode', ', '.join(gaps))
        return None
    return 'native_sol' if model.noncausal else 'native'


def iter_native(model, z, *, device, dtype):
    """Yield float32 ``[H,W,3]`` frames in [0,1] equal to the stock ``model.decode(z)``."""
    z = z.to(device=device, dtype=dtype)  # VAE.decode casts the samples the same way
    z = z * model.latents_std.view(1, -1, 1, 1, 1).to(z) + model.latents_mean.view(1, -1, 1, 1, 1).to(z)
    if model.noncausal:
        yield from _iter_sol(model, z)
    elif z.shape[2] == 1:
        if model.still_frame is not None:
            clip, frames = z, slice(model.still_frame, model.still_frame + 1)
        else:  # stock: a lone latent decodes as a full clip of copies, first real frame kept
            pad = model.frame_pre_padding
            clip, frames = z.repeat(1, 1, model.tokens_chunk_size, 1, 1), slice(pad, pad + 1)
        pixels = model._finalize_pixels(model._adaptive_decode(clip, frames))
        _check(pixels, 1, z)
        yield pixels[0, :, 0].movedim(0, -1)
    else:
        yield from _iter_causal(model, z)


def _check(pixels, frames, z):
    expected = (1, 3, frames, z.shape[-2] * 16, z.shape[-1] * 16)
    if tuple(pixels.shape) != expected:
        raise MMH3ResourceError(f'Stock H3 VAE window decoded to {tuple(pixels.shape)}; expected {expected}')


def _iter_causal(model, z):
    """``decode_temporal`` without the output buffer: 7-token windows at stride 5, the last
    5 frames of each window blended into the head of the next (the carried decoder state)."""
    expected = model.decode_output_shape(tuple(z.shape))[2]
    pad, chunks = model._decode_temporal_chunks(z.shape[2])
    if pad > 0:
        z = torch.cat([z, z[:, :, -1:].repeat(1, 1, pad, 1, 1)], dim=2)
    step, ratio, skip = model.tokens_chunk_size, model.vae_ratio_t, model.frame_pre_padding
    span, head = step + model.token_overlap, step * ratio
    tail, emitted = None, 0
    for i in range(chunks):
        clip = model._adaptive_decode(z[:, :, i * step:i * step + span])
        _check(clip, span * ratio, z)
        part = clip[:, :, skip:head]
        if tail is not None:
            part = model.blend(tail, part, model.frame_overlap, dim=-3)
        tail = clip[:, :, head + skip:].clone()
        del clip
        for piece in ((part, tail) if i == chunks - 1 else (part,)):  # stock flushes the last tail
            piece = model._finalize_pixels(piece)
            for t in range(min(piece.shape[2], expected - emitted)):
                yield piece[0, :, t].movedim(0, -1)
                emitted += 1
            del piece
            if emitted >= expected:
                return
        del part


def _iter_sol(model, z):
    still = z.shape[2] == 1
    if still:  # stock: first frame of a full block of copies
        z = z.repeat(1, 1, model.decoder.block, 1, 1)
    expected = 1 if still else model.decode_output_shape(tuple(z.shape))[2]
    emitted = 0
    blocks = model.decoder.iter_decode(model.post_quant_conv(z))
    try:
        for f0, part in blocks:
            if f0 != emitted and not still:
                raise MMH3ResourceError(f'Sol H3 decoder yielded block at frame {f0}; expected {emitted}')
            part = model._finalize_pixels(part[:, :, :1] if still else part)
            if tuple(part.shape[:2]) != (1, 3) or tuple(part.shape[-2:]) != (z.shape[-2] * 16, z.shape[-1] * 16):
                raise MMH3ResourceError(f'Sol H3 decoder block has shape {tuple(part.shape)}')
            for t in range(min(part.shape[2], expected - emitted)):
                yield part[0, :, t].movedim(0, -1)
                emitted += 1
            del part
            if emitted >= expected:
                return
    finally:
        blocks.close()
