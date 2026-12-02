"""Bounded H3 final decode. Temporal state belongs to one complete video.

Adapters follow ComfyUI TAEHV's serial MemBlock execution, H3VAE_TRT's and the stock
H3 video VAE's 7-token/5-stride temporal blend (``streaming_native``). Never restart TAE
memory or drop the blend tail at a stitched seam.
"""
from __future__ import annotations

from collections import deque
from fractions import Fraction
import json
import os
from pathlib import Path
import tempfile

import torch

from .errors import MMH3ResourceError
from .h3 import h3_frame_count_from_video_t, is_nested_tensor, nested_parts, pcm_boundary
from .streaming_native import iter_native, native_kind
from .util import scratch_args
from .video_color import configure_video_stream, rgb_to_yuv420, rgb_to_yuv422p10, yuv420_frame, yuv420_to_rgb, yuv422p10_frame

STREAM_MODES = ['off', 'auto', 'stream']
AUTO_STREAM_FRAMES = 72
NATIVE_KINDS = ('native', 'native_sol')


def video_latent(samples):
    z = samples['samples']
    z = nested_parts(z)[0] if is_nested_tensor(z) else z
    if not isinstance(z, torch.Tensor) or z.ndim != 5 or z.shape[:2] != (1, 24):
        raise MMH3ResourceError('Streaming H3 delivery requires video latent [1,24,T,H,W]')
    frames = 1 if z.shape[2] == 1 else h3_frame_count_from_video_t(z.shape[2])
    if frames is None or min(z.shape[-2:]) < 1:
        raise MMH3ResourceError('Invalid H3 temporal/spatial latent grid')
    return z, frames


def backend_kind(model):
    if (type(model).__name__ == 'TAEHV' and getattr(model, 'is_h3', False)
            and model.patch_size == 2 and model.t_upscale == 4 and model.frames_to_trim == 3
            and model.latent_format is None):
        names = [type(b).__name__ for b in model.decoder]
        if names.count('MemBlock') == 9 and names.count('TGrow') == 3 and 'TPool' not in names:
            return 'draft'
    if (type(model).__name__ == 'MiniMaxH3TRTVAE'
            and getattr(model, 'decoder_runner', None) is not None
            and all(getattr(model, k, None) == v for k, v in {
                'tokens_chunk_size': 5, 'token_overlap': 2, 'frame_pre_padding': 3,
                'frame_overlap': 5, 'vae_ratio_t': 4, 'vae_ratio': 16,
                'token_drop': 3, 'tile_size': 256}.items())
            and all(callable(getattr(model, k, None)) for k in ('tiled_decode', 'blend', '_finalize_pixels'))):
        return 'trt'
    return native_kind(model)


def select_stream(mode, frames, supported, kind=None):
    """``auto`` streams long clips only through TAEH3/TRT: the stock VAE's stream saves RAM, not VRAM, and
    has no out-of-memory fallback, so it runs only when asked for."""
    if mode not in STREAM_MODES:
        raise MMH3ResourceError(f'Unknown streaming mode {mode!r}')
    if mode == 'stream' and not supported:
        raise MMH3ResourceError('Streaming requires a supported TAEH3, H3VAE_TRT or stock H3 video VAE decoder; use off for ordinary decode')
    return mode == 'stream' or (mode == 'auto' and supported and kind not in NATIVE_KINDS and frames > AUTO_STREAM_FRAMES)


def iter_taeh3(model, z, *, device, dtype):
    """Serial TAEHV execution with a bounded DFS queue and persistent memory."""
    memory = [None] * len(model.decoder)
    raw_index = 0
    for t in range(z.shape[2]):
        xt = model.process_in(z[:, :, t:t+1].to(device=device, dtype=dtype))[:, :, 0]
        queue = deque([(xt, 0)])
        del xt
        while queue:
            xt, i = queue.popleft()
            if i == len(model.decoder):
                # Native H3 removes the first 3 of every 20 raw frames. For
                # legal 5k+2 latents the terminal padding is entirely discarded.
                keep = raw_index >= 3 if z.shape[2] == 1 else raw_index % 20 >= 3
                raw_index += 1
                if keep:
                    rgb = torch.nn.functional.pixel_shuffle(xt, model.patch_size).clamp_(0, 1)
                    yield rgb[0].movedim(0, -1)  # stays on the device; see iter_yuv420
                    del rgb
            else:
                block = model.decoder[i]
                name = type(block).__name__
                if name == 'MemBlock':
                    result = block(xt, xt * 0 if memory[i] is None else memory[i])
                    memory[i] = xt.detach().clone()
                    queue.appendleft((result, i + 1))
                    del result
                elif name == 'TGrow':
                    grown = block(xt)
                    for part in reversed(grown.chunk(block.stride, dim=0)):
                        queue.appendleft((part, i + 1))
                    del grown, part
                else:
                    queue.appendleft((block(xt), i + 1))
            del xt


def iter_trt(model, z, *, device, dtype):
    """Keep only one spatially tiled temporal window and its five-frame tail."""
    expected = 1 if z.shape[2] == 1 else h3_frame_count_from_video_t(z.shape[2])
    overlap = None
    emitted = 0
    for start in range(0, max(1, z.shape[2] - 2), 5):
        clip = z[:, :, start:start+7].to(device=device, dtype=dtype)
        if clip.shape[2] < 7:
            clip = torch.cat((clip, clip[:, :, -1:].expand(-1, -1, 7-clip.shape[2], -1, -1)), dim=2)
        clip = clip * model.latents_std.to(clip) + model.latents_mean.to(clip)
        pixels = model.tiled_decode(clip)
        del clip
        if tuple(pixels.shape[:3]) != (1, 3, 28):
            raise MMH3ResourceError('TRT temporal tile must decode to [1,3,28,H,W]')
        if z.shape[2] == 1:
            chunk = pixels[:, :, -1:]
        else:
            chunk = pixels[:, :, 3:20]
            if overlap is not None:
                chunk = model.blend(overlap, chunk, 5, dim=-3)
            overlap = pixels[:, :, 23:28].clone()
        chunk = model._finalize_pixels(chunk)
        for t in range(min(chunk.shape[2], expected - emitted)):
            yield chunk[0, :, t].movedim(0, -1)
            emitted += 1
        del pixels, chunk
    if emitted < expected and overlap is not None:
        tail = model._finalize_pixels(overlap)
        for t in range(min(tail.shape[2], expected - emitted)):
            yield tail[0, :, t].movedim(0, -1)


def iter_decoder(vae, z, kind):
    import comfy.model_management as mm
    import comfy.model_prefetch
    model = vae.first_stage_model
    # The stock VAE sizes its own estimate (one chunk; the whole clip for Sol), as in VAE.decode.
    shape = tuple(z.shape) if kind in NATIVE_KINDS else (1, 24, min(z.shape[2], 7), *z.shape[-2:])
    with torch.inference_mode(), mm.cuda_device_context(vae.device):
        if kind == 'trt':
            if min(z.shape[-2:]) < 16:
                raise MMH3ResourceError('Static TRT streaming engine requires a canvas of at least 256×256')
            if model.encoder_runner is not None:
                model.encoder_runner.offload_to_ram()
            vae.patcher.current_mode = 'decode'
            vae.patcher.size = vae.dec_size
        with comfy.model_prefetch.pause_malloc_graph():
            mm.load_models_gpu([vae.patcher], memory_required=vae.memory_used_decode(shape, vae.vae_dtype),
                               force_full_load=getattr(vae, 'disable_offload', False))
        if kind == 'trt':
            runner = model.decoder_runner
            runner.load_to_gpu()
            # The provider's infer ignores set_input_shape/execute return codes.
            # Validate its static contract before it can write an output buffer.
            import tensorrt as trt
            engine = runner.engine
            if (tuple(engine.get_tensor_shape('latent_tile')) != (1, 24, 7, 16, 16)
                    or tuple(engine.get_tensor_shape('pixel_tile')) != (1, 3, 28, 256, 256)
                    or engine.get_tensor_dtype('latent_tile') != trt.float16
                    or engine.get_tensor_dtype('pixel_tile') != trt.float16):
                raise MMH3ResourceError('Unsupported TRT engine IO profile for streaming decode')
        iterator = {'trt': iter_trt, 'draft': iter_taeh3}.get(kind, iter_native)
        for image in iterator(model, z, device=vae.device, dtype=vae.vae_dtype):
            mm.throw_exception_if_processing_interrupted()
            yield image


def _stage_yuv420(image, slots, slot, ten_bit=False):
    """Quantize like the former CPU path, convert to BT.709 yuv420p on the frame's device.
    ``ten_bit`` skips the 8-bit rounding and stages yuv422p10le codes (int16) instead."""
    with torch.inference_mode():
        image = image.float()  # the former path also checked and quantized after .float()
        # min/max propagate NaN and expose +-inf: same verdict as isfinite().all(), ~20x cheaper.
        low, high = torch.aminmax(image)
        finite = torch.isfinite(low) & torch.isfinite(high)
        if ten_bit:  # the decoder's own precision, never an 8-bit code in a 10-bit wrapper
            yuv = rgb_to_yuv422p10(image.mul(255).clamp_(0, 255))
        else:  # trunc(clamp(x*255)) == former clamp(x,0,1)*255 -> uint8, kept in float for the matrix.
            yuv = rgb_to_yuv420(image.mul(255).clamp_(0, 255).trunc_())
        if yuv.device.type != 'cuda':
            return yuv, finite, None
        if len(slots) <= slot:
            slots.append((torch.empty(yuv.shape, dtype=yuv.dtype, pin_memory=True),
                          torch.empty((), dtype=torch.bool, pin_memory=True)))
        host, host_finite = slots[slot]
        host.copy_(yuv, non_blocking=True)
        host_finite.copy_(finite, non_blocking=True)
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(yuv.device))  # staging runs outside cuda_device_context
        return host, host_finite, event


def iter_yuv420(images, *, width, height, frames, ten_bit=False):
    """Yield host uint8 yuv420p ``[H*3/2,W]`` arrays: 1.5 B/px leave the device instead of 12.
    With ``ten_bit`` they are int16 yuv422p10le codes ``[H*2,W]`` (4 B/px) for the master.

    CUDA frames go through two pinned buffers with one frame of look-ahead: frame i+1 is
    queued on the GPU before the CPU waits for frame i, so decode overlaps encode. A
    yielded array is valid until the next one is requested.
    """
    slots, pending, count = [], None, 0
    for image in images:
        if count >= frames or tuple(image.shape) != (height, width, 3):
            raise MMH3ResourceError('Streaming decoder returned unexpected frame count or dimensions')
        staged = _stage_yuv420(image, slots, count % 2, ten_bit)
        del image
        count += 1
        if pending is not None:
            yield _finish_yuv420(*pending)
        pending = staged
    if pending is not None:
        yield _finish_yuv420(*pending)


def _finish_yuv420(yuv, finite, event):
    if event is not None:
        event.synchronize()
    if not bool(finite):
        raise MMH3ResourceError('Streaming decoder returned non-finite pixels')
    return yuv.cpu().numpy()


class StreamingDecodedVideo:
    """VIDEO that decodes into the encoder, never into a full IMAGE batch."""
    _mmh3_skip_components_metadata = True
    mmh3_writes_master = True  # save_to(format='mov', codec='prores') writes the 10-bit master itself

    def __init__(self, vae, z, frames, kind, audio, report):
        self.vae, self.z, self.frames, self.kind = vae, z, frames, kind
        self.audio = audio
        self.mmh3_decode = dict(report)
        self._temporary = None
        self.on_frame = None
        self.last_save_stats = {}
        if audio is not None:
            waveform = audio['waveform']
            if waveform.ndim != 3 or waveform.shape[:2] != (1, 2) or audio['sample_rate'] != 32000:
                raise MMH3ResourceError('H3 streaming requires stereo AUDIO [1,2,S] at 32000 Hz')

    def get_dimensions(self): return (self.z.shape[-1] * 16, self.z.shape[-2] * 16)
    def get_frame_count(self): return self.frames
    def get_frame_rate(self): return Fraction(24)
    def get_duration(self): return self.frames / 24
    def get_bit_depth(self): return 8
    def get_color_space(self): return 'sRGB'

    def get_components(self):
        raise MMH3ResourceError('Streaming VIDEO has no full IMAGE batch. Use streaming=off for RGB consumers.')

    def get_stream_source(self):
        if self._temporary is None:
            temporary = tempfile.TemporaryDirectory(**scratch_args("mmh3_decode_"))
            try:
                self.save_to(str(Path(temporary.name) / 'video.mp4'))
            except BaseException:
                temporary.cleanup()
                raise
            self._temporary = temporary
        return str(Path(self._temporary.name) / 'video.mp4')

    def save_to(self, path, format='auto', codec='auto', metadata=None,
                bit_depth=None, crf=None, color_space=None, on_frame=None):
        """Encode BT.709 yuv420p while decoding. ``on_frame(done, total, preview)`` (or the
        ``on_frame`` attribute) runs after every encoded frame; ``preview()`` returns RGB24.
        ``codec='prores'`` (MOV) writes the ProRes 422 HQ 10-bit + PCM s24le master instead."""
        import av
        container = getattr(format, 'value', format)
        encoder = getattr(codec, 'value', codec)
        if encoder == 'prores' or container == 'mov':
            if encoder not in ('prores', 'auto') or container not in ('mov', 'auto') or color_space not in (None, 'sRGB'):
                raise MMH3ResourceError('The streaming H3 master is ProRes 422 HQ in MOV (sRGB / BT.709)')
            return self._save_master(path, metadata, on_frame)
        if bit_depth not in (None, 8, 'auto') or color_space not in (None, 'sRGB'):
            raise MMH3ResourceError('Streaming H3 delivery supports 8-bit sRGB')
        if container == 'auto':
            suffix = Path(path).suffix.lower() if isinstance(path, (str, os.PathLike)) else '.mp4'
            container = {'.mkv': 'matroska', '.webm': 'webm'}.get(suffix, 'mp4')
        container = 'matroska' if container == 'mkv' else container
        encoder = ('libsvtav1' if container == 'webm' else 'h264') if encoder == 'auto' else encoder
        encoder = 'libsvtav1' if encoder == 'av1' else encoder
        count = 0
        audio_pos = 0
        # Match CreateVideo's untrimmed PCM contract, including its quantized tail.
        audio_len = self.audio['waveform'].shape[-1] if self.audio is not None else 0
        iterator = iter_decoder(self.vae, self.z, self.kind)
        frames = None
        try:
            options = {}
            if container == 'mp4':
                options['movflags'] = 'use_metadata_tags+faststart' if isinstance(path, (str, os.PathLike)) else 'use_metadata_tags'
            with av.open(path, mode='w', format=container, options=options) as output:
                for key, value in (metadata or {}).items():
                    output.metadata[key] = value if isinstance(value, str) else json.dumps(value)
                video = output.add_stream(encoder, rate=Fraction(24))
                configure_video_stream(video, *self.get_dimensions())
                if crf is not None:
                    video.options = {'crf': str(crf)}
                audio = output.add_stream('libopus' if container == 'webm' else 'aac', rate=32000, layout='stereo') if audio_len else None

                def write_audio(until):
                    nonlocal audio_pos
                    while audio_pos < min(until, audio_len):
                        end = min(audio_pos + 1024, audio_len, until)
                        data = self.audio['waveform'][0, :, audio_pos:end].float().cpu().contiguous().numpy()
                        frame = av.AudioFrame.from_ndarray(data, format='fltp', layout='stereo')
                        frame.sample_rate, frame.pts, frame.time_base = 32000, audio_pos, Fraction(1, 32000)
                        for packet in audio.encode(frame): output.mux(packet)
                        audio_pos = end

                progress = self.on_frame if on_frame is None else on_frame
                width, height = self.get_dimensions()
                frames = iter_yuv420(iterator, width=width, height=height, frames=self.frames)
                for yuv in frames:
                    frame = yuv420_frame(yuv, av)
                    frame.pts, frame.time_base = count, Fraction(1, 24)
                    for packet in video.encode(frame): output.mux(packet)
                    count += 1
                    write_audio(pcm_boundary(count))
                    if progress is not None:
                        progress(count, self.frames, lambda yuv=yuv: yuv420_to_rgb(yuv))
                    del yuv, frame
                if count != self.frames:
                    raise MMH3ResourceError(f'Streaming decoded {count} frames; expected {self.frames}')
                for packet in video.encode(None): output.mux(packet)
                write_audio(audio_len)
                if audio is not None:
                    for packet in audio.encode(None): output.mux(packet)
        finally:
            if frames is not None:
                frames.close()
            iterator.close()
        self.last_save_stats = {'encoded_frames': count, 'audio_samples': audio_pos,
                                'max_temporal_latents': {'trt': 7, 'native': 7, 'native_sol': self.z.shape[2]}.get(self.kind, 1),
                                'pixel_format': 'yuv420p', 'color': 'bt709_tv'}

    def _save_master(self, path, metadata, on_frame):
        from .video_output import write_master
        width, height = self.get_dimensions()
        iterator = iter_decoder(self.vae, self.z, self.kind)
        codes = iter_yuv420(iterator, width=width, height=height, frames=self.frames, ten_bit=True)
        try:
            stats = write_master(path, (yuv422p10_frame(yuv) for yuv in codes), width=width, height=height,
                                 frame_rate=Fraction(24), frame_count=self.frames, audio=self.audio,
                                 metadata=metadata, on_frame=self.on_frame if on_frame is None else on_frame)
        finally:
            codes.close()
            iterator.close()
        stats['max_temporal_latents'] = {'trt': 7, 'native': 7, 'native_sol': self.z.shape[2]}.get(self.kind, 1)
        self.last_save_stats = stats
