"""Model-free review metrics for H3 takes and Long Video chunks.

Pure CPU functions over tensors and PCM; no ComfyUI server, models or GPU.

* ``av_sync_score`` - correlation of on-screen motion with the audio loudness
  envelope plus the best audio/video offset in frames, with review reasons.
* ``latent_divergence`` - where two takes of one segment differ, per stream,
  along the shared 24 FPS / 40 Hz grid.
* ``latent_activity_profile`` - per 17-frame block motion in the video latent and
  RMS of the PCM, flags "dead" chunks (frozen picture, unexpected silence).

Limits (all three are review hints, never automatic rejections):

* Sync score measures *co-occurrence of motion and loudness*, not lip shape.
  It cannot tell lips from gestures, head nods or a cut that happens to land on a
  loud word; with fixed speech rhythm several lags can score alike. Camera moves
  make every region active and dilute the score. A visible mask over the mouth
  is the most reliable input.
* Divergence is a latent distance: zero means "same latent", a large value only
  means "different", not "worse"; equal perceptual content with different noise
  still diverges. Video resolution in time is one latent position (1-4 frames),
  reported per H3 block of 17 frames.
* Activity thresholds are uncalibrated defaults; an intentionally static shot or
  an intentional pause is flagged too.
"""
from __future__ import annotations

import math
from typing import Any, Mapping

import torch

from .constants import AUDIO_LATENT_FPS, AUDIO_SAMPLE_RATE, FPS
from .continuation import h3_video_t_from_frames
from .errors import MMH3ResourceError
from .h3 import h3_expected_audio_t, nested_parts, validate_h3_av_latent

SYNC_CONTRACT = "mmh3_av_sync_score_v1"
DIVERGENCE_CONTRACT = "mmh3_latent_divergence_v1"
ACTIVITY_CONTRACT = "mmh3_activity_profile_v1"

_EPS = 1e-8


# ---------------------------------------------------------------- shared grid

def _finite(values: torch.Tensor, label: str) -> torch.Tensor:
    if not bool(torch.isfinite(values).all()):
        raise MMH3ResourceError(f"{label} contains NaN or Inf; metrics would read it as identical or quiet")
    return values


def _block_spans(frames: int) -> list[dict[str, int]]:
    """H3 causal blocks: frames [0,5) then every 17 frames, with latent/audio ranges."""
    frames = int(frames)
    h3_video_t_from_frames(frames)  # rejects frame counts off the 17k+5 grid
    edges = [0] + list(range(5, frames + 1, 17))
    spans = []
    for start, end in zip(edges[:-1], edges[1:]):
        spans.append({
            "frame_start": start,
            "frame_end": end,
            "video_t_start": 0 if start == 0 else h3_video_t_from_frames(start),
            "video_t_end": h3_video_t_from_frames(end),
            "audio_t_start": h3_expected_audio_t(start),
            "audio_t_end": h3_expected_audio_t(end),
        })
    return spans


def _frame_of_audio_tick(tick: int, frames: int) -> int:
    """First frame whose audio cells reach past ``tick`` on the shared 24 FPS / 40 Hz grid."""
    return next((f for f in range(frames) if h3_expected_audio_t(f + 1) > tick), frames)


def _av_streams(latent: Any, batch_index: int) -> tuple[torch.Tensor, torch.Tensor, int]:
    info = validate_h3_av_latent(latent)
    if info.frames is None:
        raise MMH3ResourceError("H3 latent is off the 17k+5 grid; block metrics need a known frame count")
    if not 0 <= batch_index < info.batch:
        raise MMH3ResourceError(f"batch_index {batch_index} out of range for batch {info.batch}")
    video, audio = nested_parts(latent["samples"])
    return (_finite(video[batch_index].detach().float().cpu(), "H3 video latent"),
            _finite(audio[batch_index].detach().float().cpu(), "H3 audio latent"), info.frames)


# ---------------------------------------------------------------- PCM helpers

def _pcm_mono(audio: Any, sample_rate: int | None) -> tuple[torch.Tensor, int]:
    if isinstance(audio, Mapping):
        sample_rate = int(audio.get("sample_rate") or sample_rate or AUDIO_SAMPLE_RATE)
        audio = audio["waveform"]
    if not isinstance(audio, torch.Tensor):
        audio = torch.as_tensor(audio)
    wave = audio.detach().to(torch.float64).cpu()
    if wave.ndim == 3:
        if wave.shape[0] != 1:
            raise MMH3ResourceError(f"PCM batch has {wave.shape[0]} takes; score one take at a time")
        wave = wave[0]
    if wave.ndim == 2:
        wave = wave.mean(dim=0)
    if wave.ndim != 1:
        raise MMH3ResourceError(f"PCM must be [N], [C,N] or [1,C,N]; got {tuple(audio.shape)}")
    return _finite(wave, "PCM"), int(sample_rate or AUDIO_SAMPLE_RATE)


def _rms_between(wave: torch.Tensor, start: int, end: int) -> float:
    part = wave[max(0, start):max(0, min(end, wave.numel()))]
    if part.numel() == 0:
        return 0.0
    return float(torch.sqrt(torch.mean(part * part)))


def _frame_rms(wave: torch.Tensor, sample_rate: int, frames: int, fps: float) -> torch.Tensor:
    edges = [round(i * sample_rate / fps) for i in range(frames + 1)]
    return torch.tensor([_rms_between(wave, edges[i], edges[i + 1]) for i in range(frames)], dtype=torch.float64)


def _db(rms: float) -> float:
    return 20.0 * math.log10(max(rms, 1e-10))


# ---------------------------------------------------------------- AV sync

def _analysis_stride(height: int, width: int, max_side: int) -> int:
    return max(1, math.ceil(max(height, width) / max(1, int(max_side))))


def _gray(frames: Any, stride: int) -> torch.Tensor:
    images = frames if isinstance(frames, torch.Tensor) else torch.as_tensor(frames)
    if images.ndim not in (3, 4):
        raise MMH3ResourceError(f"frames must be IMAGE [F,H,W,C] or [F,H,W]; got {tuple(images.shape)}")
    images = _finite(images.detach()[:, ::stride, ::stride].cpu().to(torch.float32), "frames")
    if images.ndim == 4:  # ComfyUI IMAGE [F,H,W,C]
        images = images.mean(dim=-1)
    return images


def _motion_energy(
    frames: Any, *, mask: Any = None, grid: int = 4, max_side: int = 160,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Per-frame mean absolute difference to the previous frame (frame 0 gets 0).

    With ``mask`` ([H,W] or [F,H,W], >0 = region) the masked mean is used. Without
    it the frame is split into ``grid`` x ``grid`` cells and the cell whose motion
    fluctuates most over time is used (choice does not look at the audio).
    """
    shape = tuple(frames.shape) if hasattr(frames, "shape") else tuple(torch.as_tensor(frames).shape)
    if len(shape) not in (3, 4):
        raise MMH3ResourceError(f"frames must be IMAGE [F,H,W,C] or [F,H,W]; got {shape}")
    stride = _analysis_stride(shape[1], shape[2], max_side)
    gray = _gray(frames, stride)
    count, height, width = gray.shape
    if count < 2:
        return torch.zeros(count, dtype=torch.float64), {"mode": "none"}
    diff = (gray[1:] - gray[:-1]).abs().to(torch.float64)
    if mask is not None:
        weight = torch.as_tensor(mask).detach().cpu()
        if weight.ndim in (2, 3) and tuple(weight.shape[-2:]) == tuple(shape[1:3]):
            weight = weight[..., ::stride, ::stride]
        weight = (weight.to(torch.float64) > 0).to(torch.float64)
        if weight.ndim == 2:
            weight = weight.expand(count, height, width)
        if tuple(weight.shape) != (count, height, width):
            raise MMH3ResourceError(f"mask must be [H,W] or [F,H,W] matching frames; got {tuple(weight.shape)}")
        weight = weight[1:]
        energy = (diff * weight).sum(dim=(1, 2)) / weight.sum(dim=(1, 2)).clamp_min(1.0)
        region: dict[str, Any] = {"mode": "mask"}
    else:
        grid = max(1, int(grid))
        rows = torch.linspace(0, height, grid + 1).round().long().tolist()
        cols = torch.linspace(0, width, grid + 1).round().long().tolist()
        best, best_std, best_cell = None, -1.0, (0, 0)
        for r in range(grid):
            for c in range(grid):
                cell = diff[:, rows[r]:rows[r + 1], cols[c]:cols[c + 1]]
                if cell.numel() == 0:
                    continue
                series = cell.mean(dim=(1, 2))
                spread = float(series.std()) if series.numel() > 1 else 0.0
                if spread > best_std:
                    best, best_std, best_cell = series, spread, (r, c)
        energy = best
        r, c = best_cell
        region = {"mode": "grid", "grid": grid, "cell": [r, c],
                  "box_yxyx": [min(shape[1], rows[r] * stride), min(shape[2], cols[c] * stride),
                               min(shape[1], rows[r + 1] * stride), min(shape[2], cols[c + 1] * stride)]}
    region["stride"] = stride
    return torch.cat([energy.new_zeros(1), energy]), region


def _pearson(x: torch.Tensor, y: torch.Tensor) -> float | None:
    x = x - x.mean()
    y = y - y.mean()
    denom = float(torch.sqrt((x * x).sum() * (y * y).sum()))
    return None if denom < _EPS else float((x * y).sum()) / denom


def av_sync_score(
    frames: Any, audio: Any, *, sample_rate: int | None = None, fps: float = FPS, mask: Any = None,
    max_offset_frames: int = 12, grid: int = 4, min_overlap_frames: int = 8, max_side: int = 160,
    min_score: float = 0.3, max_abs_offset_frames: int = 2, min_peak_margin: float = 0.1,
) -> dict[str, Any]:
    """Correlate motion energy with the PCM RMS envelope over lags of +-``max_offset_frames``.

    This is co-occurrence of motion and loudness, not a lipsync measure.
    ``offset_frames`` > 0 means the audio happens that many frames *after* the
    matching motion (audio late); < 0 means audio early. ``score`` is the Pearson
    correlation at that lag, ``peak_margin`` how much the peak stands out of the
    other lags (low margin = rhythmic or ambiguous signal). ``review_reasons`` lists
    hints for human review (empty = none); it never rejects a take by itself.
    """
    result = _sync_score(frames, audio, sample_rate=sample_rate, fps=fps, mask=mask,
                         max_offset_frames=max_offset_frames, grid=grid,
                         min_overlap_frames=min_overlap_frames, max_side=max_side)
    if result["status"] != "ok":
        reasons = [f"sync_{result['status']}"]
    else:
        reasons = [name for name, flagged in (
            ("sync_low_score", result["score"] < min_score),
            ("sync_offset", abs(result["offset_frames"]) > max_abs_offset_frames),
            ("sync_ambiguous", result["peak_margin"] < min_peak_margin)) if flagged]
    result["review_reasons"] = reasons
    result["thresholds"] = {"min_score": min_score, "max_abs_offset_frames": max_abs_offset_frames,
                            "min_peak_margin": min_peak_margin}
    return result


def _sync_score(frames: Any, audio: Any, *, sample_rate: int | None, fps: float, mask: Any,
                max_offset_frames: int, grid: int, min_overlap_frames: int, max_side: int) -> dict[str, Any]:
    motion, region = _motion_energy(frames, mask=mask, grid=grid, max_side=max_side)
    wave, rate = _pcm_mono(audio, sample_rate)
    count = int(motion.numel())
    envelope = _frame_rms(wave, rate, count, fps)
    result: dict[str, Any] = {
        "contract": SYNC_CONTRACT, "status": "ok", "score": None, "offset_frames": None,
        "offset_seconds": None, "score_at_zero": None, "peak_margin": None,
        "frames": count, "fps": fps, "sample_rate": rate, "region": region,
        "max_offset_frames": int(max_offset_frames),
        "note": "motion/loudness co-occurrence, not lip shape",
    }
    # frame 0 has no previous frame; skip it on both sides
    motion, envelope = motion[1:], envelope[1:]
    if motion.numel() < min_overlap_frames:
        result["status"] = "too_short"
        return result
    if float(motion.std()) < 1e-6:
        result["status"] = "low_motion"
        return result
    if float(envelope.max()) < 1e-5 or float(envelope.std()) < 1e-7:
        result["status"] = "silent"
        return result
    corr: dict[int, float] = {}
    n = motion.numel()
    for lag in range(-int(max_offset_frames), int(max_offset_frames) + 1):
        if lag >= 0:
            m, a = motion[: n - lag], envelope[lag:]
        else:
            m, a = motion[-lag:], envelope[: n + lag]
        if m.numel() < min_overlap_frames:
            continue
        value = _pearson(m, a)
        if value is not None:
            corr[lag] = value
    if not corr:
        result["status"] = "low_motion"
        return result
    best_lag = max(corr, key=lambda lag: (round(corr[lag], 9), -abs(lag)))
    others = sorted(v for lag, v in corr.items() if lag != best_lag)
    median = others[len(others) // 2] if others else 0.0
    result.update(
        score=round(corr[best_lag], 6),
        offset_frames=best_lag,
        offset_seconds=round(best_lag / fps, 6),
        score_at_zero=None if 0 not in corr else round(corr[0], 6),
        peak_margin=round(corr[best_lag] - median, 6),
    )
    return result


# ---------------------------------------------------------------- divergence

def latent_divergence(a: Any, b: Any, *, batch_index: int = 0, tolerance: float = 1e-3) -> dict[str, Any]:
    """Per-stream relative L1 distance of two H3 AV latents along time.

    Both takes must share batch, canvas and length; otherwise this refuses
    instead of interpolating. Values are relative to the mean magnitude of the
    two latents (0 = identical). Not a quality measure.
    """
    va, aa, frames = _av_streams(a, batch_index)
    vb, ab, frames_b = _av_streams(b, batch_index)
    if va.shape != vb.shape or aa.shape != ab.shape or frames != frames_b:
        raise MMH3ResourceError(
            f"Takes are not on one grid: video {tuple(va.shape)} vs {tuple(vb.shape)}, "
            f"audio {tuple(aa.shape)} vs {tuple(ab.shape)}; divergence refuses to interpolate"
        )
    v_scale = 0.5 * float(va.abs().mean() + vb.abs().mean()) + _EPS
    a_scale = 0.5 * float(aa.abs().mean() + ab.abs().mean()) + _EPS
    video_curve = (va - vb).abs().mean(dim=(0, 2, 3)) / v_scale  # [T]
    audio_curve = (aa - ab).abs().mean(dim=(0, 1)) / a_scale  # [T40]
    blocks = []
    for span in _block_spans(frames):
        v = video_curve[span["video_t_start"]:span["video_t_end"]]
        s = audio_curve[span["audio_t_start"]:span["audio_t_end"]]
        blocks.append({
            "frames": [span["frame_start"], span["frame_end"]],
            "video": round(float(v.max()), 6) if v.numel() else 0.0,
            "audio": round(float(s.max()), 6) if s.numel() else 0.0,
        })

    first_video = next((blk["frames"][0] for blk in blocks if blk["video"] > tolerance), None)
    hot_ticks = (audio_curve > tolerance).nonzero().flatten()
    first_audio = _frame_of_audio_tick(int(hot_ticks[0]), frames) if hot_ticks.numel() else None
    return {
        "contract": DIVERGENCE_CONTRACT,
        "ready": True,
        "frames": frames,
        "fps": FPS,
        "audio_latent_rate": AUDIO_LATENT_FPS,
        "tolerance": tolerance,
        "video_curve": [round(float(x), 6) for x in video_curve],
        "audio_curve": [round(float(x), 6) for x in audio_curve],
        "blocks": blocks,
        "video_identical": first_video is None,
        "audio_identical": first_audio is None,
        "first_divergent_frame": {"video": first_video, "audio": first_audio},
        "note": "latent distance, not perceptual quality",
    }


# ---------------------------------------------------------------- activity

def latent_activity_profile(
    latent: Any, pcm: Any = None, *, sample_rate: int | None = None, batch_index: int = 0,
    expect_audio: bool = False, static_threshold: float = 0.02, silence_db: float = -50.0,
    suspect_fraction: float = 0.8,
) -> dict[str, Any]:
    """Per-block video-latent motion and PCM loudness with a ``suspect`` verdict.

    Video motion of latent position t is mean|v[t]-v[t-1]| / mean|v[t]|. The
    0->1 transition is skipped (position 0 is a single independently coded
    frame), so the first 5-frame block has no video value. ``suspect`` is set when
    at least ``suspect_fraction`` of measured blocks are static, or (with
    ``expect_audio``) silent. Thresholds are uncalibrated defaults.
    """
    video, _audio_latent, frames = _av_streams(latent, batch_index)
    count = int(video.shape[1])
    motion = torch.full((count,), float("nan"), dtype=torch.float64)
    for t in range(2, count):
        delta = float((video[:, t] - video[:, t - 1]).abs().mean())
        motion[t] = delta / (float(video[:, t].abs().mean()) + _EPS)

    wave = rate = None
    if pcm is not None:
        wave, rate = _pcm_mono(pcm, sample_rate)

    blocks = []
    for span in _block_spans(frames):
        values = motion[span["video_t_start"]:span["video_t_end"]]
        values = values[~torch.isnan(values)]
        block: dict[str, Any] = {"frames": [span["frame_start"], span["frame_end"]],
                                 "video_motion": None, "video_static": None,
                                 "audio_rms_db": None, "silent": None}
        if values.numel():
            block["video_motion"] = round(float(values.mean()), 6)
            block["video_static"] = block["video_motion"] < static_threshold
        if wave is not None:
            start = round(span["frame_start"] * rate / FPS)
            end = round(span["frame_end"] * rate / FPS)
            level = _db(_rms_between(wave, start, end))
            block["audio_rms_db"] = round(level, 2)
            block["silent"] = level < silence_db
        blocks.append(block)

    def fraction(key):
        flags = [blk[key] for blk in blocks if blk[key] is not None]
        return None if not flags else sum(flags) / len(flags)

    static_fraction = fraction("video_static")
    silent_fraction = fraction("silent")
    reasons = []
    if static_fraction is not None and static_fraction >= suspect_fraction:
        reasons.append("static_video")
    if expect_audio and silent_fraction is not None and silent_fraction >= suspect_fraction:
        reasons.append("silence")
    return {
        "contract": ACTIVITY_CONTRACT,
        "frames": frames,
        "blocks": blocks,
        "static_fraction": static_fraction,
        "silent_fraction": silent_fraction,
        "suspect": bool(reasons),
        "reasons": reasons,
        "thresholds": {"static_motion": static_threshold, "silence_db": silence_db,
                       "suspect_fraction": suspect_fraction, "expect_audio": bool(expect_audio)},
    }


__all__ = ["av_sync_score", "latent_activity_profile", "latent_divergence"]
