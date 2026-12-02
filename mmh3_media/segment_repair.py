"""Repair a time interval of an H3 clip while the rest stays protected.

The plan reports the requested interval and the effective one after rounding out to
causal H3 VAE frame groups (1,4,4,...), because a partially masked group is
regenerated whole. Sampling uses the AV edit mask (``av_edit``); exact protection
is restored afterwards with MMH3 AV Protection Restore. The source is never edited
in place and the clip length never changes.
"""
from __future__ import annotations

import math
from typing import Any

import torch

from .av_edit import apply_av_edit_policy, video_frame_groups
from .errors import MMH3ResourceError
from .constants import AUDIO_LATENT_FPS, FPS
from .h3 import nested_parts, validate_h3_av_latent

CONTRACT = "mmh3_segment_repair_v1"
# One 40 Hz audio cell lasts 25 ms; a 10 ms ramp keeps two fades inside one protected cell apart.
AUDIO_FADE_SECONDS = 0.01
REPAIR_MODES = ("replace", "masked", "seam")
AUDIO_MODES = ("preserve", "regenerate", "follow_video")
_SEAM_BASELINE_RADIUS = 4


def _seconds(value: float, label: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise MMH3ResourceError(f"{label} must be finite nonnegative seconds")
    return float(value)


def requested_interval(frames: int, mode: str, start_seconds: float, end_seconds: float,
                       seam_width_frames: int) -> tuple[int, int]:
    start = _seconds(start_seconds, "Repair start")
    if mode == "seam":
        if type(seam_width_frames) is not int or seam_width_frames < 2:
            raise MMH3ResourceError("Seam repair needs a width of at least 2 frames")
        center = round(start * FPS)
        first = center - seam_width_frames // 2
        first, last = max(0, first), min(frames, first + seam_width_frames)
    else:
        end = _seconds(end_seconds, "Repair end")
        if end <= start:
            raise MMH3ResourceError("Repair end must be after its start")
        first, last = math.floor(start * FPS + 1e-9), min(frames, math.ceil(end * FPS - 1e-9))
    if not 0 <= first < last <= frames:
        raise MMH3ResourceError(f"Repair interval is outside the clip (0–{frames / FPS:.3f} s)")
    return first, last


def effective_interval(frames: int, first: int, last: int) -> tuple[int, int, int]:
    """Round out to whole VAE groups; returns (start, end, latent_groups)."""
    touched = [(a, b) for a, b in video_frame_groups(frames) if a < last and b > first]
    return touched[0][0], touched[-1][1], len(touched)


def _spatial(mask: Any, frames: int, first: int, last: int, height: int, width: int) -> torch.Tensor:
    if not isinstance(mask, torch.Tensor) or mask.ndim not in (2, 3):
        raise MMH3ResourceError("Masked repair needs a MASK [H,W], [interval,H,W] or [frames,H,W]")
    batch = mask.unsqueeze(0) if mask.ndim == 2 else mask
    if tuple(batch.shape[-2:]) != (height, width):
        raise MMH3ResourceError(f"Repair mask must be {width}x{height}; got {batch.shape[-1]}x{batch.shape[-2]}")
    if batch.shape[0] == 1:
        return batch.expand(last - first, -1, -1)
    if batch.shape[0] == last - first:
        return batch
    if batch.shape[0] == frames:
        return batch[first:last]
    raise MMH3ResourceError(
        f"Repair mask has {batch.shape[0]} frames; expected 1, the interval ({last - first}) or the clip ({frames})")


def plan_segment_repair(latent: dict, *, mode: str = "replace", start_seconds: float = 0.0,
                        end_seconds: float = 1.0, seam_width_frames: int = 16, audio: str = "preserve",
                        mask: Any = None) -> tuple[dict, dict[str, Any]]:
    if mode not in REPAIR_MODES:
        raise MMH3ResourceError(f"Repair mode must be one of {REPAIR_MODES}")
    if audio not in AUDIO_MODES:
        raise MMH3ResourceError(f"Repair audio must be one of {AUDIO_MODES}")
    info = validate_h3_av_latent(latent, strict_audio_length=True)
    if info.frames is None:
        raise MMH3ResourceError("Repair requires the H3 temporal grid")
    frames = info.frames
    first, last = requested_interval(frames, mode, start_seconds, end_seconds, seam_width_frames)
    eff_first, eff_last, groups = effective_interval(frames, first, last)

    video_mask = torch.zeros((frames, info.height, info.width), dtype=torch.float32)
    if mode == "masked":
        if mask is None:
            raise MMH3ResourceError("Masked repair needs a mask input")
        region = _spatial(mask, frames, first, last, info.height, info.width).float()
        if not torch.isfinite(region).all() or (region < 0).any() or (region > 1).any():
            raise MMH3ResourceError("Repair mask values must be finite and within [0,1]")
        video_mask[first:last] = region.to(video_mask)
    else:
        video_mask[first:last] = 1.0
    if not video_mask.any():
        raise MMH3ResourceError("Repair mask selects nothing inside the interval")

    audio_policy = {"preserve": "preserve", "regenerate": "intervals", "follow_video": "follow_video"}[audio]
    intervals = [[eff_first, eff_last]] if audio == "regenerate" else []
    edited, edit_report = apply_av_edit_policy(latent, video_policy="mask", audio_policy=audio_policy,
                                               video_mask=video_mask, audio_intervals=intervals)
    seams = [boundary for boundary in (eff_first, eff_last) if 0 < boundary < frames]
    # New PCM is delivered exactly where the audio latent was editable, not on video frame edges.
    active = (nested_parts(edited["noise_mask"])[1] > 0).flatten(0, -2).any(0).tolist()
    edges = [i for i in range(len(active) + 1)
             if (i < len(active) and active[i]) != (i > 0 and active[i - 1])]
    audio_splice = {"grid_hz": AUDIO_LATENT_FPS, "cell_count": len(active),
                    "cells": [list(pair) for pair in zip(edges[::2], edges[1::2])],
                    "fade_seconds": AUDIO_FADE_SECONDS, "curve": "half_cosine",
                    "fade_placement": "protected side of each seam",
                    # Protected PCM changed by the fades; all other protected samples stay bit-exact.
                    "protected_pcm_crossfaded_seconds": round(AUDIO_FADE_SECONDS * sum(
                        (left > 0) + (right < len(active)) for left, right in zip(edges[::2], edges[1::2])), 6)}
    report = {
        "contract": CONTRACT, "mode": mode, "audio": audio, "frames": frames, "fps": FPS,
        "requested": {"start_frame": first, "end_frame": last,
                      "start_seconds": round(first / FPS, 4), "end_seconds": round(last / FPS, 4)},
        "effective": {"start_frame": eff_first, "end_frame": eff_last, "latent_groups": groups,
                      "start_seconds": round(eff_first / FPS, 4), "end_seconds": round(eff_last / FPS, 4)},
        "context_before_frames": eff_first, "context_after_frames": frames - eff_last,
        "seams": seams, "audio_splice": audio_splice, "duration_preserved": True, "av_edit": edit_report,
    }
    return edited, report


def _splice_note(splice: dict[str, Any] | None) -> str:
    if not splice or not splice["protected_pcm_crossfaded_seconds"]:
        return ""
    return (f" ({splice['protected_pcm_crossfaded_seconds'] * 1000:.0f} ms of protected PCM crossfaded "
            f"with {splice['curve']} fades)")


def repair_summary(report: dict[str, Any]) -> str:
    req, eff = report["requested"], report["effective"]
    rounded = "" if (req["start_frame"], req["end_frame"]) == (eff["start_frame"], eff["end_frame"]) else \
        f" (requested {req['start_seconds']:.3f}–{req['end_seconds']:.3f} s, rounded to VAE groups)"
    return (f"Repair {report['mode']}: {eff['start_seconds']:.3f}–{eff['end_seconds']:.3f} s, "
            f"frames {eff['start_frame']}–{eff['end_frame']} of {report['frames']}{rounded}; "
            f"{eff['latent_groups']} latent groups regenerate; audio {report['audio']}"
            f"{_splice_note(report.get('audio_splice'))}; "
            f"context {report['context_before_frames']} before / {report['context_after_frames']} after.")


def repair_audio_gain(splice: dict[str, Any], samples: int, rate: int) -> torch.Tensor:
    """Weight of the decoded track per sample: 1 in editable cells, half-cosine ramps outside them."""
    gain = torch.zeros(samples, dtype=torch.float64)
    fade = round(splice["fade_seconds"] * rate)
    ramp = 0.5 - 0.5 * torch.cos(math.pi * (torch.arange(fade, dtype=torch.float64) + 0.5) / max(fade, 1))
    for left, right in splice["cells"]:
        first = min(samples, round(left * rate / splice["grid_hz"]))
        # The last cell may end past the PCM or before it; the clip end has no protected side.
        last = samples if right == splice["cell_count"] else min(samples, round(right * rate / splice["grid_hz"]))
        gain[first:last] = 1.0
        lead = min(fade, first)
        gain[first - lead:first] = torch.maximum(gain[first - lead:first], ramp[fade - lead:])
        tail = min(fade, samples - last)
        gain[last:last + tail] = torch.maximum(gain[last:last + tail], ramp.flip(0)[:tail])
    return gain


def deliver_repaired_audio(packet, decoded, audio_source):
    """Keep the take's PCM outside the editable audio cells at its original sample rate."""
    from .audio_preservation import checked_audio, fit_audio_samples, select_source_audio
    report = packet.manifest["extensions"]["minimax_h3"]["segment_repair"]
    primary = packet.get_primary("audio")
    original = packet.ref(primary["id"]).materialize() if primary else select_source_audio(packet, audio_source)[0]
    if original is None:
        if report["audio"] == "preserve":
            return {**decoded, "waveform": torch.zeros_like(decoded["waveform"])}
        original = {**decoded, "waveform": torch.zeros_like(decoded["waveform"])}
    if report["audio"] == "preserve":
        return original
    waveform, rate = checked_audio(original)
    audio, decoded_rate = checked_audio(decoded)
    if rate != decoded_rate:
        from torchaudio.functional import resample
        audio = resample(audio.float(), decoded_rate, rate)
    if waveform.shape[1] == 1:
        audio = audio.mean(dim=1, keepdim=True)
    audio = fit_audio_samples({"waveform": audio, "sample_rate": rate}, waveform.shape[-1])["waveform"]
    gain = repair_audio_gain(report["audio_splice"], waveform.shape[-1], rate).to(waveform)
    mixed = waveform * (1 - gain) + audio.to(waveform) * gain
    return {**original, "waveform": torch.where(gain > 0, mixed, waveform)}


def _frame_jump(video: torch.Tensor, index: int) -> float:
    return float((video[index] - video[index - 1]).abs().mean())


def compare_repair(original: torch.Tensor, repaired: torch.Tensor, report: dict[str, Any]) -> tuple[torch.Tensor, dict[str, Any]]:
    """Side-by-side IMAGE and seam metrics: the jump at each seam vs. nearby motion of the original."""
    for label, value in (("original", original), ("repaired", repaired)):
        if not isinstance(value, torch.Tensor) or value.ndim != 4:
            raise MMH3ResourceError(f"{label} must be an IMAGE batch [frames,H,W,C]")
    if original.shape != repaired.shape:
        raise MMH3ResourceError(f"Original {tuple(original.shape)} and repaired {tuple(repaired.shape)} differ; "
                                "a repair never changes duration or size")
    if report.get("contract") != CONTRACT or report.get("frames") != original.shape[0]:
        raise MMH3ResourceError("repair_info_json does not describe these frames")
    frames = original.shape[0]
    first, last = report["effective"]["start_frame"], report["effective"]["end_frame"]
    original_f, repaired_f = original.float(), repaired.float()
    seams = []
    for boundary in report.get("seams", []):
        lo, hi = max(1, boundary - _SEAM_BASELINE_RADIUS), min(frames, boundary + _SEAM_BASELINE_RADIUS + 1)
        baseline = sorted(_frame_jump(original_f, i) for i in range(lo, hi))
        median = baseline[len(baseline) // 2] if baseline else 0.0
        jump = _frame_jump(repaired_f, boundary)
        seams.append({"frame": boundary, "seconds": round(boundary / FPS, 4), "jump": round(jump, 6),
                      "original_motion": round(median, 6), "ratio": round(jump / median, 3) if median > 0 else None})
    outside = torch.ones(frames, dtype=torch.bool)
    outside[first:last] = False
    drift = float((repaired_f[outside] - original_f[outside]).abs().mean()) if outside.any() else 0.0
    metrics = {"contract": "mmh3_segment_repair_compare_v1", "seams": seams,
               "protected_mean_abs_diff": round(drift, 6),
               "worst_seam_ratio": max((s["ratio"] for s in seams if s["ratio"] is not None), default=None)}
    divider = original_f.new_ones((frames, original.shape[1], 4, original.shape[3]))
    return torch.cat([original_f, divider, repaired_f], dim=2).clamp(0, 1), metrics


__all__ = ["AUDIO_FADE_SECONDS", "AUDIO_MODES", "CONTRACT", "REPAIR_MODES", "compare_repair",
           "deliver_repaired_audio", "effective_interval", "plan_segment_repair", "repair_audio_gain",
           "repair_summary", "requested_interval"]
