"""Masks bound to source time: a static mask or a tracked MASK batch with its own FPS.

A segment never stretches a mask. Each output frame takes the mask frame shown at
the same source instant as the AV data of that frame, so a continuation's repeated
context receives exactly the mask its parent used, and a tracked sequence that does
not cover the segment is rejected before sampling.

Timeline frames are the 24-FPS H3 clock (``video_reference_timeline``). A mask
anchored at ``source_start_frame`` maps mask frame ``i`` to timeline instant
``source_start_frame / 24 + i / fps``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from .errors import MMH3ResourceError

CONTRACT = "mmh3_mask_timeline_v1"
TIMELINE_FPS = 24
MASK_MODES = ("tracked", "static")
_EPSILON = 1e-6
_ASPECT_TOLERANCE = 0.01


@dataclass(frozen=True)
class MaskTimeline:
    mode: str
    fps: float | None
    source_start_frame: int
    frames: int

    def as_dict(self) -> dict[str, Any]:
        return {"contract": CONTRACT, "mode": self.mode, "fps": self.fps,
                "source_start_frame": self.source_start_frame, "frames": self.frames}


def _as_mask_batch(mask: Any) -> torch.Tensor:
    if not isinstance(mask, torch.Tensor) or mask.ndim not in (2, 3):
        raise MMH3ResourceError(f"MASK must be [H,W] or [frames,H,W]; got {getattr(mask, 'shape', None)}")
    batch = mask.unsqueeze(0) if mask.ndim == 2 else mask
    if batch.shape[0] < 1 or batch.shape[-1] < 1 or batch.shape[-2] < 1:
        raise MMH3ResourceError("MASK must contain at least one non-empty frame")
    if not torch.isfinite(batch).all() or (batch < 0).any() or (batch > 1).any():
        raise MMH3ResourceError("MASK values must be finite and within [0,1]")
    return batch


def build_mask_timeline(mask: Any, *, mode: str = "tracked", fps: float = 24.0,
                        source_start_seconds: float = 0.0) -> MaskTimeline:
    if mode not in MASK_MODES:
        raise MMH3ResourceError(f"Mask timeline mode must be one of {MASK_MODES}")
    batch = _as_mask_batch(mask)
    if type(source_start_seconds) not in (int, float) or not math.isfinite(source_start_seconds) or source_start_seconds < 0:
        raise MMH3ResourceError("Mask source start must be finite and nonnegative seconds")
    start = round(float(source_start_seconds) * TIMELINE_FPS)
    if mode == "static":
        if batch.shape[0] != 1:
            raise MMH3ResourceError("A static mask has one frame; use tracked mode for a MASK batch")
        return MaskTimeline("static", None, start, 1)
    if type(fps) not in (int, float) or not math.isfinite(fps) or not 0 < fps <= 240:
        raise MMH3ResourceError("Tracked mask FPS must be within (0, 240]")
    return MaskTimeline("tracked", float(fps), start, int(batch.shape[0]))


def mask_timeline_from_resource(resource: dict[str, Any]) -> MaskTimeline:
    value = (resource.get("extensions") or {}).get("minimax_h3", {}).get("mask_timeline")
    if value is None:
        # A plain mask resource is static only when it has one frame; never guess a tracked FPS.
        raise MMH3ResourceError("Mask resource has no timing; store it with MMH3 Mask Timeline first")
    if (not isinstance(value, dict) or value.get("contract") != CONTRACT or value.get("mode") not in MASK_MODES
            or type(value.get("source_start_frame")) is not int or value["source_start_frame"] < 0
            or type(value.get("frames")) is not int or value["frames"] < 1):
        raise MMH3ResourceError("Unknown or malformed mask timeline")
    fps = value.get("fps")
    if value["mode"] == "static" and value["frames"] != 1:
        raise MMH3ResourceError("A static mask timeline must contain one frame")
    if value["mode"] == "tracked" and (type(fps) not in (int, float) or not 0 < fps <= 240):
        raise MMH3ResourceError("Tracked mask timeline has an invalid FPS")
    return MaskTimeline(value["mode"], None if value["mode"] == "static" else float(fps),
                        value["source_start_frame"], value["frames"])


def segment_window(packet: Any, frames: int, start_seconds: float | None = None) -> dict[str, Any]:
    """The timeline interval of this segment: explicit start, the AV clock, or frame 0."""
    if type(frames) is not int or frames < 1:
        raise MMH3ResourceError("Segment frame count must be a positive integer")
    if start_seconds is not None and (type(start_seconds) not in (int, float) or not math.isfinite(start_seconds)):
        raise MMH3ResourceError("Segment start must be finite")
    if start_seconds is not None and start_seconds >= 0:
        start = round(float(start_seconds) * TIMELINE_FPS)
        return {"start_frame": start, "end_frame": start + frames, "context_frames": 0, "source": "explicit"}
    extensions = packet.manifest.get("extensions", {}).get("minimax_h3", {}) if packet is not None else {}
    for key in ("video_reference_timeline", "audio_timeline"):
        clock = extensions.get(key)
        if not isinstance(clock, dict):
            continue
        start, end, context = (clock.get(k) for k in ("segment_start_frame", "segment_end_frame", "context_frames"))
        if (any(type(v) is not int for v in (start, end, context)) or start < 0
                or not 0 <= context < end - start):
            raise MMH3ResourceError(f"Invalid {key} bounds")
        if end - start != frames:
            raise MMH3ResourceError(
                f"{key} window is {end - start} frames but the segment has {frames}; "
                "prepare the mask for the same segment that will be sampled")
        return {"start_frame": start, "end_frame": end, "context_frames": context, "source": key}
    return {"start_frame": 0, "end_frame": frames, "context_frames": 0, "source": "segment_start"}


def _source_indices(timeline: MaskTimeline, start: int, end: int) -> list[int]:
    if timeline.mode == "static":
        return [0] * (end - start)
    indices = []
    for frame in range(start, end):
        index = math.floor((frame - timeline.source_start_frame) * timeline.fps / TIMELINE_FPS + _EPSILON)
        indices.append(index)
    first, last = indices[0], indices[-1]
    if first < 0 or last >= timeline.frames:
        covered_end = timeline.source_start_frame + math.ceil(timeline.frames * TIMELINE_FPS / timeline.fps - _EPSILON)
        raise MMH3ResourceError(
            f"Tracked mask covers timeline frames [{timeline.source_start_frame}, {covered_end}) but the segment needs "
            f"[{start}, {end}); masks are never stretched. Extend the mask track or move its start.")
    return indices


def _fit_spatial(batch: torch.Tensor, height: int | None, width: int | None) -> tuple[torch.Tensor, bool]:
    if height is None or width is None or tuple(batch.shape[-2:]) == (height, width):
        return batch, False
    source_aspect = batch.shape[-1] / batch.shape[-2]
    target_aspect = width / height
    if abs(source_aspect / target_aspect - 1) > _ASPECT_TOLERANCE:
        raise MMH3ResourceError(
            f"Mask aspect {batch.shape[-1]}x{batch.shape[-2]} differs from the video {width}x{height}; "
            "crop the mask to the video framing first")
    resized = F.interpolate(batch[:, None].float(), size=(height, width), mode="bilinear", align_corners=False)
    return resized[:, 0].clamp_(0, 1), True


def select_segment_mask(mask: Any, timeline: MaskTimeline, window: dict[str, Any], *,
                        height: int | None = None, width: int | None = None) -> tuple[torch.Tensor, dict[str, Any]]:
    batch = _as_mask_batch(mask)
    if batch.shape[0] != timeline.frames:
        raise MMH3ResourceError(f"Mask has {batch.shape[0]} frames but its timeline records {timeline.frames}")
    start, end = window["start_frame"], window["end_frame"]
    indices = _source_indices(timeline, start, end)
    selected = batch.index_select(0, torch.tensor(indices, dtype=torch.long, device=batch.device))
    selected, resized = _fit_spatial(selected, height, width)
    context = window.get("context_frames", 0)
    report = {
        "contract": "mmh3_mask_segment_v1", "timeline": timeline.as_dict(), "window": dict(window),
        "frames": end - start, "height": int(selected.shape[-2]), "width": int(selected.shape[-1]),
        "source_mask_frames": [indices[0], indices[-1]], "unique_mask_frames": len(set(indices)),
        "repeated_context_mask_frames": [indices[0], indices[context - 1]] if context else None,
        "resized": resized, "coverage": round(float(selected.mean(dtype=torch.float32)), 6),
    }
    return selected.contiguous(), report


def mask_preview(mask: torch.Tensor) -> torch.Tensor:
    """Grayscale IMAGE [frames,H,W,3] of the effective mask."""
    batch = _as_mask_batch(mask)
    return batch.float()[..., None].expand(-1, -1, -1, 3).contiguous()


__all__ = [
    "CONTRACT", "MASK_MODES", "MaskTimeline", "build_mask_timeline", "mask_preview",
    "mask_timeline_from_resource", "segment_window", "select_segment_mask",
]
