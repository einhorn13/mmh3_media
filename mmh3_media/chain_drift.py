"""Measured appearance drift of an H3 chain, from video-latent channel statistics.

A scene root records per-channel mean and spread of its video latent. Every accepted
segment records its drift: the RMS over channels of the mean shift (in units of the root
spread) and of the log spread ratio, against the root of its scene. It needs no decoding
and no model; colour and exposure drift show up as channel mean shifts. Statistics pool
batch and space, so roots and segments of any canvas or batch size are comparable.
"""
from __future__ import annotations

from typing import Any, Mapping

import torch

from .errors import MMH3ResourceError

DRIFT_CONTRACT = "mmh3_chain_drift_v1"
# Provisional and opt-in: nothing uses it unless a chain enables it. Calibrate on a GPU chain
# (scene root vs. a visibly drifted segment) before making it a default.
SUGGESTED_DRIFT_THRESHOLD = 0.35
_EPS = 1e-6


def latent_video_stats(video: torch.Tensor) -> dict[str, Any]:
    """Per-channel statistics of a [B,C,T,H,W] video latent, without the first slot.

    Slot 0 encodes a single frame (or holds a keystone), so it is excluded when more
    slots exist; all segments are therefore measured the same way.
    """
    if not isinstance(video, torch.Tensor) or video.ndim != 5:
        raise MMH3ResourceError(f"Drift needs a [B,C,T,H,W] video latent; got {getattr(video, 'shape', None)}")
    body = video.detach()[:, :, 1:] if video.shape[2] > 1 else video.detach()
    # One float copy at most (none for float32); the reduction keeps channels apart.
    var, mean = torch.var_mean(body.float(), dim=(0, 2, 3, 4), correction=0)
    return {
        "contract": DRIFT_CONTRACT,
        "slots": int(body.shape[2]),
        "mean": [round(value, 6) for value in mean.cpu().tolist()],
        "std": [round(value, 6) for value in var.sqrt().cpu().tolist()],
    }


def _vectors(stats: Mapping[str, Any], label: str) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(stats, Mapping) or stats.get("contract") != DRIFT_CONTRACT:
        raise MMH3ResourceError(f"{label} is not {DRIFT_CONTRACT} statistics")
    mean = torch.tensor(stats.get("mean") or [], dtype=torch.float64)
    std = torch.tensor(stats.get("std") or [], dtype=torch.float64)
    if mean.ndim != 1 or not len(mean) or mean.shape != std.shape:
        raise MMH3ResourceError(f"{label} has malformed mean/std vectors")
    return mean, std


def latent_drift(stats: Mapping[str, Any], reference: Mapping[str, Any]) -> float:
    """Distance of ``stats`` from the scene root ``reference``; 0 means identical."""
    mean, std = _vectors(stats, "Segment drift stats")
    mean0, std0 = _vectors(reference, "Scene root drift stats")
    if mean.shape != mean0.shape:
        raise MMH3ResourceError("Drift stats have a different channel count than the scene root")
    scale = std0.clamp_min(_EPS)
    shift = (mean - mean0) / scale
    spread = torch.log(std.clamp_min(_EPS) / scale)
    return round(float(torch.sqrt((shift.square() + spread.square()).mean())), 6)


def scene_root(segments: list[dict[str, Any]], scene_id: Any) -> dict[str, Any] | None:
    """The active first segment (scene_index 0) of ``scene_id``."""
    return next(
        (item for item in segments
         if isinstance(item, dict) and item.get("scene_id") == scene_id
         and item.get("scene_index") == 0 and item.get("status") == "active"),
        None,
    )


def scene_drift(segments: list[dict[str, Any]], segment: Mapping[str, Any], stats: Mapping[str, Any]) -> float | None:
    """Drift of ``segment`` against the active root of its scene; None without root statistics."""
    if segment.get("scene_index") == 0:
        return 0.0
    root = scene_root(segments, segment.get("scene_id"))
    reference = root.get("latent_stats") if root is not None else None
    return latent_drift(stats, reference) if isinstance(reference, Mapping) else None


__all__ = [
    "DRIFT_CONTRACT", "SUGGESTED_DRIFT_THRESHOLD", "latent_drift", "latent_video_stats", "scene_drift", "scene_root",
]
