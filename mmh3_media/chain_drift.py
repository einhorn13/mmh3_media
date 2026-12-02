"""Measured appearance and voice drift of an H3 chain, from video- and audio-latent statistics.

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
# Voice drift: the same distance over the [B,32,2,T40] audio latent (64 features), only over
# ticks that are not silence. It reacts to timbre and also to a change of background or music,
# so it is advice, never a gate. Provisional threshold; calibrate on stored chains.
AUDIO_DRIFT_CONTRACT = "mmh3_chain_audio_drift_v1"
SUGGESTED_AUDIO_DRIFT_THRESHOLD = 0.5
MIN_ACTIVE_TICKS = 8  # 0.2 s of sound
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


def latent_audio_stats(audio: torch.Tensor, active: torch.Tensor | None = None) -> dict[str, Any] | None:
    """Per-feature statistics of a [B,32,2,T40] audio latent over its active ticks.

    The 32x2 latent features stay apart (64 means and spreads); batch and ticks pool. ``active``
    is a boolean [T] mask (see :func:`pcm_active_ticks`) that keeps silence out of the
    statistics; without it every tick counts. Returns None when fewer than
    ``MIN_ACTIVE_TICKS`` ticks are active: a silent take has no voice to compare.
    """
    if not isinstance(audio, torch.Tensor) or audio.ndim != 4:
        raise MMH3ResourceError(f"Voice drift needs a [B,C,2,T] audio latent; got {getattr(audio, 'shape', None)}")
    body = audio.detach()
    ticks = int(body.shape[-1])
    source = "all"
    if active is not None:
        active = torch.as_tensor(active, dtype=torch.bool).reshape(-1).to(body.device)
        if int(active.shape[0]) != ticks:
            raise MMH3ResourceError(f"Active tick mask has {int(active.shape[0])} ticks; the audio latent has {ticks}")
        body = body[..., active]
        source = "pcm"
    if int(body.shape[-1]) < MIN_ACTIVE_TICKS:
        return None
    features = body.float().movedim(-1, 1).reshape(-1, body.shape[1] * body.shape[2])  # [B*T, 64]
    var, mean = torch.var_mean(features, dim=0, correction=0)
    return {
        "contract": AUDIO_DRIFT_CONTRACT,
        "ticks": int(body.shape[-1]),
        "active_source": source,
        "mean": [round(value, 6) for value in mean.cpu().tolist()],
        "std": [round(value, 6) for value in var.sqrt().cpu().tolist()],
    }


def pcm_active_ticks(waveform: torch.Tensor, sample_rate: int, ticks: int, *,
                     floor_db: float = -50.0, relative_db: float = -30.0) -> torch.Tensor:
    """Boolean [ticks] mask of 40 Hz ticks whose PCM is not silence.

    A tick is active when its RMS (power averaged over channels) is above ``floor_db`` dBFS and
    within ``relative_db`` of the take's 95th-percentile tick. PCM shorter than the tick grid is
    zero-padded (padding is silent), longer PCM is cropped.
    """
    from .constants import AUDIO_LATENT_FPS

    rows = waveform.detach().reshape(-1, int(waveform.shape[-1])).double()
    hop = float(sample_rate) / AUDIO_LATENT_FPS
    edges = [min(int(round(index * hop)), int(rows.shape[-1])) for index in range(int(ticks) + 1)]
    power = rows.square().mean(dim=0)
    cumsum = torch.cat([power.new_zeros(1), power.cumsum(0)])
    sums = cumsum[edges[1:]] - cumsum[edges[:-1]]
    width = max(1, int(round(hop)))
    db = 10.0 * torch.log10(sums / width + 1e-20)
    if not len(db):
        return torch.zeros(0, dtype=torch.bool)
    level = max(float(floor_db), float(torch.quantile(db, 0.95)) + float(relative_db))
    return db > level


def _vectors(stats: Mapping[str, Any], label: str, contract: str = DRIFT_CONTRACT) -> tuple[torch.Tensor, torch.Tensor]:
    if not isinstance(stats, Mapping) or stats.get("contract") != contract:
        raise MMH3ResourceError(f"{label} is not {contract} statistics")
    mean = torch.tensor(stats.get("mean") or [], dtype=torch.float64)
    std = torch.tensor(stats.get("std") or [], dtype=torch.float64)
    if mean.ndim != 1 or not len(mean) or mean.shape != std.shape:
        raise MMH3ResourceError(f"{label} has malformed mean/std vectors")
    return mean, std


def latent_drift(stats: Mapping[str, Any], reference: Mapping[str, Any]) -> float:
    """Distance of ``stats`` from the scene root ``reference``; 0 means identical.

    Works for video (``latent_video_stats``) and voice (``latent_audio_stats``) statistics;
    both sides must come from the same kind.
    """
    contract = stats.get("contract") if isinstance(stats, Mapping) else None
    contract = contract if contract in (DRIFT_CONTRACT, AUDIO_DRIFT_CONTRACT) else DRIFT_CONTRACT
    mean, std = _vectors(stats, "Segment drift stats", contract)
    mean0, std0 = _vectors(reference, "Scene root drift stats", contract)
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


def scene_drift(segments: list[dict[str, Any]], segment: Mapping[str, Any], stats: Mapping[str, Any],
                key: str = "latent_stats") -> float | None:
    """Drift of ``segment`` against the active root of its scene; None without root statistics.

    ``key`` names the root statistics: ``latent_stats`` (picture) or ``audio_latent_stats`` (voice).
    """
    if segment.get("scene_index") == 0:
        return 0.0
    root = scene_root(segments, segment.get("scene_id"))
    reference = root.get(key) if root is not None else None
    return latent_drift(stats, reference) if isinstance(reference, Mapping) else None


def audio_drift_warning(drift: float | None, threshold: float = SUGGESTED_AUDIO_DRIFT_THRESHOLD) -> str | None:
    """Advice text when the voice moved away from the scene root; None while it stays close.

    Text only: it never blocks, re-anchors or changes readiness. The threshold is uncalibrated.
    """
    if drift is None or drift < threshold:
        return None
    return (f"voice drift {drift:.3f} >= {threshold:g} (provisional, uncalibrated threshold): the voice may "
            "have moved away from the scene root; listen, then start a new scene or add a voice reference")


__all__ = [
    "AUDIO_DRIFT_CONTRACT", "DRIFT_CONTRACT", "SUGGESTED_AUDIO_DRIFT_THRESHOLD", "SUGGESTED_DRIFT_THRESHOLD",
    "audio_drift_warning", "latent_audio_stats", "latent_drift", "latent_video_stats", "pcm_active_ticks",
    "scene_drift", "scene_root",
]
