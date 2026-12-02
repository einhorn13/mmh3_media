from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from .constants import AUDIO_SAMPLE_RATE, FPS
from .core import MMH3Media
from .errors import MMH3ResourceError
from .resource_model import resource_facts


@dataclass(frozen=True)
class StitchCompatibility:
    ready: bool
    facts: tuple[dict[str, Any], ...]
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ready": self.ready,
            "contract": "mmh3_decoded_stitch_compatibility_v1",
            "segments": list(self.facts),
            "reasons": list(self.reasons),
        }


@dataclass(frozen=True)
class StitchPlan:
    video_mode: str
    audio_mode: str
    overlap_frames: int
    output_frames: int
    output_audio_samples: int
    segments: tuple[dict[str, Any], ...]
    seam_strategy: str = "manual"
    color_match_mode: str = "off"
    color_match_strength: float = 1.0
    color_match_decay_frames: int = 24

    def to_dict(self) -> dict[str, Any]:
        return {
            "ready": True,
            "contract": "mmh3_decoded_av_stitch_v2",
            "fps": FPS,
            "audio_sample_rate": AUDIO_SAMPLE_RATE,
            "video_mode": self.video_mode,
            "audio_mode": self.audio_mode,
            "overlap_frames": self.overlap_frames,
            "output_frames": self.output_frames,
            "output_audio_samples": self.output_audio_samples,
            "duration_seconds": self.output_frames / FPS,
            "segments": list(self.segments),
            "seam_strategy": self.seam_strategy,
            "color_match_mode": self.color_match_mode,
            "color_match_strength": self.color_match_strength,
            "color_match_decay_frames": self.color_match_decay_frames,
            "audio_boundary_policy": "absolute_round(frame_index*sample_rate/fps)",
            "latent_concat_used": False,
            "auto_seam_policy": {
                "timeline": "fixed_overlap_no_duration_shift",
                "video_methods": ["crossfade", "ownership_cut"],
                "selection": "scene_and_motion_aware" if self.seam_strategy == "auto_seamless" else "manual",
                "color_match_scope": "seam_local_with_decay",
            },
        }

    def summary(self) -> str:
        return (
            f"READY · F05 decoded stitch · {len(self.segments)} segments · "
            f"{self.output_frames}f / {self.output_audio_samples} samples · {self.video_mode}"
        )


def resolve_stitch_transition(transition: str, transition_frames: int, frame_counts: Sequence[int]) -> tuple[str, str, int]:
    """Auto = 0.25 s, shortened for small clips; context ownership is resolved by context_ownership."""
    if transition == "Cut":
        return "cut", "cut", 0
    if transition not in {"Crossfade", "Auto Seamless"}:
        raise MMH3ResourceError(f"Unknown stitch transition {transition!r}")
    shortest = min(frame_counts)
    requested = int(transition_frames)
    if requested < 0:
        raise MMH3ResourceError("Transition frames must be 0 (automatic) or positive")
    overlap = requested or min(round(FPS * 0.25), shortest // 2)
    if overlap < 1 or overlap >= shortest:
        raise MMH3ResourceError("Crossfade needs at least two frames per segment and a transition shorter than every segment")
    return "crossfade", "half_cosine", overlap


def pcm_boundary(frame_index: int, sample_rate: int = AUDIO_SAMPLE_RATE) -> int:
    """Absolute PCM sample at a 24 FPS frame boundary."""
    frame_index = int(frame_index)
    if frame_index < 0:
        raise MMH3ResourceError("PCM frame boundary cannot be negative")
    return round(frame_index * int(sample_rate) / FPS)


def _metadata_number(metadata: dict[str, Any], key: str, cast):
    try:
        value = cast(metadata.get(key))
    except (TypeError, ValueError):
        return None
    return value if value > 0 else None


def inspect_stitch_packet(
    packet: MMH3Media,
    *,
    index: int = 0,
    expected_dimensions: tuple[int, int] | None = None,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    """Inspect one decoded segment without materializing its video or audio payload."""
    reasons: list[str] = []
    if not isinstance(packet, MMH3Media):
        return {}, (f"Segment {index} is not an MMH3_MEDIA packet.",)
    video = packet.get_primary("video")
    audio = packet.get_primary("audio")
    if video is None or video.get("kind") != "video":
        reasons.append(f"Segment {index} has no primary decoded video.")
    if audio is None or audio.get("kind") != "audio":
        reasons.append(f"Segment {index} has no primary decoded audio.")
    video_meta = resource_facts(video) if isinstance(video, dict) else {}
    audio_meta = resource_facts(audio) if isinstance(audio, dict) else {}
    width, height = video_meta.get("width"), video_meta.get("height")
    dimensions = (int(width), int(height)) if isinstance(width, int) and isinstance(height, int) else None
    fps = _metadata_number(video_meta, "fps", float)
    if fps is None:
        fps = _metadata_number(packet.manifest.get("generation", {}), "fps", float)
    frame_count = _metadata_number(video_meta, "frames", int)
    sample_rate = _metadata_number(audio_meta, "sample_rate", int)
    channels = _metadata_number(audio_meta, "channels", int)
    samples = _metadata_number(audio_meta, "samples", int)
    if dimensions is None or dimensions[0] <= 0 or dimensions[1] <= 0:
        reasons.append(f"Segment {index} cannot prove decoded video dimensions from its canonical descriptor.")
    elif expected_dimensions is not None and dimensions != expected_dimensions:
        reasons.append(
            f"Segment {index} canvas {dimensions[0]}x{dimensions[1]} differs from "
            f"{expected_dimensions[0]}x{expected_dimensions[1]}."
        )
    if fps != float(FPS):
        reasons.append(f"Segment {index} must prove {FPS} FPS; got {fps!r}.")
    if frame_count is None:
        reasons.append(f"Segment {index} has no decoded frame_count metadata.")
    if sample_rate != AUDIO_SAMPLE_RATE:
        reasons.append(f"Segment {index} must prove {AUDIO_SAMPLE_RATE} Hz audio; got {sample_rate!r}.")
    if channels != 2:
        reasons.append(f"Segment {index} must prove stereo audio; got {channels!r} channel(s).")
    if samples is None:
        reasons.append(f"Segment {index} has no decoded audio sample count metadata.")
    elif frame_count is not None:
        delta = samples - pcm_boundary(frame_count)
        if abs(delta) > math.ceil(AUDIO_SAMPLE_RATE / FPS):
            reasons.append(
                f"Segment {index} AV duration mismatch is {delta} samples; "
                "maximum safe conform/trim is one video frame."
            )
    return {
        "index": index,
        "packet_id": packet.manifest["id"],
        "video_resource_id": video.get("id") if isinstance(video, dict) else None,
        "audio_resource_id": audio.get("id") if isinstance(audio, dict) else None,
        "dimensions": list(dimensions) if dimensions is not None else None,
        "fps": fps,
        "frame_count": frame_count,
        "audio_sample_rate": sample_rate,
        "audio_channels": channels,
        "audio_samples": samples,
    }, tuple(reasons)


def inspect_stitch_packets(packets: Sequence[MMH3Media]) -> StitchCompatibility:
    if len(packets) < 2:
        return StitchCompatibility(False, (), ("F05 stitch requires at least two ordered packets.",))
    reasons: list[str] = []
    facts: list[dict[str, Any]] = []
    expected_dimensions: tuple[int, int] | None = None
    for index, packet in enumerate(packets):
        fact, packet_reasons = inspect_stitch_packet(
            packet,
            index=index,
            expected_dimensions=expected_dimensions,
        )
        reasons.extend(packet_reasons)
        if fact:
            facts.append(fact)
            dimensions = fact.get("dimensions")
            if expected_dimensions is None and isinstance(dimensions, list) and len(dimensions) == 2:
                expected_dimensions = (int(dimensions[0]), int(dimensions[1]))
    return StitchCompatibility(not reasons, tuple(facts), tuple(reasons))


def _normalize_audio_length(
    waveform: torch.Tensor,
    target_samples: int,
    *,
    tolerance_samples: int,
) -> tuple[torch.Tensor, str, int]:
    actual = int(waveform.shape[-1])
    delta = target_samples - actual
    if abs(delta) > tolerance_samples:
        raise MMH3ResourceError(
            f"Decoded audio differs from its absolute PCM boundary by {delta} samples; "
            f"safe limit is {tolerance_samples}"
        )
    if delta == 0:
        return waveform, "none", 0
    if delta < 0:
        return waveform[..., :target_samples], "trim", delta
    if actual < 2:
        raise MMH3ResourceError("Audio undershoot cannot be time-conformed from fewer than two samples")
    conformed = F.interpolate(waveform, size=target_samples, mode="linear", align_corners=False)
    return conformed, "time_conform", delta
