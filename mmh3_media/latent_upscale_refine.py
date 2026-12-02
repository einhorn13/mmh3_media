"""Refine stage after a learned latent upscale: strict refine targets, HR second-pass sampling and stitched-segment targets."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping
import torch
from .archive import get_resource_payload
from .continuation import h3_audio_t_from_exact_frames, h3_video_t_from_frames, is_exact_h3_av_handover_boundary
from .core import MMH3Media
from .errors import MMH3ResourceError
from .h3_contract import h3_latent_contract_from_resource
from .h3 import concat_h3_av_latent, make_nested_tensor, nested_parts, validate_h3_av_latent
from .latent_cut import cut_h3_prefix, recorded_cut
from .util import deep_copy_json
from .latent_upscale import _last_process_info, _previous_upscale_sampling


def build_latent_upscale_refine_target(
    video_latent: dict[str, Any],
    audio_latent: dict[str, Any],
) -> dict[str, Any]:
    """Create a video-only high-sigma target with native per-stream AV masks.

    Video receives denoise mask 1; source audio receives mask 0 and is also
    recombined again after sampling by the canonical workflow.
    """
    joint = concat_h3_av_latent(video_latent, audio_latent)
    video = video_latent["samples"]
    audio = audio_latent["samples"]
    if not isinstance(video, torch.Tensor) or not isinstance(audio, torch.Tensor):
        raise MMH3ResourceError("F07 refine target requires separated tensor video/audio latents")
    output = dict(joint)
    output["noise_mask"] = make_nested_tensor(
        [torch.ones_like(video), torch.zeros_like(audio)]
    )
    return output


@dataclass(frozen=True)
class LatentStitchUpscaleTarget:
    """Prepared high-resolution refine target for an F05 stitch-upscale chain."""

    latent: dict[str, Any]
    process_info: dict[str, Any]
    operation: str
    mode: str
    summary: str


@dataclass(frozen=True)
class LatentUpscaleRefineSampling:
    """Source-aware low-sigma refine recipe for packet-native H3 upscale."""

    task_family: str
    steps: int
    video_shift: float
    audio_shift: float
    sampler: str
    scheduler: str
    denoise: float
    info: dict[str, Any]

    def summary(self) -> str:
        return (
            f"READY · F05/F07 source-aware refine · {self.task_family} · "
            f"{self.sampler}/{self.scheduler} · steps={self.steps} "
            f"({'override' if self.info['refine'].get('steps_override', 0) else 'auto'}) · denoise={self.denoise:.3f} · "
            f"mode={self.info['refine'].get('schedule_mode', 'regenerated_tail')}"
        )


def _packet_task_family(packet: MMH3Media) -> str:
    ext = packet.manifest.get("extensions", {})
    mmh3 = ext.get("mmh3_media") if isinstance(ext, Mapping) else None
    process = mmh3.get("last_process") if isinstance(mmh3, Mapping) else None
    process = process if isinstance(process, Mapping) else {}
    info = process.get("info") if isinstance(process.get("info"), Mapping) else {}
    family = str(info.get("task_family") or "")
    if family in {"fl2va", "ref2va"}:
        return family
    previous = _previous_upscale_sampling(packet)
    if previous is not None:
        family = previous.get("task_family")
        if family in {"fl2va", "ref2va"}:
            return family
    mode = str(process.get("mode") or packet.manifest.get("generation", {}).get("task") or "")
    if mode == "ref2va":
        return "ref2va"
    if mode in {"t2va", "i2va", "l2va", "fl2va"}:
        return "fl2va"
    return "unknown"


def build_latent_upscale_refine_sampling(
    packet: MMH3Media,
    *,
    denoise_override: float = 0.0,
    steps_override: int = 0,
    schedule_mode: str = "regenerated_tail",
) -> LatentUpscaleRefineSampling:
    """Derive a low-sigma HR refine schedule from the source MMH3 generation contract.

    The upscale second pass must not silently replace the source trajectory family with a
    generic high-sigma Euler recipe.  We inherit task family, sampler/scheduler, step grid
    and AV shifts recorded by the source packet. BasicScheduler builds a grid of
    int(effective_steps / denoise) and retains effective_steps intervals. This preserves
    the scheduler family, not the exact source sigma grid. Zero overrides inherit defaults.
    """
    if not isinstance(packet, MMH3Media):
        raise MMH3ResourceError("F05/F07 refine sampling expects an MMH3_MEDIA packet")
    if type(steps_override) is not int or not 0 <= steps_override <= 10000:
        raise MMH3ResourceError("steps_override must be an integer in 0..10000 (0 = inherit source)")
    if schedule_mode not in {"regenerated_tail", "source_tail"}:
        raise MMH3ResourceError("schedule_mode must be regenerated_tail or source_tail")
    if type(denoise_override) not in (int, float) or not math.isfinite(denoise_override):
        raise MMH3ResourceError("denoise_override must be finite")
    if denoise_override < 0 or denoise_override > 1:
        raise MMH3ResourceError("denoise_override must be within 0..1 (0 = auto)")
    family = _packet_task_family(packet)
    if family not in {"fl2va", "ref2va"}:
        raise MMH3ResourceError("F05/F07 refine sampling cannot resolve FL2VA/Ref2VA task family from the source packet")
    process, info = _last_process_info(packet)
    raw_sampling = info.get("sampling") if isinstance(info.get("sampling"), Mapping) else None
    previous = _previous_upscale_sampling(packet)
    if previous is not None:
        raw_sampling = previous["source_sampling"]
    warnings: list[str] = []

    if raw_sampling is None:
        raise MMH3ResourceError("F05/F07 source has no recorded sampling profile; include sampling provenance when packing the source")

    sampling = deep_copy_json(dict(raw_sampling))
    contract = str(sampling.get("contract") or "")
    if contract != "mmh3_h3_sampling_preset_v2":
        raise MMH3ResourceError(
            f"F05/F07 upscale does not know how to preserve source sampling contract {contract!r}; "
            "trajectory-coupled methods require an explicit compatible refine adapter"
        )
    recorded_family = str(sampling.get("task_family") or family)
    if recorded_family != family:
        raise MMH3ResourceError(
            f"F05/F07 upscale sampling/task-family mismatch: packet={family}, sampling={recorded_family}"
        )
    sigma_preset = str(sampling.get("sigma_preset") or "scheduler_generated")
    if sigma_preset != "scheduler_generated":
        raise MMH3ResourceError(
            f"F05/F07 upscale requires a scheduler-generated source trajectory; got sigma_preset={sigma_preset!r}"
        )
    try:
        steps = sampling["steps"]
        video_shift = float(sampling["video_shift"])
        audio_shift = float(sampling["audio_shift"])
        sampler = str(sampling["sampler"])
        scheduler = str(sampling["scheduler"])
    except (KeyError, TypeError, ValueError) as exc:
        raise MMH3ResourceError("F05/F07 source sampling provenance is incomplete") from exc
    if type(steps) is not int or not 1 <= steps <= 10000 or not sampler or not scheduler:
        raise MMH3ResourceError("F05/F07 source sampling provenance contains invalid steps/sampler/scheduler")
    if not all(math.isfinite(value) for value in (video_shift, audio_shift)):
        raise MMH3ResourceError("Source AV shifts must be finite")
    source_steps = previous["refine"]["steps"] if previous else steps
    steps = steps_override or source_steps

    profile = str(sampling.get("profile") or "custom").lower()
    from .fasth3 import FASTH3_PROFILE
    if profile == FASTH3_PROFILE:
        raise MMH3ResourceError("FastH3 dense has no validated low-sigma refine recipe; use decoded video upscale")
    if denoise_override and float(denoise_override) > 0:
        denoise = float(denoise_override)
    elif "turbo (4" in profile:
        # Use the lower-noise half of the scheduler-generated grid.
        denoise = 0.50
    elif "turbo (8" in profile:
        # Use a conservative low-noise scheduler tail.
        denoise = 0.375
    else:
        # Base/custom: approximately the final quarter of the source trajectory.
        denoise = 0.25
    if not 0.05 <= denoise <= 0.50:
        warnings.append(
            f"Refine denoise {denoise:.3g} is outside the recommended 0.05–0.50 upscale range; "
            "strong refinement may replace source structure."
        )
    source_sigmas = previous.get("executed_sigmas") if previous else sampling.get("executed_sigmas")
    if schedule_mode == "source_tail":
        if source_sigmas is None:
            raise MMH3ResourceError("Exact source_tail requires recorded executed sigmas. Select regenerated_tail to build a new schedule.")
        from .upscale_execution import validate_sigma_values
        validate_sigma_values(source_sigmas)
        source_steps = len(source_sigmas) - 1
        steps = steps_override or max(1, int(source_steps * denoise))
        if steps > source_steps:
            raise MMH3ResourceError("source_tail cannot retain more intervals than the recorded trajectory")
    if steps_override and steps_override != source_steps:
        change = "sigma grid changes" if schedule_mode == "regenerated_tail" else "recorded tail length changes"
        warnings.append(f"Refine steps overridden: source={source_steps}, effective={steps}; {change}.")
        if "turbo" in profile:
            warnings.append("Turbo step overrides are experimental; extra steps do not guarantee better quality.")

    refine = {
        "version": 1,
        "contract": "mmh3_f05_upscale_refine_sampling_v1",
        "task_family": family,
        "conditioning_mode": str(previous.get("conditioning_mode") if previous else process.get("mode") or ""),
        "source_sampling": sampling,
        "refine": {
            "steps": steps,
            "source_steps": source_steps,
            "steps_override": steps_override,
            "scheduler_total_steps": int(steps / denoise) if schedule_mode == "regenerated_tail" else source_steps,
            "schedule_mode": schedule_mode,
            "schedule_semantics": "basic_scheduler_expanded_grid_tail" if schedule_mode == "regenerated_tail" else "exact_recorded_sigma_tail",
            "video_shift": video_shift,
            "audio_shift": audio_shift,
            "sampler": sampler,
            "scheduler": scheduler,
            "denoise": denoise,
            "policy": "basic_scheduler_low_sigma_tail" if schedule_mode == "regenerated_tail" else "exact_recorded_sigma_tail",
            "max_denoise": 1.0,
            "recommended_denoise": [0.05, 0.50],
        },
        "warnings": warnings,
    }
    if schedule_mode == "source_tail":
        refine["source_sigmas"] = list(source_sigmas)
        refine["source_sigma_dtype"] = (previous or sampling).get("sigma_dtype", "torch.float32")
    return LatentUpscaleRefineSampling(
        family, steps, video_shift, audio_shift, sampler, scheduler, denoise, refine
    )


def _source_upscale_identity(packet: MMH3Media) -> tuple[str, str, str]:
    resource = packet.get_primary("latent")
    if resource is None or resource.get("kind") != "latent":
        raise MMH3ResourceError("F05 stitch-upscale source packet requires a primary H3 latent")
    contract = h3_latent_contract_from_resource(resource)
    if contract.get("origin") != "sampler_output":
        raise MMH3ResourceError(
            "F05 stitch-upscale requires low-resolution source segments with sampler_output provenance"
        )
    revision = str((resource.get("content") or {}).get("revision") or "")
    if not revision:
        raise MMH3ResourceError("F05 stitch-upscale source latent is missing immutable resource revision")
    return packet.manifest["id"], resource["id"], revision


def build_latent_stitch_upscale_target(
    source_packet: MMH3Media,
    upscaled_video_latent: dict[str, Any],
    source_audio_latent: dict[str, Any],
    *,
    previous_high_packet: MMH3Media | None = None,
    upscale_process_info: Mapping[str, Any] | None = None,
    conditioning_info: Mapping[str, Any] | None = None,
) -> LatentStitchUpscaleTarget:
    """Build one member of a segment-upscale -> HR-continuation -> latent-stitch chain.

    The learned upscaled video latent initializes the full current segment.  For segment 2+
    the exact joint-AV tail from the previous *high-resolution sampler output* overwrites the
    current prefix.  Video outside the prefix is denoised; audio is preserved exactly after
    the prefix replacement.  This creates a true HR continuation lineage rather than a set of
    independently refined clips that only happen to share a low-resolution ancestor.
    """
    if not isinstance(source_packet, MMH3Media):
        raise MMH3ResourceError("F05 stitch-upscale expects source_packet to be MMH3_MEDIA")
    source_packet_id, source_resource_id, source_revision = _source_upscale_identity(source_packet)
    source_resource = source_packet.get_primary("latent")
    assert source_resource is not None
    source_contract = h3_latent_contract_from_resource(source_resource)
    source_frames = source_contract["timeline"].get("frames")
    if not isinstance(source_frames, int):
        raise MMH3ResourceError("F05 stitch-upscale source must be on the stock H3 temporal grid")

    video = upscaled_video_latent.get("samples")
    audio = source_audio_latent.get("samples")
    if not isinstance(video, torch.Tensor) or not isinstance(audio, torch.Tensor):
        raise MMH3ResourceError("F05 stitch-upscale requires tensor video/audio latents")
    if video.ndim != 5 or audio.ndim != 4:
        raise MMH3ResourceError("F05 stitch-upscale received invalid separated H3 latent ranks")
    source_joint = get_resource_payload(source_packet, source_resource)
    expected_audio = nested_parts(source_joint["samples"])[1]
    if tuple(audio.shape) != tuple(expected_audio.shape) or not torch.equal(audio, expected_audio.to(audio)):
        raise MMH3ResourceError("F05 upscale audio latent does not belong to this source segment; do not wire audio from another part")

    # Validate the target joint latent before adding masks. Audio length also proves the
    # current segment duration while the upscaled video proves the target spatial geometry.
    current_joint = concat_h3_av_latent(upscaled_video_latent, source_audio_latent)
    current_info = validate_h3_av_latent(current_joint, strict_audio_length=True)
    if current_info.frames != source_frames:
        raise MMH3ResourceError(
            f"F05 stitch-upscale temporal mismatch: source={source_frames}f, upscaled target={current_info.frames}f"
        )
    if current_info.batch != 1:
        raise MMH3ResourceError("F05 stitch-upscale currently requires batch=1")

    task_family = _packet_task_family(source_packet)
    process, source_process_info = _last_process_info(source_packet)
    normalized_upscale_process: dict[str, Any] | None = None
    if upscale_process_info is not None:
        normalized_upscale_process = deep_copy_json(dict(upscale_process_info))
        if normalized_upscale_process.get("contract") != "mmh3_f07_latent_upscale_refine_v1":
            raise MMH3ResourceError("F05 stitch-upscale requires an F07 latent-upscale refine report when supplied")
    normalized_conditioning: dict[str, Any] | None = None
    if conditioning_info is not None:
        normalized_conditioning = deep_copy_json(dict(conditioning_info))
        conditioning_family = str(normalized_conditioning.get("task_family") or "")
        if conditioning_family and conditioning_family != task_family:
            raise MMH3ResourceError(
                f"F05 upscale conditioning/task-family mismatch: source={task_family}, conditioning={conditioning_family}"
            )

    upscale_info: dict[str, Any] = {
        "version": 1,
        "contract": "mmh3_f05_latent_stitch_upscale_v1",
        "strategy": "segment_upscale_then_high_res_continuation_then_latent_stitch",
        "upscale_source_packet_id": source_packet_id,
        "upscale_source_latent_resource_id": source_resource_id,
        "upscale_source_latent_revision": source_revision,
        "source_canvas": deep_copy_json(source_contract["canvas"]),
        "target_canvas": {"width": current_info.width, "height": current_info.height},
        "frames": source_frames,
        "task_family": task_family,
        "video_initializer": "learned_upscaled_low_res_segment",
        "audio_policy": "preserve_low_res_segment_audio_except_exact_hr_handover_prefix",
        "source_audio_window": {
            "absolute_start_frame": source_contract["timeline"].get("absolute_start_frame"),
            "frames": source_frames, "latent_resource_id": source_resource_id,
            "latent_revision": source_revision, "verified_against_source_packet": True,
        },
        **({"upscale_refine": normalized_upscale_process} if normalized_upscale_process is not None else {}),
        **({"conditioning": normalized_conditioning} if normalized_conditioning is not None else {}),
    }

    target_video = video.clone()
    target_audio = audio.clone()
    video_mask = torch.ones_like(target_video)
    audio_mask = torch.zeros_like(target_audio)

    if previous_high_packet is None:
        info = {
            **upscale_info,
            "segment_role": "first",
            "task_family": task_family,
            "conditioning_mode": str(process.get("mode") or ""),
            "video_mask_policy": "denoise_full_upscaled_video",
            "audio_mask_policy": "preserve_exact_source_audio",
        }
        latent = {
            "samples": make_nested_tensor([target_video, target_audio]),
            "noise_mask": make_nested_tensor([video_mask, audio_mask]),
        }
        validate_h3_av_latent(latent, strict_audio_length=True)
        return LatentStitchUpscaleTarget(
            latent=latent,
            process_info=info,
            operation="latent_upscale_refine",
            mode=task_family if task_family != "unknown" else str(process.get("mode") or ""),
            summary=(
                f"READY · F05 stitch-upscale first · {current_info.width}x{current_info.height} · "
                f"{source_frames}f · family={task_family}"
            ),
        )

    if not isinstance(previous_high_packet, MMH3Media):
        raise MMH3ResourceError("previous_high_packet must be MMH3_MEDIA when connected")
    previous_resource = previous_high_packet.get_primary("latent")
    if previous_resource is None or previous_resource.get("kind") != "latent":
        raise MMH3ResourceError("Previous high-resolution packet has no primary H3 latent")
    previous_contract = h3_latent_contract_from_resource(previous_resource)
    if previous_contract.get("origin") != "sampler_output":
        raise MMH3ResourceError(
            "F05 stitch-upscale previous high-resolution segment must be a direct sampler_output"
        )
    previous_revision = str((previous_resource.get("content") or {}).get("revision") or "")
    if not previous_revision:
        raise MMH3ResourceError("Previous high-resolution latent is missing immutable resource revision")
    previous_latent = get_resource_payload(previous_high_packet, previous_resource)
    previous_info = validate_h3_av_latent(previous_latent, strict_audio_length=True)
    if previous_info.batch != 1:
        raise MMH3ResourceError("Previous high-resolution segment must have batch=1")
    if (previous_info.width, previous_info.height) != (current_info.width, current_info.height):
        raise MMH3ResourceError(
            "F05 stitch-upscale requires one high-resolution canvas across the chain: "
            f"previous={previous_info.width}x{previous_info.height}, current={current_info.width}x{current_info.height}"
        )

    # The high-resolution chain must mirror the already-proven low-resolution continuation
    # chain.  This prevents accidentally using an unrelated low-res B with high-res A'.
    if process.get("operation") != "continuation":
        raise MMH3ResourceError(
            "F05 stitch-upscale segment 2+ requires the current low-resolution packet to be a continuation"
        )
    low_parent_packet_id = str(source_process_info.get("source_packet_id") or "")
    low_video_handover = source_process_info.get("video_handover_frames")
    low_audio_handover = source_process_info.get("audio_handover_frames")
    try:
        handover_frames = int(low_video_handover)
        audio_handover_frames = int(low_audio_handover)
    except (TypeError, ValueError) as exc:
        raise MMH3ResourceError("Low-resolution continuation is missing valid AV handover metadata") from exc
    if handover_frames != audio_handover_frames or not is_exact_h3_av_handover_boundary(handover_frames):
        raise MMH3ResourceError(
            "F05 stitch-upscale requires the low-resolution chain to use one exact shared AV handover boundary"
        )

    previous_process, previous_process_info = _last_process_info(previous_high_packet)
    previous_upscale_source_id = str(previous_process_info.get("upscale_source_packet_id") or "")
    if not previous_upscale_source_id:
        nested_upscale = previous_process_info.get("upscale")
        if isinstance(nested_upscale, Mapping):
            previous_upscale_source_id = str(nested_upscale.get("upscale_source_packet_id") or "")
    if not previous_upscale_source_id:
        raise MMH3ResourceError(
            "Previous high-resolution packet lacks F05 stitch-upscale source identity; rebuild it with the current workflow"
        )
    low_parent_identity = (low_parent_packet_id,
                           str(source_process_info.get("source_latent_resource_id") or ""),
                           str(source_process_info.get("source_latent_revision") or ""))
    # Continue from a cut: the low-res parent latent is the cut prefix of the saved one. The
    # HR parent re-rendered the saved latent, so its context ends at the same cut point.
    cut = recorded_cut(source_process_info)
    if cut and low_parent_identity[1:] == (cut["source_latent_resource_id"], cut["latent_revision"]):
        low_parent_identity = (low_parent_packet_id, cut["source_latent_resource_id"], cut["source_latent_revision"])
        if previous_info.frames != cut["source_frames"]:
            raise MMH3ResourceError(
                f"F05 stitch-upscale: the low-res segment continues from a cut of a {cut['source_frames']}-frame "
                f"source; the previous high-res segment has {previous_info.frames} frames")
    else:
        cut = None
    previous_source_identity = (previous_upscale_source_id,
                                str(previous_process_info.get("upscale_source_latent_resource_id") or ""),
                                str(previous_process_info.get("upscale_source_latent_revision") or ""))
    if not all(low_parent_identity) or low_parent_identity != previous_source_identity:
        raise MMH3ResourceError(
            "F05 stitch-upscale low/high lineage mismatch: current low-res segment does not continue "
            "the low-res source used for the previous high-res segment"
        )

    parent_frames = cut["frames"] if cut else int(previous_info.frames or 0)
    if handover_frames > source_frames or handover_frames > parent_frames:
        raise MMH3ResourceError("F05 stitch-upscale handover exceeds current or previous segment duration")
    video_handover_t = h3_video_t_from_frames(handover_frames)
    audio_handover_t = h3_audio_t_from_exact_frames(handover_frames, label="handover_frames")
    parent_latent = cut_h3_prefix(previous_latent, parent_frames) if cut else previous_latent
    previous_video, previous_audio = nested_parts(parent_latent["samples"])
    if video_handover_t > target_video.shape[2] or video_handover_t > previous_video.shape[2]:
        raise MMH3ResourceError("F05 stitch-upscale video handover exceeds latent timeline")
    if audio_handover_t > target_audio.shape[-1] or audio_handover_t > previous_audio.shape[-1]:
        raise MMH3ResourceError("F05 stitch-upscale audio handover exceeds latent timeline")

    target_video[:, :, :video_handover_t] = previous_video[:, :, -video_handover_t:]
    target_audio[..., :audio_handover_t] = previous_audio[..., -audio_handover_t:]
    video_mask[:, :, :video_handover_t] = 0.0

    previous_family = _packet_task_family(previous_high_packet)
    continuation_info = {
        "ready": True,
        "contract": "minimax_h3_joint_av_continuation_v1",
        "source_frames": parent_frames,
        "target_frames": source_frames,
        "video_handover_frames": handover_frames,
        "audio_handover_frames": handover_frames,
        "audio_feather_frames": 0,
        "source_video_t": int(previous_video.shape[2]),
        "source_audio_t": int(previous_audio.shape[-1]),
        "target_video_t": int(current_info.video_shape[2]),
        "target_audio_t": int(current_info.audio_shape[-1]),
        "copied_video_t": video_handover_t,
        "copied_audio_t": audio_handover_t,
        "feather_audio_t": 0,
        "noise_mask_semantics": "0=preserve, 1=denoise",
        "naive_latent_concat_safe": False,
        "source_packet_id": previous_high_packet.manifest["id"],
        "source_latent_resource_id": previous_resource["id"],
        "source_latent_revision": previous_revision,
        "source_process_operation": str(previous_process.get("operation") or ""),
        "source_process_mode": str(previous_process.get("mode") or ""),
        "source_task_family": previous_family,
        "task_family": task_family,
        "conditioning_mode": str(process.get("mode") or ""),
        "upscale": {
            **upscale_info,
            "segment_role": "continuation",
            "low_res_parent_packet_id": low_parent_packet_id,
            "low_res_handover_frames": handover_frames,
            "previous_high_upscale_source_packet_id": previous_upscale_source_id,
            "video_mask_policy": "protect_hr_prefix_denoise_upscaled_future",
            "audio_mask_policy": "preserve_exact_audio_after_hr_prefix_replacement",
        },
        # Duplicate the current source identity at top-level so the next HR segment can
        # validate low/high lineage without needing to understand nested process variants.
        "upscale_source_packet_id": source_packet_id,
        "upscale_source_latent_resource_id": source_resource_id,
        "upscale_source_latent_revision": source_revision,
    }
    if cut:
        # The HR parent is cut in place (no stored prefix), so the cut and the parent are one revision;
        # Latent Stitch then ends the HR parent at the cut exactly as it does the low-res one.
        continuation_info["latent_cut"] = {**deep_copy_json(cut), "source_latent_resource_id": previous_resource["id"],
                                           "source_latent_revision": previous_revision, "latent_revision": previous_revision}
    latent = {
        "samples": make_nested_tensor([target_video, target_audio]),
        "noise_mask": make_nested_tensor([video_mask, audio_mask]),
    }
    validate_h3_av_latent(latent, strict_audio_length=True)
    return LatentStitchUpscaleTarget(
        latent=latent,
        process_info=continuation_info,
        operation="continuation",
        mode=task_family if task_family != "unknown" else str(process.get("mode") or ""),
        summary=(
            f"READY · F05 stitch-upscale continuation · {current_info.width}x{current_info.height} · "
            f"{source_frames}f · handover={handover_frames}f"
            f"{f' from {parent_frames}f cut' if cut else ''} · {previous_family}->{task_family}"
        ),
    )
