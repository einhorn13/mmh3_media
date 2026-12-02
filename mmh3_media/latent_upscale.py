from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence

import torch

from .archive import get_resource_payload
from .constants import AUDIO_SAMPLE_RATE, DIT_SPATIAL_PATCH, FPS, LATENT_SPATIAL_DIVISOR
from .core import MMH3Media
from .errors import MMH3ResourceError
from .decoded_continuation import _default_audio_resampler, _normalize_canvas, _resample_frames, _stereo_waveform
from .h3_contract import h3_latent_contract_from_resource
from .h3 import H3LatentInfo, concat_h3_av_latent, fit_h3_audio_encode_input, split_h3_av_latent, validate_h3_av_latent
from .lora_provenance import normalize_generation_loras
from .spatial_tiles import SpatialTilePlan, SpatialTileRunResult, validate_masked_spatial_tile_run_report, validate_spatial_tile_plan_report, validate_spatial_tile_run_report
from .tile_backend import TileBackendFinalizeResult, validate_external_tile_finalize_report
from .util import deep_copy_json


UPSCALE_GEOMETRY_MODES = ("scale", "target_dimensions", "target_megapixels")


@dataclass(frozen=True)
class LatentUpscalePlan:
    geometry_mode: str
    source_width: int
    source_height: int
    target_width: int
    target_height: int
    frames: int
    requested_scale: float | None
    requested_megapixels: float | None
    actual_scale_x: float
    actual_scale_y: float
    align: int
    enable_chunking: bool
    warnings: tuple[str, ...]

    def summary(self) -> str:
        return (
            f"READY · F07 latent upscale · {self.source_width}x{self.source_height} → "
            f"{self.target_width}x{self.target_height} · "
            f"scale={self.actual_scale_x:.4f}x{self.actual_scale_y:.4f} · "
            f"audio=preserve · chunking={'on' if self.enable_chunking else 'off'}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "contract": "mmh3_f07_latent_upscale_prepare_v1",
            "geometry_mode": self.geometry_mode,
            "source": {
                "width": self.source_width,
                "height": self.source_height,
                "frames": self.frames,
            },
            "target": {
                "width": self.target_width,
                "height": self.target_height,
                "frames": self.frames,
            },
            "requested_scale": self.requested_scale,
            "requested_megapixels": self.requested_megapixels,
            "actual_scale": {"x": self.actual_scale_x, "y": self.actual_scale_y},
            "align": self.align,
            "enable_chunking": self.enable_chunking,
            "audio_policy": "preserve_exact_latent_stream",
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class PreparedLatentUpscale:
    packet: MMH3Media
    video_latent: dict[str, Any]
    audio_latent: dict[str, Any]
    plan: LatentUpscalePlan
    source_resource_id: str
    source_adapter: dict[str, Any] | None = None


@dataclass(frozen=True)
class LatentUpscaleProcessReport:
    info: dict[str, Any]
    applied_loras: tuple[dict[str, Any], ...]

    def summary(self) -> str:
        target = self.info["geometry"]["target"]
        tile = self.info["tile_policy"]
        if not tile["enabled"]:
            tile_summary = "tiles=full-frame"
        elif tile["mode"] == "spatial_tiles":
            tile_summary = f"tiles={len(tile['plan']['tiles'])}"
        else:
            tile_summary = "tiles=external-backend"
        return (
            f"READY · F07 upscale/refine report · {target['width']}x{target['height']} · "
            f"source_loras={len(self.info['source_lora_reapply']['applied'])} · "
            f"process_loras={len(self.info['process_loras'])} · {tile_summary} · "
            f"sigmas={self.info['refine']['sigma_profile']}"
        )

    def to_dict(self) -> dict[str, Any]:
        return deep_copy_json(self.info)


def _aligned_nearest(value: float, align: int) -> int:
    # Mirrors the external learned upscaler's pixel-space alignment exactly.
    return max(align, int(round(float(value) / align)) * align)


def plan_latent_upscale_geometry(
    info: H3LatentInfo,
    *,
    geometry_mode: str = "scale",
    scale: float = 2.0,
    target_width: int = 0,
    target_height: int = 0,
    target_megapixels: float = 0.0,
    align: int = 32,
    enable_chunking: bool = True,
) -> LatentUpscalePlan:
    if geometry_mode not in UPSCALE_GEOMETRY_MODES:
        raise MMH3ResourceError(f"Unsupported F07 geometry mode {geometry_mode!r}")
    align = int(align)
    required_align = LATENT_SPATIAL_DIVISOR * DIT_SPATIAL_PATCH
    if align < required_align or align % required_align:
        raise MMH3ResourceError(f"F07 align must be a multiple of {required_align}")
    if info.frames is None:
        raise MMH3ResourceError("F07 requires a source latent on the stock H3 temporal grid")
    if info.batch != 1:
        raise MMH3ResourceError("F07 packet-native upscale currently requires batch=1")
    source_width, source_height = int(info.width), int(info.height)
    requested_scale: float | None = None
    requested_megapixels: float | None = None
    warnings: list[str] = []

    if geometry_mode == "scale":
        requested_scale = float(scale)
        if not math.isfinite(requested_scale) or requested_scale < 1.0 or requested_scale > 4.0:
            raise MMH3ResourceError("F07 scale must be finite and within 1–4x")
        width = _aligned_nearest(source_width * requested_scale, align)
        height = _aligned_nearest(source_height * requested_scale, align)
    elif geometry_mode == "target_megapixels":
        requested_megapixels = float(target_megapixels)
        if not math.isfinite(requested_megapixels) or requested_megapixels < 0.1 or requested_megapixels > 8.0:
            raise MMH3ResourceError("F07 target_megapixels must be finite and within 0.1–8.0")
        # The current learned upscaler defines 1 MP as 1024x1024.
        target_area = requested_megapixels * 1024.0 * 1024.0
        aspect = source_width / source_height
        width = _aligned_nearest(math.sqrt(target_area * aspect), align)
        height = _aligned_nearest(math.sqrt(target_area / aspect), align)
    else:
        width, height = int(target_width), int(target_height)
        if width <= 0 or height <= 0:
            raise MMH3ResourceError("F07 target_dimensions requires positive target_width and target_height")
        if width > 4096 or height > 4096:
            raise MMH3ResourceError("F07 target_dimensions follows the external upscaler limit of 4096 pixels per axis")
        if width % align or height % align:
            raise MMH3ResourceError(f"F07 target dimensions must be divisible by align={align}")
        source_aspect = source_width / source_height
        target_aspect = width / height
        if abs(target_aspect / source_aspect - 1.0) > 0.02:
            warnings.append("Explicit target dimensions change source aspect ratio by more than 2%.")

    scale_x, scale_y = width / source_width, height / source_height
    if scale_x < 1.0 or scale_y < 1.0:
        raise MMH3ResourceError("F07 latent upscale cannot downscale either spatial axis")
    if scale_x > 4.0 or scale_y > 4.0:
        raise MMH3ResourceError("F07 target exceeds the supported 4x limit on a spatial axis")
    return LatentUpscalePlan(
        geometry_mode,
        source_width,
        source_height,
        width,
        height,
        int(info.frames),
        requested_scale,
        requested_megapixels,
        scale_x,
        scale_y,
        align,
        bool(enable_chunking),
        tuple(warnings),
    )


def prepare_packet_latent_upscale(
    packet: MMH3Media,
    *,
    geometry_mode: str = "scale",
    scale: float = 2.0,
    target_width: int = 0,
    target_height: int = 0,
    target_megapixels: float = 0.0,
    align: int = 32,
    enable_chunking: bool = True,
) -> PreparedLatentUpscale:
    if not isinstance(packet, MMH3Media):
        raise MMH3ResourceError("Expected an MMH3_MEDIA packet")
    descriptor = packet.get_primary("latent")
    if descriptor is None or descriptor.get("kind") != "latent":
        raise MMH3ResourceError("F07 requires a primary H3 latent resource")
    origin = h3_latent_contract_from_resource(descriptor).get("origin", "unknown")
    previous = _previous_upscale_sampling(packet)
    process, _ = _last_process_info(packet)
    known_derived = (origin == "derived" and previous is not None
                     and process.get("output_resource_ids", {}).get("latent") == descriptor["id"])
    if origin != "sampler_output" and not known_derived:
        raise MMH3ResourceError(f"F07 high-sigma refine requires sampler_output provenance; got {origin!r}")
    latent = get_resource_payload(packet, descriptor)
    info = validate_h3_av_latent(latent, strict_audio_length=True)
    if known_derived:
        recorded_content = process.get("output_content", {}).get("latent")
        current_content = packet.ref(descriptor["id"]).descriptor["content"]
        if recorded_content is not None and not _same_recorded_resource_content(recorded_content, current_content):
            raise MMH3ResourceError("F07 source latent changed after its recorded upscale result")
        target = _last_process_info(packet)[1].get("geometry", {}).get("target")
        if target != {"width": info.width, "height": info.height, "frames": info.frames}:
            raise MMH3ResourceError("Previous F07 output geometry disagrees with its latent")
        source_mode = previous.get("conditioning_mode")
        if source_mode not in {"t2va", "i2va", "l2va", "fl2va", "ref2va"}:
            source_mode = "ref2va" if previous["task_family"] == "ref2va" else "t2va"
        packet = packet.edit_metadata(merge_patch_json={"generation": {"task": source_mode}})
    plan = plan_latent_upscale_geometry(
        info,
        geometry_mode=geometry_mode,
        scale=scale,
        target_width=target_width,
        target_height=target_height,
        target_megapixels=target_megapixels,
        align=align,
        enable_chunking=enable_chunking,
    )
    # SamplerCustomAdvanced forwards its input mask into the completed output.
    # It belongs to the previous sampling stage; the HR target builds its own
    # protection mask from continuation lineage. Keep the source packet intact.
    video_latent, audio_latent = split_h3_av_latent({"samples": latent["samples"]})
    return PreparedLatentUpscale(packet, video_latent, audio_latent, plan, descriptor["id"])


def _same_recorded_resource_content(recorded: Any, current: Any) -> bool:
    """Compare immutable identity without treating archive storage facts as a mutation.

    ``MMH3Save`` adds the serialized byte size and digest after ``last_process`` has
    captured its output.  Those facts may consequently be absent from the recorded
    snapshot even though the resource revision is unchanged.  A digest remains an
    additional integrity proof when it was already known on both sides.
    """
    if not isinstance(recorded, dict) or not isinstance(current, dict):
        return False
    recorded_revision = str(recorded.get("revision") or "")
    current_revision = str(current.get("revision") or "")
    if not recorded_revision or recorded_revision != current_revision:
        return False
    recorded_digest = recorded.get("digest")
    current_digest = current.get("digest")
    return not (recorded_digest and current_digest and recorded_digest != current_digest)


def prepare_decoded_packet_latent_upscale(
    packet: MMH3Media,
    *,
    video_vae: Any,
    audio_vae: Any,
    missing_audio_policy: str = "error",
    geometry_mode: str = "target_megapixels",
    scale: float = 2.0,
    target_width: int = 0,
    target_height: int = 0,
    target_megapixels: float = 2.1,
    align: int = 32,
    enable_chunking: bool = True,
) -> PreparedLatentUpscale:
    """Encode primary decoded AV as an F07 source before learned latent upscale.

    The decoded timeline is normalized to 24 FPS and trimmed to the largest
    complete H3 17n+5 grid. Audio is stereo/32 kHz and duration-locked before
    VAE encoding. This is intentionally a lossy ``vae_encoded`` entry path.
    """
    if not isinstance(packet, MMH3Media):
        raise MMH3ResourceError("Expected an MMH3_MEDIA packet")
    if missing_audio_policy not in {"error", "silence"}:
        raise MMH3ResourceError("missing_audio_policy must be 'error' or 'silence'")
    video_resource = packet.get_primary("video")
    if video_resource is None or video_resource.get("kind") != "video":
        raise MMH3ResourceError("F07 decoded upscale requires a primary decoded video")
    video = get_resource_payload(packet, video_resource)
    if not hasattr(video, "get_components"):
        raise MMH3ResourceError("Decoded video does not expose get_components()")
    components = video.get_components()
    frames = getattr(components, "images", None)
    try:
        source_fps = float(getattr(components, "frame_rate", None))
    except (TypeError, ValueError) as exc:
        raise MMH3ResourceError("Decoded video has an invalid frame rate") from exc
    normalized = _resample_frames(frames, source_fps, float(FPS))
    available_frames = int(normalized.shape[0])
    if available_frames < 5:
        raise MMH3ResourceError("F07 decoded upscale requires at least 5 frames at 24 FPS")
    h3_frames = 5 + 17 * ((available_frames - 5) // 17)
    source_h, source_w = int(normalized.shape[1]), int(normalized.shape[2])
    canvas_width = max(32, (source_w // 32) * 32)
    canvas_height = max(32, (source_h // 32) * 32)
    normalized_frames = _normalize_canvas(normalized[:h3_frames], canvas_width, canvas_height)

    audio_resource = packet.get_primary("audio")
    selected_audio = get_resource_payload(packet, audio_resource) if audio_resource is not None else getattr(components, "audio", None)
    required_samples = h3_frames * AUDIO_SAMPLE_RATE // FPS
    used_silence = False
    source_audio_rate: int | None = None
    if selected_audio is None:
        if missing_audio_policy == "error":
            raise MMH3ResourceError("F07 decoded upscale requires audio or explicit silence policy")
        waveform = normalized_frames.new_zeros((1, 2, required_samples))
        used_silence = True
    else:
        waveform, source_audio_rate = _stereo_waveform(selected_audio)
        if source_audio_rate != AUDIO_SAMPLE_RATE:
            waveform = _default_audio_resampler(waveform, source_audio_rate, AUDIO_SAMPLE_RATE)
        if int(waveform.shape[-1]) < required_samples:
            if missing_audio_policy == "error":
                raise MMH3ResourceError("Decoded audio is too short for the normalized F07 timeline")
            waveform = torch.nn.functional.pad(waveform, (0, required_samples - int(waveform.shape[-1])))
            used_silence = True
        waveform = waveform[..., :required_samples]

    audio_vae_rate = int(getattr(audio_vae, "audio_sample_rate", AUDIO_SAMPLE_RATE))
    if audio_vae_rate != AUDIO_SAMPLE_RATE:
        raise MMH3ResourceError(f"F07 decoded upscale requires a 32 kHz audio VAE; got {audio_vae_rate}")
    video_latent = {"samples": video_vae.encode(normalized_frames)}
    from .audio_vae import preserve_h3_audio_onset
    audio_latent = {"samples": preserve_h3_audio_onset(audio_vae).encode(fit_h3_audio_encode_input(waveform, h3_frames).movedim(1, -1))}
    joint = concat_h3_av_latent(video_latent, audio_latent)
    info = validate_h3_av_latent(joint, strict_audio_length=True)
    plan = plan_latent_upscale_geometry(
        info,
        geometry_mode=geometry_mode,
        scale=scale,
        target_width=target_width,
        target_height=target_height,
        target_megapixels=target_megapixels,
        align=align,
        enable_chunking=enable_chunking,
    )
    warnings = list(plan.warnings)
    if h3_frames != available_frames:
        warnings.append(f"Decoded timeline trimmed from {available_frames} to {h3_frames} frames for the H3 17n+5 grid.")
        plan = replace(plan, warnings=tuple(warnings))
    source_adapter = {
        "version": 1,
        "contract": "mmh3_f07_decoded_upscale_source_v1",
        "latent_origin": "vae_encoded",
        "source_resource_ids": {
            "video": video_resource["id"],
            **({"audio": audio_resource["id"]} if audio_resource is not None else {}),
        },
        "source_fps": source_fps,
        "normalized_fps": FPS,
        "source_frames": available_frames,
        "frames": h3_frames,
        "canvas": {"width": canvas_width, "height": canvas_height},
        "audio_source": "packet_audio" if audio_resource is not None else ("embedded_audio" if selected_audio is not None else "silence"),
        "source_audio_sample_rate": source_audio_rate,
        "audio_samples": required_samples,
        "used_silence": used_silence,
    }
    return PreparedLatentUpscale(packet, video_latent, audio_latent, plan, video_resource["id"], source_adapter)


def build_latent_upscale_process_report(
    geometry_report: Mapping[str, Any],
    source_lora_report: Mapping[str, Any],
    *,
    process_loras: Sequence[Mapping[str, Any]] = (),
    upscaler_model: str,
    device: str,
    precision: str,
    sigma_profile: str,
    execution_profile: Mapping[str, Any] | None = None,
    refine_sampling: Mapping[str, Any] | None = None,
    tile_plan: SpatialTilePlan | Mapping[str, Any] | None = None,
    tile_run_report: SpatialTileRunResult | Mapping[str, Any] | None = None,
    native_tile_adapter_report: Mapping[str, Any] | None = None,
    external_tile_report: TileBackendFinalizeResult | Mapping[str, Any] | None = None,
) -> LatentUpscaleProcessReport:
    geometry = deep_copy_json(dict(geometry_report))
    if geometry.get("contract") != "mmh3_f07_latent_upscale_prepare_v1":
        raise MMH3ResourceError("F07 process report requires the versioned prepare geometry contract")
    lora_report = deep_copy_json(dict(source_lora_report))
    if lora_report.get("version") != 1 or lora_report.get("ready") is not True:
        raise MMH3ResourceError("F07 process report requires a READY source LoRA reapply report v1")
    source_applied_raw = lora_report.get("applied")
    if not isinstance(source_applied_raw, list):
        raise MMH3ResourceError("F07 source LoRA report is missing its applied array")
    source_applied = normalize_generation_loras(
        [{key: value for key, value in entry.items() if key != "source_index"} for entry in source_applied_raw]
    )
    normalized_process = normalize_generation_loras(process_loras)
    upscaler_model = str(upscaler_model or "").strip()
    if not upscaler_model:
        raise MMH3ResourceError("F07 process report requires the learned upscaler model name")
    if device not in {"cuda", "rocm", "cpu"}:
        raise MMH3ResourceError(f"Unsupported F07 upscaler device {device!r}")
    if precision not in {"fp32", "fp16", "bf16"}:
        raise MMH3ResourceError(f"Unsupported F07 upscaler precision {precision!r}")
    if sigma_profile not in {"3_steps", "4_steps", "5_steps", "fast_res2m_4step", "source_aware"}:
        raise MMH3ResourceError(f"Unsupported F07 sigma profile {sigma_profile!r}")
    normalized_execution_profile: dict[str, Any] | None = None
    if execution_profile is not None:
        normalized_execution_profile = deep_copy_json(dict(execution_profile))
        if (
            normalized_execution_profile.get("version") != 1
            or normalized_execution_profile.get("contract") != "mmh3_f07_execution_profile_v1"
        ):
            raise MMH3ResourceError("F07 execution profile requires mmh3_f07_execution_profile_v1")
    normalized_refine_sampling: dict[str, Any] | None = None
    if refine_sampling is not None:
        normalized_refine_sampling = deep_copy_json(dict(refine_sampling))
        if (
            normalized_refine_sampling.get("version") != 1
            or normalized_refine_sampling.get("contract") != "mmh3_f05_upscale_refine_sampling_v1"
        ):
            raise MMH3ResourceError("F05/F07 source-aware refine sampling requires mmh3_f05_upscale_refine_sampling_v1")
    if sigma_profile == "source_aware" and normalized_refine_sampling is None:
        raise MMH3ResourceError("F07 sigma_profile=source_aware requires refine_sampling provenance")
    if external_tile_report is not None:
        if tile_plan is not None or tile_run_report is not None or native_tile_adapter_report is not None:
            raise MMH3ResourceError("F07 external tile finalize and shared tile-run contracts cannot be mixed")
        raw_external_report = (
            external_tile_report.report
            if isinstance(external_tile_report, TileBackendFinalizeResult)
            else external_tile_report
        )
        target = geometry["target"]
        tile_policy = {
            "enabled": True,
            "mode": "external_decoded_backend",
            "finalize": validate_external_tile_finalize_report(
                raw_external_report,
                target_width=target["width"],
                target_height=target["height"],
                frames=target["frames"],
            ),
            "peak_vram_reduction_claimed": False,
        }
    elif tile_plan is None:
        if tile_run_report is not None or native_tile_adapter_report is not None:
            raise MMH3ResourceError("F07 tile run report requires its owning spatial tile plan")
        tile_policy: dict[str, Any] = {
            "enabled": False,
            "mode": "full_frame",
            "peak_vram_reduction_claimed": False,
        }
    else:
        raw_tile_plan = tile_plan.to_dict() if isinstance(tile_plan, SpatialTilePlan) else tile_plan
        target = geometry["target"]
        tile_policy = {
            "enabled": True,
            "mode": "spatial_tiles",
            "plan": validate_spatial_tile_plan_report(
                raw_tile_plan,
                target_width=target["width"],
                target_height=target["height"],
                frames=target["frames"],
            ),
            "peak_vram_reduction_claimed": False,
        }
        if tile_run_report is not None:
            raw_run_report = tile_run_report.report if isinstance(tile_run_report, SpatialTileRunResult) else tile_run_report
            if raw_run_report.get("contract") == "mmh3_spatial_masked_tile_run_v1":
                tile_policy["run"] = validate_masked_spatial_tile_run_report(raw_run_report, plan=tile_policy["plan"])
            else:
                tile_policy["run"] = validate_spatial_tile_run_report(raw_run_report, plan=tile_policy["plan"])
        if native_tile_adapter_report is not None:
            if "run" not in tile_policy:
                raise MMH3ResourceError("F07 native tile adapter report requires a completed tile run")
            adapter = deep_copy_json(dict(native_tile_adapter_report))
            expected_sampler = {
                "batch_size": 1,
                "timeline_per_tile": "complete",
                "video_noise_mask": 1,
                "audio_noise_mask": 0,
                "sampled_audio_action": "discard",
            }
            observed = adapter.get("observed")
            if (
                adapter.get("version") != 1
                or adapter.get("contract") != "mmh3_h3_native_tile_refine_v1"
                or adapter.get("operation") != "native_h3_spatial_tile_refine"
                or adapter.get("plan") != tile_policy["plan"]
                or adapter.get("spatial_run") != tile_policy["run"]
                or adapter.get("sampler") != expected_sampler
                or adapter.get("final_audio_owner")
                != "source_audio_latent_recombined_after_full_video_vae_encode"
                or not isinstance(observed, dict)
                or observed.get("tiles_sampled") != len(tile_policy["plan"]["tiles"])
                or observed.get("source_audio_identity_preserved_in_each_target") is not True
                or observed.get("peak_vram_measured") is not False
            ):
                raise MMH3ResourceError("F07 native tile adapter report does not match canonical H3 sampler ownership")
            tile_policy["native_adapter"] = adapter
    # Process LoRAs are loaded onto the base refine model first; recorded source
    # LoRAs are then reapplied by the expandable adapter in original source order.
    actual_stack = normalized_process + source_applied
    refine_info: dict[str, Any] = {"sigma_profile": sigma_profile}
    if normalized_execution_profile is not None:
        refine_info["execution_profile"] = normalized_execution_profile
    if normalized_refine_sampling is not None:
        refine_info["source_aware_sampling"] = normalized_refine_sampling
    info = {
        "version": 1,
        "contract": "mmh3_f07_latent_upscale_refine_v1",
        "operation": "latent_upscale_refine",
        "geometry": geometry,
        "upscaler": {
            "model": upscaler_model,
            "device": device,
            "precision": precision,
            "enable_chunking": bool(geometry.get("enable_chunking", False)),
        },
        "source_lora_reapply": lora_report,
        "process_loras": deep_copy_json(normalized_process),
        "actual_model_loras": deep_copy_json(actual_stack),
        "refine": refine_info,
        "tile_policy": tile_policy,
        "audio_policy": "preserve_exact_source_latent_after_joint_refine",
    }
    if normalized_refine_sampling is not None:
        info["task_family"] = normalized_refine_sampling["task_family"]
    return LatentUpscaleProcessReport(info, tuple(actual_stack))


def _last_process_info(packet: MMH3Media) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    ext = packet.manifest.get("extensions", {})
    mmh3 = ext.get("mmh3_media") if isinstance(ext, Mapping) else None
    process = mmh3.get("last_process") if isinstance(mmh3, Mapping) else None
    process = process if isinstance(process, Mapping) else {}
    info = process.get("info") if isinstance(process.get("info"), Mapping) else {}
    return process, info


def _previous_upscale_sampling(packet: MMH3Media) -> Mapping[str, Any] | None:
    _, info = _last_process_info(packet)
    if info.get("contract") != "mmh3_f07_latent_upscale_refine_v1":
        return None
    previous = info.get("refine", {}).get("source_aware_sampling")
    if not isinstance(previous, Mapping) or previous.get("contract") != "mmh3_f05_upscale_refine_sampling_v1":
        raise MMH3ResourceError("Previous F07 result has no valid source-aware sampling provenance")
    if not isinstance(previous.get("source_sampling"), Mapping) or not isinstance(previous.get("refine"), Mapping):
        raise MMH3ResourceError("Previous F07 sampling provenance is incomplete")
    steps = previous["refine"].get("steps")
    if type(steps) is not int or not 1 <= steps <= 10000:
        raise MMH3ResourceError("Previous F07 result has invalid effective steps")
    return previous

