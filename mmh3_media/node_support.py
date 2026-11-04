from __future__ import annotations

import json
import hashlib
import torch
from pathlib import Path
from typing import Any

import folder_paths  # type: ignore
from comfy_api.latest import ComfyExtension, InputImpl, Types, io, ui  # type: ignore
from typing_extensions import override

from .archive import get_resource_payload, load_archive, save_archive
from .constants import H3_LATENT_ORIGINS, REFERENCE_PRESETS, REFERENCE_PURPOSES
from .core import MMH3Media
from .errors import MMH3ResourceError
from .h3 import (
    concat_h3_av_latent,
    h3_expected_audio_t,
    nested_parts,
    split_h3_av_latent,
    validate_h3_av_latent,
)
from .inspection import inspect_packet
from .compare import compare_packets
from .export import export_packet
from .preview import build_fastvae_preview, preview_is_fresh
from .resolution import MODES, resolve_packet, resolve_reference_set
from .generation_contract import H3_MODEL_FAMILIES
from .continuation import build_h3_continuation_handover
from .decoded_continuation import encode_decoded_prefix, prepare_decoded_prefix
from .stitch import inspect_stitch_packets
from .streaming_stitch import build_streaming_stitch, materialize_streaming_segment
from .reference_management import configure_reference
from .comfy_h3_expansion import build_h3_expansion
from .h3_references import materialize_video_reference
from .lora_provenance import get_generation_loras, set_generation_loras
from .lora_reapply import build_high_sigma_lora_plan, build_lora_reapply_expansion
from .latent_upscale import (
    UPSCALE_GEOMETRY_MODES,
    build_latent_upscale_process_report,
    prepare_packet_latent_upscale,
)
from .latent_upscale_refine import (
    build_latent_stitch_upscale_target,
    build_latent_upscale_refine_sampling,
    build_latent_upscale_refine_target,
)
from .h3_tile_refine import run_native_h3_tile_refine
from .spatial_tiles import TILE_BLEND_MODES, TILE_CONTEXT_SOURCES, TILE_OVERLAP_MODES, TILE_TRAVERSALS, plan_spatial_tiles
from .process_result import pack_h3_result, unpack_primary
from .serializers import infer_kind
from .media_metadata import describe_media_payload
from .runtime_contract import ADD_GUIDE_NODE_ID, TILE_GUIDER_NODE_ID
from .preflight import PREFLIGHT_OPERATIONS, preflight_packet

MMH3 = io.Custom("MMH3_MEDIA")
CATEGORY = "MiniMax H3/MMH3 Media"

_ROLE_OPTIONS = ["auxiliary", "reference", "context", "control", "intermediate"]



def _packet(value: Any) -> MMH3Media:
    if not isinstance(value, MMH3Media):
        raise MMH3ResourceError("Expected an MMH3_MEDIA packet")
    return value


def _parse_object(text: str, label: str) -> dict[str, Any]:
    if not text or not text.strip():
        return {}
    try:
        value = json.loads(text)
    except json.JSONDecodeError as e:
        raise MMH3ResourceError(f"{label} is not valid JSON: {e}") from e
    if not isinstance(value, dict):
        raise MMH3ResourceError(f"{label} must be a JSON object")
    return value



def _json_object(value: str, label: str) -> dict[str, Any]:
    """Parse a JSON object input; an empty value means ``{}``."""
    try:
        parsed = json.loads(value or "{}")
    except json.JSONDecodeError as exc:
        raise MMH3ResourceError(f"{label} is invalid: {exc}") from exc
    if not isinstance(parsed, dict):
        raise MMH3ResourceError(f"{label} must be a JSON object")
    return parsed


def _safe_output_prefix(prefix: str) -> Path:
    raw = (prefix or "mmh3/MMH3").strip().replace("\\", "/")
    p = Path(raw)
    if p.is_absolute() or any(part in ("", ".", "..") or ":" in part for part in p.parts):
        raise MMH3ResourceError("filename_prefix must be a safe portable relative path without '..' or ':'")
    if p.suffix.lower() == ".mmh3":
        p = p.with_suffix("")
    return p


def _unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    stem = path.stem
    for i in range(1, 100000):
        candidate = path.with_name(f"{stem}_{i:05d}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise MMH3ResourceError(f"Could not allocate a unique filename near {path}")


def _resolve_save_path(packet: MMH3Media, filename_prefix: str, target: str, overwrite: bool) -> Path:
    if target == "source (in-place)":
        if not packet.source_archive:
            raise MMH3ResourceError("In-place save requires a packet loaded/saved from a .mmh3 file")
        if not overwrite:
            raise MMH3ResourceError("Enable overwrite to replace the source archive in place")
        return Path(packet.source_archive).resolve()
    rel = _safe_output_prefix(filename_prefix)
    path = (Path(folder_paths.get_output_directory()) / rel.parent / (rel.name + ".mmh3")).resolve()
    output_root = Path(folder_paths.get_output_directory()).resolve()
    try:
        path.relative_to(output_root)
    except ValueError as e:
        raise MMH3ResourceError("Save path escapes the ComfyUI output directory") from e
    if path.exists() and not overwrite:
        path = _unique_path(path)
    return path
