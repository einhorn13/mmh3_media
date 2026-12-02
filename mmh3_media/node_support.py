"""Shared node-schema helpers: ComfyUI API handles, the MMH3 socket and safe save paths.

Domain code is imported from its owning module, never re-exported here.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import folder_paths  # type: ignore
from comfy_api.latest import ComfyExtension, InputImpl, Types, io, ui  # type: ignore
from typing_extensions import override

from .core import MMH3Media
from .errors import MMH3ResourceError

MMH3 = io.Custom("MMH3_MEDIA")
CATEGORY = "MiniMax H3/MMH3 Media"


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
    devices = {"CON", "PRN", "AUX", "NUL"} | {f"{port}{n}" for port in ("COM", "LPT") for n in range(10)}
    if any(part.split(".", 1)[0].rstrip(" ").upper() in devices for part in p.parts):
        raise MMH3ResourceError("filename_prefix must not use a Windows device name such as CON, NUL or COM1")
    if p.suffix.lower() == ".mmh3":
        p = p.with_suffix("")
    limit = 255 - len(".mmh3") - len("_00001")  # NTFS name limit minus extension and a uniqueness counter
    if len(p.name) > limit:
        raise MMH3ResourceError(
            f"filename_prefix file name is {len(p.name)} characters; at most {limit} are allowed"
        )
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


__all__ = [
    "CATEGORY", "MMH3", "ComfyExtension", "InputImpl", "Types", "folder_paths", "io", "override", "ui",
    "_json_object", "_packet", "_parse_object", "_resolve_save_path", "_safe_output_prefix", "_unique_path",
]
