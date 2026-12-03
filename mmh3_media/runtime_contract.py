from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Mapping

from .errors import MMH3ResourceError
from .util import json_dumps_canonical


IMAGE_TO_VIDEO_NODE_ID = "MiniMaxH3ImageToVideo"
REFERENCE_TO_VIDEO_NODE_ID = "MiniMaxH3ReferenceToVideo"


@dataclass(frozen=True)
class AutogrowContract:
    group: str
    prefix: str
    maximum: int

    def input_path(self, index: int) -> str:
        if index < 0 or index >= self.maximum:
            raise MMH3ResourceError(
                f"Native H3 autogrow group {self.group!r} accepts indexes 0..{self.maximum - 1}; got {index}"
            )
        return f"{self.group}.{self.prefix}{index}"


@dataclass(frozen=True)
class NativeH3Contract:
    node_id: str
    fingerprint: str
    output_types: tuple[str, ...]
    autogrow: tuple[AutogrowContract, ...] = ()

    def group(self, name: str) -> AutogrowContract:
        found = next((item for item in self.autogrow if item.group == name), None)
        if found is None:
            raise MMH3ResourceError(f"Native H3 node {self.node_id} lacks autogrow group {name!r}")
        return found


def _input_type(spec: Any) -> str | None:
    if not isinstance(spec, (list, tuple)) or not spec:
        return None
    return str(spec[0])


def parse_native_h3_contract(node_id: str, info: Mapping[str, Any]) -> NativeH3Contract:
    if not isinstance(info, Mapping):
        raise MMH3ResourceError(f"Runtime contract for {node_id} is not an object")
    inputs = info.get("input")
    required = inputs.get("required") if isinstance(inputs, Mapping) else None
    optional = inputs.get("optional") if isinstance(inputs, Mapping) else None
    if not isinstance(required, Mapping):
        raise MMH3ResourceError(f"Runtime contract for {node_id} has no required-input map")
    optional = optional if isinstance(optional, Mapping) else {}

    expected_required = {
        IMAGE_TO_VIDEO_NODE_ID: {"clip", "vae", "prompt", "width", "height", "length"},
        REFERENCE_TO_VIDEO_NODE_ID: {"clip", "prompt", "width", "height", "length", "ref_image_size"},
    }.get(node_id)
    if expected_required is None:
        raise MMH3ResourceError(f"Unsupported native H3 node contract {node_id!r}")
    missing = sorted(expected_required.difference(required))
    if missing:
        raise MMH3ResourceError(f"Native H3 node {node_id} is missing required inputs: {', '.join(missing)}")

    if node_id == REFERENCE_TO_VIDEO_NODE_ID:
        for name in ("vae", "audio_vae"):
            if name in required or name not in optional:
                raise MMH3ResourceError(f"Native H3 node {node_id} must expose {name} as an optional input; update ComfyUI")
            actual_type = _input_type(optional[name])
            if actual_type != "VAE":
                raise MMH3ResourceError(
                    f"Native H3 node {node_id} input {name!r} changed type: expected VAE, got {actual_type!r}"
                )

    outputs = info.get("output")
    if not isinstance(outputs, (list, tuple)) or tuple(outputs[:2]) != ("CONDITIONING", "LATENT"):
        raise MMH3ResourceError(
            f"Native H3 node {node_id} output contract changed; expected CONDITIONING, LATENT at indexes 0, 1"
        )

    groups: list[AutogrowContract] = []
    if node_id == REFERENCE_TO_VIDEO_NODE_ID:
        expected_groups = {
            "ref_images": ("ref_image_", 9),
            "ref_videos": ("ref_video_", 3),
            "ref_video_audios": ("ref_video_audio_", 3),
            "ref_audios": ("ref_audio_", 3),
        }
        for group, (expected_prefix, minimum_max) in expected_groups.items():
            spec = optional.get(group)
            if not isinstance(spec, (list, tuple)) or len(spec) < 2 or spec[0] != "COMFY_AUTOGROW_V3":
                raise MMH3ResourceError(f"Native H3 node {node_id} lacks V3 autogrow group {group!r}")
            options = spec[1] if isinstance(spec[1], Mapping) else {}
            template = options.get("template") if isinstance(options, Mapping) else None
            prefix = template.get("prefix") if isinstance(template, Mapping) else None
            maximum = template.get("max") if isinstance(template, Mapping) else None
            if prefix != expected_prefix or not isinstance(maximum, int) or maximum < minimum_max:
                raise MMH3ResourceError(
                    f"Native H3 autogrow {group!r} changed: prefix={prefix!r}, max={maximum!r}"
                )
            groups.append(AutogrowContract(group, prefix, maximum))

    fingerprint = hashlib.sha256(json_dumps_canonical(dict(info)).encode("utf-8")).hexdigest()
    return NativeH3Contract(node_id, fingerprint, tuple(str(item) for item in outputs), tuple(groups))


def require_native_h3_contract(mode: str) -> NativeH3Contract:
    node_id = REFERENCE_TO_VIDEO_NODE_ID if mode == "ref2va" else IMAGE_TO_VIDEO_NODE_ID
    try:
        import nodes as comfy_nodes  # type: ignore
    except ImportError as exc:
        raise MMH3ResourceError("Native H3 contract probe requires a running ComfyUI node registry") from exc
    node_class = getattr(comfy_nodes, "NODE_CLASS_MAPPINGS", {}).get(node_id)
    if node_class is None:
        raise MMH3ResourceError(
            f"Native node {node_id} is not registered. Update/restart ComfyUI before running MMH3 H3 Auto Condition."
        )
    try:
        info = node_class.GET_NODE_INFO_V1()
    except Exception as exc:  # Foreign node schema code.
        raise MMH3ResourceError(f"Could not inspect runtime contract for native node {node_id}: {exc}") from exc
    return parse_native_h3_contract(node_id, info)
