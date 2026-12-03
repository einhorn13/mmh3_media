from __future__ import annotations

from typing import Any

from .core import MMH3Media
from .representations import PACKET_TARGET, best_representation


def _fmt_number(value: Any) -> str | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if isinstance(value, float) and not value.is_integer():
        return f"{value:.2f}".rstrip("0").rstrip(".")
    return str(int(value))


def resource_summary(packet: MMH3Media, resource_id: str) -> str:
    ref = packet.ref(resource_id)
    descriptor = ref.descriptor
    kind = descriptor["kind"].upper()
    observed = descriptor.get("descriptor", {})
    shape = observed.get("shape", {}) if isinstance(observed.get("shape"), dict) else {}
    timing = observed.get("timing", {}) if isinstance(observed.get("timing"), dict) else {}
    tensor = observed.get("tensor", {}) if isinstance(observed.get("tensor"), dict) else {}
    parts = [kind]
    width, height = shape.get("width"), shape.get("height")
    if isinstance(width, int) and isinstance(height, int):
        parts.append(f"{width}×{height}")
    frames = shape.get("frames")
    if isinstance(frames, int):
        parts.append(f"{frames}f")
    fps = _fmt_number(timing.get("fps"))
    if fps:
        parts.append(f"{fps} fps")
    duration = _fmt_number(timing.get("duration"))
    if duration:
        parts.append(f"{duration} s")
    channels = shape.get("channels")
    if isinstance(channels, int):
        parts.append(f"{channels} ch")
    sample_rate = timing.get("sample_rate")
    if isinstance(sample_rate, int):
        parts.append(f"{sample_rate / 1000:g} kHz")
    if kind == "LATENT":
        tensor_shape = tensor.get("shape")
        if isinstance(tensor_shape, list):
            parts.append("×".join(str(x) for x in tensor_shape))
        h3 = descriptor.get("extensions", {}).get("minimax_h3")
        if isinstance(h3, dict):
            parts.append("H3")
    name = str(descriptor.get("name") or "").strip()
    prefix = f"{name} · " if name else ""
    return prefix + " · ".join(parts)


def preview_info(packet: MMH3Media, *, target: str) -> dict[str, Any]:
    """Descriptor-first preview card; does not materialize source payload data."""
    if target == PACKET_TARGET:
        primary = {
            kind: (packet.primary(kind).resource_id if packet.primary(kind) is not None else None)
            for kind in packet._primary_kinds()
        }
        summaries = []
        for kind in packet._primary_kinds():
            ref = packet.primary(kind)
            if ref is not None:
                summaries.append(resource_summary(packet, ref.resource_id))
        record = best_representation(packet, target, fresh_only=True)
        return {
            "target": target,
            "type": "packet",
            "name": packet.manifest.get("name") or "untitled",
            "summary": " | ".join(summaries) if summaries else "Empty packet",
            "primary": primary,
            "resource_count": len(packet.manifest.get("resources", [])),
            "representation": record,
        }

    ref = packet.ref(target)
    record = best_representation(packet, target, fresh_only=True)
    return {
        "target": target,
        "type": "resource",
        "summary": resource_summary(packet, target),
        "descriptor": ref.descriptor,
        "representation": record,
    }


__all__ = [
    "resource_summary",
    "preview_info",
]
