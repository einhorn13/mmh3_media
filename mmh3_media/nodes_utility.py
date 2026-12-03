from __future__ import annotations

import json
from .node_support import CATEGORY, MMH3, _packet, io
from .errors import MMH3ResourceError
from .resource_model import CORE_RESOURCE_KINDS, CORE_RESOURCE_ROLES


def _typed_resource(packet, kind: str, role: str, order: int | None, resource_id: str):
    if resource_id:
        resource = packet.get_by_id(resource_id)
        if resource is not None and resource["kind"] != kind:
            raise MMH3ResourceError(f"Resource {resource_id} is kind={resource['kind']!r}, expected {kind!r}")
        return resource
    if kind != "json" and role == "auxiliary" and order is None:
        primary = packet.get_primary(kind)
        if primary is not None:
            return primary
    matches = [r for r in packet.resources()
               if r["kind"] == kind and r["role"] == role and r.get("order") == order]
    if len(matches) > 1:
        raise MMH3ResourceError(f"Multiple {kind} resources match {role}@{order}; select a resource_id")
    return matches[0] if matches else None


class MMH3Get(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MMH3Get", display_name="MMH3 Get", category=CATEGORY + "/Advanced",
            description=(
                "Extract one resource by kind and ID or role/order. Connect the output that matches the selected kind. "
                "An unordered auxiliary selection checks the primary binding first when the kind supports one."
            ),
            inputs=[
                MMH3.Input("packet"),
                io.Combo.Input("kind", options=list(CORE_RESOURCE_KINDS), default="latent"),
                io.Combo.Input("role", options=list(CORE_RESOURCE_ROLES), default="auxiliary"),
                io.Int.Input("order", display_name="Resource order (0-based)", default=-1, min=-1, max=9999,
                             tooltip="Stored order, not a prompt tag. -1 selects an unordered resource; auxiliary selection prefers the primary binding."),
                io.String.Input("resource_id", default="", advanced=True, tooltip="Stable selector; overrides role/order when set."),
                io.Combo.Input("missing", options=["error", "none"], default="error", advanced=True),
            ],
            outputs=[
                io.Latent.Output("latent"), io.Image.Output("image"), io.Video.Output("video"),
                io.Audio.Output("audio"), io.Mask.Output("mask"), io.String.Output("json"),
                io.Boolean.Output("exists"),
                io.String.Output("resource_id"), io.String.Output("descriptor_json"),
            ],
        )

    @classmethod
    def execute(cls, packet, kind: str, role: str, order: int, resource_id: str, missing: str) -> io.NodeOutput:
        packet = _packet(packet)
        resource_id = resource_id.strip()
        requested_order = None if int(order) < 0 else int(order)
        res = _typed_resource(packet, kind, role, requested_order, resource_id)
        outputs = [None] * len(CORE_RESOURCE_KINDS)
        slot = CORE_RESOURCE_KINDS.index(kind)
        if res is None:
            if missing == "none":
                if kind == "json":
                    outputs[slot] = ""
                return io.NodeOutput(*outputs, False, "", "{}")
            label = resource_id or f"{role}@{requested_order}"
            raise MMH3ResourceError(f"{kind.upper()} resource {label} does not exist")
        payload = packet.ref(res["id"]).materialize()
        outputs[slot] = json.dumps(payload, ensure_ascii=False, indent=2) if kind == "json" else payload
        return io.NodeOutput(*outputs, True, res["id"], json.dumps(res, ensure_ascii=False, indent=2))
