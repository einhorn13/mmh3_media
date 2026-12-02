"""Reference configuration, reporting, reference-cache and resolution nodes."""
from __future__ import annotations

import json
from .node_support import CATEGORY, MMH3, _packet, io, ui
from .constants import REFERENCE_PRESETS, REFERENCE_PURPOSES
from .errors import MMH3ResourceError
from .reference_management import configure_reference
from .resolution import resolve_reference_set


class MMH3ReferenceConfigure(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MMH3ReferenceConfigure",
            display_name="MMH3 Reference Settings",
            category=CATEGORY + "/References",
            description="Set how one image, video or audio reference is used by H3. Payload data is not loaded or copied.",
            inputs=[
                MMH3.Input("packet"),
                io.String.Input(
                    "resource_id",
                    tooltip="Stable resource ID. Connect resource_id from the MMH3 Put node that added this reference.",
                ),
                io.Combo.Input(
                    "inclusion",
                    options=["keep", "include", "exclude"],
                    default="keep",
                    tooltip="keep leaves the current state; include enables this reference; exclude keeps it in the packet but omits it from H3 conditioning.",
                ),
                io.Int.Input(
                    "order",
                    display_name="Reference order (0-based)",
                    default=-1,
                    min=-1,
                    max=9999,
                    tooltip="Stored reference order. -1 keeps an existing reference position or appends a newly configured reference. Prompt tags are numbered separately by kind.",
                ),
                io.String.Input(
                    "purposes_json",
                    display_name="purposes (JSON)",
                    default="",
                    multiline=False,
                    advanced=True,
                    tooltip=f"How H3 should classify this reference. Blank keeps the current value. JSON array using: {', '.join(REFERENCE_PURPOSES)}.",
                ),
                io.Combo.Input(
                    "binding_action",
                    display_name="soundtrack binding",
                    options=["keep", "set", "clear"],
                    default="keep",
                    advanced=True,
                    tooltip="Audio only: keep the current video binding, set a binding, or clear it.",
                ),
                io.String.Input(
                    "video_resource_id",
                    display_name="bind to video resource ID",
                    default="",
                    advanced=True,
                    tooltip="For soundtrack binding=set, enter the stable ID of an existing video reference.",
                ),
                io.Combo.Input("video_timing", options=["keep", "full", "follow_timeline"], default="keep", optional=True,
                               display_name="Video timing", tooltip="Video only: follow_timeline reads the current F01/F02 window. full uses the original reference behavior. keep inherits the saved setting."),
                io.Float.Input("video_start_seconds", default=-1.0, min=-1.0, max=86400.0, step=0.01, optional=True,
                               display_name="Video source start (s)", tooltip="-1 keeps the saved start. Otherwise sets the source offset, rounded to a 24 FPS frame."),
            ],
            outputs=[
                MMH3.Output("packet", tooltip="Packet with the updated reference settings."),
                io.String.Output("resource_id", tooltip="Stable ID of the configured reference."),
                io.String.Output("summary", tooltip="Short result suitable for a text preview."),
                io.String.Output("info_json", tooltip="Resolved reference report after this change."),
            ],
        )

    @classmethod
    def execute(
        cls,
        packet,
        resource_id: str,
        inclusion: str,
        order: int,
        purposes_json: str,
        binding_action: str,
        video_resource_id: str,
        video_timing: str = "keep",
        video_start_seconds: float = -1.0,
    ) -> io.NodeOutput:
        purposes = None
        if purposes_json.strip():
            try:
                purposes = json.loads(purposes_json)
            except json.JSONDecodeError as e:
                raise MMH3ResourceError(f"purposes_json is not valid JSON: {e}") from e
            if not isinstance(purposes, list):
                raise MMH3ResourceError("purposes_json must be a JSON array")
        result = configure_reference(
            _packet(packet),
            resource_id,
            inclusion=inclusion,
            purposes=purposes,
            order=None if int(order) < 0 else int(order),
            binding_action=binding_action,
            video_resource_id=video_resource_id,
            video_timing=video_timing,
            video_start_seconds=None if video_start_seconds == -1 else video_start_seconds,
        )
        report = result.report
        summary = (
            f"Reference {result.resource_id}: configured · active={len(report.resources)} "
            f"disabled={len(report.disabled_resources)} · ready={report.ready}"
        )
        return io.NodeOutput(result.packet, result.resource_id, summary, result.info_json())


class MMH3VideoReferenceSettings(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MMH3VideoReferenceSettings", is_deprecated=True, display_name="Video Reference · Timeline", category=CATEGORY + "/References",
            description="Optional video reference and timeline switch. keep inherits saved settings; full disables slicing; follow_timeline enables F01/F02 windows.",
            inputs=[MMH3.Input("packet"),
                    io.Combo.Input("video_timing", options=["keep", "full", "follow_timeline"], default="keep"),
                    io.Float.Input("source_start_seconds", default=-1.0, min=-1.0, max=86400.0, step=0.01,
                                   tooltip="-1 inherits the saved video offset. F01 defaults to zero."),
                    io.Video.Input("source_video", optional=True, tooltip="Optional new video reference. Leave disconnected to use saved references.")],
            outputs=[MMH3.Output("packet")])

    @classmethod
    def execute(cls, packet, video_timing="keep", source_start_seconds=-1.0, source_video=None):
        from .video_reference_timeline import apply_video_reference_settings
        return io.NodeOutput(apply_video_reference_settings(_packet(packet), video_timing, source_start_seconds, source_video))


class MMH3ReferenceReport(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MMH3ReferenceReport", is_deprecated=True,
            display_name="MMH3 Reference Report",
            category=CATEGORY + "/References",
            description="Manifest-only F13 preflight: exact H3 presentation order, prompt tags, soundtrack bindings, filters and native limits.",
            inputs=[
                MMH3.Input("packet"),
                io.Combo.Input("preset", options=list(REFERENCE_PRESETS), default="all"),
                io.Int.Input("target_width_override", default=0, min=0, max=16384, advanced=True),
                io.Int.Input("target_height_override", default=0, min=0, max=16384, advanced=True),
                io.Int.Input("target_frames_override", default=0, min=0, max=3600, advanced=True),
                io.Combo.Input("ref_image_size", options=["match", "max"], default="match", advanced=True),
            ],
            outputs=[
                MMH3.Output("packet"),
                io.Boolean.Output("ready"),
                io.Int.Output("active_count"),
                io.String.Output("prompt_tags_json"),
                io.String.Output("binding_map_json"),
                io.String.Output("summary"),
                io.String.Output("info_json"),
                io.String.Output("cost_json"),
            ],
            is_output_node=True,
        )

    @classmethod
    def execute(
        cls,
        packet,
        preset: str,
        target_width_override: int = 0,
        target_height_override: int = 0,
        target_frames_override: int = 0,
        ref_image_size: str = "match",
    ) -> io.NodeOutput:
        packet = _packet(packet)
        generation = packet.manifest.get("generation", {})
        target_width = int(target_width_override or generation.get("width") or 0)
        target_height = int(target_height_override or generation.get("height") or 0)
        target_frames = int(target_frames_override or generation.get("frames") or 0)
        report = resolve_reference_set(
            packet,
            preset=preset,
            target_width=target_width or None,
            target_height=target_height or None,
            target_frames=target_frames or None,
            ref_image_size=ref_image_size,
        )
        tags = [item.prompt_tag for item in report.presentation]
        bindings = {
            item.resource.resource_id: item.paired_video_resource_id
            for item in report.presentation
            if item.paired_video_resource_id
        }
        state = "READY" if report.ready else "BLOCKED"
        lines = [
            f"{state} · references preset={report.preset} · active={len(report.resources)} "
            f"disabled={len(report.disabled_resources)} filtered={len(report.filtered_resources)}"
        ]
        lines.extend(
            f"{index + 1}. {item.prompt_tag} ← {item.resource.kind} order={item.resource.order} ({item.resource.resource_id})"
            for index, item in enumerate(report.presentation)
        )
        lines.extend(f"{item.severity.upper()} [{item.code}] {item.message}" for item in report.diagnostics)
        if report.cost is not None:
            lines.append(report.cost.summary())
            lines.extend(
                f"{item.get('severity', 'info').upper()} [{item.get('code', 'reference_cost')}] {item.get('message', '')}"
                for item in report.cost.diagnostics
            )
        summary = "\n".join(lines)
        return io.NodeOutput(
            packet,
            report.ready,
            len(report.resources),
            json.dumps(tags, ensure_ascii=False),
            json.dumps(bindings, ensure_ascii=False, indent=2),
            summary,
            json.dumps(report.to_dict(), ensure_ascii=False, indent=2),
            json.dumps(None if report.cost is None else report.cost.to_dict(), ensure_ascii=False, indent=2),
            ui=ui.PreviewText(summary),
        )

