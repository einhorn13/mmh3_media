"""Reference configuration node."""
from __future__ import annotations

import json
from .node_support import CATEGORY, MMH3, _packet, io
from .constants import REFERENCE_PURPOSES
from .errors import MMH3ResourceError
from .reference_management import configure_reference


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
