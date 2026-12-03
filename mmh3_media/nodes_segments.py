from __future__ import annotations

from .node_support import CATEGORY, MMH3, _packet, io, ui
from .segment_plan import review_segment


class MMH3SegmentReview(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MMH3SegmentReview", display_name="Review H3 Segment", category=CATEGORY + "/Continue",
            description="Draft keeps the accepted parent unchanged. Accept records this result and enables the next prompt. Save the accepted packet and load it as Source to continue.",
            inputs=[MMH3.Input("packet"),
                    io.Combo.Input("decision", options=["Draft", "Accept"], default="Draft"),
                    MMH3.Input("chain_packet", optional=True, tooltip="Connect the same accepted chain as Prepare for rerolls.")],
            outputs=[MMH3.Output("packet"), io.String.Output("filename_prefix"), io.String.Output("summary")],
        )

    @classmethod
    def execute(cls, packet, decision="Draft", chain_packet=None):
        if decision not in {"Draft", "Accept"}:
            raise ValueError("Decision must be Draft or Accept")
        out, prefix, summary = review_segment(_packet(packet), accept=decision == "Accept",
                                              chain_packet=_packet(chain_packet) if chain_packet is not None else None)
        return io.NodeOutput(out, prefix, summary, ui=ui.PreviewText(summary))
