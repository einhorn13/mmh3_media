"""H3 Reframe: a finished clip in another aspect ratio, margins extended instead of cropped."""
from __future__ import annotations

from fractions import Fraction

from .node_support import CATEGORY, MMH3, InputImpl, Types, _packet, io, ui


class MMH3H3Reframe(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MMH3H3Reframe", display_name="H3 Reframe", category=CATEGORY + "/Control",
            essentials_category="MMH3", search_aliases=["outpaint", "vertical", "9:16", "aspect ratio", "reframe"],
            description="Put a finished clip into a new aspect ratio and let the next H3 Generate paint the margins "
                        "(nothing is cropped). Timing and frames are kept; connect audio to Generate's source_audio "
                        "to keep the soundtrack unchanged.",
            inputs=[MMH3.Input("packet", optional=True, tooltip="Result packet; its video and soundtrack are reframed."),
                io.Video.Input("video", optional=True, tooltip="A clip without a packet. Overrides the packet's video."),
                io.Combo.Input("aspect", options=["9:16", "1:1", "4:5", "3:4", "4:3", "16:9"], default="9:16"),
                io.String.Input("prompt", default="", multiline=True,
                                tooltip="Blank keeps the source prompt. Describe what surrounds the frame: a large jump "
                                        "(16:9 to 9:16) invents more picture than the source holds."),
                io.Int.Input("seed", default=-1, min=-1, max=0xFFFFFFFFFFFFFFFF, tooltip="-1 keeps the source seed."),
                io.Int.Input("overlap", default=16, min=0, max=64, step=16, advanced=True,
                             tooltip="Pixels of the source edge regenerated with the margins, to hide the seam "
                                     "(rounded inward to the 16 px latent grid)."),
            ], outputs=[MMH3.Output("packet"), io.Audio.Output("audio")])

    @classmethod
    def execute(cls, packet=None, video=None, aspect="9:16", prompt="", seed=-1, overlap=16):
        from .errors import MMH3ResourceError
        from .reframe import build_reframe_packet, reframe_frames, source_media
        source = _packet(packet) if packet is not None else None
        frames, fps, audio, facts = source_media(source, video)
        generation = source.manifest.get("generation", {}) if source is not None else {}
        prompt = prompt.strip() or str(generation.get("prompt") or "").strip()
        if not prompt:
            raise MMH3ResourceError("Reframe needs a prompt: the source has none to reuse")
        seed = int(generation.get("seed", 0)) if seed < 0 else int(seed)
        prepared, plan = reframe_frames(frames, fps, aspect, overlap)
        payload = InputImpl.VideoFromComponents(Types.VideoComponents(images=prepared.source_video, audio=None,
                                                                      frame_rate=Fraction(24, 1)))
        value, _ = build_reframe_packet(payload, prepared, plan, aspect=aspect, prompt=prompt, seed=seed,
                                        overlap=overlap, audio=audio, source=facts)
        summary = (f"Reframe {aspect} · {plan.width}x{plan.height} · clip {plan.content_width}x{plan.content_height} "
                   f"at {plan.x},{plan.y} · {prepared.frames}f" + ("" if audio is not None else " · no soundtrack"))
        return io.NodeOutput(value, audio, ui=ui.PreviewText(summary))
