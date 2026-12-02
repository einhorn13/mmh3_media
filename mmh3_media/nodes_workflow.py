"""Compact user-facing nodes built on the established H3 operations."""
from __future__ import annotations

import json
import logging

from .node_support import CATEGORY, MMH3, _packet, io, ui
from .errors import MMH3ResourceError
from .keyframes import prepare_keyframe
from .reference_cards import apply_reference_cards
from .engine_selection import parse_engine_config, resolve_engine_assets

LOGGER = logging.getLogger(__name__)


class MMH3KeyframePrepare(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MMH3KeyframePrepare", is_deprecated=True, display_name="H3 Prepare Keyframe", category=CATEGORY + "/Generate",
            description="Preview the exact pixel canvas before connecting a first or last frame. crop preserves proportions and trims edges; contain adds borders; stretch is explicit.",
            inputs=[io.Image.Input("image"), io.Int.Input("width", default=1344, min=32, max=4096, step=32),
                    io.Int.Input("height", default=768, min=32, max=4096, step=32),
                    io.Combo.Input("fit", options=["crop", "contain", "stretch"], default="crop"),
                    io.Float.Input("background", default=0.0, min=0.0, max=1.0, step=0.05)],
            outputs=[io.Image.Output("image"), io.String.Output("info_json")])

    @classmethod
    def execute(cls, image, width, height, fit="crop", background=0.0):
        prepared, report = prepare_keyframe(image, width, height, fit, background)
        return io.NodeOutput(prepared, json.dumps(report), ui=ui.PreviewImage(prepared))


class MMH3PacketKeyframes(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MMH3PacketKeyframes", display_name="H3 Prepare Packet Keyframes",
            category=CATEGORY + "/Advanced", is_dev_only=True,
            description="Fit first/last-frame resources to the actual generation canvas. No frame inputs is a pass-through; reference images keep their independent geometry.",
            inputs=[MMH3.Input("packet"), io.Int.Input("width", default=1344, min=32, max=4096, step=32),
                    io.Int.Input("height", default=768, min=32, max=4096, step=32),
                    io.Combo.Input("fit", options=["crop", "contain", "stretch"], default="crop"),
                    io.Float.Input("background", default=0.0, min=0.0, max=1.0, step=0.05)],
            outputs=[MMH3.Output("packet"), io.String.Output("info_json")])

    @classmethod
    def execute(cls, packet, width, height, fit="crop", background=0.0):
        from .archive import get_resource_payload
        from .media_metadata import describe_media_payload
        from .resource_model import descriptor_from_media_metadata
        out, reports, previews = _packet(packet), [], []
        for resource in out.manifest["resources"]:
            usage = resource.get("extensions", {}).get("minimax_h3", {}).get("context", {}).get("usage")
            if resource["kind"] != "image" or usage not in {"first_frame", "last_frame"}:
                continue
            image, report = prepare_keyframe(get_resource_payload(out, resource), width, height, fit, background)
            out, _ = out.put_with_id(image, kind="image", role=resource["role"], order=resource.get("order"),
                resource_id=resource["id"], mode="replace", extensions=resource.get("extensions"),
                descriptor=descriptor_from_media_metadata("image", describe_media_payload(image, "image")))
            reports.append({"usage": usage, **report})
            previews.extend(ui.PreviewImage(image[:1]).as_dict()["images"])
        out = out.set_extension_value("minimax_h3", "keyframe_preparation", reports)
        return io.NodeOutput(out, json.dumps(reports), ui={"images": previews})


class MMH3ReferenceCards(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MMH3ReferenceCards", is_deprecated=True, display_name="H3 Reference Cards", category=CATEGORY + "/References",
            description="Visual aliases, roles, scene activation and optional Follow timeline windows for video references. Queue once to discover connected references. Encoder-only affects every reference in this packet, not individual cards.",
            inputs=[MMH3.Input("packet"), io.String.Input("scene_id", default="scene_1"),
                    io.Combo.Input("conditioning", options=["encoder_and_vae", "encoder_only"], default="encoder_and_vae"),
                    io.String.Input("cards_json", default="[]", multiline=True, advanced=True),
                    io.String.Input("prompt", default="", multiline=True, tooltip="Blank inherits the packet prompt; @aliases compile to native media labels.")],
            outputs=[MMH3.Output("packet"), io.String.Output("prompt"), io.String.Output("report_json")])

    @classmethod
    def execute(cls, packet, scene_id="scene_1", conditioning="encoder_and_vae", cards_json="[]", prompt=""):
        out, compiled, report = apply_reference_cards(_packet(packet), cards_json, scene_id, prompt, conditioning)
        # Image previews are saved by ComfyUI; only reference images are thumbnails.
        from .archive import get_resource_payload
        for card in report["cards"]:
            if card["kind"] == "image":
                images = get_resource_payload(out, out.get_by_id(card["resource_id"]))
                from .keyframes import prepare_keyframe
                thumbnail, _ = prepare_keyframe(images[:1], 256, 256, "contain")
                card["preview"] = ui.PreviewImage(thumbnail).as_dict()["images"][0]
        return io.NodeOutput(out, compiled, json.dumps(report, ensure_ascii=False), ui={"mmh3_reference_cards": [report]})


class MMH3H3Refine(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MMH3H3Refine", display_name="H3 Refine", category=CATEGORY + "/Refine",
            description="One F07 interface: full frame, tiles or masked tile composite. Models come from H3 Engine (empty = Auto). "
                        "Tile size, windows and the processing plan are computed from the source and written under the node and into the packet. "
                        "Masked mode composites selected pixels onto the upscaled baseline, not trained inpainting.",
            inputs=[MMH3.Input("packet"), io.Combo.Input("method", options=["full_frame", "tiles", "masked_tiles"], default="full_frame"),
                    io.Float.Input("scale", default=1.5, min=1.0, max=4.0, step=0.05),
                    io.Float.Input("denoise", default=0.25, min=0.01, max=1.0, step=0.01),
                    io.Int.Input("steps", default=0, min=0, max=100, tooltip="0 inherits source steps."),
                    io.Boolean.Input("preserve_audio", display_name="Keep source audio", default=True,
                                     tooltip="Restore the packet's primary soundtrack, cut to the clip. With no source soundtrack, output silence. Off uses decoded latent audio."),
                    io.Int.Input("tile_width", default=0, min=0, max=4096, step=32, advanced=True,
                                 tooltip="0 = Auto: 640 px, at most the refined width. Tiles only."),
                    io.Int.Input("tile_height", default=0, min=0, max=4096, step=32, advanced=True,
                                 tooltip="0 = Auto: 384 px, at most the refined height. Tiles only."),
                    io.Int.Input("overlap", default=64, min=0, max=4096, step=32, advanced=True,
                                 tooltip="Tile overlap in pixels. Tiles only."),
                    io.Boolean.Input("tone_match", default=False, advanced=True,
                                     tooltip="Match small RGB offsets on tile overlaps. Tiles only."),
                    io.Mask.Input("mask", optional=True),
                    io.String.Input("engine", optional=True, force_input=True,
                                    tooltip="Connect H3 Engine to choose models; empty selects Auto, as in Generate.")],
            outputs=[MMH3.Output("packet"), io.Video.Output("video")], enable_expand=True)

    @classmethod
    def execute(cls, packet, method, scale, denoise, steps, preserve_audio=True, tile_width=0, tile_height=0,
                overlap=64, tone_match=False, mask=None, engine=None):
        from comfy_execution.graph_utils import GraphBuilder
        from .processing_plan import processing_plan_for_packet, processing_plan_record, processing_plan_summary
        from .refine_workflow import expand_refinement
        graph = GraphBuilder()
        packet = _packet(packet)
        config = parse_engine_config(engine)
        # The plan validates geometry before any model work; its actual values drive the graph.
        plan = processing_plan_for_packet(packet, method=method, scale=scale, tile_width=tile_width,
            tile_height=tile_height, overlap=overlap, tone_match=tone_match,
            context_windows=config.get("context_windows"))
        family = "ref2va" if packet.manifest.get("generation", {}).get("task") == "ref2va" else "fl2va"
        # One error lists every missing Auto file instead of one per run.
        assets = resolve_engine_assets(config, family)
        if "sol" in assets["video_vae_name"].lower():
            raise MMH3ResourceError("Select Sol in H3 Engine Decoder VAE; refinement still needs an encoder")
        if preserve_audio:
            from .audio_preservation import prepare_audio_packet
            packet, _ = prepare_audio_packet(packet, plan["source"]["frames"], fit="cut", source="auto")
        else:
            packet = packet.set_extension_value("minimax_h3", "audio_preservation", {"enabled": False})
        settings = plan["settings"]
        options = dict(settings, denoise=denoise, steps=steps,
                       audio_policy="source_pcm" if preserve_audio else "decoded_latent", **assets)
        record = processing_plan_record(plan)
        record["refine"] = dict(denoise=denoise, steps=steps, preserve_audio=bool(preserve_audio), models=assets,
                                model_source="engine" if engine else "auto")
        packet = packet.set_extension_value("minimax_h3", "refine_plan", record)
        # Resolved names, so the decode record names the VAE file rather than "Auto".
        outputs = expand_refinement(graph, packet, options, mask, engine_config=dict(config, **assets))
        summary = processing_plan_summary(plan, detail=False) + "\nModel: " + assets["checkpoint"]
        return io.NodeOutput(*outputs, expand=graph.finalize(), ui=ui.PreviewText(summary))


class MMH3RefineMaskRestore(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MMH3RefineMaskRestore", category=CATEGORY + "/Advanced", is_dev_only=True,
            inputs=[io.Image.Input("source_video"), io.Image.Input("refined_video"), io.Mask.Input("mask"),
                    io.Vae.Input("video_vae"), io.Latent.Input("audio_latent")],
            outputs=[io.Latent.Output("latent"), io.Image.Output("video")])

    @classmethod
    def execute(cls, source_video, refined_video, mask, video_vae, audio_latent):
        from .keyframes import composite_refinement_mask
        from .h3 import make_nested_tensor
        image = composite_refinement_mask(source_video, refined_video, mask)
        video = video_vae.encode(image)
        return io.NodeOutput({"samples": make_nested_tensor([video, audio_latent["samples"]])}, image)
