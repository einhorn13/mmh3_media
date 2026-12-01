"""Compact user-facing nodes built on the established H3 operations."""
from __future__ import annotations

import json
import logging

from .node_support import CATEGORY, MMH3, _packet, io, ui, folder_paths
from .errors import MMH3ResourceError
from .keyframes import prepare_keyframe
from .reference_cards import apply_reference_cards
from .engine_selection import parse_engine_config, select_asset, select_checkpoint

LOGGER = logging.getLogger(__name__)


class MMH3KeyframePrepare(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MMH3KeyframePrepare", display_name="H3 Prepare Keyframe", category=CATEGORY + "/Generate",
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
        return io.Schema(node_id="MMH3ReferenceCards", display_name="H3 Reference Cards", category=CATEGORY + "/References",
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


_ENGINE_OVERRIDES = "Auto selects an installed H3 model. A connected H3 Engine overrides this field."


class MMH3H3Refine(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MMH3H3Refine", display_name="H3 Refine", category=CATEGORY + "/Refine",
            description="One F07 interface: full frame, tiles or masked tile composite. Preserves source audio and reuses source LoRAs/sampling. Masked mode composites selected pixels onto the upscaled baseline, not trained inpainting.",
            inputs=[MMH3.Input("packet"), io.Combo.Input("method", options=["full_frame", "tiles", "masked_tiles"], default="full_frame"),
                    io.Float.Input("scale", default=1.5, min=1.0, max=4.0, step=0.05),
                    io.Combo.Input("checkpoint", options=["Auto"] + folder_paths.get_filename_list("diffusion_models"), default="Auto", advanced=True, tooltip=_ENGINE_OVERRIDES),
                    io.Combo.Input("clip_name", options=["Auto"] + folder_paths.get_filename_list("text_encoders"), default="Auto", advanced=True, tooltip=_ENGINE_OVERRIDES),
                    io.Combo.Input("video_vae_name", options=["Auto"] + folder_paths.get_filename_list("vae"), default="Auto", advanced=True, tooltip=_ENGINE_OVERRIDES),
                    io.Combo.Input("audio_vae_name", options=["Auto"] + folder_paths.get_filename_list("vae"), default="Auto", advanced=True, tooltip=_ENGINE_OVERRIDES),
                    io.Float.Input("denoise", default=0.25, min=0.01, max=1.0, step=0.01),
                    io.Int.Input("steps", default=0, min=0, max=100, tooltip="0 inherits source steps."),
                    io.Combo.Input("audio_policy", options=["source_pcm", "decoded_latent"], default="source_pcm", advanced=True),
                    io.Int.Input("tile_width", default=640, min=32, max=4096, step=32, advanced=True),
                    io.Int.Input("tile_height", default=384, min=32, max=4096, step=32, advanced=True),
                    io.Int.Input("overlap", default=64, min=0, max=4096, step=32, advanced=True), io.Mask.Input("mask", optional=True),
                    io.Boolean.Input("preserve_audio", display_name="Keep source audio", default=True, optional=True,
                                     tooltip="Restore the source soundtrack. With no source soundtrack, output silence. Off uses decoded latent audio."),
                    io.Combo.Input("audio_fit", options=["cut", "stretch"], default="cut", optional=True),
                    io.String.Input("audio_source", default="auto", optional=True, advanced=True,
                                    tooltip="auto, audio:0, video:0, or a resource ID."),
                    io.String.Input("engine", optional=True, force_input=True,
                                    tooltip="Connect H3 Engine to choose models automatically, as in Generate."),
                    io.Boolean.Input("tone_match", default=False, optional=True, advanced=True,
                                     tooltip="Match small RGB offsets on tile overlaps; disabled by default. Tiles only."),
                    io.String.Input("processing_plan", optional=True, force_input=True,
                                    tooltip="Connect H3 Processing Plan.plan_json. Its method, scale, tile and tone settings override these widgets; source and Engine context must still match.")],
            outputs=[MMH3.Output("packet"), io.Video.Output("video")], enable_expand=True)

    @classmethod
    def execute(cls, packet, method, scale, checkpoint, clip_name, video_vae_name, audio_vae_name, denoise, steps,
                audio_policy="source_pcm", tile_width=640, tile_height=384, overlap=64, mask=None,
                preserve_audio=None, audio_fit="cut", audio_source="auto", engine=None,
                tone_match=False, processing_plan=None):
        from comfy_execution.graph_utils import GraphBuilder
        from .refine_workflow import expand_refinement
        graph = GraphBuilder()
        packet = _packet(packet)
        # A connected Engine wins; otherwise these widgets act as its model fields.
        config = parse_engine_config(engine) if engine else dict(checkpoint=checkpoint, clip_name=clip_name,
                                                            video_vae_name=video_vae_name, audio_vae_name=audio_vae_name)
        plan_report = None
        if processing_plan:
            from .processing_plan import read_processing_plan
            plan_report = read_processing_plan(packet, processing_plan, config.get('context_windows'))
            planned = plan_report['settings']
            method, scale = planned['method'], planned['scale']
            tile_width, tile_height, overlap = planned['tile_width'], planned['tile_height'], planned['overlap']
            tone_match = planned['tone_match']
        family = "ref2va" if packet.manifest.get("generation", {}).get("task") == "ref2va" else "fl2va"
        checkpoint = select_checkpoint(config.get("checkpoint", "Auto"), family, folder_paths.get_filename_list("diffusion_models"))
        clip_name = select_asset("text_encoders", config.get("clip_name", "Auto"), ("qwen", "minimax", "h3"))
        video_vae_name = select_asset("vae", config.get("video_vae_name", "Auto"), ("minimax", "h3", "video"), ("audio",))
        if 'sol' in video_vae_name.lower():
            raise MMH3ResourceError('Select Sol in H3 Engine Decoder VAE; refinement still needs an encoder')
        audio_vae_name = select_asset("vae", config.get("audio_vae_name", "Auto"), ("minimax", "h3", "audio"))
        if preserve_audio is not None:
            audio_policy = "source_pcm" if preserve_audio else "decoded_latent"
            if preserve_audio:
                from .audio_preservation import prepare_audio_packet
                from .h3 import validate_h3_av_latent
                resource = packet.get_primary("latent")
                if resource is None:
                    raise MMH3ResourceError("Refinement requires a primary H3 AV latent")
                frames = validate_h3_av_latent(packet.ref(resource["id"]).materialize()).frames
                packet, _ = prepare_audio_packet(packet, frames, fit=audio_fit, source=audio_source)
            else:
                packet = packet.set_extension_value("minimax_h3", "audio_preservation", {"enabled": False})
        options = dict(method=method, scale=scale, checkpoint=checkpoint, clip_name=clip_name,
                       video_vae_name=video_vae_name, audio_vae_name=audio_vae_name, denoise=denoise,
                       steps=steps, audio_policy=audio_policy, tile_width=tile_width, tile_height=tile_height, overlap=overlap,
                       tone_match=tone_match)
        outputs = expand_refinement(graph, packet, options, mask, engine_config=config)
        ownership = {
            "model_source": "engine" if engine else "local",
            "geometry_source": "processing_plan" if plan_report else "local",
            "models": {name: options[name] for name in ("checkpoint", "clip_name", "video_vae_name", "audio_vae_name")},
            "geometry": {name: options[name] for name in ("method", "scale", "tile_width", "tile_height", "overlap", "tone_match")},
        }
        preview = {"mmh3_refine_settings": [ownership]}
        if plan_report:
            from .processing_plan import processing_plan_summary
            preview["text"] = [processing_plan_summary(plan_report)]
        return io.NodeOutput(*outputs, expand=graph.finalize(), ui=preview)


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
