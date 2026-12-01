"""H3 conditioning nodes: reference images/video, auto and continuation conditioning, result packing."""
from __future__ import annotations

from .generation_contract import H3_CONTINUATION_FAMILIES, resolve_h3_continuation_family
import json
import torch
from .node_support import CATEGORY, MMH3, _packet, _parse_object, io
from .comfy_h3_expansion import build_h3_expansion
from .constants import H3_LATENT_ORIGINS
from .errors import MMH3ResourceError
from .h3_references import materialize_video_reference
from .process_result import pack_h3_result
from .resolution import resolve_packet, resolve_reference_set
from .reference_sizing import native_reference_image_size, reference_image_sizing_from_manifest, reference_resize_dimensions


class MMH3H3ReferenceImageResize(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MMH3H3ReferenceImageResize",
            display_name="H3 Reference Image Resize",
            category=CATEGORY + "/Advanced", is_dev_only=True,
            description="Internal aspect-preserving short-edge downscale used by Ref2VA custom sizing.",
            inputs=[
                io.Image.Input("image"),
                io.Int.Input("short_edge", min=32, max=2048, step=32),
            ],
            outputs=[io.Image.Output("image")],
        )

    @classmethod
    def execute(cls, image, short_edge: int) -> io.NodeOutput:
        height, width = int(image.shape[1]), int(image.shape[2])
        target_width, target_height = reference_resize_dimensions(width, height, int(short_edge))
        if (target_width, target_height) == (width, height):
            return io.NodeOutput(image)
        channels_first = image.movedim(-1, 1)
        resized = torch.nn.functional.interpolate(
            channels_first,
            size=(target_height, target_width),
            mode="bicubic",
            align_corners=False,
            antialias=True,
        ).movedim(1, -1)
        return io.NodeOutput(resized)


class MMH3H3VideoReference(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MMH3H3VideoReference",
            display_name="MMH3 H3 Video Reference",
            category=CATEGORY + "/Advanced", is_dev_only=True,
            description="Lazy canonical reference/video adapter for native H3 Ref2VA. Returns an IMAGE frame batch and an explicitly selected soundtrack.",
            inputs=[
                MMH3.Input("packet"),
                io.String.Input("resource_id"),
                io.String.Input("paired_audio_resource_id", default="", advanced=True),
                io.Boolean.Input("include_embedded_audio", default=False, advanced=True),
                io.Float.Input("target_fps", default=24.0, min=1.0, max=120.0, advanced=True),
            ],
            outputs=[
                io.Image.Output("frames"),
                io.Audio.Output("audio"),
                io.String.Output("info_json"),
            ],
        )

    @classmethod
    def execute(
        cls,
        packet,
        resource_id: str,
        paired_audio_resource_id: str,
        include_embedded_audio: bool,
        target_fps: float,
    ) -> io.NodeOutput:
        result = materialize_video_reference(
            _packet(packet),
            resource_id.strip(),
            paired_audio_resource_id=paired_audio_resource_id.strip(),
            include_embedded_audio=bool(include_embedded_audio),
            target_fps=float(target_fps),
        )
        return io.NodeOutput(result.frames, result.audio, result.info_json())


class MMH3H3AutoCondition(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MMH3H3AutoCondition",
            display_name="Prepare H3 Generation",
            category=CATEGORY + "/Generate",
            description="Resolve the packet task and prepare native H3 conditioning and latent inputs.",
            inputs=[
                MMH3.Input("packet"),
                io.String.Input(
                    "prompt_override",
                    display_name="Prompt override",
                    default="",
                    multiline=True,
                    tooltip="Leave blank to use the prompt stored in the MMH3 packet.",
                ),
                io.Int.Input(
                    "seed_override",
                    display_name="Seed override",
                    default=-1,
                    min=-1,
                    max=0xFFFFFFFFFFFFFFFF,
                    advanced=True,
                    tooltip="-1 uses the seed stored in the packet.",
                ),
                io.Clip.Input("clip"),
                io.Vae.Input("video_vae", display_name="Video VAE"),
                io.Vae.Input("audio_vae", display_name="Audio VAE", optional=True),
                io.Int.Input("width_override", display_name="Width", default=0, min=0, max=16384, force_input=True),
                io.Int.Input("height_override", display_name="Height", default=0, min=0, max=16384, force_input=True),
                io.Int.Input("frames_override", display_name="Frames", default=0, min=0, max=3600, force_input=True),
                io.Boolean.Input("reuse_video_reference_window", default=False, optional=True, advanced=True,
                                 tooltip="Refinement only: retain the saved Follow timeline window instead of starting a new F01 timeline."),
            ],
            outputs=[
                io.Conditioning.Output("positive"),
                io.Latent.Output("latent"),
                io.Int.Output("seed"),
                MMH3.Output("packet"),
                io.String.Output("mode"),
                io.String.Output("status"),
                io.String.Output("info_json"),
                io.Combo.Output("task_family"),
            ],
            enable_expand=True,
        )

    @classmethod
    def execute(
        cls,
        packet,
        prompt_override: str,
        seed_override: int,
        clip,
        video_vae,
        width_override: int,
        height_override: int,
        frames_override: int,
        audio_vae=None,
        reuse_video_reference_window=False,
    ) -> io.NodeOutput:
        packet = _packet(packet)
        from .scheduled_references import validate_scene_compilation
        validate_scene_compilation(packet, prompt_override or packet.manifest.get("generation", {}).get("prompt", ""))
        reference_size_mode, reference_short_edge = reference_image_sizing_from_manifest(packet.manifest)
        native_ref_image_size = native_reference_image_size(reference_size_mode)
        resolved = resolve_packet(
            packet,
            intent="condition/generate",
            mode="ref2va" if packet.manifest.get("generation", {}).get("task") == "ref2va" else "auto",
            policy="auto",
            reference_preset="all",
            ref_image_size=native_ref_image_size,
            overrides={
                "prompt": prompt_override,
                "seed": seed_override,
                "width": width_override,
                "height": height_override,
                "frames": frames_override,
            },
        )
        if not resolved.ready:
            raise MMH3ResourceError(resolved.summary())
        width = int(resolved.value("width") or 0)
        height = int(resolved.value("height") or 0)
        frames = int(resolved.value("frames") or 0)
        fps = float(resolved.value("fps") or 0.0)
        import logging
        if width < 32 or height < 32 or width % 32 or height % 32:
            logging.getLogger(__name__).warning("H3 canvas %sx%s is outside the usual 32-pixel grid; attempting it", width, height)
        if frames < 5 or (frames - 5) % 17:
            logging.getLogger(__name__).warning("H3 frame count %s is outside the 17n+5 grid; the native node may align it", frames)
        if fps != 24.0:
            logging.getLogger(__name__).warning("H3 generation uses 24 FPS; packet requested %s FPS", fps)
        from .video_reference_timeline import prepare_video_reference_timeline
        packet = prepare_video_reference_timeline(packet, frames, reuse=reuse_video_reference_window)
        expansion = build_h3_expansion(
            packet,
            resolved,
            reuse_conditioning=True,
            clip=clip,
            video_vae=video_vae,
            audio_vae=audio_vae,
            ref_image_size=native_ref_image_size,
            ref_image_short_edge=reference_short_edge if reference_size_mode == "custom" else None,
        )
        info = resolved.to_dict()
        info["reference_image_sizing"] = {
            "mode": reference_size_mode,
            "short_edge": reference_short_edge,
            "native_mode": native_ref_image_size,
        }
        task_family = "ref2va" if resolved.mode == "ref2va" else "fl2va"
        info["task_family"] = task_family
        info["conditioning_mode"] = resolved.mode
        info["native_h3_contract_fingerprint"] = expansion.contract_fingerprint
        status = resolved.summary() + f"\nNative H3 contract: {expansion.contract_fingerprint[:12]}"
        return io.NodeOutput(
            expansion.positive,
            expansion.latent,
            int(resolved.value("seed") or 0),
            packet,
            resolved.mode,
            status,
            json.dumps(info, ensure_ascii=False, indent=2),
            task_family,
            expand=expansion.graph,
        )


class MMH3H3ContinuationCondition(io.ComfyNode):
    """Prepare future conditioning independently from the family that produced the source latent."""

    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MMH3H3ContinuationCondition",
            display_name="Prepare H3 Continuation",
            category=CATEGORY + "/Continue",
            description=(
                "Prepare the unknown future of a direct H3 continuation. The protected joint-AV prefix owns "
                "continuity; choose FL2VA or Ref2VA independently for future conditioning. Auto uses Ref2VA "
                "when active packet references exist, otherwise FL2VA."
            ),
            inputs=[
                MMH3.Input("packet"),
                io.String.Input(
                    "handover_info_json",
                    display_name="Handover info",
                    multiline=True,
                    force_input=True,
                    tooltip="Connect info_json from MMH3 H3 Continuation Handover so source-lineage proof is preserved.",
                ),
                io.Combo.Input(
                    "task_family",
                    display_name="Future task family",
                    options=list(H3_CONTINUATION_FAMILIES),
                    default="auto",
                    tooltip=(
                        "FL2VA ignores packet references/keyframes for future conditioning. Ref2VA consumes active "
                        "packet references. This does not change the family that produced the source latent."
                    ),
                ),
                io.String.Input(
                    "prompt_override",
                    display_name="Prompt override",
                    default="",
                    multiline=True,
                    tooltip="Leave blank to use the prompt stored in the MMH3 packet.",
                ),
                io.Int.Input(
                    "seed_override",
                    display_name="Seed override",
                    default=-1,
                    min=-1,
                    max=0xFFFFFFFFFFFFFFFF,
                    advanced=True,
                    tooltip="-1 uses the seed stored in the packet.",
                ),
                io.Clip.Input("clip"),
                io.Vae.Input("video_vae", display_name="Video VAE"),
                io.Vae.Input("audio_vae", display_name="Audio VAE", optional=True),
                io.Int.Input("width_override", display_name="Width", default=0, min=0, max=16384, force_input=True),
                io.Int.Input("height_override", display_name="Height", default=0, min=0, max=16384, force_input=True),
                io.Int.Input("frames_override", display_name="Frames", default=0, min=0, max=3600, force_input=True),
            ],
            outputs=[
                io.Conditioning.Output("positive"),
                io.Int.Output("seed"),
                MMH3.Output("packet"),
                io.String.Output("mode"),
                io.String.Output("status"),
                io.String.Output("info_json"),
                io.Combo.Output("task_family"),
            ],
            enable_expand=True,
        )

    @classmethod
    def execute(
        cls,
        packet,
        handover_info_json: str,
        task_family: str,
        prompt_override: str,
        seed_override: int,
        clip,
        video_vae,
        width_override: int,
        height_override: int,
        frames_override: int,
        audio_vae=None,
    ) -> io.NodeOutput:
        packet = _packet(packet)
        reference_size_mode, reference_short_edge = reference_image_sizing_from_manifest(packet.manifest)
        native_ref_image_size = native_reference_image_size(reference_size_mode)
        handover_info = _parse_object(handover_info_json, "handover_info_json")
        from .scheduled_references import validate_scene_compilation
        validate_scene_compilation(packet, prompt_override or packet.manifest.get("generation", {}).get("prompt", ""))
        if handover_info.get("contract") != "minimax_h3_joint_av_continuation_v1":
            raise MMH3ResourceError(
                "Prepare H3 Continuation requires info_json from MMH3 H3 Continuation Handover"
            )

        reference_set = resolve_reference_set(packet, preset="all")
        family, conditioning_mode = resolve_h3_continuation_family(
            task_family,
            has_references=bool(reference_set.resources),
        )
        resolved = resolve_packet(
            packet,
            intent="condition/generate",
            mode=conditioning_mode,
            policy="auto",
            reference_preset="all",
            ref_image_size=native_ref_image_size,
            overrides={
                "prompt": prompt_override,
                "seed": seed_override,
                "width": width_override,
                "height": height_override,
                "frames": frames_override,
            },
        )
        if not resolved.ready:
            raise MMH3ResourceError(resolved.summary())
        width = int(resolved.value("width") or 0)
        height = int(resolved.value("height") or 0)
        frames = int(resolved.value("frames") or 0)
        fps = float(resolved.value("fps") or 0.0)
        import logging
        if width < 32 or height < 32 or width % 32 or height % 32:
            logging.getLogger(__name__).warning("H3 canvas %sx%s is outside the usual 32-pixel grid; attempting it", width, height)
        if frames < 5 or (frames - 5) % 17:
            logging.getLogger(__name__).warning("H3 frame count %s is outside the 17n+5 grid; the native node may align it", frames)
        if fps != 24.0:
            logging.getLogger(__name__).warning("H3 continuation uses 24 FPS; packet requested %s FPS", fps)

        from .video_reference_timeline import prepare_video_reference_timeline
        packet = prepare_video_reference_timeline(packet, frames, handover_info)
        expansion = build_h3_expansion(
            packet,
            resolved,
            reuse_conditioning=True,
            clip=clip,
            video_vae=video_vae,
            audio_vae=audio_vae,
            ref_image_size=native_ref_image_size,
            ref_image_short_edge=reference_short_edge if reference_size_mode == "custom" else None,
        )
        conditioning_info = resolved.to_dict()
        conditioning_info["reference_image_sizing"] = {
            "mode": reference_size_mode,
            "short_edge": reference_short_edge,
            "native_mode": native_ref_image_size,
        }
        conditioning_info["task_family"] = family
        conditioning_info["native_conditioning_mode"] = conditioning_mode
        conditioning_info["native_h3_contract_fingerprint"] = expansion.contract_fingerprint

        # Keep the resolver fields at the process-info root so Pack H3 Result can
        # preserve prompt/seed and selected input-resource provenance exactly as it
        # does for ordinary Auto Condition. Handover metadata wins on overlapping
        # contract fields and remains directly readable by Latent Stitch.
        process_info = dict(conditioning_info)
        process_info.update(handover_info)
        process_info["task_family"] = family
        process_info["conditioning_mode"] = conditioning_mode
        process_info["conditioning"] = conditioning_info
        status = (
            f"{handover_info.get('summary') or 'READY · F02 continuation'}\n"
            f"Future conditioning: {family} ({conditioning_mode}) · refs={len(reference_set.resources)} · "
            f"native={expansion.contract_fingerprint[:12]}"
        )
        return io.NodeOutput(
            expansion.positive,
            int(resolved.value("seed") or 0),
            packet,
            conditioning_mode,
            status,
            json.dumps(process_info, ensure_ascii=False, indent=2),
            family,
            expand=expansion.graph,
        )


class MMH3PackH3Result(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MMH3PackH3Result",
            display_name="MMH3 Pack H3 Result",
            category=CATEGORY + "/Advanced",
            description="Atomically pack standard H3 process outputs into a new packet and record one process-level provenance entry.",
            inputs=[
                MMH3.Input("packet"),
                io.Latent.Input("latent", optional=True),
                io.Video.Input("video", optional=True),
                io.Audio.Input("audio", optional=True),
                io.Image.Input("first_frame", optional=True),
                io.Image.Input("last_frame", optional=True),
                io.String.Input("operation", default="generate"),
                io.String.Input("mode", default="", advanced=True),
                io.String.Input("status", default="", multiline=True, advanced=True),
                io.String.Input("process_info_json", default="", multiline=True, advanced=True),
                io.String.Input(
                    "generation_settings_json",
                    default="",
                    multiline=True,
                    optional=True,
                    advanced=True,
                ),
                io.String.Input(
                    "sampling_profile_json",
                    default="",
                    multiline=True,
                    optional=True,
                    advanced=True,
                ),
                io.String.Input(
                    "optimization_profile_json",
                    default="",
                    multiline=True,
                    optional=True,
                    advanced=True,
                ),
                io.Sigmas.Input("executed_sigmas", optional=True),
                io.String.Input("runtime_settings_json", default="", optional=True, advanced=True, force_input=True),
                io.String.Input("applied_loras_json", default="", multiline=True, optional=True, advanced=True),
                io.String.Input("control_process_info_json", default="", multiline=True, optional=True, advanced=True),
                io.Combo.Input(
                    "latent_origin",
                    options=list(H3_LATENT_ORIGINS),
                    default="sampler_output",
                    advanced=True,
                ),
            ],
            outputs=[
                MMH3.Output("packet"),
                io.String.Output("summary"),
                io.String.Output("result_info_json"),
            ],
        )

    @classmethod
    def execute(
        cls,
        packet,
        operation: str,
        mode: str,
        status: str,
        process_info_json: str,
        latent_origin: str,
        latent=None,
        video=None,
        audio=None,
        first_frame=None,
        last_frame=None,
        generation_settings_json: str = "",
        sampling_profile_json: str = "",
        optimization_profile_json: str = "",
        applied_loras_json: str = "",
        control_process_info_json: str = "",
        executed_sigmas=None,
        runtime_settings_json="",
    ) -> io.NodeOutput:
        applied_loras = None
        if applied_loras_json.strip():
            try:
                applied_loras = json.loads(applied_loras_json)
            except json.JSONDecodeError as exc:
                raise MMH3ResourceError(f"applied_loras_json is not valid JSON: {exc}") from exc
            if applied_loras is not None and not isinstance(applied_loras, list):
                raise MMH3ResourceError("applied_loras_json must be an ordered JSON array or null")
        control_process_info = None
        if control_process_info_json.strip():
            control_process_info = _parse_object(
                control_process_info_json, "control_process_info_json"
            )
        process_info = _parse_object(process_info_json, "process_info_json")
        if generation_settings_json.strip():
            if "generation_settings" in process_info:
                raise MMH3ResourceError(
                    "process_info.generation_settings is reserved; pass generation_settings_json separately"
                )
            process_info["generation_settings"] = _parse_object(
                generation_settings_json, "generation_settings_json"
            )
        if sampling_profile_json.strip():
            if "sampling" in process_info:
                raise MMH3ResourceError(
                    "process_info.sampling is reserved; pass sampling_profile_json separately"
                )
            process_info["sampling"] = _parse_object(
                sampling_profile_json, "sampling_profile_json"
            )
        if optimization_profile_json.strip():
            if "optimization" in process_info:
                raise MMH3ResourceError(
                    "process_info.optimization is reserved; pass optimization_profile_json separately"
                )
            process_info["optimization"] = _parse_object(
                optimization_profile_json, "optimization_profile_json"
            )
        from .engine_features import runtime_identity
        process_info['runtime'] = runtime_identity()
        if runtime_settings_json:
            process_info['runtime_settings'] = _parse_object(runtime_settings_json, 'runtime_settings_json')
            from .engine_features import asset_identities
            process_info['runtime_assets'] = asset_identities(process_info['runtime_settings'])
        if executed_sigmas is not None:
            process_info.setdefault('sampling', {}).update(executed_sigmas=executed_sigmas.detach().cpu().tolist(), sigma_dtype=str(executed_sigmas.dtype))
        result = pack_h3_result(
            _packet(packet),
            latent=latent,
            video=video,
            audio=audio,
            first_frame=first_frame,
            last_frame=last_frame,
            operation=operation,
            mode=mode,
            status=status,
            process_info=process_info,
            latent_origin=latent_origin,
            applied_loras=applied_loras,
            control_process_info=control_process_info,
        )
        info_json = json.dumps(result.to_dict(), ensure_ascii=False, indent=2)
        return io.NodeOutput(result.packet, result.summary(), info_json)
