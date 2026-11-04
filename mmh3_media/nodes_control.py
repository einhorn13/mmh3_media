from __future__ import annotations

from fractions import Fraction

from .control_contract import get_control_configuration
from .control_provider import (
    build_control_apply_plan,
    build_control_pass_through_info,
    h3_fun_control_video_required,
    materialize_control_video,
)
from .h3_fun_model_patch import (
    CURRENT_BACKEND,
    apply_current_h3_fun_patch,
    available_h3_fun_checkpoints,
    load_current_h3_fun_patch,
    current_patch_preflight_info,
)
from .node_support import (
    CATEGORY,
    MMH3,
    MMH3ResourceError,
    InputImpl,
    Types,
    _packet,
    folder_paths,
    io,
    json,
    ui,
)

from .h3_resource_semantics import find_control_resource
from .inpaint_prepare import (
    MASK_MODE_AUTO,
    MASK_MODE_EXISTING,
    MASK_MODE_MANUAL,
    TARGET_FPS,
    build_inpaint_packet,
    prepare_inpaint_inputs,
)


INPAINT_MASK_MODE_OPTIONS = ("Auto Object — SAM 3.1", "Manual Mask", "Existing MMH3 Mask")


class MMH3InpaintPrepare(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MMH3InpaintPrepare",
            display_name="MMH3 Prepare Masked Inpaint",
            category=CATEGORY + "/Control",
            description=(
                "User-facing F16/F10 inpaint preparation. Conforms source video and the selected mask to "
                "MiniMax H3's 24fps / 32px / 17n+5 contract, creates canonical inpaint_source and mask "
                "resources, and hides resource-ID plumbing from the workflow."
            ),
            inputs=[
                io.Image.Input("source_frames", tooltip="Frames from Get Video Components."),
                io.Float.Input("source_fps", default=24.0, min=0.001, max=1000.0, force_input=True),
                io.String.Input(
                    "prompt",
                    default="",
                    multiline=True,
                    dynamic_prompts=True,
                    placeholder="Describe the desired edited result...",
                    tooltip="The generation instruction. MMH3 does not rewrite or classify this prompt.",
                ),
                io.Int.Input(
                    "seed",
                    default=0,
                    min=0,
                    max=0xFFFFFFFFFFFFFFFF,
                    control_after_generate=True,
                ),
                io.Combo.Input("mask_mode", options=list(INPAINT_MASK_MODE_OPTIONS), default="Auto Object — SAM 3.1"),
                io.String.Input(
                    "existing_mask_resource_id",
                    default="",
                    optional=True,
                    advanced=True,
                    tooltip="Existing MMH3 Mask only. Blank auto-selects the packet's canonical/primary/first mask.",
                ),
                io.Mask.Input("auto_mask", optional=True, lazy=True, tooltip="SAM 3.1 temporal mask."),
                io.Mask.Input("manual_mask", optional=True, lazy=True),
                MMH3.Input("existing_packet", optional=True, lazy=True),
            ],
            outputs=[
                MMH3.Output("packet"),
                io.Image.Output("source_video"),
                io.Mask.Output("mask"),
                io.String.Output("source_resource_id"),
                io.String.Output("mask_resource_id"),
                io.Int.Output("width"),
                io.Int.Output("height"),
                io.Int.Output("frames"),
                io.String.Output("generation_settings_json"),
                io.String.Output("summary"),
            ],
        )

    @classmethod
    def check_lazy_status(
        cls,
        source_frames=None,
        source_fps: float = 24.0,
        prompt: str = "",
        seed: int = 0,
        mask_mode: str = MASK_MODE_AUTO,
        existing_mask_resource_id: str = "",
        auto_mask=None,
        manual_mask=None,
        existing_packet=None,
    ) -> list[str]:
        if mask_mode == MASK_MODE_AUTO and auto_mask is None:
            return ["auto_mask"]
        if mask_mode == MASK_MODE_MANUAL and manual_mask is None:
            return ["manual_mask"]
        if mask_mode == MASK_MODE_EXISTING and existing_packet is None:
            return ["existing_packet"]
        return []

    @staticmethod
    def _existing_mask(packet, resource_id: str):
        packet = _packet(packet)
        selected = None
        resource_id = str(resource_id or "").strip()
        if resource_id:
            selected = packet.get_resource(resource_id)
            if selected is None:
                raise MMH3ResourceError(f"Existing MMH3 mask resource {resource_id!r} does not exist")
            if selected.get("kind") != "mask":
                raise MMH3ResourceError(f"Existing MMH3 resource {resource_id!r} is not a mask")
        else:
            selected = find_control_resource(packet, "mask")
            if selected is None:
                selected = packet.get_primary("mask")
            if selected is None:
                refs = packet.filter_resource_refs(kind="mask")
                selected = refs[0].descriptor if refs else None
            if selected is None:
                raise MMH3ResourceError(
                    "Existing MMH3 Mask mode requires a packet containing a mask resource"
                )
        return packet.ref(str(selected["id"])).materialize()

    @classmethod
    def execute(
        cls,
        source_frames,
        source_fps: float,
        prompt: str,
        seed: int,
        mask_mode: str,
        existing_mask_resource_id: str = "",
        auto_mask=None,
        manual_mask=None,
        existing_packet=None,
    ) -> io.NodeOutput:
        prompt = str(prompt or "").strip()
        if not prompt:
            raise MMH3ResourceError("Masked inpaint requires a generation prompt")
        if mask_mode == MASK_MODE_AUTO:
            if auto_mask is None:
                raise MMH3ResourceError("Auto Object — SAM 3.1 requires the connected SAM 3.1 mask")
            selected_mask = auto_mask
        elif mask_mode == MASK_MODE_MANUAL:
            if manual_mask is None:
                raise MMH3ResourceError("Manual Mask mode requires manual_mask")
            selected_mask = manual_mask
        elif mask_mode == MASK_MODE_EXISTING:
            if existing_packet is None:
                raise MMH3ResourceError("Existing MMH3 Mask mode requires existing_packet")
            selected_mask = cls._existing_mask(existing_packet, existing_mask_resource_id)
        else:
            raise MMH3ResourceError(f"Unsupported inpaint mask mode {mask_mode!r}")

        prepared = prepare_inpaint_inputs(
            source_frames,
            source_fps,
            selected_mask,
            mask_mode=mask_mode,
        )

        source_video = InputImpl.VideoFromComponents(
            Types.VideoComponents(
                images=prepared.source_video,
                audio=None,
                frame_rate=Fraction(int(TARGET_FPS), 1),
            )
        )
        # This workflow-level node owns the routine F16 plumbing so the user only
        # selects a mask source and writes the generation prompt.
        packet, source_id, mask_id, settings = build_inpaint_packet(
            source_video,
            prepared,
            prompt=prompt,
            seed=int(seed),
        )
        summary = prepared.summary()
        return io.NodeOutput(
            packet,
            prepared.source_video,
            prepared.mask,
            source_id,
            mask_id,
            prepared.width,
            prepared.height,
            prepared.frames,
            json.dumps(settings, ensure_ascii=False, indent=2),
            summary,
            ui=ui.PreviewText(summary),
        )


class MMH3ControlVideo(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MMH3ControlVideo",
            display_name="MMH3 Control Video",
            category=CATEGORY + "/Advanced", is_dev_only=True,
            description=(
                "Lazy packet VIDEO to upstream IMAGE-timeline bridge by canonical H3 control usage. "
                "FPS conversion is explicit; spatial resize and control timeline alignment are deferred."
            ),
            inputs=[
                MMH3.Input("packet"),
                io.Combo.Input("usage", options=["control_video", "inpaint_source"], default="control_video"),
                io.String.Input("resource_id", default="", optional=True),
                io.Float.Input("target_fps", default=24.0, min=1.0, max=120.0, advanced=True),
            ],
            outputs=[
                io.Image.Output("frames"),
                io.String.Output("resource_id"),
                io.String.Output("info_json"),
                io.Int.Output("frame_count"),
                io.Int.Output("width"),
                io.Int.Output("height"),
            ],
        )

    @classmethod
    def execute(cls, packet, usage: str, resource_id: str, target_fps: float) -> io.NodeOutput:
        result = materialize_control_video(
            _packet(packet),
            usage=usage,
            resource_id=resource_id,
            target_fps=target_fps,
        )
        return io.NodeOutput(
            result.frames,
            result.resource_id,
            result.info_json(),
            int(result.frames.shape[0]),
            int(result.frames.shape[2]),
            int(result.frames.shape[1]),
        )


class MMH3H3FunControl(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        checkpoints = available_h3_fun_checkpoints(folder_paths) or ["minimax_h3_fun_controlnet_union_pruned_int8_convrot.safetensors"]
        return io.Schema(
            node_id="MMH3H3FunControl",
            display_name="MMH3 H3 Fun Control",
            category=CATEGORY + "/Advanced", is_dev_only=True,
            description=(
                "High-level F16 owner for the current upstream MiniMax H3 Fun MODEL_PATCH contract (PR #15975). "
                "Loads the control patch, verifies live checkpoint/base compatibility, aligns strict control inputs, "
                "patches MODEL, and emits canonical MMH3 control provenance. Checkpoints are resolved from "
                "models/model_patches first, then models/controlnet."
            ),
            inputs=[
                MMH3.Input("packet"),
                io.Model.Input("model"),
                io.Vae.Input("vae"),
                io.Combo.Input("control_checkpoint", options=checkpoints),
                io.Int.Input("width", default=1344, min=32, max=16384, step=32),
                io.Int.Input("height", default=768, min=32, max=16384, step=32),
                io.Int.Input("target_frames", default=124, min=5, max=3600, step=17),
                io.Image.Input(
                    "control_video", optional=True, lazy=True,
                    tooltip=(
                        "Lazy structural control input. For inpaint this is an optional supplemental Pose stream; "
                        "it is requested only when control_video_resource_id is configured."
                    ),
                ),
                io.Mask.Input("mask", optional=True),
                io.Image.Input("source_video", optional=True),
            ],
            outputs=[
                io.Model.Output("model"),
                MMH3.Output("packet"),
                io.String.Output("summary"),
                io.String.Output("process_info_json"),
            ],
        )

    @classmethod
    def check_lazy_status(
        cls, packet, model=None, vae=None, control_checkpoint: str = "", width: int = 1344,
        height: int = 768, target_frames: int = 124, control_video=None, mask=None, source_video=None,
    ) -> list[str]:
        """Request the expensive control-video branch only when the configured contract needs it."""
        config = get_control_configuration(_packet(packet))
        if config is None or config.strength == 0.0:
            return []
        if h3_fun_control_video_required(config) and control_video is None:
            return ["control_video"]
        return []

    @classmethod
    def execute(
        cls, packet, model, vae, control_checkpoint: str, width: int, height: int, target_frames: int,
        control_video=None, mask=None, source_video=None,
    ) -> io.NodeOutput:
        packet = _packet(packet)
        config = get_control_configuration(packet)
        if config is None:
            raise MMH3ResourceError("Packet has no F16 control configuration; run MMH3 Control Configure first")
        if config.effective_algorithm not in ("fun_controlnet_union_bf16", "fun_controlnet_union_int8_convrot"):
            raise MMH3ResourceError(
                f"MMH3 H3 Fun Control requires a Fun Control algorithm, got {config.effective_algorithm!r}"
            )
        if int(width) % 32 or int(height) % 32:
            raise MMH3ResourceError("H3 Fun control width and height must be exact multiples of 32")
        if int(target_frames) < 5 or (int(target_frames) - 5) % 17:
            raise MMH3ResourceError("H3 Fun control target_frames must follow the 17n+5 grid")

        if config.strength == 0.0:
            info = build_control_pass_through_info(config)
            info["backend"] = CURRENT_BACKEND
            return io.NodeOutput(
                model, packet,
                f"F16 control pass-through · algorithm={config.effective_algorithm} strength=0",
                json.dumps(info, ensure_ascii=False, indent=2),
            )

        # Reuse the packet's temporal policy and strict geometry checks before the runtime patch owns any model state.
        from .control_provider import H3ControlApplyPlan, control_provider_for_algorithm, prepare_control_inputs
        adapter = control_provider_for_algorithm(config.effective_algorithm)
        provisional = H3ControlApplyPlan(
            adapter=adapter, config=config, capability_fingerprint="",
            target_width=int(width), target_height=int(height), target_frames=int(target_frames),
            pass_through=False, capability={},
        )
        control_video, mask, source_video = prepare_control_inputs(
            provisional, control_video=control_video, mask=mask, source_video=source_video
        )

        loaded = load_current_h3_fun_patch(folder_paths, control_checkpoint, model)
        expected_quant = "bf16" if config.effective_algorithm.endswith("_bf16") else "int8_convrot"
        if loaded.quantization != expected_quant:
            raise MMH3ResourceError(
                f"Selected algorithm requires {expected_quant}, but checkpoint runtime detected {loaded.quantization}"
            )
        if config.control_kind == "inpaint" and loaded.control_in_dim != 49:
            raise MMH3ResourceError(
                f"H3 Fun inpaint requires control_in_dim=49; checkpoint exposes {loaded.control_in_dim}"
            )

        patched = apply_current_h3_fun_patch(
            model, loaded, vae,
            control_video=control_video, mask=mask, source_video=source_video,
            strength=config.strength, start_percent=config.start_percent, end_percent=config.end_percent,
        )

        preflight = current_patch_preflight_info(
            config, loaded, width=int(width), height=int(height), frames=int(target_frames)
        )
        plan = build_control_apply_plan(config, preflight)
        info = plan.to_dict()
        info["backend"] = CURRENT_BACKEND
        info["checkpoint"] = loaded.filename
        info["checkpoint_source_folder"] = loaded.source_folder
        summary = (
            f"F16 H3 Fun MODEL_PATCH applied · kind={config.control_kind} strength={config.strength:g} "
            f"checkpoint={loaded.filename} capability={plan.capability_fingerprint[:12]}"
        )
        return io.NodeOutput(patched, packet, summary, json.dumps(info, ensure_ascii=False, indent=2))
