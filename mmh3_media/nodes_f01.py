"""Compact generate, continue, edit and save interfaces; expansions use the ordinary H3 nodes."""
from __future__ import annotations

import json
import logging
from pathlib import Path, PurePosixPath

from .errors import MMH3ResourceError
from .node_support import CATEGORY, MMH3, _packet, folder_paths, io
from .engine_selection import (engine_config, model_family_note, parse_engine_config, resolve_engine_assets, select_asset,
                               select_control_checkpoint, warn_model_family)
from .validation_policy import ValidationPolicyFingerprint
from .h3_fun_model_patch import available_h3_fun_checkpoints

LOGGER = logging.getLogger(__name__)


def _selected_profile(profile, family, checkpoint, lora_files, lora_config=""):
    from .fasth3_omniref import FASTH3_OMNIREF_LABEL, is_omniref_checkpoint
    from .fasth3_v2 import FASTH3_V2_LABEL, is_fasth3_v2_checkpoint
    from .sampling_presets import AUTO_TURBO_ORDER, auto_preset_label, is_turboh3_checkpoint, TURBOH3_LABEL
    selected = dict(profile) if isinstance(profile, dict) else {"profile": str(profile)}
    if selected.get("profile") == "Auto":
        if is_omniref_checkpoint(checkpoint):
            selected = {"profile": FASTH3_OMNIREF_LABEL}
        elif is_fasth3_v2_checkpoint(checkpoint):
            selected = {"profile": FASTH3_V2_LABEL}
        elif is_turboh3_checkpoint(checkpoint):
            selected = {"profile": TURBOH3_LABEL}
        else:
            from .turbo_loras import turbo_lora_mode
            auto_adapter = turbo_lora_mode(lora_config) in {"auto", "extension"}
            selected = {"profile": auto_preset_label(family, lora_files, turbo_allowed=auto_adapter)}
            preferred = AUTO_TURBO_ORDER.get(family, ())[:1]
            if auto_adapter and preferred and selected["profile"] != preferred[0]:
                LOGGER.info("H3 Engine: Auto skips %s for %s because its LoRA is missing or ambiguous", preferred[0], family.upper())
        LOGGER.info("H3 Engine: Auto sampling selected %s", selected["profile"])
    return selected


def _preset_speed(profile):
    """Optimizations Off follows the preset's own optimizations, skipping backends this ComfyUI lacks."""
    from importlib.util import find_spec
    from .sampling_presets import EXPRESS_PROFILES, preset_optimizations
    label = profile.get("profile") if isinstance(profile, dict) else profile
    speed = preset_optimizations(label)
    if speed is None:
        return None
    import nodes as comfy_nodes
    available = getattr(comfy_nodes, "NODE_CLASS_MAPPINGS", {})
    if speed["attention"]["attention"] == "Sol (ComfyUI)" and "BlockSparseAttention" not in available:
        if label in EXPRESS_PROFILES:
            raise MMH3ResourceError("H3 Express Fast requires BlockSparseAttention. Update ComfyUI and comfy_kitchen.")
        LOGGER.warning("H3 Engine: %s skips Sol attention; this ComfyUI has no BlockSparseAttention", label)
        speed["attention"] = "Default"
    if speed["sage_attention"] != "disabled" and not (
            {"PathchSageAttentionKJ", "PatchSageAttentionKJ"} & set(available) and find_spec("sageattention")):
        LOGGER.warning("H3 Engine: %s skips SageAttention; install ComfyUI-KJNodes and sageattention to use it", label)
        speed["sage_attention"] = "disabled"
    LOGGER.info("H3 Engine: optimizations follow the %s preset", label)
    return {"speed": "Custom", **speed}


def _dynamic_inputs(name, value):
    """Encode a V3 DynamicCombo as graph inputs, including nested widgets."""
    value = dict(value) if isinstance(value, dict) else {name: value}
    result = {name: value.pop(name)}
    def add(prefix, items):
        for key, item in items.items():
            full = f"{prefix}.{key}"
            if isinstance(item, dict) and key in item:
                result[full] = item[key]
                add(full, {k: v for k, v in item.items() if k != key})
            else:
                result[full] = item
    add(name, value)
    return result


def _build_engine(graph, config, task, *, source_packet=None):
    """Load models and apply sampling/optimizations for one task.

    Every input is a string or number, so ComfyUI reuses this branch across prompt,
    seed and media changes. ``source_packet`` inherits recorded LoRAs and is passed
    only when the source records some, because a packet literal is never cached.
    """
    from types import SimpleNamespace
    from . import anyflow2
    from .fasth3_omniref import is_omniref_checkpoint
    from .fasth3_v2 import is_fasth3_v2_checkpoint
    from .engine_features import context_settings, decoder_graph
    from .sampling_presets import EXPRESS_PROFILES, TURBOH3_PROFILE, UI_PROFILE_NAMES, is_turboh3_checkpoint
    family = "ref2va" if task == "ref2va" else "fl2va"
    requested = config.get("profile", "Auto")
    label = requested.get("profile") if isinstance(requested, dict) else requested
    anyflow2.require_generation(config, "Generate", task)
    if anyflow2.selected(config):
        anyflow2.require_backend()
    profile_id = UI_PROFILE_NAMES.get(label, label)
    # One report for every missing Auto file; an explicit choice comes from config["checkpoint"].
    assets = resolve_engine_assets(config, family, sampling_profile=profile_id)
    checkpoint = assets["checkpoint"]
    if anyflow2.selected(config):
        anyflow2.check_base(checkpoint, family)
    warn_model_family(task, checkpoint)
    profile = _selected_profile(requested, family, checkpoint, folder_paths.get_filename_list("loras"), config.get("loras", ""))
    note = model_family_note(task, checkpoint)
    if label != "Auto" and (profile_id == TURBOH3_PROFILE) != is_turboh3_checkpoint(checkpoint):
        warning = ("TurboH3 I2VA requires the complete TurboH3 checkpoint. Set Checkpoint to Auto to find it."
                   if profile_id == TURBOH3_PROFILE else
                   "TurboH3 I2VA expects its four-step schedule. Set sampling to Auto to use it.")
        LOGGER.warning("H3 Engine: %s", warning)
        note = " ".join(filter(None, (note, warning)))
    fast = is_fasth3_v2_checkpoint(checkpoint)
    if is_omniref_checkpoint(checkpoint):
        model = graph.node("MMH3FastH3OmniRefModel", checkpoint=checkpoint)
    elif fast:
        model = graph.node("MMH3FastH3V2Model", checkpoint=checkpoint)
    else:
        model = graph.node("UNETLoader", unet_name=checkpoint, weight_dtype="default")
    clip = graph.node("CLIPLoader", clip_name=assets['clip_name'], type="minimax", device="default")
    video_vae = graph.node("VAELoader", vae_name=assets['video_vae_name'])
    sampler_id = "SamplerCustomAdvanced"
    sampler_settings = {}
    if label in EXPRESS_PROFILES:
        import nodes as comfy_nodes
        from .express_fast import SPEED_SETTINGS, lynnreal_decoder, speed_sampler_id
        registry = comfy_nodes.NODE_CLASS_MAPPINGS
        sampler_id = speed_sampler_id(registry)
        sampler_settings = dict(SPEED_SETTINGS)
        if "H3AdaLNLoRAFix" not in registry:
            raise MMH3ResourceError("H3 Express Fast requires H3AdaLNLoRAFix from ComfyUI-PlagueKind-Nodes.")
        if config.get("decoder_vae_name", "Same as encoder") == "Same as encoder":
            config = dict(config, decoder_vae_name=lynnreal_decoder(folder_paths.get_filename_list("vae")))
        config = dict(config, sampler_node=sampler_id, sampler_settings=sampler_settings, adaln_mode="port")
    decoder = decoder_graph(graph, video_vae.out(0), dict(config, video_vae_name=assets['video_vae_name']))
    audio_vae = graph.node("VAELoader", vae_name=assets['audio_vae_name'])
    sampling_inputs = dict(model=model.out(0), task_family=family, turbo_loras_json=config.get("loras", ""),
                           **_dynamic_inputs("profile", profile))
    if source_packet is not None:
        sampling_inputs.update(source_packet=source_packet, source_clip=clip.out(0))
    sampling = graph.node("MMH3H3SamplingPreset", **sampling_inputs)
    speed = config.get("speed", "Off")
    speed = speed if isinstance(speed, dict) else {"speed": speed}
    if speed.get("speed") == "Off":
        speed = _preset_speed(profile) or speed
    attention = speed.get("attention", "Default") if speed.get("speed") == "Custom" else "Default"
    sampling_model = sampling.out(6)
    if label in EXPRESS_PROFILES:
        sampling_model = graph.node("H3AdaLNLoRAFix", model=sampling_model, mode="port").out(0)
    optimization_inputs = dict(model=sampling_model, fp16_accumulation=speed.get("fp16_accumulation", "Default"),
                               sage_attention=speed.get("sage_attention", "disabled"),
                               sage_allow_compile=speed.get("sage_allow_compile", False))
    optimization_inputs.update(_dynamic_inputs("attention", attention))
    optimized = graph.node("MMH3H3ModelOptimizations", **optimization_inputs)
    # base_model may still be patched (H3 Control); _sample applies the sigma shift last.
    return SimpleNamespace(family=family, checkpoint=checkpoint, profile=profile, fast=fast,
                           sampler_id=sampler_id, sampler_settings=sampler_settings,
                           model_note=note,
                           clip=sampling.out(8) if source_packet is not None else clip.out(0),
                           video_vae=video_vae.out(0), audio_vae=audio_vae.out(0),
                           sampling=sampling, optimized=optimized, base_model=optimized.out(0), decoder=decoder,
                           context=context_settings(config.get("context_windows")), config=dict(config, resolved_assets=assets))


def _sample(graph, engine, conditioning, seed, latent):
    model = graph.node("MiniMaxH3SigmaShift", model=engine.base_model, shift_video=engine.sampling.out(2),
                       shift_audio=engine.sampling.out(3)).out(0)
    from .engine_features import apply_context
    model = apply_context(graph, model, engine.context)
    guider = graph.node("BasicGuider", model=model, conditioning=conditioning)
    noise = graph.node("RandomNoise", noise_seed=seed)
    sampler = graph.node("KSamplerSelect", sampler_name=engine.sampling.out(4))
    from .anyflow2 import selected, schedule_mode
    if selected({"profile": getattr(engine, "profile", None)}):
        sigmas = graph.node("AnyFlow2Sigmas", steps=4, mode=schedule_mode(engine.family))
    else:
        sigmas = graph.node("MMH3H3Scheduler", model=model, scheduler=engine.sampling.out(5), steps=engine.sampling.out(1), denoise=1.0)
    engine.executed_sigmas = sigmas.out(0)
    return graph.node(engine.sampler_id, noise=noise.out(0), guider=guider.out(0), sampler=sampler.out(0),
                      sigmas=sigmas.out(0), latent_image=latent, **engine.sampler_settings).out(0)


def _provenance(engine):
    """PackH3Result inputs recording how the engine sampled."""
    return dict(sampling_profile_json=engine.sampling.out(0), applied_loras_json=engine.sampling.out(7),
                optimization_profile_json=engine.optimized.out(1), executed_sigmas=engine.executed_sigmas,
                runtime_settings_json=json.dumps(dict(engine.config, resolved_checkpoint=engine.checkpoint, context_windows_effective=engine.context)))


def _decode_inputs():
    from .video_output import trt_decoder_options
    return [io.Combo.Input("decode_mode", display_name="Video decoder", options=["vae", "draft", "trt"], default="vae",
                           tooltip="draft previews quickly with TAEH3; re-decode the saved latent later for the final file."),
            io.Combo.Input("trt_decoder", options=trt_decoder_options(), default="auto",
                           tooltip="Compiled TensorRT decoder for the trt decoder. auto needs exactly one installed decoder engine."),
            io.Combo.Input("streaming", options=["auto", "off", "stream"], default="auto",
                           tooltip="stream decodes window by window to save memory; auto streams draft and trt clips longer than 72 frames.")]


def _decode_and_pack(graph, engine, *, packet, latent, audio, operation, mode="", status="", info="", settings=None,
                     options=None, latent_origin="sampler_output", control_info=""):
    """Decode the sampled AV latent and record a result packet; returns (packet, video) links."""
    options = options or {}
    latent = graph.node("MMH3H3LatentCheckpoint", packet=packet, av_latent=latent, audio=audio, operation=operation,
                        latent_origin=latent_origin).out(0)
    separated = graph.node("MMH3H3AVSeparate", av_latent=latent)
    decoded = graph.node("MMH3H3DecodeVideo", samples=separated.out(0), vae=engine.decoder, audio=audio,
                         decode_mode=options.get("decode_mode", "vae"), trt_decoder=options.get("trt_decoder", "auto"),
                         streaming=options.get("streaming", "auto"))
    packed = graph.node("MMH3PackH3Result", packet=packet, latent=latent, video=decoded.out(0), audio=audio,
                        operation=operation, mode=mode, status=status, process_info_json=info,
                        generation_settings_json=json.dumps(settings) if settings else "", latent_origin=latent_origin,
                        control_process_info_json=control_info, **_provenance(engine))
    return packed.out(0), decoded.out(0)


def _generation_settings(packet):
    settings = packet.manifest.get("extensions", {}).get("minimax_h3", {}).get("generation_settings", {})
    settings = settings if isinstance(settings, dict) else {}
    return settings, settings.get("effective_overrides", {}) or {}


def _summary(engine, label=""):
    name = PurePosixPath(engine.checkpoint.replace(chr(92), "/")).name
    profile = engine.profile["profile"] if isinstance(engine.profile, dict) else engine.profile
    note = getattr(engine, "model_note", "")
    return " · ".join(part for part in (label, engine.family.upper(), name, profile, note) if part)


def _with_lint(summary, prompt, mode=None, advice=()):
    """The node summary plus at most two hint lines, the prompt-format hint first; prompt and run are unchanged."""
    from .prompt_lint import lint_prompt, lint_summary
    note = lint_summary(lint_prompt(prompt, mode=mode))
    hints = ([note] if note else []) + list(advice)
    return "\n".join([summary] + hints[:2])


def _quality_lines(engine, frames, audio=True):
    """Quality advice for explicit Engine choices, one line each; Auto and defaults give none, values stay."""
    from .fasth3_omniref import is_omniref_checkpoint
    from .quality_advice import quality_advice
    from .sampling_presets import is_turboh3_checkpoint
    requested = engine.config.get("profile", "Auto")
    requested = requested if isinstance(requested, dict) else {"profile": requested}
    distilled = engine.fast or is_omniref_checkpoint(engine.checkpoint) or is_turboh3_checkpoint(engine.checkpoint)
    try:
        advice = quality_advice(mode=engine.family, profile=requested.get("profile", "Auto"), steps=requested.get("steps", 20),
                                frames=frames, distilled=distilled, audio=audio)
    except (TypeError, ValueError) as error:  # advice is optional; a malformed value must not stop Generate
        LOGGER.warning("H3 Generate: quality advice skipped: %s", error)
        return []
    return [item["message"] for item in advice]


def _packet_prompt_mode(packet):
    """The H3 mode of a packet's own keyframes and references, as the resolver detects it."""
    from .h3_resource_semantics import context_usage
    from .resolution import _keyframe_mode
    usages = {context_usage(ref.descriptor) for ref in packet.filter_resource_refs(role="context")}
    if packet.filter_resource_refs(role="reference"):
        return "ref2va"
    return _keyframe_mode("first_frame" in usages, "last_frame" in usages)


def _retimed(prompt, context_frames, frames, mode="new_part"):
    """Prompt time codes moved past the repeated context, and the summary note; blank keeps the source prompt."""
    from .prompt_timing import prompt_timing_summary, retime_prompt
    prompt = prompt.strip()
    if not prompt:
        return "", ""
    prompt, report = retime_prompt(prompt, context_frames=int(context_frames), frames=int(frames), mode=mode)
    return prompt, prompt_timing_summary(report)


def _apply_control(graph, engine, packet, packet_link, width, height, frames):
    """Patch the engine model with the packet's H3 Control; returns the provenance link or ""."""
    from .control_contract import get_control_configuration
    from .control_provider import h3_fun_control_video_required
    config = get_control_configuration(packet)
    if config is None or config.strength == 0.0:
        return ""
    from .anyflow2 import selected
    if selected({"profile": getattr(engine, "profile", None)}):
        raise MMH3ResourceError("AnyFlow 2.0 needs a plain H3 base model; disable H3 Control or select another sampling preset")
    stored = packet.manifest.get("extensions", {}).get("minimax_h3", {}).get("control_checkpoint", "Auto")
    inputs = dict(packet=packet_link, model=engine.base_model, vae=engine.video_vae, width=width, height=height,
                  target_frames=frames, control_checkpoint=select_control_checkpoint(stored, config.effective_algorithm))
    if h3_fun_control_video_required(config):
        inputs["control_video"] = graph.node("MMH3ControlVideo", packet=packet_link, usage="control_video",
                                             resource_id=config.control_video_resource_id, target_fps=24.0).out(0)
    if config.control_kind == "inpaint":
        inputs["source_video"] = graph.node("MMH3ControlVideo", packet=packet_link, usage="inpaint_source",
                                            resource_id=config.inpaint_source_resource_id, target_fps=24.0).out(0)
        inputs["mask"] = packet.ref(config.mask_resource_id).materialize()
    control = graph.node("MMH3H3FunControl", **inputs)
    engine.base_model = control.out(0)
    return control.out(3)


class MMH3H3Engine(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        from .nodes_optimization import MMH3H3SamplingPreset, h3_optimization_inputs
        profile = MMH3H3SamplingPreset.define_schema().inputs[0]
        profile.options.insert(0, io.DynamicCombo.Option("Auto", []))
        profile.tooltip = profile.tooltip or "Sampling preset. Auto uses Turbo when its LoRA is installed (Ref2VA: 8 steps, then 4), otherwise Standard."
        return io.Schema(node_id="MMH3H3Engine", display_name="H3 Engine", category=CATEGORY + "/Generate",
            essentials_category="MMH3", search_aliases=["H3 models", "H3 quality", "H3 sampling"],
            description="Choose models, sampling, LoRAs and optimizations. Optional: Generate, Continue and Edit use Auto when nothing is connected. "
                        "Auto uses the matching preset for a selected FastH3 or TurboH3 checkpoint. With a base checkpoint, Auto tries 8 then 4 steps for Ref2VA and 4 steps for FL2VA. It uses Standard when no matching Turbo LoRA is available.",
            inputs=[
                io.Combo.Input("checkpoint", options=["Auto"] + folder_paths.get_filename_list("diffusion_models"), default="Auto", tooltip="Auto follows the task; select any model explicitly to use it with any task."),
                io.Combo.Input("clip_name", display_name="Text encoder", options=["Auto"] + folder_paths.get_filename_list("text_encoders"), default="Auto", advanced=True,
                               tooltip="Auto picks the MiniMax H3 Qwen encoder in models/text_encoders."),
                io.Combo.Input("video_vae_name", display_name="Video VAE", options=["Auto"] + folder_paths.get_filename_list("vae"), default="Auto", advanced=True,
                               tooltip="Encodes keyframes and context. Auto picks the H3 video VAE in models/vae."),
                io.Combo.Input("audio_vae_name", display_name="Audio VAE", options=["Auto"] + folder_paths.get_filename_list("vae"), default="Auto", advanced=True,
                               tooltip="Auto picks the H3 32 kHz audio VAE in models/vae."),
                profile,
                io.Combo.Input("mode", display_name="LoRA mode", options=["auto", "custom", "extension", "disabled"], default="auto",
                               tooltip="auto applies the preset's speed LoRA when installed; custom and extension use the LoRA list; disabled applies none."),
                io.String.Input("lora_entries_json", default="[]", multiline=True, advanced=True,
                                tooltip="Ordered LoRA list, edited by the LoRA panel: [{\"name\": file, \"strength\": 1.0}]."),
                io.Combo.Input("lora_catalog", options=["None"] + folder_paths.get_filename_list("loras"), default="None", advanced=True,
                               tooltip="Installed LoRAs offered by the LoRA panel."),
                io.DynamicCombo.Input("speed", display_name="Optimizations", options=[
                    io.DynamicCombo.Option("Off", []),
                    io.DynamicCombo.Option("Custom", h3_optimization_inputs()),
                ], tooltip="Off uses the preset's optimizations, including Sol attention for H3 Express Fast and Einhorn. Custom exposes attention, FP16 and SageAttention options."),
                io.Combo.Input("decoder_vae_name", display_name="Decoder VAE", options=["Same as encoder", "Sol Auto"] + folder_paths.get_filename_list("vae"), default="Same as encoder", optional=True, advanced=True,
                               tooltip="H3 Express Fast uses the LynnReal light decoder by default. Choose a file to override the preset. Sol Auto uses an installed Sol decoder."),
                io.Combo.Input("vae_compute_dtype", options=["default", "fp16", "bf16", "fp32"], default="default", optional=True, advanced=True,
                               tooltip="Precision of VAE encode/decode. default follows ComfyUI."),
                io.DynamicCombo.Input("context_windows", options=[io.DynamicCombo.Option("Off", []),
                    io.DynamicCombo.Option("Native H3", [io.Int.Input("context_length", default=124, min=22, step=17),
                        io.Int.Input("context_overlap", default=39, min=5, step=17), io.Boolean.Input("freenoise", default=True)])],
                    optional=True, extra_dict={"advanced": True},
                    tooltip="Native H3 samples long clips in overlapping windows to bound VRAM."),
            ], outputs=[io.String.Output("engine", display_name="Engine")])

    @classmethod
    def execute(cls, checkpoint, clip_name, video_vae_name, audio_vae_name, profile,
                mode="auto", lora_entries_json="[]", lora_catalog="None", speed="Off", decoder_vae_name="Same as encoder", vae_compute_dtype="default", context_windows="Off"):
        config = engine_config(checkpoint, clip_name, video_vae_name, audio_vae_name, profile, mode, lora_entries_json,
                               speed, decoder_vae_name, vae_compute_dtype, context_windows)
        return io.NodeOutput(json.dumps(config, ensure_ascii=False, sort_keys=True))

    @classmethod
    def fingerprint_inputs(cls, **_kwargs):
        # Auto selection must notice a model or LoRA added since the last run.
        return {name: sorted(folder_paths.get_filename_list(name))
                for name in ("diffusion_models", "text_encoders", "vae", "loras")}


_ENGINE_TOOLTIP = "Optional H3 Engine. Leave empty for Auto models and sampling."


class _EngineInput(ValidationPolicyFingerprint):
    """Optional engine input: without H3 Engine, Auto must still notice a model or LoRA added since the last run."""

    @classmethod
    def fingerprint_inputs(cls, engine=None, **kwargs):
        policy = super().fingerprint_inputs(**kwargs)
        return policy if engine else {"policy": policy, "models": MMH3H3Engine.fingerprint_inputs()}


class MMH3F01Generate(_EngineInput, io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MMH3F01Generate", display_name="H3 Generate", category=CATEGORY + "/Generate",
            essentials_category="MMH3", search_aliases=["generate video", "text to video", "reference to video"],
            description="Generate video and an editable MMH3 packet. Video Settings controls format; Engine (optional, Auto when empty) controls models and quality.",
            inputs=[MMH3.Input("packet"), io.String.Input("engine", force_input=True, optional=True, tooltip=_ENGINE_TOOLTIP),
                io.DynamicCombo.Input("sound", display_name="Source audio", options=[
                    io.DynamicCombo.Option("Auto", [
                        io.Combo.Input("audio_fit", display_name="Audio fit", options=["cut", "stretch"], default="cut",
                                       tooltip="When source_audio is connected: cut trims or pads the track with silence; stretch fits it to the clip without changing pitch."),
                    ]),
                    io.DynamicCombo.Option("Generate", []),
                    io.DynamicCombo.Option("Keep source", [
                        io.Combo.Input("audio_fit", display_name="Audio fit", options=["cut", "stretch"], default="cut",
                                       tooltip="cut trims or pads the track with silence; stretch fits it to the clip without changing pitch."),
                        io.String.Input("audio_source", display_name="Audio source", default="auto", advanced=True,
                                        tooltip="auto, audio:0, video:0 or a resource ID of the packet."),
                    ]),
                ], tooltip="Auto keeps a connected source_audio and generates sound otherwise. Keep source generates the picture "
                           "under the connected or packet soundtrack and keeps its PCM exactly."),
                io.Audio.Input("source_audio", optional=True, tooltip="Your soundtrack: kept exactly under Auto or Keep source; ignored by Generate."),
                io.DynamicCombo.Input("options", display_name="Generation options", options=[
                    io.DynamicCombo.Option("Default", []),
                    io.DynamicCombo.Option("Advanced", _decode_inputs() + [
                        io.Combo.Input("keyframe_fit", options=["crop", "contain", "stretch"], default="crop",
                                       tooltip="How keyframes of another aspect ratio fill the canvas."),
                        io.Combo.Input("reference_size", options=["match", "max", "custom"], default="match",
                                       tooltip="match scales reference images to the canvas area; max keeps up to the model's largest short edge; custom uses the edge below."),
                        io.Int.Input("reference_short_edge", default=768, min=32, max=2048, step=32,
                                     tooltip="Short edge of reference images when reference size is custom."),
                        io.Combo.Input("video_timing", options=["keep", "full", "follow_timeline"], default="keep",
                                       tooltip="Video references: keep the stored timing, use the whole clip, or follow the clip from the start below."),
                        io.Float.Input("video_start_seconds", default=-1.0, min=-1.0, max=86400.0, step=0.01,
                                       tooltip="Start of the video reference in seconds; -1 keeps the stored start."),
                        io.String.Input("prompt_override", default="", multiline=True,
                                        tooltip="Replaces the packet prompt for this run. Blank keeps it."),
                    ]),
                ]),
            ], outputs=[MMH3.Output("packet"), io.Video.Output("video")], enable_expand=True)

    @classmethod
    def execute(cls, packet, engine=None, sound="Auto", source_audio=None, options="Default"):
        from comfy_execution.graph_utils import GraphBuilder
        from .audio_preservation import checked_audio, has_source_soundtrack
        from .reference_sizing import normalize_reference_image_sizing
        from .video_reference_timeline import apply_video_reference_settings
        options = options if isinstance(options, dict) else {"options": options}
        config = parse_engine_config(engine)
        packet = _packet(packet)
        task = packet.manifest.get("generation", {}).get("task", "t2va")
        sound = sound if isinstance(sound, dict) else {"sound": sound}
        mode = sound.get("sound", "Auto")
        preserve = mode == "Keep source" or (mode == "Auto" and source_audio is not None)
        if mode == "Keep source" and source_audio is None and not has_source_soundtrack(packet):
            raise MMH3ResourceError("Keep source needs a soundtrack: connect Load Audio to source_audio, add an audio or "
                                    "video reference to the packet, or set Source audio to Auto or Generate.")
        if preserve and source_audio is not None:
            try:  # before any model loads: an empty Load Audio would otherwise fail after the text encoder
                checked_audio(source_audio)
            except MMH3ResourceError as error:
                raise MMH3ResourceError(f"source_audio cannot be kept: {error}. Connect a track with sound, "
                                        "or set Source audio to Generate.") from error
        size_mode, short_edge = normalize_reference_image_sizing(options.get("reference_size", "match"), options.get("reference_short_edge", 768))
        packet = packet.set_extension_value("minimax_h3", "reference_image_sizing", {"mode": size_mode, "short_edge": short_edge})
        video_timing, video_start = options.get("video_timing", "keep"), options.get("video_start_seconds", -1.0)
        if video_timing != "keep" or video_start != -1:
            packet = apply_video_reference_settings(packet, video_timing, video_start)
        settings, overrides = _generation_settings(packet)
        generation = packet.manifest.get("generation", {})
        width = int(overrides.get("width") or generation.get("width") or 0)
        height = int(overrides.get("height") or generation.get("height") or 0)
        if not width or not height:
            # Without Video Settings follow the frame/reference proportions, as its Auto mode does.
            from .generation_settings import adapt_h3_canvas, auto_source_geometry
            source = auto_source_geometry(packet)
            width, height = adapt_h3_canvas(source["width"], source["height"])
        frames = int(overrides.get("frames") or generation.get("frames") or 73)
        packet, tail = _reframe_tail(packet, frames)
        graph = GraphBuilder()
        from . import anyflow2
        if anyflow2.selected(config):
            from .resolution import resolve_packet
            task = resolve_packet(packet, mode="ref2va" if task == "ref2va" else "auto").mode
        engine = _build_engine(graph, config, task)
        if engine.fast and (engine.family == "ref2va" or preserve):
            LOGGER.warning("FastH3 V2 was designed for text-to-video with generated audio; attempting the requested settings")
        keyframes = graph.node("MMH3PacketKeyframes", packet=packet, width=width, height=height, fit=options.get("keyframe_fit", "crop"), background=0.0)
        condition = graph.node("MMH3H3AutoCondition", packet=keyframes.out(0), clip=engine.clip, video_vae=engine.video_vae,
                               audio_vae=engine.audio_vae, prompt_override=options.get("prompt_override", ""), seed_override=-1,
                               width_override=width, height_override=height, frames_override=frames)
        audio_args = dict(packet=condition.out(3), latent=condition.out(1), audio_vae=engine.audio_vae,
                          preserve_audio=preserve, audio_fit=sound.get("audio_fit", "cut"), audio_source=sound.get("audio_source", "auto"))
        if source_audio is not None:
            audio_args["source_audio"] = source_audio
        protected = graph.node("MMH3H3AudioPreservationPrepare", **audio_args)
        control = _apply_control(graph, engine, packet, condition.out(3), width, height, frames)
        sampled = _sample(graph, engine, condition.out(0), condition.out(2), protected.out(0))
        finished = graph.node("MMH3H3AudioPreservationFinish", packet=protected.out(1), protected_source=protected.out(0),
                              sampled=sampled, audio_vae=engine.audio_vae)
        result, video = _decode_and_pack(graph, engine, packet=protected.out(1), latent=finished.out(0), audio=finished.out(1),
                                         operation="generate", mode=condition.out(4), status=condition.out(5),
                                         info=condition.out(6), settings=settings, control_info=control,
                                         # MMH3BridgeMiddle cuts decoded frames: it needs the full IMAGE batch.
                                         options={**(options or {}), "streaming": "off"} if tail is not None else options)
        label = ""
        if tail is not None:
            # The packet keeps the sampled H3 timeline as primary; the delivered video ends where the source did.
            delivered = graph.node("MMH3BridgeMiddle", video=video, bridge_info_json=json.dumps(tail), packet=result)
            video, result = delivered.out(0), delivered.out(1)
            label = f"Reframe · {tail['gap_frames']} frames delivered, {frames - tail['gap_frames']} held tail frames dropped"
        from .node_support import ui
        prompt = options.get("prompt_override") or overrides.get("prompt") or generation.get("prompt") or ""
        text = _with_lint(_summary(engine, label), prompt, _packet_prompt_mode(packet), _quality_lines(engine, frames, not preserve))
        return io.NodeOutput(result, video, expand=graph.finalize(), ui=ui.PreviewText(text))


def _reframe_tail(packet, frames):
    """H3 Reframe held its last frame to reach the 17k+5 grid: (packet recording the drop, delivery report) or (packet, None).

    The delivery report is a Bridge report keeping frames [0, frames - held), so MMH3BridgeMiddle cuts the
    decoded video and its PCM at pcm_boundary(frames - held) as it does for a bridge middle.
    """
    record = packet.manifest.get("extensions", {}).get("mmh3_media", {}).get("reframe")
    held = int(((record or {}).get("canvas") or {}).get("held_tail_frames") or 0)
    if held <= 0:
        return packet, None
    canvas = int(record["canvas"].get("frames") or 0)
    if canvas != frames or held >= frames:
        LOGGER.warning("H3 Generate: Reframe held %d tail frames of a %d-frame canvas, but this run has %d frames; "
                       "the tail is kept", held, canvas, frames)
        return packet, None
    kept = frames - held
    packet = packet.set_extension_value("mmh3_media", "reframe", {
        **record, "delivery": {"frames": kept, "dropped_tail_frames": held, "by": "H3 Generate"}})
    return packet, {"contract": "mmh3_two_clip_av_bridge_v1", "mode": "bridge", "frames": frames, "gap_frames": kept,
                    "assembly": {"bridge_keep_frames": [0, kept]}}


class MMH3F01Save(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MMH3F01Save", display_name="MMH3 Save Result", category=CATEGORY + "/Generate",
            essentials_category="MMH3", search_aliases=["save video", "save archive"],
            description="Save video and/or MMH3 in one node. When both are enabled, the archive reuses the encoded video file.",
            inputs=[MMH3.Input("packet"), io.Video.Input("video", optional=True, tooltip="Blank uses the packet's primary video."),
                    io.String.Input("filename_prefix", default="MMH3/Generate", tooltip="Path and name prefix inside the ComfyUI output folder."),
                    io.Boolean.Input("save_video", default=True, tooltip="Write a playable video file."),
                    io.Boolean.Input("save_archive", default=True,
                                     tooltip="Write the .mmh3 archive with the latent; Continue, Edit and Re-decode need it."),
                    io.DynamicCombo.Input("options", display_name="Encoding", options=[
                        io.DynamicCombo.Option("Auto", []), io.DynamicCombo.Option("Custom", [
                            io.Combo.Input("format", options=["auto", "mp4", "mkv", "webm", "mov (ProRes 422 HQ)"], default="auto",
                                           tooltip="Container; auto picks MP4, or WebM for AV1. mov writes a ProRes 422 HQ 10-bit "
                                                   "master with 24-bit PCM; codec must be auto."),
                            io.Combo.Input("codec", options=["auto", "h264", "av1"], default="auto", tooltip="Video codec; auto picks one the container supports."),
                        ]),
                    ], tooltip="Auto writes a widely playable file."),
                    io.Combo.Input("loudness", options=["off", "web_-14_lufs", "voice_-16_lufs", "ebu_-23_lufs"], default="off",
                                   optional=True, advanced=True,
                                   tooltip="Delivery loudness (ITU-R BS.1770): one static gain toward the target, capped at -1 dBTP. "
                                           "Applies only to the delivered video; the PCM kept in the .mmh3 archive stays original. "
                                           "off leaves the audio untouched."),
                    io.Combo.Input("clean_head", options=["detect", "clean", "off"], default="detect", optional=True, advanced=True,
                                   tooltip="Head blip in the first 0.6 s of the delivered audio: detect warns, clean fades it out "
                                           "of a generated track, off skips. The archived PCM stays original."),
                    io.Int.Input("crf", default=-1, min=-1, max=63, optional=True, advanced=True,
                                 tooltip="Quality: lower is better and larger (h264 0-51, AV1 0-63); -1 keeps the encoder default."),
                    io.Boolean.Input("subtitles", default=False, optional=True, advanced=True,
                                     tooltip="Write .srt and .vtt beside the video from the prompt's quoted lines and time codes."),
                    io.String.Input("review_project", optional=True, force_input=True,
                                       tooltip="Project ID for registering a repaired draft in Project Manager.")],
            outputs=[MMH3.Output("packet"), io.String.Output("archive_path")],
            hidden=[io.Hidden.prompt, io.Hidden.extra_pnginfo], is_output_node=True)

    @classmethod
    def execute(cls, packet, video=None, filename_prefix="MMH3/Generate", save_video=True, save_archive=True, options="Auto",
                review_project="", loudness="off", clean_head="detect", crf=-1, subtitles=False):
        # Save here rather than expanding: the frontend keeps only the last UI
        # message per node, so an expansion would replace the video player.
        from .nodes_delivery import save_video_result
        from .nodes_packet import save_archive_result
        from .recovery import FOLDER, discard_recovery
        options = options if isinstance(options, dict) else {"options": options}
        result, path, preview = _packet(packet), "", {}
        output = folder_paths.get_output_directory()
        if save_video:
            if video is None:
                resource = result.get_primary("video")
                if resource is None:
                    raise MMH3ResourceError("This packet has no video to save. Connect a video, or turn off Save video to write only the archive.")
                video = result.ref(resource["id"]).materialize()
            try:
                _, result, shown = save_video_result(
                    video, filename_prefix, options.get("format", "auto"), options.get("codec", "auto"), result,
                    loudness=loudness, clean_head=clean_head, crf=crf, subtitles=subtitles,
                    prompt=cls.hidden.prompt, extra_pnginfo=cls.hidden.extra_pnginfo)
            except MMH3ResourceError:
                raise
            except Exception as exc:
                # A long clip decodes lazily while it is encoded: keep the sampled latent anyway.
                if not save_archive or result.get_primary("latent") is None:
                    raise MMH3ResourceError(f"Saving the video failed ({exc}). The sampled latent, if any, is in "
                                            f"{Path(output, *FOLDER)}; open it in H3 Re-decode.") from exc
                resource = result.get_primary("video")
                if resource is not None:
                    result = result.remove(resource_id=resource["id"])
                _, path, _ = save_archive_result(result, filename_prefix)
                discard_recovery(output, result)
                if type(exc).__name__ == "InterruptProcessingException":
                    raise  # Comfy reports a cancel as a cancel.
                raise MMH3ResourceError(f"Saving the video failed ({exc}). The latent is saved: {path}; open it in "
                                        "H3 Re-decode with the draft decoder.") from exc
            preview.update(shown.as_dict())
        if save_archive:
            result, path, card = save_archive_result(result, filename_prefix)
            preview.update(card)
            discard_recovery(output, result)  # only the archive keeps the latent; a video alone does not
            if review_project:
                from .project_manager import ProjectManager
                manager = ProjectManager(folder_paths.get_input_directory(), output)
                state = manager.state(review_project)
                try:
                    manager.add_candidate(review_project, manager.selector(path), state["state"]["state_digest"])
                except (ValueError, OSError, MMH3ResourceError) as exc:
                    raise MMH3ResourceError(f"Repair saved at {path}. Could not add the take to the project: {exc}") from exc
        return io.NodeOutput(result, str(path), ui=preview or None)


class MMH3H3LatentCheckpoint(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MMH3H3LatentCheckpoint", display_name="H3 Latent Checkpoint", category=CATEGORY + "/Advanced",
            description="Write the sampled latent to output/MMH3/_recovery before the decode; MMH3 Save Result removes it.",
            inputs=[MMH3.Input("packet"), io.Latent.Input("av_latent"), io.Audio.Input("audio", optional=True),
                    io.String.Input("operation", default="generate"), io.String.Input("latent_origin", default="sampler_output")],
            outputs=[io.Latent.Output("av_latent")])

    @classmethod
    def execute(cls, packet, av_latent, operation="generate", latent_origin="sampler_output", audio=None):
        from .recovery import write_recovery
        try:
            path = write_recovery(folder_paths.get_output_directory(), _packet(packet), av_latent, audio,
                                  operation=operation, latent_origin=latent_origin)
            LOGGER.info("H3: sampled latent kept at %s until the result is saved", path)
        except Exception as exc:  # A rescue copy must never stop the run it protects.
            LOGGER.warning("H3: could not write the recovery latent: %s", exc)
        return io.NodeOutput(av_latent)


_DECODED_ACTION = "Continue from video"


def _continue_action(action, source, *, reanchor_image=None, chain_packet=None, source_context="auto"):
    """The internal segment action the connected inputs select; raises before any model loads."""
    if action not in ("Continue", "New scene", "Reroll accepted"):
        raise MMH3ResourceError(f"H3 Continue: unknown action {action!r}; choose Continue, New scene or Reroll accepted")
    if action == "Reroll accepted":
        if chain_packet is None:
            raise MMH3ResourceError("H3 Continue · Reroll accepted needs chain_packet: connect the latest accepted chain "
                                    "and load the rerolled segment's parent as Source.")
        return action
    if action == "New scene":
        return "Reanchor" if reanchor_image is not None else "New scene"
    if reanchor_image is not None:
        raise MMH3ResourceError("H3 Continue · Continue: reanchor_image starts a fresh scene from that frame. "
                                "Choose New scene, or disconnect the image.")
    has_video = source.get_primary("video") is not None
    if source_context == "decoded video" and not has_video:
        raise MMH3ResourceError("H3 Continue · Continue from decoded video: the source has no decoded video. "
                                "Set Source context to auto to continue the saved H3 latent.")
    if source_context != "decoded video" and source.get_primary("latent") is not None:
        return "Continue"
    if has_video:
        if chain_packet is not None:
            raise MMH3ResourceError("H3 Continue · Continue from decoded video does not extend an accepted chain, so "
                                    "chain_packet would be ignored. Disconnect it, or continue the saved H3 latent.")
        return _DECODED_ACTION
    if source.manifest.get("extensions", {}).get("mmh3_media", {}).get("chain", {}).get("head_segment_id"):
        raise MMH3ResourceError("H3 Continue · Continue: the source has neither an H3 latent nor a decoded video. "
                                "Load the accepted .mmh3 saved with Save archive on.")
    return "First segment"


def _continue_task(source, family):
    """auto: Ref2VA when the source has enabled references, otherwise the task the source was generated with."""
    task = source.manifest.get("generation", {}).get("task") or "fl2va"
    if family != "auto":
        return family
    from .resolution import resolve_reference_set
    return "ref2va" if resolve_reference_set(source, preset="all").resources else task


class MMH3F02Continue(_EngineInput, io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MMH3F02Continue", display_name="H3 Continue", category=CATEGORY + "/Continue",
            essentials_category="MMH3", search_aliases=["continue video", "extend video", "next segment", "reroll", "new scene",
                                                         "reanchor", "continue from video"],
            description="Extend a saved result, reroll an accepted segment, or start a new scene (reanchored on an image when "
                        "one is connected). A source without an H3 latent continues from its decoded video; one with neither "
                        "starts the first segment. Review H3 Segment accepts the result.",
            inputs=[MMH3.Input("packet", display_name="Source"),
                io.String.Input("engine", force_input=True, optional=True, tooltip=_ENGINE_TOOLTIP),
                io.Combo.Input("action", options=["Continue", "New scene", "Reroll accepted"], default="Continue",
                               tooltip="Continue keeps the exact AV prefix of the saved latent, or re-encodes the decoded tail when "
                                       "the source has no latent. New scene starts fresh; with reanchor_image connected it starts "
                                       "from that frame. Reroll accepted needs chain_packet."),
                io.String.Input("prompts", default="", multiline=True, dynamic_prompts=False,
                                tooltip="Separate segment prompts with a line containing ---. Blank inherits the saved plan."),
                io.Int.Input("seed", default=-1, min=-1, max=0xFFFFFFFFFFFFFFFF, tooltip="-1 inherits the saved seed. Change it to try another draft."),
                io.DynamicCombo.Input("sound", display_name="Audio mode", options=[
                    io.DynamicCombo.Option("Generate", []),
                    io.DynamicCombo.Option("Continue source", []),
                    io.DynamicCombo.Option("New audio", [
                        io.Combo.Input("audio_fit", display_name="Audio fit", options=["cut", "stretch"], default="cut"),
                        io.String.Input("audio_source", display_name="New audio source", default="auto", advanced=True),
                        io.Float.Input("new_audio_offset_seconds", display_name="New audio start (s)", default=0.0,
                                       min=0.0, max=86400.0, step=0.01, advanced=True),
                    ]),
                ], tooltip="Continue source reads the next window of the protected source track. New audio places a track at the first new frame."),
                io.String.Input("target_segment_id", default="", advanced=True, tooltip="Reroll only. Blank selects the last accepted segment."),
                io.DynamicCombo.Input("options", display_name="Continuation options", options=[
                    io.DynamicCombo.Option("Default", []),
                    io.DynamicCombo.Option("Advanced", [
                        io.Int.Input("context_frames", default=39, min=39, max=3600, step=51,
                                     tooltip="Exact synchronized boundaries are 39, 90, 141, ... frames."),
                        io.Combo.Input("task_family", options=["auto", "fl2va", "ref2va"], default="auto",
                                       tooltip="Model family. auto uses Ref2VA when the source has enabled references, "
                                               "otherwise the source task."),
                        io.Combo.Input("source_context", options=["auto", "decoded video"], default="auto",
                                       tooltip="Continue: auto keeps the saved H3 latent and uses the decoded video only for "
                                               "sources without one; decoded video re-encodes the video tail even when a "
                                               "latent exists, for example after a pixel upscale."),
                        io.Combo.Input("video_timing", options=["keep", "full", "follow_timeline"], default="keep",
                                       tooltip="Video references: keep the stored timing, use the whole clip, or follow the clip from the start below."),
                        io.Float.Input("video_start_seconds", default=-1.0, min=-1.0, max=86400.0, step=0.01,
                                       tooltip="Start of the video reference in seconds; -1 keeps the stored start."),
                        io.Combo.Input("missing_audio", options=["error", "silence"], default="error",
                                       tooltip="Continue from video: allow a source without enough sound."),
                        io.Combo.Input("prompt_timing", options=["auto", "new_part", "whole_window"], default="auto",
                                       tooltip="Prompt time codes such as [0s-2s]: new_part counts from the first new frame, "
                                               "whole_window from the window start, context included. auto follows the source segment."),
                        io.Combo.Input("keystone", options=["Off", "Chain root"], default="Off",
                                       tooltip="Chain root holds identity and color to the first frame of the scene. "
                                               "Best for static and medium shots. Latent Continue only."),
                        io.Combo.Input("continue_from", options=["end", "auto", "time"], default="end", display_name="Continue from",
                                       tooltip="Where the source ends for this continuation. auto cuts at the quietest, stillest "
                                               "point of its second half; time cuts at the time below. The saved latent is cut "
                                               "exactly, without resampling. Latent Continue only."),
                        io.Float.Input("continue_from_seconds", default=0.0, min=0.0, max=86400.0, step=0.01,
                                       display_name="Continue from time (s)",
                                       tooltip="Continue from time: keep the source up to here, rounded down to the H3 grid "
                                               "(0.71 s steps)."),
                    ] + _decode_inputs()),
                ]),
                MMH3.Input("chain_packet", optional=True, tooltip="Reroll only: latest accepted chain. Source must be the target's parent."),
                io.Image.Input("reanchor_image", optional=True,
                               tooltip="New scene: first frame of the fresh scene (reanchor). Reroll accepted: required again "
                                       "for a reanchored segment."),
                io.Image.Input("last_frame", display_name="End frame", optional=True, tooltip="Optional endpoint for a latent continuation."),
                io.Audio.Input("source_audio", optional=True, tooltip="New audio mode: the track to introduce."),
            ], outputs=[MMH3.Output("packet"), io.Video.Output("video")], enable_expand=True)

    @classmethod
    def execute(cls, packet, engine=None, action="Continue", prompts="", seed=-1, sound="Generate", target_segment_id="",
                options="Default", chain_packet=None, reanchor_image=None, last_frame=None, source_audio=None):
        from comfy_execution.graph_utils import GraphBuilder
        from .lora_provenance import get_generation_loras
        from .node_support import ui
        from .video_reference_timeline import apply_video_reference_settings
        options = options if isinstance(options, dict) else {"options": options}
        sound = sound if isinstance(sound, dict) else {"sound": sound}
        config = parse_engine_config(engine)
        from .anyflow2 import require_generation
        require_generation(config, "Continue")
        source = _packet(packet)
        video_timing, video_start = options.get("video_timing", "keep"), options.get("video_start_seconds", -1.0)
        if video_timing != "keep" or video_start != -1:
            source = apply_video_reference_settings(source, video_timing, video_start)
        generation = source.manifest.get("generation", {})
        selected = _continue_action(action, source, reanchor_image=reanchor_image, chain_packet=chain_packet,
                                    source_context=options.get("source_context", "auto"))
        settings, overrides = _generation_settings(source)
        # Zero keeps the source canvas, as Video Settings · Source does.
        width, height = int(overrides.get("width") or 0), int(overrides.get("height") or 0)
        frames = int(overrides.get("frames") or generation.get("frames") or 124)
        task = _continue_task(source, options.get("task_family", "auto"))
        recorded = get_generation_loras(source)
        if recorded is None:
            LOGGER.warning("H3 Continue: the source does not record its LoRAs; using the H3 Engine selection only")
        graph = GraphBuilder()
        engine_graph = _build_engine(graph, config, task, source_packet=source if recorded else None)
        clip, video_vae, audio_vae = engine_graph.clip, engine_graph.video_vae, engine_graph.audio_vae
        audio_mode = sound.get("sound", "Generate")
        if selected == _DECODED_ACTION:
            prefix = int(options.get("context_frames", 39))
            timing = options.get("prompt_timing", "auto")
            prompt, timing_note = _retimed(prompts, prefix, frames, "new_part" if timing == "auto" else timing)
            tail = graph.node("MMH3H3DecodedContinuation", packet=source, video_vae=video_vae, audio_vae=audio_vae,
                              target_frames=frames, prefix_frames=prefix,
                              missing_audio_policy=options.get("missing_audio", "error"),
                              width=width, height=height, audio_feather_frames=0)
            condition = graph.node("MMH3H3AutoCondition", packet=tail.out(0), clip=clip, video_vae=video_vae, audio_vae=audio_vae,
                                   prompt_override=prompt, seed_override=int(seed), width_override=width,
                                   height_override=height, frames_override=frames)
            positive, seed_link, outputs = condition.out(0), condition.out(2), [condition.out(i) for i in (4, 5, 6)]
            controlled = (source, condition.out(3), frames)
            prepared = graph.node("MMH3H3AudioPreservationPrepare", packet=condition.out(3), latent=tail.out(1),
                                  audio_vae=audio_vae, preserve_audio=False,
                                  audio_fit="cut", audio_source="auto")
            operation, summary = "decoded_continuation", " · ".join(filter(None, ("Continue from video", timing_note)))
            if last_frame is not None or audio_mode != "Generate" or options.get("continue_from", "end") != "end":
                LOGGER.warning("H3 Continue: end frame, audio modes and Continue from apply to latent continuations only")
        else:
            from .segment_plan import prepare_segment
            plan = prepare_segment(source, action=selected, prompts=prompts, seed=seed, frames=frames,
                                   context_frames=int(options.get("context_frames", 39)),
                                   chain_packet=_packet(chain_packet) if chain_packet is not None else None,
                                   target_segment_id=target_segment_id, reanchor_image=reanchor_image,
                                   prompt_timing=None if options.get("prompt_timing", "auto") == "auto" else options["prompt_timing"])
            if selected == "Reroll accepted" and reanchor_image is not None and plan.info["preparation_action"] != "Reanchor":
                raise MMH3ResourceError("H3 Continue · Reroll accepted: the rerolled segment did not start from an image, "
                                        "so reanchor_image would be ignored. Disconnect it.")
            if plan.info["operation"] == "continuation":
                # Cut after planning: the chain head is checked against the saved, uncut source.
                from .latent_cut import cut_continuation_source
                cut_from = (options.get("continue_from", "end"), options.get("continue_from_seconds", 0.0))
                if plan.info["action"] == "reroll":
                    # A reroll keeps the target's cut; the widget would silently move the parent's seam.
                    chain = plan.packet.manifest["extensions"]["mmh3_media"]["chain"]
                    target = next(s for s in chain["segments"] if s["segment_id"] == plan.info["target_segment_id"])
                    recorded = (target.get("segment_plan") or {}).get("latent_cut") or {}
                    cut_from = (recorded.get("mode", "end"), recorded.get("requested_seconds", 0.0))
                cut_packet, cut = cut_continuation_source(plan.packet, mode=cut_from[0], seconds=cut_from[1],
                                                          context_frames=plan.info["timing"]["context_frames"])
                if cut:
                    info = {**plan.info, "latent_cut": cut}
                    plan = type(plan)(cut_packet.set_extension_value("mmh3_media", "segment_plan", info), info)
            elif options.get("continue_from", "end") != "end":
                LOGGER.warning("H3 Continue: %s starts a fresh timeline; Continue from applies to continuations", selected)
            generated = plan.info["timing"]["generated_frames"]
            common = dict(packet=plan.packet, prompt_override="", seed_override=-1, clip=clip, video_vae=video_vae,
                          audio_vae=audio_vae, width_override=width, height_override=height, frames_override=generated)
            operation, summary = plan.info["operation"], f"{selected} · {plan.summary}"
            if plan.info.get("latent_cut"):
                summary += f" · from {plan.info['latent_cut']['seconds']:.2f}s"
            if operation == "continuation":
                anchor = {"keystone": True} if options.get("keystone", "Off") == "Chain root" else {}
                handover = graph.node("MMH3H3ContinuationHandover", packet=plan.packet, target_frames=generated,
                                      video_handover_frames=plan.info["timing"]["context_frames"],
                                      audio_handover_frames=0, audio_feather_frames=0, target_width=width, target_height=height,
                                      **anchor)
                condition = graph.node("MMH3H3ContinuationCondition", **common, task_family=engine_graph.family,
                                       handover_info_json=handover.out(3))
                positive, seed_link, outputs = condition.out(0), condition.out(1), [condition.out(i) for i in (3, 4, 5)]
                controlled = (plan.packet, condition.out(2), generated)
                if last_frame is not None:
                    positive = graph.node("MMH3H3ContinuationGuide", positive=positive, latent=handover.out(1),
                                          video_vae=video_vae, last_frame=last_frame).out(0)
                audio_args = dict(packet=condition.out(2), latent=handover.out(1), audio_vae=audio_vae,
                                  handover_info_json=handover.out(3), audio_mode=audio_mode,
                                  new_audio_fit=sound.get("audio_fit", "cut"), audio_source=sound.get("audio_source", "auto"),
                                  new_audio_offset_seconds=sound.get("new_audio_offset_seconds", 0.0))
                if source_audio is not None:
                    audio_args["new_audio"] = source_audio
                prepared = graph.node("MMH3H3AudioContinuationPrepare", **audio_args)
            else:
                if audio_mode != "Generate" or last_frame is not None:
                    LOGGER.warning("H3 Continue: %s starts a fresh timeline; end frame and audio modes apply to continuations", selected)
                condition = graph.node("MMH3H3AutoCondition", **common)
                positive, seed_link, outputs = condition.out(0), condition.out(2), [condition.out(i) for i in (4, 5, 6)]
                controlled = (plan.packet, condition.out(3), generated)
                prepared = graph.node("MMH3H3AudioPreservationPrepare", packet=condition.out(3), latent=condition.out(1),
                                      audio_vae=audio_vae, preserve_audio=False,
                                  audio_fit="cut", audio_source="auto")
        control_packet, control_link, control_frames = controlled
        control_width, control_height = width, height
        if not control_width or not control_height:
            # H3 Fun Control needs the explicit canvas that Video Settings · Source would choose.
            from .generation_settings import build_generation_settings
            from .inspection import inspect_packet
            canvas = build_generation_settings(inspect_packet(source).get("geometry"), geometry_mode="source")
            control_width, control_height = canvas.width_override, canvas.height_override
        control = _apply_control(graph, engine_graph, control_packet, control_link, control_width, control_height, control_frames)
        sampled = _sample(graph, engine_graph, positive, seed_link, prepared.out(0))
        finished = graph.node("MMH3H3AudioPreservationFinish", packet=prepared.out(1), protected_source=prepared.out(0),
                              sampled=sampled, audio_vae=audio_vae)
        mode, status, info = outputs
        result, video = _decode_and_pack(graph, engine_graph, packet=prepared.out(1), latent=finished.out(0), audio=finished.out(1),
                                         operation=operation, mode=mode, status=status, info=info, settings=settings, options=options,
                                         control_info=control)
        if task == "ref2va" and options.get("task_family", "auto") == "auto" and generation.get("task") != "ref2va":
            summary += " · Ref2VA for the source references"
        return io.NodeOutput(result, video, expand=graph.finalize(), ui=ui.PreviewText(_with_lint(_summary(engine_graph, summary), prompts)))


_CONTEXT_TOOLTIP = "Protected context frames: 39, 90, 141, ... (exact H3 AV boundaries)."
_GAP_TOOLTIP = "Generated frames; rounded up to the H3 frame grid."
_MISSING_AUDIO_TOOLTIP = "A source without sound: error stops, silence uses silent context, generate lets H3 create it."
_PROMPT_TIMING_TOOLTIP = ("Prompt time codes such as [0s-2s]: new_part counts from the first bridge frame, "
                          "whole_window from the window start, Source A context included.")


_EDIT_AUDIO_POLICIES = {"Keep": "preserve", "Regenerate": "all", "Follow mask": "follow_video", "Intervals": "intervals"}


def _edit_policy(mode, *, video_mask=None, donor=False):
    """Video and audio: the MMH3AVEditPolicy values that Picture, Sound and the connected inputs select."""
    action = "H3 Edit · Video and audio"
    sound = mode.get("sound", "Keep")
    sound = sound if isinstance(sound, dict) else {"sound": sound}
    picture, audio = mode.get("picture", "Regenerate"), sound.get("sound", "Keep")
    if picture not in ("Regenerate", "Keep") or audio not in _EDIT_AUDIO_POLICIES:
        raise MMH3ResourceError(f"{action}: unknown Picture {picture!r} or Sound {audio!r}")
    if picture == "Keep" and video_mask is not None:
        raise MMH3ResourceError(f"{action}: Picture Keep ignores the connected video_mask. Set Picture to Regenerate "
                                "to redraw the masked area, or disconnect the mask.")
    if picture == "Keep" and audio in ("Keep", "Follow mask"):
        raise MMH3ResourceError(f"{action}: Picture Keep with Sound {audio} regenerates nothing. Set Sound to Regenerate "
                                "or Intervals, or Picture to Regenerate.")
    if audio == "Follow mask" and video_mask is None:
        raise MMH3ResourceError(f"{action}: Sound Follow mask needs a connected video_mask; Regenerate redraws all sound.")
    if donor and audio == "Regenerate":
        raise MMH3ResourceError(f"{action}: Sound Regenerate replaces Source B's sound. Set Sound to Keep, Follow mask "
                                "or Intervals, or disconnect Source B.")
    intervals = sound.get("audio_intervals_json", "[]") if audio == "Intervals" else "[]"
    if audio == "Intervals":
        try:
            parsed = json.loads(intervals)
        except (TypeError, ValueError) as error:
            raise MMH3ResourceError(f"{action}: Sound Intervals needs JSON like [[0, 24]]: {error}") from error
        if not parsed:
            raise MMH3ResourceError(f"{action}: Sound Intervals lists no interval; add [[start_frame, end_frame]] at 24 FPS.")
    video_policy = "preserve" if picture == "Keep" else "mask" if video_mask is not None else "all"
    delivery = "decoded_latent" if sound.get("delivery_audio") == "decoded latent" else "original_when_preserved"
    label = f"picture {'kept' if picture == 'Keep' else 'in mask' if video_mask is not None else 'regenerated'} · sound " + (
        {"Keep": "from Source B" if donor else "kept", "Regenerate": "regenerated", "Follow mask": "follows mask",
         "Intervals": "intervals regenerated"}[audio])
    return dict(video_policy=video_policy, audio_policy=_EDIT_AUDIO_POLICIES[audio], audio_intervals_json=intervals,
                preserve_audio=audio == "Keep"), delivery, label


def _edit_delivery_fit(source):
    """The fit the kept soundtrack was protected with: a re-fit of the recorded original must match the latent."""
    saved = source.manifest.get("extensions", {}).get("minimax_h3", {}).get("audio_preservation", {})
    primary = source.get_primary("audio")
    if saved.get("enabled") and primary and primary["id"] == saved.get("output_resource_id") and saved.get("fit") in ("cut", "stretch"):
        return saved["fit"]
    return "cut"


class MMH3H3Edit(_EngineInput, io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MMH3H3Edit", display_name="H3 Edit", category=CATEGORY + "/Edit",
            essentials_category="MMH3", search_aliases=["edit video", "edit audio", "bridge clips", "regenerate area",
                                                         "loop video", "seamless loop", "prepend", "extend backward"],
            description="Regenerate the picture, the sound or a masked area of a saved result, bridge two clips, "
                        "close a clip into a seamless AV loop, or prepend new frames before it. "
                        "Protected parts are restored exactly after sampling.",
            inputs=[MMH3.Input("packet", display_name="Source A"),
                io.String.Input("engine", force_input=True, optional=True, tooltip=_ENGINE_TOOLTIP),
                io.DynamicCombo.Input("mode", display_name="Edit", options=[
                    io.DynamicCombo.Option("Video and audio", [
                        io.Combo.Input("picture", options=["Regenerate", "Keep"], default="Regenerate",
                                       tooltip="Regenerate redraws the picture, only inside video_mask when one is connected; "
                                               "Keep restores it exactly."),
                        io.DynamicCombo.Input("sound", options=[
                            io.DynamicCombo.Option("Keep", [
                                io.Combo.Input("delivery_audio", options=["source PCM", "decoded latent"], default="source PCM",
                                               advanced=True, tooltip="source PCM delivers the kept track exactly, fitted as the "
                                                                      "source recorded it; decoded latent delivers the decoded H3 audio."),
                            ]),
                            io.DynamicCombo.Option("Regenerate", []),
                            io.DynamicCombo.Option("Follow mask", []),
                            io.DynamicCombo.Option("Intervals", [
                                io.String.Input("audio_intervals_json", default="[]", multiline=True,
                                                tooltip="[[start_frame, end_frame], ...] at 24 FPS to regenerate; the rest is kept."),
                            ]),
                        ], tooltip="Keep keeps the source PCM exactly, or Source B's sound when Source B is connected. "
                                   "Follow mask regenerates sound in the frames the video mask touches."),
                    ]),
                    io.DynamicCombo.Option("Bridge two clips", [
                        io.Int.Input("context_a", default=39, min=1, max=1000, tooltip=_CONTEXT_TOOLTIP + " Taken from the end of Source A."),
                        io.Int.Input("context_b", default=39, min=1, max=1000, tooltip=_CONTEXT_TOOLTIP + " Taken from the start of Source B."),
                        io.Int.Input("gap_frames", default=46, min=1, max=3600, tooltip=_GAP_TOOLTIP),
                        io.Combo.Input("missing_audio", options=["error", "silence", "generate"], default="error", tooltip=_MISSING_AUDIO_TOOLTIP),
                        io.Combo.Input("prompt_timing", options=["new_part", "whole_window"], default="new_part", advanced=True,
                                       tooltip=_PROMPT_TIMING_TOOLTIP),
                    ]),
                    io.DynamicCombo.Option("Loop", [
                        io.Int.Input("context_frames", default=39, min=39, max=1000, step=51,
                                     tooltip=_CONTEXT_TOOLTIP + " Taken from both the end and the start of the clip."),
                        io.Int.Input("gap_frames", default=46, min=1, max=3600, tooltip=_GAP_TOOLTIP + " The video is the clip plus this bridge."),
                        io.Combo.Input("missing_audio", options=["error", "silence", "generate"], default="error", tooltip=_MISSING_AUDIO_TOOLTIP),
                        io.Combo.Input("prompt_timing", options=["new_part", "whole_window"], default="new_part", advanced=True,
                                       tooltip=_PROMPT_TIMING_TOOLTIP),
                    ]),
                    io.DynamicCombo.Option("Prepend", [
                        io.Int.Input("context_frames", default=39, min=39, max=1000, step=51,
                                     tooltip=_CONTEXT_TOOLTIP + " Taken from the start of the clip."),
                        io.Int.Input("gap_frames", display_name="New frames", default=46, min=1, max=3600,
                                     tooltip="New frames before the clip; rounded up to the H3 frame grid. The video is these frames plus the clip."),
                        io.Combo.Input("missing_audio", options=["error", "silence", "generate"], default="error", tooltip=_MISSING_AUDIO_TOOLTIP),
                    ]),
                    io.DynamicCombo.Option("Repair interval", [
                        io.Float.Input("start_seconds", default=0.0, min=0.0, max=86400.0, step=0.001, tooltip="Start of the interval to regenerate."),
                        io.Float.Input("end_seconds", default=1.0, min=0.0, max=86400.0, step=0.001, tooltip="End of the interval to regenerate."),
                        io.Boolean.Input("keep_audio", default=True, tooltip="Keep the source PCM inside the interval. "
                                                                             "Ignored when new_line is connected."),
                        io.Audio.Input("new_line", optional=True,
                                       tooltip="A recording of a new line: it replaces the sound of the interval (PCM outside "
                                               "stays exact) and the picture (lips) is redrawn to it."),
                        io.Int.Input("prompt_line", default=0, min=0, max=100, optional=True, advanced=True,
                                     tooltip='0 uses the seconds above. N uses the time code of the N-th timed line of the '
                                             'prompt, for example [2.0-3.5s] "new words".'),
                        io.Combo.Input("line_fit", options=["cut", "stretch"], default="cut", optional=True, advanced=True,
                                       tooltip="cut keeps the recording's speed (trims a longer one, pads a shorter one "
                                               "with silence); stretch fits the whole recording, keeping pitch."),
                        io.String.Input("project_binding", optional=True, force_input=True,
                                        tooltip="Project Manager source and revision for this repair."),
                    ]),
                ], tooltip="Loop closes the clip into a seamless AV loop; Prepend generates what happens before it. "
                           "Both work from the decoded video and need no Source B."),
                io.String.Input("prompt", default="", multiline=True, dynamic_prompts=False,
                                tooltip="Describe the edited result. Blank keeps the source prompt."),
                io.Int.Input("seed", default=-1, min=-1, max=0xFFFFFFFFFFFFFFFF, tooltip="-1 keeps the source seed."),
                io.DynamicCombo.Input("options", display_name="Decoding", options=[
                    io.DynamicCombo.Option("Default", []), io.DynamicCombo.Option("Advanced", _decode_inputs())],
                    tooltip="Advanced exposes the video decoder and streaming."),
                io.Mask.Input("video_mask", optional=True,
                              tooltip="Video and audio: Regenerate redraws only this area; Follow mask also regenerates its sound."),
                MMH3.Input("packet_b", display_name="Source B", optional=True,
                           tooltip="Bridge two clips: the clip after the bridge. Video and audio: another take of this shot, at "
                                   "least as long as A, whose sound (H3 audio and PCM) to keep under a new picture."),
            ], outputs=[MMH3.Output("packet"), io.Video.Output("video")], enable_expand=True)

    @classmethod
    def execute(cls, packet, engine=None, mode="Video and audio", prompt="", seed=-1, options="Default", video_mask=None, packet_b=None):
        from comfy_execution.graph_utils import GraphBuilder
        from .node_support import ui
        mode = mode if isinstance(mode, dict) else {"mode": mode}
        options = options if isinstance(options, dict) else {"options": options}
        config = parse_engine_config(engine)
        from .anyflow2 import require_generation
        require_generation(config, "Edit")
        source = _packet(packet)
        selected = mode.get("mode")
        donor = selected == "Video and audio" and packet_b is not None
        if selected == "Video and audio":
            av_policy, delivery_policy, edit_label = _edit_policy(mode, video_mask=video_mask, donor=donor)
        if selected == "Bridge two clips" and packet_b is None:
            raise MMH3ResourceError("H3 Edit · Bridge two clips needs Source B: connect the clip that plays after the bridge, "
                                    "or choose Loop or Prepend to work with Source A alone.")
        if selected in ("Video and audio", "Repair interval") and source.get_primary("latent") is None:
            raise MMH3ResourceError(f"H3 Edit · {selected}: this packet has no H3 latent. Load an .mmh3 saved with Save "
                                    "archive on, or use Loop or Prepend, which work from the decoded video.")
        graph = GraphBuilder()
        engine_graph = _build_engine(graph, config, source.manifest.get("generation", {}).get("task", "t2va"))
        video_vae, audio_vae = engine_graph.video_vae, engine_graph.audio_vae
        operations = {"Bridge two clips": "two_clip_av_bridge", "Loop": "av_loop", "Prepend": "av_prepend"}
        bridge = selected in operations
        repair = selected == "Repair interval"
        if repair:
            prompt = prompt.strip() or source.manifest.get("generation", {}).get("prompt", "")
            seed = source.manifest.get("generation", {}).get("seed", 0) if seed == -1 else seed
            if mode.get("project_binding"):
                from .project_manager import ProjectManager
                manager = ProjectManager(folder_paths.get_input_directory(), folder_paths.get_output_directory())
                source = manager.bind_repair_draft(source, json.loads(mode["project_binding"]), prompt, seed)
            else:
                source = source.edit_metadata(prompt=prompt, seed=seed)
        if packet_b is not None and selected not in ("Bridge two clips", "Video and audio"):
            LOGGER.warning("H3 Edit: Source B is used only by Bridge two clips and Video and audio")
        if bridge:
            context = mode.get("context_frames", 39)
            # Loop bridges the clip's end to its own head; Prepend uses no A context, only the clip's head.
            context_a, context_b = {"Loop": (context, context), "Prepend": (0, context)}.get(
                selected, (mode.get("context_a", 39), mode.get("context_b", 39)))
            # The window opens with Source A context; the grid may round it up to 16 frames longer.
            prompt, timing_note = _retimed(prompt, context_a, context_a + mode.get("gap_frames", 46) + context_b,
                                           mode.get("prompt_timing", "new_part"))
            prepared = graph.node("MMH3TwoClipAVBridge", packet_a=source, packet_b=_packet(packet_b) if packet_b is not None else source,
                                  video_vae=video_vae, audio_vae=audio_vae, context_a=context_a, context_b=context_b,
                                  gap_frames=mode.get("gap_frames", 46), missing_audio=mode.get("missing_audio", "error"),
                                  loop=selected == "Loop")
            geometry = dict(width_override=prepared.out(4), height_override=prepared.out(5), frames_override=prepared.out(3))
        else:
            latent = source.primary("latent").materialize()
            donor_audio = ""
            delivery_fit = "cut" if repair or donor else _edit_delivery_fit(source)
            if donor:
                from .av_edit import transplant_packet_audio
                source, latent, donor_audio = transplant_packet_audio(source, latent, _packet(packet_b))
            if repair:
                from .segment_repair import check_repair_request
                line = mode.get("new_line")
                plan = dict(start_seconds=mode["start_seconds"], end_seconds=mode["end_seconds"], audio="new_line"
                            if line is not None else "preserve" if mode.get("keep_audio", True) else "regenerate")
                plan.update({"prompt_line": mode["prompt_line"]} if mode.get("prompt_line") else {})
                plan.update(dict(new_audio=line, line_fit=mode.get("line_fit") or "cut") if line is not None else {})
                check_repair_request(latent, prompt=prompt, **plan)  # interval, prompt line and recording, before models load
                prepared = graph.node("MMH3RepairSegmentPlan", packet=source, latent=latent, mode="replace",
                                      seam_width_frames=16, **plan, **({"audio_vae": audio_vae} if line is not None else {}))
            else:
                policy = dict(packet=source, latent=latent, **av_policy)
                if video_mask is not None:
                    policy["video_mask"] = video_mask
                prepared = graph.node("MMH3AVEditPolicy", **policy)
            generation = source.manifest.get("generation", {})
            geometry = {}
            for name in ("width", "height", "frames"):
                try:
                    geometry[f"{name}_override"] = int(generation.get(name) or 0)
                except (TypeError, ValueError):
                    geometry[f"{name}_override"] = 0
        condition = graph.node("MMH3H3AutoCondition", packet=prepared.out(0), clip=engine_graph.clip, video_vae=video_vae,
                               audio_vae=audio_vae, prompt_override=prompt.strip(), seed_override=int(seed), **geometry)
        sampled = _sample(graph, engine_graph, condition.out(0), condition.out(2), prepared.out(1))
        restored = graph.node("MMH3AVProtectionRestore", protected_source=prepared.out(1), sampled=sampled)
        separated = graph.node("MMH3H3AVSeparate", av_latent=restored.out(0))
        audio = graph.node("VAEDecodeAudio", samples=separated.out(1), vae=audio_vae).out(0)
        result_packet = prepared.out(0)
        if not bridge:
            soundtrack = (source.get_primary("audio") or source.get_primary("video")) if repair else None
            delivered = graph.node("MMH3AVEditAudio", packet=prepared.out(0), decoded_audio=audio,
                                   delivery_policy="repair_interval" if repair else delivery_policy, audio_fit=delivery_fit,
                                   audio_source=soundtrack["id"] if soundtrack else donor_audio or "auto")
            audio, result_packet = delivered.out(0), delivered.out(1)
        operation = operations.get(selected, "independent_av_edit")
        origin = "derived"
        if repair:
            from .h3_contract import h3_latent_contract_from_resource
            operation = "segment_repair"
            # The new sample and protected cells share the original native AV grid.
            if h3_latent_contract_from_resource(source.get_primary("latent"))["origin"] == "sampler_output":
                origin = "sampler_output"
        result, video = _decode_and_pack(graph, engine_graph, packet=result_packet, latent=restored.out(0), audio=audio,
                                         operation=operation, info=prepared.out(2), latent_origin=origin,
                                         # MMH3BridgeMiddle recomposes decoded frames: it needs the full IMAGE batch.
                                         options={**(options or {}), "streaming": "off"} if bridge else options)
        if bridge:
            # Bridge delivers the middle, Loop clip + middle, Prepend middle + clip. The packet keeps the
            # bridge timeline as primary and stores the delivered video so Save can write it.
            delivered = graph.node("MMH3BridgeMiddle", video=video, bridge_info_json=prepared.out(2), packet=result,
                                   **({"source": source} if selected != "Bridge two clips" else {}))
            video, result = delivered.out(0), delivered.out(1)
        label = ("Bridge" if selected == "Bridge two clips" else selected) if bridge else (
            "Repair interval" + (" · new line" if mode.get("new_line") is not None else "")) if repair else (
            "Edit · " + edit_label + (" · stretched to the clip" if delivery_fit == "stretch" and av_policy["preserve_audio"]
                                      and delivery_policy != "decoded_latent" else "")
            + (" · decoded H3 audio" if delivery_policy == "decoded_latent" else ""))
        if bridge and timing_note:
            label += " · " + timing_note
        return io.NodeOutput(result, video, expand=graph.finalize(), ui=ui.PreviewText(_summary(engine_graph, label)))


class MMH3H3Control(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        def window():
            return [io.Float.Input("start_percent", default=0.0, min=0.0, max=1.0, step=0.01, advanced=True),
                    io.Float.Input("end_percent", default=1.0, min=0.0, max=1.0, step=0.01, advanced=True),
                    io.Combo.Input("temporal_policy", options=["strict", "trim", "pad_hold_last"], default="trim", advanced=True,
                                   tooltip="trim shortens a longer control video; pad_hold_last repeats its last frame; strict requires an exact length.")]
        return io.Schema(node_id="MMH3H3Control", display_name="H3 Control", category=CATEGORY + "/Control",
            essentials_category="MMH3", search_aliases=["controlnet", "pose control", "depth control", "inpaint"],
            description="Guide the next Generate, Continue or Refine with a pose/depth/edge video, or regenerate a masked area. "
                        "Connect a preprocessed control video; the packet keeps it with the result.",
            inputs=[MMH3.Input("packet"),
                io.DynamicCombo.Input("mode", display_name="Control", options=[
                    io.DynamicCombo.Option("Structure", [
                        io.Combo.Input("control_kind", display_name="Type", options=["pose", "depth", "canny", "hed", "mlsd"], default="pose",
                                       tooltip="Must match how the control video was made (e.g. a DWPose or depth preprocessor)."),
                        io.Float.Input("strength", default=1.0, min=0.0, max=10.0, step=0.05)] + window()),
                    io.DynamicCombo.Option("Inpaint", [
                        io.Float.Input("strength", default=1.0, min=0.0, max=10.0, step=0.05)] + window()),
                    io.DynamicCombo.Option("Off", []),
                ], tooltip="Inpaint regenerates the white area of the mask over the packet video. Off removes control from the packet."),
                io.Combo.Input("control_checkpoint", display_name="Control model", options=["Auto"] + available_h3_fun_checkpoints(folder_paths), default="Auto",
                               advanced=True, tooltip="Auto selects an installed H3 Fun Control checkpoint, preferring INT8 ConvRot."),
                io.MultiType.Input("control_video", types=[io.Image, io.Video], optional=True,
                                   tooltip="Structure: preprocessed control frames. Inpaint: optional pose guidance."),
                io.Mask.Input("mask", optional=True, tooltip="Inpaint: white = regenerate."),
                io.MultiType.Input("source_video", types=[io.Image, io.Video], optional=True,
                                   tooltip="Inpaint: video to edit. Blank uses the packet's video."),
            ], outputs=[MMH3.Output("packet")])

    @classmethod
    def execute(cls, packet, mode="Structure", control_checkpoint="Auto", control_video=None, mask=None, source_video=None):
        from .control_contract import build_control_configuration, set_control_configuration
        from .h3_resource_semantics import find_control_resource, make_control_resource_contract
        from .node_support import ui
        mode = mode if isinstance(mode, dict) else {"mode": mode}
        value = _packet(packet)
        selected = mode.get("mode", "Structure")
        if selected == "Off":
            return io.NodeOutput(value.set_extension_value("mmh3_media", "control", None), ui=ui.PreviewText("Control off"))
        checkpoint = select_control_checkpoint(control_checkpoint)
        algorithm = "fun_controlnet_union_bf16" if "bf16" in checkpoint.lower() else "fun_controlnet_union_int8_convrot"
        inpaint = selected == "Inpaint"
        kind = "inpaint" if inpaint else mode.get("control_kind", "pose")
        ids = {}
        if control_video is not None:
            value, ids["control_video_resource_id"] = _put_control(value, _as_video(control_video), "control_video", "pose" if inpaint else kind)
        elif not inpaint:
            existing = find_control_resource(value, "control_video")
            if existing is None:
                raise MMH3ResourceError("Connect a control video for Structure control")
            ids["control_video_resource_id"] = existing["id"]
        if inpaint:
            if mask is None:
                raise MMH3ResourceError("Inpaint control needs a mask (white = regenerate)")
            if source_video is None:
                resource = value.get_primary("video")
                if resource is None:
                    raise MMH3ResourceError("Inpaint control needs a source video or a packet with a video")
                source_video = value.ref(resource["id"]).materialize()
            value, ids["inpaint_source_resource_id"] = _put_control(value, _as_video(source_video), "inpaint_source")
            value, ids["mask_resource_id"] = value.put_with_id(mask, kind="mask", role="control", name="Inpaint mask",
                tags=["inpaint-mask", "white-regenerate"], descriptor={"tensor": {"shape": list(mask.shape), "dtype": str(mask.dtype)}},
                extensions={"minimax_h3": {"control": make_control_resource_contract(usage="mask")}}, record_history=False)
        references = bool(value.filter_resource_refs(role="reference"))
        config = build_control_configuration(
            requested_algorithm=algorithm, control_kind=kind, strength=mode.get("strength", 1.0),
            start_percent=mode.get("start_percent", 0.0), end_percent=mode.get("end_percent", 1.0),
            temporal_policy=mode.get("temporal_policy", "trim"), reference_composition=references and not inpaint,
            preprocessor_name="" if inpaint and "control_video_resource_id" not in ids else f"external_{'pose' if inpaint else kind}",
            **ids)
        value = set_control_configuration(value, config).set_extension_value("minimax_h3", "control_checkpoint", checkpoint)
        summary = f"{kind} control · strength {config.strength:g} · {PurePosixPath(checkpoint.replace(chr(92), '/')).name}"
        return io.NodeOutput(value, ui=ui.PreviewText(summary))


def _as_video(value):
    """IMAGE frames become a 24 fps VIDEO resource; VIDEO passes through."""
    if hasattr(value, "get_components"):
        return value
    from fractions import Fraction
    from .node_support import InputImpl, Types
    return InputImpl.VideoFromComponents(Types.VideoComponents(images=value, audio=None, frame_rate=Fraction(24, 1)))


def _put_control(packet, video, usage, control_kind=None):
    from .h3_resource_semantics import make_control_resource_contract
    from .media_metadata import describe_media_payload
    from .resource_model import descriptor_from_media_metadata
    return packet.put_with_id(video, kind="video", role="control" if usage == "control_video" else "context",
        name=f"{control_kind or usage} control video" if usage == "control_video" else "Inpaint source video",
        tags=[usage.replace("_", "-")], descriptor=descriptor_from_media_metadata("video", describe_media_payload(video, "video")),
        extensions={"minimax_h3": {"control": make_control_resource_contract(usage=usage, control_kind=control_kind)}},
        record_history=False)


class MMH3H3Redecode(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        from .video_output import trt_decoder_options
        return io.Schema(node_id="MMH3H3Redecode", display_name="H3 Re-decode Latent", category=CATEGORY + "/Generate",
            essentials_category="MMH3", search_aliases=["final decode", "decode without resampling"],
            description="Re-decode a saved H3 latent without running the sampler again. Existing packet audio is reused.",
            inputs=[MMH3.Input("packet"),
                    io.Combo.Input("video_vae_name", display_name="Video VAE", options=["Auto", "Sol Auto"] + folder_paths.get_filename_list("vae"), default="Auto",
                                   tooltip="Auto picks the H3 video VAE in models/vae; Sol Auto uses an installed Sol decoder."),
                    io.Combo.Input("decode_mode", display_name="Video decoder", options=["vae", "draft", "trt"], default="vae",
                                   tooltip="vae for the final file; draft previews quickly with TAEH3; trt uses a compiled TensorRT decoder."),
                    io.Combo.Input("trt_decoder", options=trt_decoder_options(), default="auto", advanced=True,
                                   tooltip="Compiled TensorRT decoder for the trt decoder. auto needs exactly one installed decoder engine."),
                    io.Combo.Input("streaming", options=["auto", "off", "stream"], default="auto", advanced=True,
                                   tooltip="stream decodes window by window to save memory; auto streams draft and trt clips longer than 72 frames."),
                    io.Audio.Input("audio", optional=True, tooltip="Blank reuses the packet audio, or decodes the latent audio if there is none.")],
            outputs=[MMH3.Output("packet"), io.Video.Output("video")], enable_expand=True)

    @classmethod
    def execute(cls, packet, video_vae_name="Auto", decode_mode="vae", trt_decoder="auto", streaming="auto", audio=None):
        from comfy_execution.graph_utils import GraphBuilder
        from .h3 import split_h3_av_latent
        from .h3_contract import h3_latent_contract_from_resource
        value = _packet(packet)
        latent = value.get_primary("latent")
        if latent is None:
            raise MMH3ResourceError("This packet has no H3 latent to re-decode. Load the .mmh3 written by MMH3 Save Result "
                                    "with Save archive on.")
        audio_resource = value.get_primary("audio")
        if audio is None and audio_resource is not None:
            audio = value.ref(audio_resource["id"]).materialize()
        graph = GraphBuilder()
        video_latent, audio_latent = split_h3_av_latent(value.ref(latent["id"]).materialize())
        from .engine_features import decoder_graph
        if video_vae_name == 'Sol Auto':
            decoder = decoder_graph(graph, None, {'decoder_vae_name': 'Sol Auto'})
        else:
            vae_name = select_asset("vae", video_vae_name, ("minimax", "h3", "video"), ("audio",))
            vae = graph.node("VAELoader", vae_name=vae_name)
            decoder = graph.node('MMH3H3DecoderInfo', vae=vae.out(0), weights=vae_name).out(0)
        if audio is None:
            audio_name = select_asset("vae", "Auto", ("minimax", "h3", "audio"))
            audio_vae = graph.node("VAELoader", vae_name=audio_name)
            audio = graph.node("VAEDecodeAudio", samples=audio_latent, vae=audio_vae.out(0)).out(0)
        decoded = graph.node("MMH3H3DecodeVideo", samples=video_latent, vae=decoder, audio=audio,
                             decode_mode=decode_mode, trt_decoder=trt_decoder, streaming=streaming)
        packed = graph.node("MMH3PackH3Result", packet=value, video=decoded.out(0), audio=audio,
                            operation="redecode", mode=decode_mode, status="Decoded existing latent without sampling",
                            process_info_json="{}", latent_origin=h3_latent_contract_from_resource(latent)["origin"])
        return io.NodeOutput(packed.out(0), decoded.out(0), expand=graph.finalize())
