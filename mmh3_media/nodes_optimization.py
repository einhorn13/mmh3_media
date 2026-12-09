from __future__ import annotations

import json
import os
from .sampling_runtime import sampler_options, scheduler_options, scheduler_sigmas


from .node_support import CATEGORY, MMH3, io, folder_paths
from .errors import MMH3ResourceError
from .fasth3_omniref import FASTH3_OMNIREF_CHECKPOINTS
from .validation_policy import ValidationPolicyFingerprint, current_policy
from .optimization_contract import (
    record_optimization, require_unoptimized_sampling_model,
    resolve_sampling_profile, validate_optimization_application,
)
from .model_optimizations import (
    build_model_optimization_expansion,
    build_model_optimization_plan,
)
from .sampling_presets import (
    build_sampling_preset,
)
from .vdn_optimization import (
    VDN_ATTENTION_BACKENDS,
    VDN_BRANCH_WEIGHT_MODES,
    VDN_DEFAULT_CHECKPOINT,
    vdn_checkpoint_options,
    VDN_LORA_MODES,
    VDN_NODE_ID,
    VDN_RETAIN_BUFFER_MODES,
    apply_external_vdn,
    build_vdn_settings,
)
from .sla_optimization import (
    H3_SLA_BLOCK_SIZES,
    H3_SLA_DENSE_BACKENDS,
    H3_SLA_NODE_ID,
    apply_external_h3_sla,
)



class MMH3H3VDNApply(ValidationPolicyFingerprint, io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MMH3H3VDNApply",
            display_name="MMH3 VDN-H3 Apply",
            category=CATEGORY + "/Advanced", is_dev_only=True,
            description=(
                "Fail-closed adapter for Saganaki22/ComfyUI-VDN-H3 ApplyVDNH3. "
                "Supports FL2VA and Ref2VA packed layouts; validates the external node contract before patching."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Combo.Input("task_family", options=["fl2va", "ref2va"], default="fl2va"),
                io.Combo.Input(
                    "vdn_checkpoint",
                    options=vdn_checkpoint_options(),
                    default=VDN_DEFAULT_CHECKPOINT,
                    tooltip="Auto selects a compatible installed VDN stage; or choose a discovered models/vdn directory explicitly.",
                ),
                io.Boolean.Input("apply_turbo_adapter", default=True),
                io.Float.Input("strength", default=1.0, min=0.0, max=2.0, step=0.05),
                io.Combo.Input("lora_mode", options=list(VDN_LORA_MODES), default="merge"),
                io.Combo.Input("branch_weights", options=list(VDN_BRANCH_WEIGHT_MODES), default="auto"),
                io.Combo.Input("retain_buffers", options=list(VDN_RETAIN_BUFFER_MODES), default="auto"),
                io.Combo.Input("attention_backend", options=list(VDN_ATTENTION_BACKENDS), default="grouped"),
                io.Boolean.Input("verbose", default=False),
                io.String.Input("sampling_profile_json", default="", multiline=True, advanced=True),
            ],
            outputs=[
                io.Model.Output("model"),
                io.String.Output("execution_profile_json"),
                io.String.Output("status"),
            ],
        )

    @classmethod
    def execute(
        cls, model, task_family: str, vdn_checkpoint: str, apply_turbo_adapter: bool,
        strength: float, lora_mode: str, branch_weights: str, retain_buffers: str,
        attention_backend: str, verbose: bool, sampling_profile_json: str = "",
    ) -> io.NodeOutput:
        settings = build_vdn_settings(
            task_family=task_family, checkpoint=vdn_checkpoint,
            apply_turbo_adapter=apply_turbo_adapter, strength=strength,
            lora_mode=lora_mode, branch_weights=branch_weights,
            retain_buffers=retain_buffers, attention_backend=attention_backend, verbose=verbose,
        )
        try:
            sampling_profile = json.loads(sampling_profile_json) if sampling_profile_json.strip() else None
        except json.JSONDecodeError as exc:
            raise MMH3ResourceError(f"VDN-H3 sampling_profile_json is not valid JSON: {exc}") from exc
        try:
            import nodes as comfy_nodes  # type: ignore
        except ImportError as exc:
            raise MMH3ResourceError("ComfyUI runtime nodes registry is unavailable") from exc
        node_class = getattr(comfy_nodes, "NODE_CLASS_MAPPINGS", {}).get(VDN_NODE_ID)
        patched, profile, status = apply_external_vdn(model, node_class, settings, sampling_profile)
        return io.NodeOutput(patched, json.dumps(profile, ensure_ascii=False, indent=2), status)


class MMH3H3SLAApply(ValidationPolicyFingerprint, io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MMH3H3SLAApply",
            display_name="MMH3 H3 SLA Apply (PlagueKind v1.3.6)",
            category=CATEGORY + "/Advanced", is_dev_only=True,
            description=(
                "Fail-closed F07 adapter for PlagueKind H3SLAAttention v1.3.6. "
                "Verifies the external schema and the materialized ModelPatcher hooks before sampling."
            ),
            inputs=[
                io.Model.Input("model"),
                io.Float.Input("sparsity_ratio", default=0.90, min=0.0, max=0.95, step=0.05),
                io.Combo.Input("block_size", options=list(H3_SLA_BLOCK_SIZES), default="64"),
                io.Int.Input("min_seq_len", default=4096, min=0, max=1_000_000, step=1024),
                io.Int.Input("dense_last_steps", default=1, min=0, max=8),
                io.Boolean.Input("protect_audio", default=True),
                io.Boolean.Input("enabled", default=True),
                io.String.Input("dense_steps", default="0"),
                io.Combo.Input("dense_backend", options=list(H3_SLA_DENSE_BACKENDS), default="comfy_kitchen"),
                io.Boolean.Input("disable_fp16_accum", default=True),
                io.Boolean.Input("stabilize_motion", default=True),
            ],
            outputs=[
                io.Model.Output("model"),
                io.String.Output("execution_profile_json"),
                io.String.Output("status"),
            ],
        )

    @classmethod
    def execute(
        cls,
        model,
        sparsity_ratio: float,
        block_size: str,
        min_seq_len: int,
        dense_last_steps: int,
        protect_audio: bool,
        enabled: bool,
        dense_steps: str,
        dense_backend: str,
        disable_fp16_accum: bool,
        stabilize_motion: bool,
    ) -> io.NodeOutput:
        if not enabled:
            patched, profile, status = apply_external_h3_sla(
                model,
                None,
                sparsity_ratio=sparsity_ratio,
                block_size=block_size,
                min_seq_len=min_seq_len,
                dense_last_steps=dense_last_steps,
                protect_audio=protect_audio,
                enabled=False,
                dense_steps=dense_steps,
                dense_backend=dense_backend,
                disable_fp16_accum=disable_fp16_accum,
                stabilize_motion=stabilize_motion,
            )
            return io.NodeOutput(patched, json.dumps(profile, ensure_ascii=False, indent=2), status)
        try:
            import nodes as comfy_nodes  # type: ignore
        except ImportError as exc:
            raise MMH3ResourceError("ComfyUI runtime nodes registry is unavailable") from exc
        node_class = getattr(comfy_nodes, "NODE_CLASS_MAPPINGS", {}).get(H3_SLA_NODE_ID)
        if node_class is None:
            raise MMH3ResourceError(
                "H3SLAAttention is missing; install/update PlagueKind Nodes to v1.3.6"
            )
        patched, profile, status = apply_external_h3_sla(
            model,
            node_class,
            sparsity_ratio=sparsity_ratio,
            block_size=block_size,
            min_seq_len=min_seq_len,
            dense_last_steps=dense_last_steps,
            protect_audio=protect_audio,
            enabled=enabled,
            dense_steps=dense_steps,
            dense_backend=dense_backend,
            disable_fp16_accum=disable_fp16_accum,
            stabilize_motion=stabilize_motion,
        )
        return io.NodeOutput(patched, json.dumps(profile, ensure_ascii=False, indent=2), status)


class MMH3H3FP16AccumulationPatch(ValidationPolicyFingerprint, io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MMH3H3FP16AccumulationPatch",
            display_name="MMH3 H3 FP16 Accumulation Patch",
            category=CATEGORY + "/Advanced", is_dev_only=True,
            description="Scope FP16 accumulation to one MODEL sampling lifecycle.",
            inputs=[
                io.Model.Input("model"),
                io.Boolean.Input("enabled", default=True),
            ],
            outputs=[io.Model.Output("model")],
        )

    @classmethod
    def execute(cls, model, enabled: bool) -> io.NodeOutput:
        import torch
        from comfy.patcher_extension import CallbacksMP  # type: ignore

        validate_optimization_application(model, fp16="enabled" if enabled else "disabled")
        backend = torch.backends.cuda.matmul
        if not hasattr(backend, "allow_fp16_accumulation"):
            raise MMH3ResourceError("FP16 accumulation requires a PyTorch build that exposes allow_fp16_accumulation")
        patched = model.clone()
        saved: list[bool] = []

        def before_run(*_args, **_kwargs):
            saved.append(bool(backend.allow_fp16_accumulation))
            backend.allow_fp16_accumulation = bool(enabled)

        def after_run(*_args, **_kwargs):
            if saved:
                backend.allow_fp16_accumulation = saved.pop()

        patched.add_callback(CallbacksMP.ON_PRE_RUN, before_run)
        patched.add_callback(CallbacksMP.ON_CLEANUP, after_run)
        record_optimization(patched, fp16="enabled" if enabled else "disabled")
        return io.NodeOutput(patched)


class MMH3H3SageAttentionPatch(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MMH3H3SageAttentionPatch", display_name="H3 SageAttention composition",
            category=CATEGORY + "/Advanced", is_dev_only=True,
            inputs=[io.Model.Input("model"), io.String.Input("sage_attention"),
                io.Boolean.Input("allow_compile", default=False),
                io.Boolean.Input("preserve_strategy", default=True)], outputs=[io.Model.Output("model")])

    @classmethod
    def execute(cls, model, sage_attention, allow_compile=False, preserve_strategy=True):
        import nodes
        from .sage_optimization import apply_sage_attention
        provider = (nodes.NODE_CLASS_MAPPINGS.get("PathchSageAttentionKJ")
                    or nodes.NODE_CLASS_MAPPINGS.get("PatchSageAttentionKJ"))
        if provider is None:
            raise MMH3ResourceError("SageAttention requires ComfyUI-KJNodes and the sageattention package")
        return io.NodeOutput(apply_sage_attention(model, provider, sage_attention, allow_compile, preserve_strategy))


class MMH3H3OptimizationRecord(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MMH3H3OptimizationRecord", category=CATEGORY + "/Advanced", is_dev_only=True,
            inputs=[io.Model.Input("model"), io.String.Input("attention_mode"),
                    io.String.Input("fp16_accumulation")],
            outputs=[io.Model.Output("model")],
        )

    @classmethod
    def execute(cls, model, attention_mode: str, fp16_accumulation: str):
        patched = model.clone()
        record_optimization(patched, attention_mode, fp16_accumulation)
        return io.NodeOutput(patched)


def _recipe_lora_names(value):
    """Adapter filenames anywhere in a preset recipe, including task overrides and extras."""
    if isinstance(value, dict):
        return [n for key, item in value.items() for n in
                ([item] if key in {"recommended_lora", "name"} and isinstance(item, str)
                 else list(item) if key == "alternative_loras" and isinstance(item, list)
                 else _recipe_lora_names(item))]
    if isinstance(value, list):
        return [n for item in value for n in _recipe_lora_names(item)]
    return []


def _selection_lora_names(text):
    try:
        return [str(entry.get("name")) for entry in json.loads(text).get("loras", []) if isinstance(entry, dict)]
    except (TypeError, ValueError, AttributeError):
        return []


def lora_file_stamps(names):
    """Filesystem identity of installed LoRAs whose basename matches one of ``names``."""
    wanted = {str(n).replace("\\", "/").rsplit("/", 1)[-1].lower() for n in names if n}
    result = []
    for name in folder_paths.get_filename_list("loras") if wanted else []:
        if name.replace("\\", "/").rsplit("/", 1)[-1].lower() not in wanted:
            continue
        path = folder_paths.get_full_path("loras", name)
        try:
            stat = os.stat(path) if path else None
            result.append((name, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino) if stat else (name, None))
        except OSError:
            result.append((name, None))
    return sorted(result)


class MMH3H3TurboLoRAs(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MMH3H3TurboLoRAs", display_name="Load LoRAs", category=CATEGORY + "/Generate",
            description="Add LoRA files and strengths with + Add LoRA. Sampling or Refine Source LoRAs loads the ordered model-only list. Custom replaces preset LoRAs; Extension adds to them; Auto preserves the preset/source. Actual files and strengths are recorded in MMH3.",
            inputs=[io.Combo.Input("mode", display_name="LoRA mode", options=["auto", "custom", "extension", "disabled"], default="auto", tooltip="auto: use preset/source LoRAs. custom: replace preset LoRAs with your selection. extension: keep preset LoRAs and add your selection. disabled: no preset LoRAs."),
                io.String.Input("lora_entries_json", default="[]", multiline=True, advanced=True,
                                tooltip="Ordered list managed by the Load LoRAs editor."),
                io.Combo.Input("lora_catalog", options=["None"] + folder_paths.get_filename_list("loras"), default="None", advanced=True,
                               tooltip="Installed filename catalog for the searchable editor."),
            ],
            outputs=[io.String.Output("turbo_loras_json", display_name="LoRAs")])

    @classmethod
    def fingerprint_inputs(cls, lora_entries_json="[]", **_kwargs):
        # Replacing a selected file under the same name must reload it downstream.
        try:
            entries = json.loads(lora_entries_json)
        except (TypeError, ValueError):
            return []
        return lora_file_stamps([e.get("name") for e in entries if isinstance(e, dict)] if isinstance(entries, list) else [])

    @classmethod
    def execute(cls, mode="auto", lora_entries_json="[]", lora_catalog="None"):
        from .turbo_loras import build_lora_selection
        config = build_lora_selection(mode, lora_entries_json)
        return io.NodeOutput(config)


def fasth3_v2_checkpoint_options():
    from .fasth3_v2 import is_fasth3_v2_checkpoint
    return [name for name in folder_paths.get_filename_list("diffusion_models") if is_fasth3_v2_checkpoint(name)] or ["(install FastH3 V2 Comfy checkpoint)"]


class MMH3FastH3V2Model(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MMH3FastH3V2Model", display_name="H3 FastH3 V2 Model",
            category=CATEGORY + "/Advanced", is_dev_only=True,
            description="Load a complete FastH3 V2 Comfy checkpoint and validate all 50 VSA gates. Use FastH3 V2 Sampling for text-to-audio-video. No base-model LoRA substitution.",
            inputs=[io.Combo.Input("checkpoint", options=fasth3_v2_checkpoint_options())],
            outputs=[io.Model.Output("model")])

    @classmethod
    def execute(cls, checkpoint):
        from .fasth3_v2 import load_fasth3_v2
        return io.NodeOutput(load_fasth3_v2(checkpoint))


class MMH3FastH3OmniRefModel(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        files = folder_paths.get_filename_list("diffusion_models")
        choices = [name for checkpoint in FASTH3_OMNIREF_CHECKPOINTS for name in files
                   if name.replace("\\", "/").rsplit("/", 1)[-1].lower() == checkpoint]
        return io.Schema(node_id="MMH3FastH3OmniRefModel", display_name="H3 FastH3 OmniRef Model",
            category=CATEGORY + "/Advanced", is_dev_only=True,
            description="Load the complete FastH3 OmniRef Ref2VA checkpoint and validate its native joint audio-video heads and VSA gates. Connect to H3 Sampling and select FastH3 OmniRef - 8 steps.",
            inputs=[io.Combo.Input("checkpoint", options=choices or ["(install FastH3 OmniRef Comfy checkpoint)"])],
            outputs=[io.Model.Output("model")])

    @classmethod
    def execute(cls, checkpoint):
        from .fasth3_omniref import load_fasth3_omniref
        return io.NodeOutput(load_fasth3_omniref(checkpoint))


class MMH3H3SamplingPreset(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        import folder_paths
        return io.Schema(
            node_id="MMH3H3SamplingPreset",
            display_name="H3 Sampling",
            category=CATEGORY + "/Generate",
            description="Select a sampling recipe; matching Turbo/FastH3 loading and actual adapter provenance follow automatically. Connect the unpatched H3 base model. An optional Load LoRAs block replaces or extends automatic adapters.",
            inputs=[
                io.DynamicCombo.Input(
                    "profile",
                    display_name="Preset",
                    options=[
                        io.DynamicCombo.Option("Turbo - 4 steps", []),
                        io.DynamicCombo.Option("Standard - 20 steps", []),
                        io.DynamicCombo.Option("Turbo - 8 steps", []),
                        io.DynamicCombo.Option("FastH3 V2 - 8 steps", []),
                        io.DynamicCombo.Option("FastH3 OmniRef - 8 steps", []),
                        io.DynamicCombo.Option("Taomate - 3 steps (experimental)", []),
                        io.DynamicCombo.Option("Taomate - 6 steps (experimental)", []),
                        io.DynamicCombo.Option("Taomate Ref2VA - 8 steps (experimental)", []),
                        io.DynamicCombo.Option("Einhorn - 6 steps", []),
                        io.DynamicCombo.Option("TurboH3 I2VA - 4 steps", []),
                        io.DynamicCombo.Option("AnyFlow 2.0 - 4 steps", []),
                        io.DynamicCombo.Option("H3 Express Fast + LynnReal", []),
                        io.DynamicCombo.Option("H3 Express Fast + SMD + LynnReal", []),
                        io.DynamicCombo.Option("VDN-H3 DMD - 8 steps (experimental)", []),
                        io.DynamicCombo.Option("VDN-H3 Stage-B - 50 steps (experimental)", []),
                        io.DynamicCombo.Option("FastH3 dense - 6 steps (experimental)", [
                            io.Combo.Input("lora_name", options=["(select converted dense LoRA)"] + folder_paths.get_filename_list("loras"),
                                           tooltip="Select lora_convert_h3 output from dense-datafree, adaln=drop. Never select a converted VSA student. The converter does not certify training provenance."),
                        ]),
                        io.DynamicCombo.Option(
                            "Custom",
                            [
                                io.Int.Input("steps", display_name="Steps", default=20, min=1, max=100),
                                io.Float.Input("video_shift", display_name="Video shift", default=12.0, min=0.0, max=30.0, step=0.1, advanced=True),
                                io.Float.Input("audio_shift", display_name="Audio shift", default=3.0, min=0.0, max=30.0, step=0.1, advanced=True),
                                io.Combo.Input("sampler", display_name="Sampler", options=sampler_options(), default="res_multistep", tooltip="Registered ComfyUI samplers. res_2s requires RES4LYF with beta samplers enabled; validate joint AV quality separately."),
                                io.Combo.Input("scheduler", display_name="Scheduler", options=scheduler_options(), default="simple"),
                            ],
                        ),
                    ],
                ),
                io.Combo.Input("task_family", display_name="Task family", options=["fl2va", "ref2va"], default="fl2va"),
                io.Model.Input("model", tooltip="Connect an unpatched base MODEL or the dedicated FastH3 V2/OmniRef checkpoint loader for the matching preset. Connect MODEL to Optimizations and applied_loras_json to Pack."),
                io.String.Input("turbo_loras_json", display_name="LoRAs", default="", optional=True, force_input=True, tooltip="Connect Load LoRAs to select your own adapter files and strengths."),
                MMH3.Input("source_packet", optional=True, tooltip="Inherit the recorded source LoRA stack. Auto restores it; extension appends entries; custom/disabled replace/drop acceleration while keeping creative LoRAs. Sampling settings still come from the selected profile."),
                io.Clip.Input("source_clip", optional=True, tooltip="Base CLIP for inherited text-encoder LoRAs. Use the CLIP output for conditioning."),
            ],
            outputs=[
                io.String.Output("sampling_profile_json"),
                io.Int.Output("steps"),
                io.Float.Output("video_shift"),
                io.Float.Output("audio_shift"),
                io.Combo.Output("sampler_name"),
                io.Combo.Output("scheduler"),
                io.Model.Output("model"),
                io.String.Output("applied_loras_json"),
                io.Clip.Output("clip"),
            ],
        )

    @classmethod
    def fingerprint_inputs(cls, profile=None, turbo_loras_json=None, **_kwargs):
        # A replaced LoRA must invalidate ComfyUI's node cache even when its
        # filename and widget values stay the same. Only files this recipe can
        # load are checked, so adding an unrelated LoRA keeps the model cached.
        # A linked LoRA list is absent here; Load LoRAs fingerprints its own files.
        from .sampling_presets import PROFILE_PRESETS, TURBO_RECIPES, UI_PROFILE_NAMES
        selected = profile if isinstance(profile, dict) else {"profile": profile}
        label = UI_PROFILE_NAMES.get(selected.get("profile"), selected.get("profile"))
        names = [selected.get("lora_name")] + _recipe_lora_names(PROFILE_PRESETS.get(label)) + _recipe_lora_names(TURBO_RECIPES.get(label))
        if isinstance(turbo_loras_json, str):
            names += _selection_lora_names(turbo_loras_json)
        return (current_policy(), lora_file_stamps(names))

    @classmethod
    def execute(
        cls,
        profile: dict | str,
        task_family: str,
        model,
        turbo_loras_json: str = "",
        source_packet=None,
        source_clip=None,
    ) -> io.NodeOutput:
        if model is None:
            raise MMH3ResourceError("H3 Sampling requires the unpatched base MODEL input")
        already_patched = bool(getattr(model, "patches", None) or getattr(model, "object_patches", None))
        if already_patched:
            import logging
            logging.getLogger(__name__).warning("H3 Sampling received an already patched model; attempting the selected recipe")
        require_unoptimized_sampling_model(model)
        selected = profile if isinstance(profile, dict) else {"profile": profile}
        label = str(selected.get("profile") or "Turbo - 4 steps")
        from .sampling_presets import UI_PROFILE_NAMES
        preset = build_sampling_preset(
            profile=UI_PROFILE_NAMES.get(label, label),
            task_family=task_family,
            custom_steps=int(selected.get("steps", 20)),
            custom_video_shift=float(selected.get("video_shift", 12.0)),
            custom_audio_shift=float(selected.get("audio_shift", 3.0)),
            custom_sampler=str(selected.get("sampler", "res_multistep")),
            custom_scheduler=str(selected.get("scheduler", "simple")),
        )
        from .fasth3 import FASTH3_PROFILE, apply_fasth3
        from .fasth3_omniref import FASTH3_OMNIREF_PROFILE, FASTH3_OMNIREF_SOURCE, apply_fasth3_omniref_recipe
        omniref_source = getattr(model, "get_attachment", lambda key: None)(FASTH3_OMNIREF_SOURCE)
        if preset.profile == FASTH3_OMNIREF_PROFILE and not omniref_source:
            raise MMH3ResourceError("FastH3 OmniRef Sampling requires H3 FastH3 OmniRef Model")
        if omniref_source and preset.profile != FASTH3_OMNIREF_PROFILE:
            raise MMH3ResourceError("Select FastH3 OmniRef - 8 steps for the OmniRef checkpoint")
        applied_loras = []
        info = preset.to_dict()
        if already_patched:
            info["external_patches_present"] = True
            info["runtime_validated"] = False
            info["warnings"] = ["Model had existing patches whose provenance is not known to H3 Sampling"]
        def required_adapter(load, label):
            # A selected recipe without its adapter is a different, unvalidated
            # trajectory: stop instead of sampling the base model with it.
            try:
                return load()
            except OSError as exc:
                raise MMH3ResourceError(f"{label} could not be read: {exc}") from exc
            except MMH3ResourceError as exc:
                raise MMH3ResourceError(f"{label}: {exc}") from exc
        from .turbo_loras import parse_turbo_loras, turbo_lora_mode
        turbo_selection = parse_turbo_loras(turbo_loras_json)
        lora_mode = turbo_lora_mode(turbo_loras_json)
        from .sampling_presets import ANYFLOW2_PROFILE
        if preset.profile == ANYFLOW2_PROFILE and (source_packet is not None or lora_mode not in {"auto", "extension"}):
            raise MMH3ResourceError("AnyFlow 2.0 requires its basis-head LoRA. Choose Auto or Extension without a source LoRA stack.")
        from .fasth3_v2 import FASTH3_V2_PROFILE, FASTH3_V2_SOURCE, apply_fasth3_v2_recipe
        from .sampling_presets import TURBOH3_PROFILE
        if preset.profile == TURBOH3_PROFILE and (source_packet is not None or turbo_selection):
            import logging
            # Its AdaLN table is baked for 4 euler steps at shift 12/3; a Turbo LoRA would distill it twice.
            logging.getLogger(__name__).warning("TurboH3 is a complete DMD checkpoint; added or inherited LoRAs may be incompatible")
        inherit_trajectory = source_packet is not None
        if source_packet is not None:
            from .lora_provenance import get_generation_loras
            # A basis-head adapter opts out of generic high-sigma reapplication.
            # The new preset must supply its own trajectory while creative LoRAs still follow the source.
            inherit_trajectory = not any(e.get("loader") == "AnyFlow2LoraLoader"
                                         for e in get_generation_loras(source_packet) or ())
            if preset.profile in {FASTH3_PROFILE, FASTH3_V2_PROFILE, FASTH3_OMNIREF_PROFILE}:
                import logging
                logging.getLogger(__name__).warning("Combining a FastH3 recipe with a source LoRA stack is experimental")
            # The source stack owns adapters; do not also load the preset adapter.
            if inherit_trajectory:
                turbo_selection = []
        if getattr(model, "get_attachment", lambda key: None)(FASTH3_V2_SOURCE) and preset.profile != FASTH3_V2_PROFILE:
            import logging
            logging.getLogger(__name__).warning("FastH3 V2 checkpoint normally uses its matching sampling preset; attempting %s", preset.profile)
        if preset.profile == FASTH3_V2_PROFILE:
            if turbo_selection is not None:
                import logging
                logging.getLogger(__name__).warning("FastH3 V2 uses a complete checkpoint; additional LoRAs may be incompatible")
            model = apply_fasth3_v2_recipe(model, info)
        if turbo_selection is not None and preset.profile == FASTH3_PROFILE:
            import logging
            logging.getLogger(__name__).warning("FastH3 with custom LoRAs is experimental")
        if inherit_trajectory or (turbo_selection is not None and lora_mode != "extension"):
            pass  # Explicit replacement/disable skips the preset's LoRA loader.
        elif preset.profile == ANYFLOW2_PROFILE:
            from .anyflow2 import apply_anyflow2
            model, entry = required_adapter(lambda: apply_anyflow2(model, preset), "AnyFlow 2.0 adapter")
            applied_loras = [entry]
            info.update(adapter=entry, adapters=applied_loras, recommended_lora=entry["name"])
        elif preset.profile == FASTH3_PROFILE:
            import folder_paths
            name = str(selected.get("lora_name") or "")
            path = folder_paths.get_full_path("loras", name)
            if not path or not path.lower().endswith(".safetensors"):
                raise MMH3ResourceError(
                    f"FastH3 dense needs its converted .safetensors LoRA in models/loras; "
                    f"{name or 'no file'} is not installed. Select the file or choose another sampling preset."
                )
            model, entry = required_adapter(lambda: apply_fasth3(model, path, name), "FastH3 dense adapter")
            applied_loras = [entry]
            info["adapter"] = entry
        elif preset.recommended_lora:
            import folder_paths
            from .fasth3 import apply_packaged_turbo
            from .sampling_presets import missing_lora_error, resolve_installed_lora
            installed = folder_paths.get_filename_list("loras")
            # Check every file of the stack before loading any of them.
            stack = [(preset.lora_candidates, preset.lora_strength)]
            stack += [((extra["name"],), extra["strength"]) for extra in preset.extra_loras]
            resolved = []
            for candidates, strength in stack:
                name = resolve_installed_lora(candidates, installed)
                if name is None:
                    raise missing_lora_error(f"Sampling preset {label!r}", candidates, installed)
                resolved.append((name, strength))
            for index, (name, strength) in enumerate(resolved):
                model, entry = required_adapter(
                    lambda: apply_packaged_turbo(model, name, strength=strength, allow_existing=index > 0), name)
                applied_loras.append(entry)
            info["adapter"] = applied_loras[0]
            info["recommended_lora"] = resolved[0][0]
            info["adapters"] = applied_loras

        if source_packet is not None:
            from .sampling_loras import apply_source_sampling_loras
            model, source_clip, inherited_loras = apply_source_sampling_loras(
                source_packet, model, source_clip, turbo_loras_json)
            applied_loras.extend(inherited_loras)
            from .upscale_overrides import _looks_like_acceleration, _source_sampling_adapter_name
            source_adapter_name = _source_sampling_adapter_name(source_packet)
            adapter = next((entry for entry in applied_loras if _looks_like_acceleration(
                entry, adapter_name=source_adapter_name)), None)
            info.update(adapter=adapter, adapters=applied_loras,
                        recommended_lora=adapter["name"] if adapter else None,
                        source_loras_inherited=True, runtime_validated=False)
            if turbo_loras_json.strip():
                info["turbo_loras_override"] = json.loads(turbo_loras_json)
        elif turbo_selection is not None:
            from .fasth3 import apply_packaged_turbo
            for item in turbo_selection:
                model, entry = required_adapter(lambda: apply_packaged_turbo(model, item["name"], strength=item["strength"],
                                                allow_existing=bool(applied_loras), exact_name=True), item["name"])
                if preset.profile == ANYFLOW2_PROFILE:
                    # The mandatory basis head owns acceleration. The optional user LoRA's purpose is unspecified.
                    entry = dict(entry, purpose="unknown")
                applied_loras.append(entry)
            info.update(adapter=applied_loras[0] if applied_loras else None, adapters=applied_loras,
                        recommended_lora=applied_loras[0]["name"] if applied_loras else None,
                        turbo_loras_override=json.loads(turbo_loras_json), runtime_validated=False)

        if preset.profile == FASTH3_OMNIREF_PROFILE:
            model = apply_fasth3_omniref_recipe(model, info)

        # Sampling is a trajectory contract, so carry it with MODEL into H3 Optimizations.
        # CLIP-only and no-op LoRA loaders can return the shared base MODEL.
        # Attachments belong to this sampling branch even when a stack is recorded.
        if callable(getattr(model, "clone", None)):
            model = model.clone()
        setter = getattr(model, "set_attachments", None)
        if callable(setter):
            setter("mmh3_sampling_profile", json.loads(json.dumps(info)))
            if info.get("adapter"):
                setter("mmh3_sampling_adapter", preset.profile)
        return io.NodeOutput(
            json.dumps(info, ensure_ascii=False, indent=2),
            preset.steps,
            preset.video_shift,
            preset.audio_shift,
            preset.sampler,
            preset.scheduler,
            model,
            json.dumps(applied_loras, ensure_ascii=False),
            source_clip,
        )


def _sol_attention_inputs():
    return [
        io.Float.Input("sol_tau", display_name="Tau", default=1.0, min=0.0, max=4.0, step=0.05, advanced=True),
        io.Float.Input("sol_start_percent", display_name="Start fraction", default=0.2, min=0.0, max=1.0, step=0.01, advanced=True),
        io.Float.Input("sol_end_percent", display_name="End fraction", default=0.9, min=0.0, max=1.0, step=0.01, advanced=True),
        io.Int.Input("sol_min_tokens", display_name="Minimum tokens", default=4096, min=0, max=1048576, step=512, advanced=True),
        io.Int.Input("sol_extra_tokens", display_name="Extra exact tokens", default=256, min=0, max=256, step=64, advanced=True),
        io.Combo.Input("sol_sink_conditioning", display_name="Conditioning protection", options=["exact_kv", "exact_kv_and_rows", "off"], default="exact_kv_and_rows", advanced=True),
        io.String.Input("sol_dense_blocks", display_name="Dense blocks", default="", tooltip="Non-negative block indices, e.g. 0-2,47-49.", advanced=True),
    ]


def _vsa_attention_inputs():
    return [
        io.Float.Input("vsa_keep_percent", display_name="Keep video blocks (%)", default=10.0, min=0.5, max=95.0, step=0.5,
                       tooltip="Requires complete VSA model weights and their sampling recipe. No gate transplantation."),
        io.Float.Input("vsa_start_percent", display_name="Start fraction", default=0.0, min=0.0, max=1.0, step=0.01, advanced=True),
        io.Float.Input("vsa_end_percent", display_name="End fraction", default=1.0, min=0.0, max=1.0, step=0.01, advanced=True),
        io.Int.Input("vsa_min_tokens", display_name="Minimum tokens", default=0, min=0, max=1048576, step=512, advanced=True),
        io.String.Input("vsa_dense_blocks", display_name="Dense blocks", default="", advanced=True,
                        tooltip="Optional dense-only blocks. Changes the VSA execution recipe."),
        io.Boolean.Input("vsa_verbose", display_name="Log attention routing", default=True, advanced=True),
    ]


def _native_sla_attention_inputs():
    return [
        io.Float.Input("native_sla_keep_percent", display_name="Keep blocks (%)", default=15.0, min=0.5, max=95.0, step=0.5,
                       tooltip="Percentage kept exact, not sparsity. Core SLA-style routing; not identical to PlagueKind SLA."),
        *_sol_attention_inputs()[1:],
    ]


def _sla_attention_inputs():
    return [
        io.Float.Input("sla_sparsity_ratio", display_name="Sparsity", default=0.90, min=0.0, max=0.95, step=0.05, advanced=True),
        io.Combo.Input("sla_block_size", display_name="Block size", options=list(H3_SLA_BLOCK_SIZES), default="64", advanced=True),
        io.Int.Input("sla_min_seq_len", display_name="Minimum sequence length", default=4096, min=0, max=1_000_000, step=1024, advanced=True),
        io.Int.Input("sla_dense_last_steps", display_name="Dense final steps", default=1, min=0, max=8, advanced=True),
        io.Boolean.Input("sla_protect_audio", display_name="Protect audio", default=True, advanced=True),
        io.Combo.Input("sla_dense_backend", display_name="Dense backend", options=list(H3_SLA_DENSE_BACKENDS), default="comfy_kitchen", advanced=True),
    ]


def _vdn_attention_inputs(task_family: str):
    return [
        io.Combo.Input(
            "vdn_checkpoint", display_name="VDN checkpoint",
            options=vdn_checkpoint_options(), default=VDN_DEFAULT_CHECKPOINT,
            tooltip="Auto selects a compatible installed stage from ApplyVDNH3. You can also choose a discovered models/vdn directory explicitly.",
        ),
        io.Boolean.Input(
            "vdn_apply_turbo_adapter", display_name="VDN 8-step turbo adapter", default=True,
            tooltip="ON: released DMD/turbo path; use 8 sampling steps. OFF: Stage-B path; use about 50 steps.",
        ),
        io.Float.Input("vdn_strength", display_name="VDN adapter strength", default=1.0, min=0.0, max=2.0, step=0.05, advanced=True),
        io.Combo.Input("vdn_lora_mode", display_name="VDN LoRA mode", options=list(VDN_LORA_MODES), default="merge", advanced=True),
        io.Combo.Input("vdn_branch_weights", display_name="VDN branch weights", options=list(VDN_BRANCH_WEIGHT_MODES), default="auto", advanced=True),
        io.Combo.Input("vdn_retain_buffers", display_name="VDN retain buffers", options=list(VDN_RETAIN_BUFFER_MODES), default="auto", advanced=True),
        io.Combo.Input("vdn_attention_backend", display_name="VDN local softmax", options=list(VDN_ATTENTION_BACKENDS), default="grouped", advanced=True),
        io.Boolean.Input("vdn_verbose", display_name="VDN verbose", default=False, advanced=True),
        io.String.Input("vdn_task_family", default=task_family, optional=True, advanced=True),
    ]


def h3_optimization_inputs(*, optional=False):
    """Shared attention and accumulation controls for generation and upscale."""
    return [
        io.DynamicCombo.Input(
            "attention",
            display_name="Attention",
            optional=optional,
            tooltip="Sol (ComfyUI) uses the native sparse backend.",
            options=[
                io.DynamicCombo.Option("Default", []),
                io.DynamicCombo.Option("PyTorch", []),
                io.DynamicCombo.Option("Comfy Kitchen", []),
                io.DynamicCombo.Option("Sol (ComfyUI)", _sol_attention_inputs()),
                io.DynamicCombo.Option("VSA (ComfyUI)", _vsa_attention_inputs()),
                io.DynamicCombo.Option("SLA (ComfyUI)", _native_sla_attention_inputs()),
                io.DynamicCombo.Option("H3 SLA", _sla_attention_inputs()),
                io.DynamicCombo.Option("VDN-H3 · FL2VA (experimental)", _vdn_attention_inputs("fl2va")),
                io.DynamicCombo.Option("VDN-H3 · Ref2VA (experimental)", _vdn_attention_inputs("ref2va")),
            ],
        ),
        io.Combo.Input("fp16_accumulation", display_name="FP16 accumulation", options=["Default", "Enabled", "Disabled"], default="Default", optional=optional),
        io.Combo.Input("sage_attention", display_name="SageAttention (KJ)", options=["disabled", "auto", "sageattn_qk_int8_pv_fp16_cuda", "sageattn_qk_int8_pv_fp16_triton", "sageattn_qk_int8_pv_fp8_cuda", "sageattn_qk_int8_pv_fp8_cuda++", "sageattn3", "sageattn3_per_block_mean"], default="disabled", optional=True,
                       tooltip="Optional dense attention backend. Sparse/architecture routing stays active; Sage handles its standard dense fallbacks."),
        io.Boolean.Input("sage_allow_compile", display_name="Sage allow compile", default=False, optional=True, advanced=True),
    ]


class MMH3H3ModelOptimizations(ValidationPolicyFingerprint, io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MMH3H3ModelOptimizations",
            display_name="H3 Optimizations",
            category=CATEGORY + "/Generate",
            description="Apply one H3 attention/architecture strategy plus independent SageAttention for dense paths and scoped FP16 accumulation. VDN-H3 is an exclusive hybrid-attention architecture extension (FL2VA/Ref2VA) and requires the external ComfyUI-VDN-H3 runtime + VDN stage weights; do not stack it with Sol/SLA.",
            inputs=[
                io.Model.Input("model"),
                *h3_optimization_inputs(),
                io.String.Input("sampling_profile_json", default="", multiline=True, optional=True, advanced=True, tooltip="Optional explicit H3 Sampling contract. Normally carried on MODEL automatically; used by internal/refine graphs."),
            ],
            outputs=[
                io.Model.Output("model"),
                io.String.Output("optimization_profile_json"),
            ],
            enable_expand=True,
        )

    @classmethod
    def execute(cls, model, attention: dict | str, fp16_accumulation: str, sampling_profile_json: str = "", sage_attention: str = "disabled", sage_allow_compile: bool = False, **_unused) -> io.NodeOutput:
        selected = dict(attention) if isinstance(attention, dict) else {"attention": attention}
        attention_label = str(selected.get("attention") or "Default")
        attention_modes = {
            "Default": "inherit",
            "PyTorch": "pytorch",
            "Comfy Kitchen": "comfy_kitchen",
            "SageAttention (KJ)": "sage_attention_kj",
            "Sol (ComfyUI)": "sol_native",
            "SLA (ComfyUI)": "sla_native",
            "VSA (ComfyUI)": "vsa_native",
            "H3 SLA": "h3_sla",
            "VDN-H3 · FL2VA (experimental)": "vdn_h3",
            "VDN-H3 · Ref2VA (experimental)": "vdn_h3",
        }
        fp16_modes = {"Default": "inherit", "Enabled": "enabled", "Disabled": "disabled"}
        attention_mode = attention_modes.get(attention_label, attention_label)
        if attention_label == "VDN-H3 · FL2VA (experimental)":
            selected["vdn_task_family"] = "fl2va"
        elif attention_label == "VDN-H3 · Ref2VA (experimental)":
            selected["vdn_task_family"] = "ref2va"
        explicit_sampling = None
        if sampling_profile_json.strip():
            try:
                explicit_sampling = json.loads(sampling_profile_json)
            except json.JSONDecodeError as exc:
                raise MMH3ResourceError(f"sampling_profile_json is not valid JSON: {exc}") from exc
            if not isinstance(explicit_sampling, dict):
                raise MMH3ResourceError("sampling_profile_json must contain a JSON object")
        sampling_profile = resolve_sampling_profile(model, explicit_sampling)
        fp16_mode = fp16_modes.get(fp16_accumulation, fp16_accumulation)
        plan = build_model_optimization_plan(
            enabled=attention_mode != "inherit" or fp16_mode != "inherit" or sage_attention != "disabled",
            sage_attention=sage_attention,
            attention_mode=attention_mode,
            fp16_accumulation=fp16_mode,
            sampling_profile=sampling_profile,
            **{**{"sage_allow_compile": sage_allow_compile}, **{key: value for key, value in selected.items() if key != "attention"}},
        )
        validate_optimization_application(model, plan.attention_mode, plan.fp16_accumulation, sampling_profile)
        runtime_nodes = None
        if plan.enabled:
            import nodes as comfy_nodes  # type: ignore

            runtime_nodes = tuple(getattr(comfy_nodes, "NODE_CLASS_MAPPINGS", {}).keys())
        expansion = build_model_optimization_expansion(
            plan,
            model=model,
            runtime_node_ids=runtime_nodes,
        )
        return io.NodeOutput(
            expansion.model,
            json.dumps(expansion.profile, ensure_ascii=False, indent=2),
            expand=expansion.graph,
        )


class MMH3H3Scheduler(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MMH3H3Scheduler", display_name="H3 Scheduler", category=CATEGORY + "/Generate",
            inputs=[io.Model.Input("model"), io.Combo.Input("scheduler", options=[*scheduler_options(), "anyflow2"]),
                    io.Int.Input("steps", default=20, min=1, max=10000),
                    io.Float.Input("denoise", default=1.0, min=0.0, max=1.0, step=0.01)],
            outputs=[io.Sigmas.Output("SIGMAS")])

    @classmethod
    def execute(cls, model, scheduler, steps, denoise=1.0):
        from .sampling_presets import explicit_preset_sigmas
        profile = resolve_sampling_profile(model)
        from .sampling_presets import ANYFLOW2_PROFILE
        if (profile or {}).get("profile") == ANYFLOW2_PROFILE:
            from .anyflow2 import anyflow_sigmas
            return io.NodeOutput(anyflow_sigmas(profile, steps, denoise))
        if scheduler == "anyflow2":
            raise MMH3ResourceError("Select AnyFlow 2.0 in H3 Sampling to use its scheduler")
        fixed = explicit_preset_sigmas(profile, steps, denoise)
        if fixed is not None:
            import torch
            return io.NodeOutput(torch.tensor(fixed, dtype=torch.float32))
        return io.NodeOutput(scheduler_sigmas(model, scheduler, steps, denoise))
