from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Callable, Mapping, Sequence

from .errors import MMH3ResourceError
from .util import deep_copy_json
from .vdn_optimization import VDN_DEFAULT_CHECKPOINT, build_vdn_settings, validate_vdn_sampling_profile
from .optimization_contract import (
    ATTENTION_MODES, FP16_ACCUMULATION_MODES, validate_optimization_application,
)


MODEL_OPTIMIZATION_CONTRACT = "mmh3_h3_model_optimizations_v1"
ATTENTION_NODE_IDS = {
    "pytorch": "ModelAttentionBackend",
    "comfy_kitchen": "ModelAttentionBackend",
    # KJNodes registers this historical spelling (including the extra 'h').
    "sage_attention_kj": "PathchSageAttentionKJ",
    "sol_native": "BlockSparseAttention",
    "sla_native": "BlockSparseAttention",
    "vsa_native": "BlockSparseAttention",
    "h3_sla": "MMH3H3SLAApply",
    "vdn_h3": "MMH3H3VDNApply",
}
FP16_PATCH_NODE_ID = "MMH3H3FP16AccumulationPatch"


def native_sparse_selection(node_class: type, mode: str) -> str:
    """Resolve the native DynamicCombo key across ComfyUI schema revisions."""
    try:
        inputs = node_class.INPUT_TYPES()
        fields = {**inputs.get("required", {}), **inputs.get("optional", {})}
        options = fields["selection"][1]["options"]
        keys = ({"sla_native": ("sla",), "vsa_native": ("vsa",)}.get(mode, ("sol-attn", "Sol-Attn (adaptive tau)")))
        field = "tau" if mode == "sol_native" else "keep_percent"
        for key in keys:
            for option in options:
                if option["key"] == key:
                    nested = option["inputs"]
                    if field in {**nested.get("required", {}), **nested.get("optional", {})}:
                        return key
    except (AttributeError, KeyError, TypeError, IndexError):
        pass
    raise MMH3ResourceError(f"Unsupported BlockSparseAttention {mode} schema; update compatible ComfyUI/comfy_kitchen")


@dataclass(frozen=True)
class ModelOptimizationPlan:
    enabled: bool
    attention_mode: str
    fp16_accumulation: str
    settings: dict[str, Any]

    @property
    def attention_stages(self) -> tuple[str, ...]:
        if not self.enabled or self.attention_mode == "inherit":
            return ()
        if self.settings.get("dense_attention"):
            return (self.settings["dense_attention"], self.attention_mode)
        return (self.attention_mode,)

    @property
    def required_nodes(self) -> tuple[str, ...]:
        if not self.enabled:
            return ()
        nodes: list[str] = []
        if self.fp16_accumulation != "inherit":
            nodes.append(FP16_PATCH_NODE_ID)
        nodes.extend(ATTENTION_NODE_IDS[stage] for stage in self.attention_stages)
        if self.settings.get("sage"):
            nodes.append(ATTENTION_NODE_IDS["sage_attention_kj"])
        return tuple(nodes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 1,
            "contract": MODEL_OPTIMIZATION_CONTRACT,
            "enabled": self.enabled,
            "attention": {
                "mode": self.attention_mode if self.enabled else "inherit",
                "settings": deep_copy_json(self.settings.get("attention", {})) if self.enabled else {},
                **({"dense_backend": self.settings["dense_attention"]} if self.settings.get("dense_attention") else {}),
            },
            "sage_attention": deep_copy_json(self.settings.get("sage", {})) if self.enabled else {},
            "torch": {
                "fp16_accumulation": self.fp16_accumulation if self.enabled else "inherit",
            },
        }

    def summary(self) -> str:
        if not self.enabled:
            return "BYPASS · H3 model optimizations"
        return (
            "READY · H3 model optimizations · "
            f"attention={self.attention_mode} · fp16_accumulation={self.fp16_accumulation}"
        )


@dataclass(frozen=True)
class ModelOptimizationExpansion:
    model: Any
    profile: dict[str, Any]
    status: str
    graph: dict[str, Any]


def build_model_optimization_plan(
    *,
    enabled: bool,
    attention_mode: str,
    fp16_accumulation: str,
    sage_attention: str = "disabled",
    sage_mode: str = "auto",
    sage_allow_compile: bool = False,
    sol_tau: float = 1.0,
    sol_start_percent: float = 0.2,
    sol_end_percent: float = 0.9,
    sol_min_tokens: int = 4096,
    sol_sink_conditioning: str = "exact_kv_and_rows",
    sol_dense_blocks: str = "",
    sol_extra_tokens: int = 256,
    native_sla_keep_percent: float = 15.0,
    vsa_keep_percent: float = 10.0,
    vsa_start_percent: float = 0.0,
    vsa_end_percent: float = 1.0,
    vsa_min_tokens: int = 0,
    vsa_dense_blocks: str = "",
    vsa_verbose: bool = True,
    sla_sparsity_ratio: float = 0.90,
    sla_block_size: str = "64",
    sla_min_seq_len: int = 4096,
    sla_dense_last_steps: int = 1,
    sla_protect_audio: bool = True,
    sla_dense_backend: str = "comfy_kitchen",
    vdn_task_family: str = "fl2va",
    vdn_checkpoint: str = VDN_DEFAULT_CHECKPOINT,
    vdn_apply_turbo_adapter: bool = True,
    vdn_strength: float = 1.0,
    vdn_lora_mode: str = "merge",
    vdn_branch_weights: str = "auto",
    vdn_retain_buffers: str = "auto",
    vdn_attention_backend: str = "grouped",
    vdn_verbose: bool = False,
    sampling_profile: Mapping[str, Any] | None = None,
) -> ModelOptimizationPlan:
    if not enabled:
        return ModelOptimizationPlan(False, "inherit", "inherit", {})
    if attention_mode not in ATTENTION_MODES:
        raise MMH3ResourceError(f"Unknown attention mode {attention_mode!r}")
    if sage_attention not in {"disabled", "auto", "sageattn_qk_int8_pv_fp16_cuda", "sageattn_qk_int8_pv_fp16_triton", "sageattn_qk_int8_pv_fp8_cuda", "sageattn_qk_int8_pv_fp8_cuda++", "sageattn3", "sageattn3_per_block_mean"}:
        raise MMH3ResourceError(f"Unknown SageAttention mode {sage_attention!r}")
    if fp16_accumulation not in FP16_ACCUMULATION_MODES:
        raise MMH3ResourceError(f"Unknown FP16 accumulation mode {fp16_accumulation!r}")

    attention: dict[str, Any] = {}
    if attention_mode == "sage_attention_kj":
        attention = {"sage_mode": str(sage_mode), "allow_compile": bool(sage_allow_compile)}
    if attention_mode in {"sol_native", "sla_native"}:
        try:
            sol_tau = float(sol_tau)
            token_count = float(sol_min_tokens)
        except (TypeError, ValueError, OverflowError) as exc:
            raise MMH3ResourceError("Sol tau and minimum tokens must be finite numbers") from exc
        if not math.isfinite(sol_tau) or not 0 <= sol_tau <= 4:
            raise MMH3ResourceError("Sol tau must be finite and between 0 and 4")
        if not math.isfinite(token_count) or not token_count.is_integer() or not 0 <= token_count <= 1048576:
            raise MMH3ResourceError("Sol minimum tokens must be an integer between 0 and 1048576")
        if not 0 <= sol_start_percent <= sol_end_percent <= 1:
            raise MMH3ResourceError("Sol-Attn requires 0 <= start <= end <= 1")
        if sol_sink_conditioning not in {"exact_kv", "exact_kv_and_rows", "off"}:
            raise MMH3ResourceError("Unsupported Sol-Attn conditioning protection")
        sol_settings = {
            "tau": float(sol_tau),
            "start_percent": float(sol_start_percent),
            "end_percent": float(sol_end_percent),
            "min_tokens": int(sol_min_tokens),
            "sink_conditioning": sol_sink_conditioning,
            "dense_blocks": str(sol_dense_blocks),
        }
        attention = sol_settings
        if attention_mode in {"sol_native", "sla_native"}:
            if isinstance(sol_extra_tokens, bool) or sol_extra_tokens not in (0, 64, 128, 192, 256):
                raise MMH3ResourceError("Native Sol extra tokens must be 0, 64, 128, 192 or 256")
            if any(part.strip() and not re.fullmatch(r"\s*\d+\s*(?:-\s*\d+\s*)?", part)
                   for part in str(sol_dense_blocks).split(",")):
                raise MMH3ResourceError("Native Sol requires non-negative dense block indices")
            attention["extra_tokens"] = int(sol_extra_tokens)
        if attention_mode == "sla_native":
            try:
                keep = float(native_sla_keep_percent)
            except (TypeError, ValueError, OverflowError) as exc:
                raise MMH3ResourceError("Native SLA keep percent must be between 0.5 and 95") from exc
            if not math.isfinite(keep) or not 0.5 <= keep <= 95:
                raise MMH3ResourceError("Native SLA keep percent must be between 0.5 and 95")
            attention.pop("tau")
            attention["keep_percent"] = keep
    if attention_mode == "vsa_native":
        from .vsa_optimization import validate_vsa_sampling
        validate_vsa_sampling(sampling_profile)
        try:
            keep, start, end, tokens = map(float, (vsa_keep_percent, vsa_start_percent, vsa_end_percent, vsa_min_tokens))
        except (TypeError, ValueError, OverflowError) as exc:
            raise MMH3ResourceError("Native VSA parameters must be finite numbers") from exc
        if not all(math.isfinite(x) for x in (keep, start, end, tokens)):
            raise MMH3ResourceError("Native VSA parameters must be finite numbers")
        if not 0.5 <= keep <= 95 or not 0 <= start <= end <= 1:
            raise MMH3ResourceError("Native VSA requires keep=0.5..95 and 0 <= start <= end <= 1")
        if not tokens.is_integer() or not 0 <= tokens <= 1048576:
            raise MMH3ResourceError("Native VSA minimum tokens must be an integer between 0 and 1048576")
        if any(part.strip() and not re.fullmatch(r"\s*\d+\s*(?:-\s*\d+\s*)?", part)
               for part in str(vsa_dense_blocks).split(",")):
            raise MMH3ResourceError("Native VSA requires non-negative dense block indices")
        attention = {"keep_percent": keep, "start_percent": start, "end_percent": end,
                     "min_tokens": int(tokens), "dense_blocks": str(vsa_dense_blocks),
                     "extra_tokens": 0, "sink_conditioning": "exact_kv_and_rows", "verbose": bool(vsa_verbose)}
    if attention_mode == "vdn_h3":
        vdn = build_vdn_settings(
            task_family=vdn_task_family,
            checkpoint=vdn_checkpoint,
            apply_turbo_adapter=vdn_apply_turbo_adapter,
            strength=vdn_strength,
            lora_mode=vdn_lora_mode,
            branch_weights=vdn_branch_weights,
            retain_buffers=vdn_retain_buffers,
            attention_backend=vdn_attention_backend,
            verbose=vdn_verbose,
        )
        validated_sampling = validate_vdn_sampling_profile(vdn, sampling_profile)
        attention = vdn.to_dict()
        attention["sampling"] = validated_sampling
    if attention_mode == "h3_sla":
        sla_settings = {
            "sparsity_ratio": float(sla_sparsity_ratio),
            "block_size": str(sla_block_size),
            "min_seq_len": int(sla_min_seq_len),
            "dense_last_steps": int(sla_dense_last_steps),
            "protect_audio": bool(sla_protect_audio),
            "dense_backend": "auto" if sage_attention != "disabled" else str(sla_dense_backend),
        }
        attention = sla_settings
    from .sampling_presets import EXPRESS_PROFILES
    dense = (attention_mode == "sol_native" and (sampling_profile or {}).get("profile") in EXPRESS_PROFILES
             and sage_attention == "disabled")
    return ModelOptimizationPlan(
        True,
        attention_mode,
        fp16_accumulation,
        {"attention": attention, **({"dense_attention": "comfy_kitchen"} if dense else {}),
         **({"sage": {"sage_mode": sage_attention, "allow_compile": bool(sage_allow_compile)}}
                                  if sage_attention != "disabled" and attention_mode != "sage_attention_kj" else {})},
    )


def build_model_optimization_expansion(
    plan: ModelOptimizationPlan,
    *,
    model: Any,
    runtime_node_ids: Sequence[str] | None = None,
    graph_builder_factory: Callable[[], Any] | None = None,
    native_sol_node_class: type | None = None,
) -> ModelOptimizationExpansion:
    profile = plan.to_dict()
    if not plan.enabled:
        return ModelOptimizationExpansion(model, profile, plan.summary(), {})
    validate_optimization_application(
        model, plan.attention_mode, plan.fp16_accumulation,
        plan.settings.get("attention", {}).get("sampling"),
    )

    if plan.settings.get("sage"):
        from .sage_optimization import validate_sage_application
        validate_sage_application(model)
    sage_node_id = ATTENTION_NODE_IDS["sage_attention_kj"]
    if runtime_node_ids is not None:
        available = set(runtime_node_ids)
        if sage_node_id not in available and "PatchSageAttentionKJ" in available:
            sage_node_id = "PatchSageAttentionKJ"
        required = [sage_node_id if node_id == ATTENTION_NODE_IDS["sage_attention_kj"] else node_id
                    for node_id in plan.required_nodes]
        missing = [node_id for node_id in required if node_id not in available]
        if missing:
            hint = ""
            if ATTENTION_NODE_IDS["sage_attention_kj"] in missing:
                hint += (". SageAttention (KJ) requires ComfyUI-KJNodes: PathchSageAttentionKJ "
                         "(or the compatible PatchSageAttentionKJ alias). Check KJNodes startup import errors.")
            raise MMH3ResourceError("Missing selected optimization node(s): " + ", ".join(missing) + hint)
    if plan.attention_mode == "sage_attention_kj":
        profile["runtime_attention_node"] = sage_node_id

    if plan.attention_mode == "vsa_native":
        from .vsa_optimization import validate_vsa_model
        profile["vsa_model"] = validate_vsa_model(model)
        profile["sampling_validation"] = "caller_managed_checkpoint_recipe"
    sol_selection = {"sla_native": "sla", "vsa_native": "vsa"}.get(plan.attention_mode, "Sol-Attn (adaptive tau)")
    if plan.attention_mode in {"sol_native", "sla_native", "vsa_native"}:
        if native_sol_node_class is None and graph_builder_factory is None:
            import nodes as comfy_nodes
            if plan.settings.get("dense_attention") == "comfy_kitchen":
                backend = comfy_nodes.NODE_CLASS_MAPPINGS.get("ModelAttentionBackend")
                fields = backend.define_schema().inputs if backend else ()
                if not any(field.id == "attention" and "comfy kitchen attention" in field.options for field in fields):
                    raise MMH3ResourceError("H3 Express Fast requires the Comfy Kitchen INT8 dense attention backend.")
            native_sol_node_class = comfy_nodes.NODE_CLASS_MAPPINGS.get("BlockSparseAttention")
            if native_sol_node_class is None:
                raise MMH3ResourceError("Native Sol requires BlockSparseAttention; update ComfyUI/comfy_kitchen")
        if native_sol_node_class is not None:
            sol_selection = native_sparse_selection(native_sol_node_class, plan.attention_mode)

    if graph_builder_factory is None:
        from comfy_execution.graph_utils import GraphBuilder  # type: ignore

        graph_builder_factory = GraphBuilder
    graph = graph_builder_factory()
    current_model = model

    if plan.fp16_accumulation != "inherit":
        torch_patch = graph.node(
            FP16_PATCH_NODE_ID,
            model=current_model,
            enabled=plan.fp16_accumulation == "enabled",
        )
        current_model = torch_patch.out(0)

    attention = dict(plan.settings.get("attention", {}))
    for stage in plan.attention_stages:
        settings = attention
        if stage in {"pytorch", "comfy_kitchen"}:
            backend = graph.node(
                "ModelAttentionBackend",
                model=current_model,
                attention=(
                    "pytorch attention"
                    if stage == "pytorch"
                    else "comfy kitchen attention"
                ),
            )
            current_model = backend.out(0)
        elif stage == "sage_attention_kj":
            sage = graph.node(
                sage_node_id,
                model=current_model,
                sage_attention=settings["sage_mode"],
                allow_compile=settings["allow_compile"],
            )
            current_model = sage.out(0)
        elif stage in {"sol_native", "sla_native", "vsa_native"}:
            native_settings = dict(settings)
            selection_field = "tau" if stage == "sol_native" else "keep_percent"
            selection_value = native_settings.pop(selection_field)
            verbose = native_settings.pop("verbose", False)
            sol = graph.node(
                "BlockSparseAttention",
                model=current_model,
                selection=sol_selection,
                **{f"selection.{selection_field}": selection_value},
                **native_settings,
                verbose=verbose,
            )
            current_model = sol.out(0)
        elif stage == "vdn_h3":
            vdn = graph.node(
                "MMH3H3VDNApply",
                model=current_model,
                task_family=settings["task_family"],
                vdn_checkpoint=settings["checkpoint"],
                apply_turbo_adapter=settings["apply_turbo_adapter"],
                strength=settings["strength"],
                lora_mode=settings["lora_mode"],
                branch_weights=settings["branch_weights"],
                retain_buffers=settings["retain_buffers"],
                attention_backend=settings["attention_backend"],
                verbose=settings["verbose"],
                sampling_profile_json=__import__("json").dumps(settings["sampling"], ensure_ascii=False),
            )
            current_model = vdn.out(0)
        elif stage == "h3_sla":
            sla = graph.node(
                "MMH3H3SLAApply",
                model=current_model,
                enabled=True,
                sparsity_ratio=settings["sparsity_ratio"],
                block_size=settings["block_size"],
                min_seq_len=settings["min_seq_len"],
                dense_last_steps=settings["dense_last_steps"],
                protect_audio=settings["protect_audio"],
                dense_steps="0",
                dense_backend="auto" if plan.settings.get("sage") else settings["dense_backend"],
                disable_fp16_accum=False,
                stabilize_motion=True,
            )
            current_model = sla.out(0)

    if plan.settings.get("sage"):
        sage = graph.node("MMH3H3SageAttentionPatch", model=current_model,
                          sage_attention=plan.settings["sage"]["sage_mode"],
                          allow_compile=plan.settings["sage"]["allow_compile"],
                          preserve_strategy=plan.attention_mode not in {"pytorch", "comfy_kitchen"})
        current_model = sage.out(0)

    recorded = graph.node(
        "MMH3H3OptimizationRecord", model=current_model,
        attention_mode=plan.attention_mode, fp16_accumulation=plan.fp16_accumulation,
    )
    return ModelOptimizationExpansion(
        recorded.out(0),
        profile,
        plan.summary(),
        graph.finalize(),
    )


__all__ = [
    "ATTENTION_MODES",
    "ATTENTION_NODE_IDS",
    "FP16_ACCUMULATION_MODES",
    "FP16_PATCH_NODE_ID",
    "MODEL_OPTIMIZATION_CONTRACT",
    "ModelOptimizationExpansion",
    "ModelOptimizationPlan",
    "build_model_optimization_expansion",
    "build_model_optimization_plan",
]
