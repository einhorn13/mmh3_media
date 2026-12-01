"""Checkpoint admission and native ComfyUI sampling for FastH3 OmniRef."""
from .errors import MMH3ResourceError


FASTH3_OMNIREF_PROFILE = "fasth3 omniref native (8 steps)"
FASTH3_OMNIREF_LABEL = "FastH3 OmniRef - 8 steps"
FASTH3_OMNIREF_SOURCE = "mmh3_fasth3_omniref_checkpoint"
FASTH3_OMNIREF_WORKFLOW = "https://github.com/Comfy-Org/workflow_templates/blob/main/templates/video_fasth3_ominiref_r2v.json"
FASTH3_OMNIREF_CHECKPOINTS = (
    "fasth3_omniref_8step_pruned_int8_convrot.safetensors",
    "fasth3_omniref_8step_pruned_bf16.safetensors",
)
FASTH3_OMNIREF_VSA = dict(selection={"selection": "vsa", "keep_percent": 10.0},
    start_percent=0.0, end_percent=1.0, dense_blocks="", min_tokens=12288,
    extra_tokens=256, sink_conditioning="exact_kv_and_rows", verbose=False)


def omniref_checkpoint_names(files):
    """Installed official variants, with the template's INT8 checkpoint first."""
    return sorted((name for name in files if is_omniref_checkpoint(name)),
                  key=lambda name: (FASTH3_OMNIREF_CHECKPOINTS.index(_basename(name)), name.lower(), name))


def _basename(name):
    return str(name).replace("\\", "/").rsplit("/", 1)[-1].lower()


def is_omniref_checkpoint(name):
    return _basename(name) in FASTH3_OMNIREF_CHECKPOINTS


def validate_omniref_header(path):
    """Check the 32-interval output heads and all 50 VSA gates before model admission."""
    from safetensors import safe_open

    expected = {
        "adaln_t_table": (1025, 8),
        "final_layer.video_out.weight": (3072, 5376),
        "final_layer.audio_out.weight": (1024, 5376),
        **{f"blocks.{i}.attn.to_gate_compress.weight": (7168, 5376) for i in range(50)},
    }
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        keys = set(handle.keys())
        prefix = "" if "adaln_t_table" in keys else "diffusion_model."
        gates = {key for key in keys if key.startswith(prefix + "blocks.")
                 and key.endswith(".attn.to_gate_compress.weight")}
        expected_gates = {prefix + key for key in expected if key.startswith("blocks.")}
        if gates != expected_gates or any(prefix + key not in keys or
                tuple(handle.get_slice(prefix + key).get_shape()) != shape for key, shape in expected.items()):
            raise MMH3ResourceError("FastH3 OmniRef requires a complete native checkpoint with 32-interval joint AV heads and all 50 VSA gates")


def load_fasth3_omniref(checkpoint):
    import comfy.sd
    import folder_paths

    if not is_omniref_checkpoint(checkpoint):
        raise MMH3ResourceError("Select an official FastH3 OmniRef INT8 ConvRot or BF16 Comfy checkpoint")
    path = folder_paths.get_full_path("diffusion_models", checkpoint)
    if not path:
        raise MMH3ResourceError("The selected FastH3 OmniRef checkpoint is not installed in models/diffusion_models")
    validate_omniref_header(path)
    try:
        from comfy_extras import nodes_sparse_attention as sparse
    except ImportError as exc:
        raise MMH3ResourceError("FastH3 OmniRef requires a ComfyUI build with native VSA support") from exc
    if getattr(sparse, "BLOCK_SIZE", None) != 64 or getattr(sparse, "VSA_CUBE", None) != (4, 4, 4):
        raise MMH3ResourceError("FastH3 OmniRef requires native ComfyUI 64-token cube VSA support")

    model = comfy.sd.load_diffusion_model(path, model_options={})
    from .vsa_optimization import validate_vsa_model
    checked = validate_vsa_model(model)
    diffusion = model.get_model_object("diffusion_model")
    if checked["gate_blocks"] != 50 or getattr(getattr(diffusion, "final_layer", None), "pdd_steps", None) != 32:
        raise MMH3ResourceError("ComfyUI did not load the FastH3 OmniRef VSA gates and 32-interval heads. Update ComfyUI.")
    model.set_attachments(FASTH3_OMNIREF_SOURCE, {"checkpoint": checkpoint.replace("\\", "/"),
        "gate_blocks": 50, "pdd_steps": 32, "runtime_validated": False})
    return model


def apply_fasth3_omniref_recipe(model, profile):
    from comfy.ldm.modules.attention import COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE
    from comfy_extras.nodes_model_advanced import ModelAttentionBackend
    from comfy_extras.nodes_sparse_attention import BlockSparseAttention
    from .optimization_contract import record_optimization, validate_optimization_application
    from .vsa_optimization import validate_vsa_model

    source = model.get_attachment(FASTH3_OMNIREF_SOURCE)
    checked = validate_vsa_model(model)
    validate_optimization_application(model, "vsa_native", sampling_profile=profile)
    backend = "comfy kitchen attention" if COMFY_KITCHEN_INT8_ATTENTION_IS_AVAILABLE else "pytorch attention"
    dense = ModelAttentionBackend.execute(model=model, attention=backend).result[0]
    patched = BlockSparseAttention.execute(model=dense, **FASTH3_OMNIREF_VSA).result[0]
    record_optimization(patched, "vsa_native")
    profile.update(checkpoint=dict(source), vsa_model=checked, vsa_settings=dict(FASTH3_OMNIREF_VSA),
                   dense_attention_backend=backend, guidance=1.0,
                   integration_scope=["ref2va"], training_scope=["ref2va"],
                   schedule_parity="comfy_template; FastVideo trained-ladder parity unverified",
                   recipe_source=FASTH3_OMNIREF_WORKFLOW)
    return patched
