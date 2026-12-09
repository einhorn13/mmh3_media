from __future__ import annotations

from .errors import MMH3ResourceError


UPSCALER_NODE = "MinimaxH3LatentUpscaler3D"
DEFAULT_UPSCALER = "minimax_h3_latent_upscaler_3d_bf16.safetensors"


def _steppe_weights(name: str) -> bool:
    return name.replace("\\", "/").rsplit("/", 1)[-1].lower().startswith("steppe_")


def upscaler_model_options() -> list[str]:
    """Installed latent_upscale_models files; the default stays selectable for saved workflows."""
    try:
        import folder_paths
        files = [name for name in folder_paths.get_filename_list("latent_upscale_models")
                 if not _steppe_weights(name)]
    except Exception:
        files = []
    return files if DEFAULT_UPSCALER in files else [DEFAULT_UPSCALER, *files]


def _input_names(backend) -> set[str]:
    define_schema = getattr(backend, "define_schema", None)
    if callable(define_schema):
        return {item.id for item in define_schema().inputs}
    input_types = getattr(backend, "INPUT_TYPES", None)
    if callable(input_types):
        declared = input_types()
        return set(declared.get("required", {})) | set(declared.get("optional", {}))
    return set()


def resolve_upscaler_api(backend) -> str:
    """Recognize the Plus and original LBH 3D-upscaler contracts."""
    names = _input_names(backend)
    common = {"latent", "model_name", "mode", "align", "device", "precision"}
    if not common.issubset(names):
        raise MMH3ResourceError(
            "Unsupported MinimaxH3LatentUpscaler3D schema: missing "
            + ", ".join(sorted(common - names))
        )
    if {"keep_proportion", "offload_after_upscale"}.issubset(names):
        return "plus_v1"
    if {"enable_temporal_chunking", "force_unload"}.issubset(names):
        return "upstream_v1"
    raise MMH3ResourceError(
        "Unsupported MinimaxH3LatentUpscaler3D schema. Expected Plus "
        "(keep_proportion, offload_after_upscale) or LBH "
        "(enable_temporal_chunking, force_unload). Declared inputs: "
        + ", ".join(sorted(names))
    )


def build_upscaler_inputs(
    api: str,
    *,
    latent,
    model_name: str,
    target_width: int,
    target_height: int,
    align: int,
    device: str,
    precision: str,
    offload_after_upscale: bool,
) -> dict:
    common = {
        "latent": latent,
        "model_name": model_name,
        "mode": "target dimensions",
        "mode.width": int(target_width),
        "mode.height": int(target_height),
        "align": int(align),
        "device": device,
        "precision": precision,
    }
    if api == "plus_v1":
        if device == "rocm":
            raise MMH3ResourceError("Upscaler-Plus supports cuda or cpu; select cpu for a non-CUDA runtime")
        return {
            **common,
            "keep_proportion": True,
            "offload_after_upscale": bool(offload_after_upscale),
        }
    if api == "upstream_v1":
        return {
            **common,
            # Process each supplied clip as one temporal window. The original
            # chunked path pads internal boundaries and changes seam inference.
            "enable_temporal_chunking": False,
            "force_unload": bool(offload_after_upscale),
        }
    raise MMH3ResourceError(f"Unknown learned-upscaler API {api!r}")


NATIVE_UPSCALER = "MiniMaxH3LatentUpscaleWithModel"
NATIVE_LOADER = "LatentUpscaleModelLoader"


def select_upscaler_api(nodes, device="cuda", precision="bf16"):
    if (device != "cuda" or precision != "bf16") and UPSCALER_NODE in nodes:
        return resolve_upscaler_api(nodes[UPSCALER_NODE])
    if NATIVE_UPSCALER in nodes and NATIVE_LOADER in nodes:
        if not {"model", "samples", "width", "height"} <= _input_names(nodes[NATIVE_UPSCALER]):
            raise MMH3ResourceError("Native H3 latent upscaler schema changed")
        if "model_name" not in _input_names(nodes[NATIVE_LOADER]):
            raise MMH3ResourceError("Native latent upscaler loader schema changed")
        return "native_v1"
    if UPSCALER_NODE not in nodes:
        raise MMH3ResourceError("H3 upscale needs ComfyUI v0.44 native latent upscaler or Plus/LBH")
    return resolve_upscaler_api(nodes[UPSCALER_NODE])


def resolve_upscaler_model(api, name):
    if _steppe_weights(name):
        raise MMH3ResourceError("Steppe weights require a Steppe method in H3 Refine.")
    if api != "native_v1" or name != DEFAULT_UPSCALER:
        return name
    import folder_paths

    files = folder_paths.get_filename_list("latent_upscale_models")
    if name in files:
        return name
    basename = "minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors"
    matches = [filename for filename in files if filename.replace("\\", "/").rsplit("/", 1)[-1] == basename]
    candidates = [filename for filename in files if not _steppe_weights(filename)]
    if len(matches) != 1 and len(candidates) == 1 and any(t in candidates[0].lower() for t in ("h3", "minimax")):
        # The only installed H3 upscaler under another name. The folder is shared
        # with LTX spatial upscalers, so an unrelated lone file is not guessed.
        matches = candidates
    if len(matches) != 1:
        found = ", ".join(files) if files else "the folder is empty"
        raise MMH3ResourceError(
            f"H3 latent upscaler weights not found. Put {DEFAULT_UPSCALER} or {basename} into "
            f"models/latent_upscale_models and press R (Refresh). Found: {found}.")
    return matches[0]


def upscale_graph(graph, api, **values):
    if api == "native_v1":
        if values['device'] != 'cuda' or values['precision'] != 'bf16':
            raise MMH3ResourceError("Native upscaler uses host device/dtype; use cuda/bf16 defaults or Plus/LBH for explicit overrides")
        name = resolve_upscaler_model(api, values['model_name'])
        model = graph.node(NATIVE_LOADER, model_name=name)
        return graph.node(NATIVE_UPSCALER, model=model.out(0), samples=values['latent'],
                          width=values['target_width'], height=values['target_height'])
    return graph.node(UPSCALER_NODE, **build_upscaler_inputs(api, **values))
