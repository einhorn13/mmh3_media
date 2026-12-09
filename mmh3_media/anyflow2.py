"""NVlabs AnyFlow 2.0 MiniMax-H3 basis-head adapter and its coupled sigma schedule."""
from pathlib import Path

from .errors import MMH3ResourceError
from .sampling_presets import ANYFLOW2_PROFILE, missing_lora_error


def selected(config):
    profile = config.get("profile")
    return (profile.get("profile") if isinstance(profile, dict) else profile) == ANYFLOW2_PROFILE


def require_generation(config, operation, task=None):
    if selected(config) and (operation != "Generate" or task not in {"t2va", "ref2va"}):
        raise MMH3ResourceError(f"AnyFlow 2.0 supports Generate with T2VA or Ref2VA; "
                                f"{operation} ({task or 'source processing'}) needs another sampling preset")


def check_base(checkpoint, family):
    from .generation_contract import infer_h3_model_family
    name = checkpoint.replace("\\", "/").rsplit("/", 1)[-1].lower()
    if (infer_h3_model_family(name) != family or
            any(token in name for token in ("turbo", "fasth3", "pdd", "dmd", "vdn", "omniref"))):
        raise MMH3ResourceError(f"AnyFlow 2.0 needs a plain MiniMax-H3 {family.upper()} base checkpoint; got {checkpoint}")


def _backend(name):
    from nodes import NODE_CLASS_MAPPINGS
    kind = NODE_CLASS_MAPPINGS.get(name)
    method = {"AnyFlow2LoraLoader": "load", "AnyFlow2Sigmas": "sigmas"}[name]
    if kind is None or not callable(getattr(kind, method, None)):
        raise MMH3ResourceError(f"AnyFlow 2.0 needs {name}. Install NVlabs/AnyFlow branch "
                                "anyflow2-comfyui with native MiniMax-H3 (ComfyUI 0.47+).")
    return kind


def require_backend():
    _backend("AnyFlow2LoraLoader")
    _backend("AnyFlow2Sigmas")


def apply_anyflow2(model, preset):
    import folder_paths
    from .file_hash import sha256_file
    require_backend()
    if getattr(model, "model_options", {}).get("transformer_options", {}).get("anyflow2_head") is not None:
        raise MMH3ResourceError("AnyFlow 2.0 was already applied; connect the base MODEL")
    diffusion = getattr(getattr(model, "model", None), "diffusion_model", None)
    layer = getattr(diffusion, "final_layer", None)
    if getattr(layer, "pdd_steps", None) != 1 or getattr(layer, "audio_out", None) is None:
        raise MMH3ResourceError("AnyFlow 2.0 requires a plain native H3 video/audio output head (pdd_steps=1)")
    installed = folder_paths.get_filename_list("loras")
    matches = [n for n in installed if n.replace("\\", "/").rsplit("/", 1)[-1] == preset.recommended_lora]
    if len(matches) != 1:
        raise missing_lora_error(ANYFLOW2_PROFILE, preset.lora_candidates, installed)
    name = matches[0]
    path = Path(folder_paths.get_full_path_or_raise("loras", name))
    before = path.stat()
    digest = sha256_file(path)
    patched, = _backend("AnyFlow2LoraLoader")().load(model, name, 1.0)
    after = path.stat()
    if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
        raise MMH3ResourceError("AnyFlow 2.0 LoRA changed during loading; retry with the completed file")
    return patched, dict(name=name.replace("\\", "/"), strength_model=1.0, strength_clip=None,
                         loader="AnyFlow2LoraLoader", purpose="acceleration", sha256=digest,
                         reapply_for_high_sigma=False)


def schedule_mode(family):
    if family not in {"fl2va", "ref2va"}:
        raise MMH3ResourceError("AnyFlow 2.0 requires the T2VA or Ref2VA schedule")
    return "t2va" if family == "fl2va" else "ref2va"


def anyflow_sigmas(profile, steps, denoise):
    if steps != 4 or denoise != 1.0:
        raise MMH3ResourceError("AnyFlow 2.0 requires four full steps and denoise=1")
    return _backend("AnyFlow2Sigmas")().sigmas(steps, schedule_mode(profile["task_family"]))[0]
