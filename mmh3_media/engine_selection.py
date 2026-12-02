"""H3 Engine model selection: checkpoints, text encoders, VAEs and Fun Control patches.

Shared by the compact F01 nodes, the workflow nodes and refine graph builders. File
lists come from ComfyUI ``folder_paths`` at call time; callers and tests may pass
``list_files`` / ``folder_paths_module`` instead, so this module imports without a
running ComfyUI.
"""
from __future__ import annotations

import json
import logging
from pathlib import PurePosixPath
from typing import Any, Callable, Iterable

from .errors import MMH3ResourceError
from .generation_contract import validate_generation_model_family

LOGGER = logging.getLogger(__name__)

NO_MODEL_PLACEHOLDER = "(install a model)"

ListFiles = Callable[[str], list]


def _folder_paths():
    import folder_paths  # type: ignore  # supplied by the ComfyUI host
    return folder_paths


def model_files(folder: str) -> list:
    return list(_folder_paths().get_filename_list(folder))


def catalog(folder: str, tokens: Iterable[str], exclude: Iterable[str] = (), *,
            list_files: ListFiles | None = None) -> list:
    """Most specific names first; a name with an excluded token (audio for video) comes last."""
    tokens, exclude = tuple(tokens), tuple(exclude)

    def rank(name):
        lower = name.lower()
        return (any(t in lower for t in exclude), -sum(t in lower for t in tokens), lower)

    return sorted((list_files or model_files)(folder), key=rank) or [NO_MODEL_PLACEHOLDER]


def select_checkpoint(requested: str, family: str, files: Iterable[str], *, omniref: bool = False) -> str:
    from .fasth3_omniref import omniref_checkpoint_names
    from .fasth3_v2 import is_fasth3_v2_checkpoint
    def supported(name):
        lower = name.lower()
        return (lower.endswith('.safetensors') and not any(t in lower for t in
                ('hyperflow', 'flash', 'quantfunc', 'hybrid', 'vdn', 'pdmd'))
                and ('minimax' in lower or 'h3' in lower))
    if requested != "Auto":
        if requested.lower().endswith(".gguf") or any(t in requested.lower() for t in ("hyperflow", "quantfunc", "vdn", "pdmd")):
            raise MMH3ResourceError("This checkpoint needs a different H3 runtime/loader: " + requested)
        return requested
    if omniref:
        checkpoints = omniref_checkpoint_names(files)
        if not checkpoints:
            raise MMH3ResourceError("Install an official FastH3 OmniRef INT8 ConvRot or BF16 checkpoint in models/diffusion_models")
        return checkpoints[0]
    candidates = [n for n in files if supported(n) and family in PurePosixPath(n.replace("\\", "/")).name.lower()
                  and not is_fasth3_v2_checkpoint(n)]
    if not candidates:
        raise MMH3ResourceError(f"No MiniMax H3 {family} checkpoint in models/diffusion_models. Install the {family} "
                                "safetensors listed in the README, or select a checkpoint in H3 Engine.")
    return min(candidates, key=lambda n: ('pruned_int8_convrot' not in n.lower(), n.lower()))


def select_asset(folder: str, requested: str, tokens: Iterable[str], exclude: Iterable[str] = (), *,
                 list_files: ListFiles | None = None) -> str:
    if requested != "Auto":
        return requested
    tokens, exclude = tuple(tokens), tuple(exclude)
    choices = catalog(folder, tokens, exclude, list_files=list_files)
    if choices == [NO_MODEL_PLACEHOLDER]:
        raise MMH3ResourceError(f"models/{folder} is empty. Install the MiniMax H3 files listed in the README, "
                                "or select a file in H3 Engine.")
    matches = [n for n in choices if all(t in n.lower() for t in tokens)
               and not any(t in n.lower() for t in exclude)]
    if folder == 'text_encoders':
        matches = [n for n in choices if 'qwen' in n.lower() and ('h3' in n.lower() or 'minimax' in n.lower())]
    if folder == 'vae':
        if 'video' in tokens:
            matches = [n for n in choices if all(t in n.lower() for t in tokens if t != 'video') and 'vae' in n.lower() and 'audio' not in n.lower()]
        matches = [n for n in matches if not any(t in n.lower() for t in ('sol', 'taeh', 'lightvae', 'decoder'))]
    if not matches:
        raise MMH3ResourceError(f"No MiniMax H3 file in models/{folder} matches {'/'.join(tokens)}. Install it (see the "
                                "README) or select one in H3 Engine.")
    result = min(matches, key=lambda n: ('int8_convrot' not in n.lower(), n.lower()))
    LOGGER.info("H3 Engine: Auto selected %s", result)
    return result


def select_control_checkpoint(requested: str, algorithm: str = "", *, folder_paths_module: Any = None) -> str:
    """Auto prefers a Fun Control checkpoint whose precision matches the configured algorithm."""
    if requested and requested != "Auto":
        return requested
    from .h3_fun_model_patch import available_h3_fun_checkpoints
    files = [n for n in available_h3_fun_checkpoints(folder_paths_module or _folder_paths())
             if "fun" in n.lower() or "control" in n.lower()]
    if not files:
        raise MMH3ResourceError("No H3 Fun Control checkpoint in models/model_patches or models/controlnet. Install one "
                                "(see the README) or set H3 Control to Off.")
    wanted = "bf16" if algorithm.endswith("_bf16") else "int8"
    return sorted(files, key=lambda n: (wanted not in n.lower(), "h3" not in n.lower(), n.lower()))[0]


def engine_config(checkpoint="Auto", clip_name="Auto", video_vae_name="Auto", audio_vae_name="Auto", profile="Auto",
                  mode="auto", lora_entries_json="[]", speed="Off", decoder_vae_name="Same as encoder",
                  vae_compute_dtype="default", context_windows="Off") -> dict:
    """The H3 Engine wire configuration; the defaults are what an unconnected engine input means."""
    from .turbo_loras import build_lora_selection
    return {"checkpoint": checkpoint, "clip_name": clip_name, "video_vae_name": video_vae_name,
            "audio_vae_name": audio_vae_name, "profile": profile, "loras": build_lora_selection(mode, lora_entries_json),
            "speed": speed, "decoder_vae_name": decoder_vae_name, "vae_compute_dtype": vae_compute_dtype,
            "context_windows": context_windows}


def parse_engine_config(engine: Any) -> dict:
    """An empty engine input selects Auto, exactly as an H3 Engine node left at its defaults."""
    if engine is None or (isinstance(engine, str) and not engine.strip()):
        return engine_config()
    try:
        config = json.loads(engine)
    except (TypeError, ValueError) as exc:
        raise MMH3ResourceError("The engine input is not an H3 Engine configuration. Connect the H3 Engine output, "
                                "or leave the input empty for Auto.") from exc
    if not isinstance(config, dict):
        raise MMH3ResourceError("The engine input is not an H3 Engine configuration. Connect the H3 Engine output, "
                                "or leave the input empty for Auto.")
    return config


def warn_model_family(task: str, checkpoint: str):
    report = validate_generation_model_family(task, checkpoint_name=checkpoint)
    for item in report.diagnostics:
        if item.severity == "warning":
            LOGGER.warning("H3 model: %s", item.message)
    return report
