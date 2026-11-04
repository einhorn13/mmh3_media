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


def select_checkpoint(requested: str, family: str, files: Iterable[str]) -> str:
    if requested != "Auto":
        return requested
    files = list(files)
    candidates = sorted(name for name in files if family in PurePosixPath(name.replace("\\", "/")).name.lower())
    if not candidates:
        if not files:
            raise MMH3ResourceError("No diffusion checkpoints found. Add a model or select one in H3 Engine.")
        # Prefer any H3 checkpoint over an unrelated model that merely sorts first.
        fallback = sorted(files, key=lambda name: (not any(t in name.lower() for t in ("h3", "minimax")), name.lower()))[0]
        LOGGER.warning("H3 Engine: no checkpoint name identifies %s; trying %s", family, fallback)
        return fallback
    if len(candidates) > 1:
        LOGGER.warning("H3 Engine: several %s checkpoints found; using %s. Select a file explicitly to change it.", family, candidates[0])
    return candidates[0]


def select_asset(folder: str, requested: str, tokens: Iterable[str], exclude: Iterable[str] = (), *,
                 list_files: ListFiles | None = None) -> str:
    if requested != "Auto":
        return requested
    tokens, exclude = tuple(tokens), tuple(exclude)
    choices = catalog(folder, tokens, exclude, list_files=list_files)
    if choices == [NO_MODEL_PLACEHOLDER]:
        raise MMH3ResourceError(f"No {folder} files found. Install or select a model in H3 Engine.")
    result = choices[0]
    lower = result.lower()
    if not all(token in lower for token in tokens) or any(token in lower for token in exclude):
        LOGGER.warning("H3 Engine: no %s file matches %s; trying %s", folder, ', '.join(tokens), result)
    else:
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
        raise MMH3ResourceError("No H3 Fun Control checkpoint found in models/model_patches or models/controlnet")
    wanted = "bf16" if algorithm.endswith("_bf16") else "int8"
    return sorted(files, key=lambda n: (wanted not in n.lower(), "h3" not in n.lower(), n.lower()))[0]


def parse_engine_config(engine: Any) -> dict:
    try:
        config = json.loads(engine)
    except (TypeError, ValueError) as exc:
        raise MMH3ResourceError("Connect an H3 Engine configuration") from exc
    if not isinstance(config, dict):
        raise MMH3ResourceError("Invalid H3 Engine configuration")
    return config


def warn_model_family(task: str, checkpoint: str):
    report = validate_generation_model_family(task, checkpoint_name=checkpoint)
    for item in report.diagnostics:
        if item.severity == "warning":
            LOGGER.warning("H3 model: %s", item.message)
    return report
