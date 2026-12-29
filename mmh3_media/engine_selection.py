"""H3 Engine model selection: checkpoints, text encoders, VAEs and Fun Control patches.

Shared by the compact F01 nodes, the workflow nodes and refine graph builders. File
lists come from ComfyUI ``folder_paths`` at call time; callers and tests may pass
``list_files`` / ``folder_paths_module`` instead, so this module imports without a
running ComfyUI.
"""
from __future__ import annotations

import json
import logging
import re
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


_FOLDER_MODELS = "diffusion_models"
_UNSUPPORTED = ('hyperflow', 'flash', 'quantfunc', 'hybrid', 'vdn', 'pdmd')
_DECODE_ONLY = ('taeh', 'lightvae', 'decoder')
_FAMILY_LABEL = {"fl2va": "FL2VA", "ref2va": "Ref2VA"}
# Official file names, preferred in this order; other matching names need to be unique.
# Keep existing selections stable and rank additional Comfy-Org/MiniMax-H3 builds next.
_CHECKPOINT_SUFFIXES = ("_pruned_int8_convrot", "_bf16", "", "_int8_convrot", "_pruned_bf16",
                        "_pruned_w6a8", "_pruned_fp8_scaled")
_OFFICIAL = {
    **{family: tuple(f"minimax_h3_{family}{suffix}.safetensors" for suffix in _CHECKPOINT_SUFFIXES)
       for family in _FAMILY_LABEL},
    "clip_name": ("qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors", "qwen3vl_32b_nvfp4.safetensors",
                  "qwen3vl_32b_minimax_h3_int8_convrot.safetensors", "qwen3vl_32b_minimax_h3_bf16.safetensors"),
    "video_vae_name": ("minimax_h3_video_vae_int8_convrot.safetensors", "minimax_h3_video_vae_fp16.safetensors",
                       "minimax_h3_video_vae.safetensors", "minimax_h3_vae.safetensors"),
    "audio_vae_name": ("minimax_h3_audio_vae_fp32.safetensors", "minimax_h3_audio_vae.safetensors"),
}
_FAMILY_NEED = {"fl2va": "a prompt with optional keyframes needs FL2VA",
                "ref2va": "this graph uses references, which need Ref2VA"}
# slot -> (label, folder, what Auto looks for, official file name)
_SLOTS = {
    "clip_name": ("Text encoder", "text_encoders", 'a Qwen3-VL encoder with "qwen" and "h3" or "minimax" in its name',
                  "qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors"),
    "video_vae_name": ("Video VAE", "vae", 'an H3 video VAE with "vae" and "h3" or "minimax" in its name',
                       "minimax_h3_video_vae_int8_convrot.safetensors"),
    "audio_vae_name": ("Audio VAE", "vae", 'an H3 audio VAE with "audio" and "h3" or "minimax" in its name',
                       "minimax_h3_audio_vae_fp32.safetensors"),
}


def _base(name: str) -> str:
    return PurePosixPath(str(name).replace("\\", "/")).name.lower()


def is_sol_vae(name: str) -> bool:
    """Folder names such as 'high_resolution' do not identify a Sol decoder."""
    return bool(re.search(r"(?<![a-z])sol(?=$|[^a-z]|h3|vae)", _base(name)))


def _found(rejected: list) -> str:
    if not rejected:
        return " Found: nothing usable."
    shown = "; ".join(f"{name} - {why}" for name, why in rejected[:4])
    return f" Found: {shown}{'; ...' if len(rejected) > 4 else ''}."


def _pick(names: list, official: tuple) -> str | None:
    """An official name in preference order, else the only candidate; ``None`` when several fit."""
    for wanted in official:
        hits = sorted((n for n in names if _base(n) == wanted), key=str.lower)
        if hits:
            return hits[0]
    if len(names) == 1:
        if official:
            LOGGER.warning("H3 Engine: Auto uses %s, which is not an official H3 file name", names[0])
        return names[0]
    return None


def _ambiguous(head: str, names: list) -> str:
    return f"{head}: several files fit, select one in H3 Engine: {', '.join(sorted(names, key=str.lower))}."


def _checkpoint_choice(family: str, files: Iterable[str], omniref: bool = False, *,
                       sampling_profile: str | None = None) -> tuple[str | None, str]:
    """Auto checkpoint for ``family``, or ``(None, why nothing fits)`` naming every rejected file."""
    from .fasth3_omniref import FASTH3_OMNIREF_CHECKPOINTS, FASTH3_OMNIREF_PROFILE
    from .fasth3_v2 import FASTH3_V2_PROFILE, is_fasth3_v2_checkpoint
    from .sampling_presets import TURBOH3_PROFILE, is_turboh3_checkpoint
    files = list(files)
    if omniref:
        sampling_profile = FASTH3_OMNIREF_PROFILE
    # An explicitly selected distilled preset needs the corresponding full model.
    # Ordinary Auto sampling must never switch from a base checkpoint to one of these.
    dedicated = {
        FASTH3_OMNIREF_PROFILE: ("FastH3 OmniRef", FASTH3_OMNIREF_CHECKPOINTS),
        FASTH3_V2_PROFILE: ("FastH3 V2", ("fastvideo_fasth3_8step_v2_pruned_int8_convrot.safetensors",
                                          "fastvideo_fasth3_8step_v2_pruned_bf16.safetensors")),
        TURBOH3_PROFILE: ("TurboH3 I2VA", ("minimax_h3_fl2va_turboh3_i2va_pruned_int8_convrot.safetensors",)),
    }
    if sampling_profile in dedicated:
        label, filenames = dedicated[sampling_profile]
        for filename in filenames:
            matches = [name for name in files if _base(name) == filename]
            if len(matches) == 1:
                return matches[0], ""
            if matches:
                return None, _ambiguous(label, matches)
        return None, (f"Model ({label}) -> models/{_FOLDER_MODELS}: install {' or '.join(filenames)} "
                      "or select the matching complete checkpoint in H3 Engine.")
    other = "ref2va" if family == "fl2va" else "fl2va"
    candidates, rejected = [], []
    for name in files:
        lower, base = name.lower(), _base(name)
        token = next((t for t in _UNSUPPORTED if t in base), None)
        selected_only = is_fasth3_v2_checkpoint(name) or is_turboh3_checkpoint(name)
        if family in base and lower.endswith(".safetensors") and not token and not selected_only:
            candidates.append(name)
        elif not any(t in lower for t in ("minimax", "h3", "fl2va", "ref2va")):
            continue
        elif lower.endswith(".gguf"):
            rejected.append((name, "GGUF is not supported, install the .safetensors"))
        elif token:
            rejected.append((name, f"Auto skips {token} builds"))
        elif is_fasth3_v2_checkpoint(name):
            rejected.append((name, "FastH3 v2 is used only when selected in H3 Engine"))
        elif is_turboh3_checkpoint(name):
            rejected.append((name, "TurboH3 is used only when selected"))
        elif other in base:
            rejected.append((name, f"this is {_FAMILY_LABEL[other]}; {_FAMILY_NEED[family]}"))
        elif not lower.endswith(".safetensors"):
            rejected.append((name, "not a .safetensors file"))
        else:
            rejected.append((name, f'no "{family}" in the file name'))
    if candidates:
        picked = _pick(candidates, _OFFICIAL[family])
        if picked:
            return picked, ""
        return None, _ambiguous(f"Model ({_FAMILY_LABEL[family]} checkpoint) -> models/{_FOLDER_MODELS}", candidates)
    return None, (f"Model ({_FAMILY_LABEL[family]} checkpoint; {_FAMILY_NEED[family]}) -> models/{_FOLDER_MODELS}: expected a "
                  f'.safetensors with "{family}" in its name, e.g. minimax_h3_{family}_pruned_int8_convrot.safetensors.'
                  + _found(rejected))


def _asset_choice(slot: str, files: Iterable[str]) -> tuple[str | None, str]:
    """Auto file for a text-encoder or VAE slot, or ``(None, why nothing fits)``.

    A name with ``h3`` or ``minimax`` wins. A lone Qwen3-VL text encoder is accepted
    too, so a renamed official file still works; VAEs of other models are too common
    in ``models/vae`` to guess from.
    """
    label, folder, wanted, example = _SLOTS[slot]
    kinds, rejected = [], []
    for name in files:
        lower = _base(name)
        if name == NO_MODEL_PLACEHOLDER:
            continue
        if lower.endswith(".gguf"):
            rejected.append((name, "GGUF is not supported by the standard loader"))
        elif slot == "clip_name":
            if "qwen" in lower:
                kinds.append(name)
        elif "vae" not in lower and "audio" not in lower:
            continue
        elif is_sol_vae(name) or any(t in lower for t in _DECODE_ONLY):
            rejected.append((name, "decode-only, has no encoder"))
        elif ("audio" in lower) != (slot == "audio_vae_name"):
            rejected.append((name, "this is the audio VAE" if "audio" in lower else "this is a video VAE"))
        else:
            kinds.append(name)
    named = [n for n in kinds if "h3" in _base(n) or "minimax" in _base(n) or _base(n) in _OFFICIAL[slot]]
    # Qwen3-VL only: plain Qwen3 encoders (Z-Image, FLUX.2 Klein) share models/text_encoders.
    lone = [n for n in kinds if "qwen3" in _base(n) and "vl" in _base(n)] if slot == "clip_name" else []
    if not named and len(lone) == 1:
        LOGGER.info("H3 Engine: Auto accepted the only Qwen3-VL text encoder %s", lone[0])
        named = lone
    if named:
        picked = _pick(named, _OFFICIAL[slot])
        if picked:
            return picked, ""
        return None, _ambiguous(f"{label} -> models/{folder}", named)
    rejected += [(n, "not named h3/minimax; select it in H3 Engine if it is the H3 file") for n in kinds]
    return None, f"{label} -> models/{folder}: expected {wanted}, e.g. {example}." + _found(rejected)


def _missing(problems: list, total: int = 1) -> MMH3ResourceError:
    head = (f"H3 Engine (Auto) cannot start: {len(problems)} of {total} model files are missing or ambiguous."
            if total > 1 else "H3 Engine (Auto) cannot choose a model file.")
    return MMH3ResourceError("\n".join([head, *("- " + p for p in problems),
                                        "Install the files and press R (Refresh), or select existing files in H3 Engine."]))


def _slot_of(folder: str, tokens: Iterable[str]) -> str | None:
    if folder == "text_encoders":
        return "clip_name"
    if folder == "vae":
        return "audio_vae_name" if "audio" in tuple(tokens) else "video_vae_name"
    return None


def select_checkpoint(requested: str, family: str, files: Iterable[str], *, omniref: bool = False) -> str:
    if requested != "Auto":
        base = _base(requested)
        if base.endswith(".gguf") or any(t in base for t in ("hyperflow", "quantfunc", "vdn", "pdmd")):
            raise MMH3ResourceError("This checkpoint needs a different H3 runtime/loader: " + requested)
        return requested
    name, problem = _checkpoint_choice(family, files, omniref)
    if name is None:
        raise _missing([problem])
    return name


def require_standard_asset(name: str) -> None:
    if name.lower().endswith(".gguf"):
        raise MMH3ResourceError("GGUF is not supported by the standard loader: " + name)


def select_asset(folder: str, requested: str, tokens: Iterable[str], exclude: Iterable[str] = (), *,
                 list_files: ListFiles | None = None) -> str:
    if requested != "Auto":
        if folder in {"text_encoders", "vae"}:
            require_standard_asset(requested)
        return requested
    tokens, exclude = tuple(tokens), tuple(exclude)
    choices = catalog(folder, tokens, exclude, list_files=list_files)
    slot = _slot_of(folder, tokens)
    if slot:
        result, problem = _asset_choice(slot, choices)
        if result is None:
            raise _missing([problem])
    else:
        matches = [n for n in choices if n != NO_MODEL_PLACEHOLDER and all(t in n.lower() for t in tokens)
                   and not any(t in n.lower() for t in exclude)]
        if not matches:
            raise MMH3ResourceError(f"No file in models/{folder} has {'/'.join(tokens)} in its name. Install it, "
                                    "or select one in H3 Engine.")
        result = min(matches, key=lambda n: ('int8_convrot' not in n.lower(), n.lower()))
    LOGGER.info("H3 Engine: Auto selected %s", result)
    return result


def resolve_engine_assets(config: dict, family: str, *, list_files: ListFiles | None = None,
                          omniref: bool = False, sampling_profile: str | None = None) -> dict:
    """Resolve the checkpoint, text encoder and both VAEs at once.

    Every slot left on Auto is checked before anything is reported, so a fresh install
    gets one error that lists each missing file, its folder and why an installed file
    was not used, instead of one error per run.
    """
    list_files = list_files or model_files
    assets, problems = {}, []
    requested = config.get("checkpoint", "Auto")
    if requested != "Auto":
        assets["checkpoint"] = select_checkpoint(requested, family, ())
    else:
        assets["checkpoint"], problem = _checkpoint_choice(family, list_files(_FOLDER_MODELS), omniref,
                                                           sampling_profile=sampling_profile)
        if problem:
            problems.append(problem)
    for slot, (_, folder, _, _) in _SLOTS.items():
        requested = config.get(slot, "Auto")
        if requested != "Auto":
            assets[slot] = select_asset(folder, requested, ())
            continue
        assets[slot], problem = _asset_choice(slot, list_files(folder))
        if problem:
            problems.append(problem)
    if problems:
        raise _missing(problems, 4)
    if is_sol_vae(assets["video_vae_name"]):
        raise MMH3ResourceError("Sol VAE only decodes. In H3 Engine select an H3 video VAE with an encoder "
                                "and choose Sol under Decoder VAE.")
    for slot in _SLOTS:
        if config.get(slot, "Auto") == "Auto":
            LOGGER.info("H3 Engine: Auto selected %s", assets[slot])
    return assets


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


def model_family_note(task: str, checkpoint: str) -> str:
    """Text for the node summary when the selected checkpoint is not proven to fit the task."""
    report = validate_generation_model_family(task, checkpoint_name=checkpoint)
    return " ".join(item.message for item in report.diagnostics
                    if item.code in ("model_family_mismatch", "experimental_model_family_requires_opt_in", "turboh3_i2va_only"))
