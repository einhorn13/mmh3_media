from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import logging
from typing import Any

from .errors import MMH3ResourceError
from .util import deep_copy_json
from .fasth3 import FASTH3_PROFILE
from .fasth3_v2 import FASTH3_V2_PROFILE
from .fasth3_omniref import FASTH3_OMNIREF_LABEL, FASTH3_OMNIREF_PROFILE


STANDARD_PROFILE = "standard (20 steps)"
TURBO_4_PROFILE = "turbo (4 steps)"
TURBO_8_PROFILE = "turbo (8 steps)"
VDN_DMD_PROFILE = "vdn-h3 dmd (8 steps)"
VDN_STAGE_B_PROFILE = "vdn-h3 stage-b (50 steps)"
TAOMATE_3_PROFILE = "Taomate - 3 steps (experimental)"
TAOMATE_6_PROFILE = "Taomate - 6 steps (experimental)"
TAOMATE_8_PROFILE = "Taomate Ref2VA - 8 steps (experimental)"
EINHORN_6_PROFILE = "einhorn (6 steps)"
ANYFLOW2_PROFILE = "AnyFlow 2.0 - 4 steps"
EXPRESS_FAST = "H3 Express Fast + LynnReal"
EXPRESS_SMD = "H3 Express Fast + SMD + LynnReal"
EXPRESS_PROFILES = (EXPRESS_FAST, EXPRESS_SMD)
# TurboH3-FL2VA-I2VA: a complete DMD transformer, not a LoRA.  Source schedule
# (https://huggingface.co/TurboDiffusion/TurboH3-FL2VA-I2VA, adaln/adaln_i2va_s5_v12_a3.json):
# i2va, steps=5 (4 updates), video_shift 12, audio_shift 3; its baked timesteps
# (1 - sigma) are video .027/.077/.2 and audio .1/.25/.5 after t=0.  Comfy's
# ``simple`` scheduler at 4 steps gives video sigmas 1, .973, .923, .8, 0 and, via
# ModelSamplingAV's audio scale 12/3, audio 1, .9, .75, .5, 0 -- the same points.
# Kijai's Comfy conversion states euler/simple, 4 steps, CFG 1.0.
TURBOH3_PROFILE = "turboh3 i2va (4 steps)"
TURBOH3_LABEL = "TurboH3 I2VA - 4 steps"
TAOMATE_LORA = "taomate_3step_lora_avg_rank_19_bf16.safetensors"
TAOMATE_RECIPES = {
    TAOMATE_3_PROFILE: (3, [1.0, 0.961165, 0.853333, 0.0], 1.0, ["fl2va"]),
    TAOMATE_6_PROFILE: (6, [1.0, 0.9806, 0.9612, 0.9072, 0.8533, 0.64, 0.0], 1.0, ["fl2va"]),
    TAOMATE_8_PROFILE: (8, None, 0.7, ["ref2va"]),
}
CUSTOM_PROFILE = "custom"
SAMPLING_PRESET_CONTRACT = "mmh3_h3_sampling_preset_v2"
SAMPLING_PROFILES = (
    STANDARD_PROFILE,
    TURBO_4_PROFILE,
    TURBO_8_PROFILE,
    FASTH3_PROFILE,
    FASTH3_V2_PROFILE,
    FASTH3_OMNIREF_PROFILE,
    VDN_DMD_PROFILE,
    VDN_STAGE_B_PROFILE,
    *TAOMATE_RECIPES,
    EINHORN_6_PROFILE,
    ANYFLOW2_PROFILE,
    *EXPRESS_PROFILES,
    TURBOH3_PROFILE,
    CUSTOM_PROFILE,
)
PROFILE_PRESETS: dict[str, dict[str, Any]] = {
    ANYFLOW2_PROFILE: {
        "steps": 4, "video_shift": 12.0, "audio_shift": 3.0, "sampler": "euler", "scheduler": "anyflow2",
        "sigma_preset": "anyflow2", "runtime_validated": False, "trajectory": "anyflow2_t2va_4",
        "supported_task_families": ["fl2va", "ref2va"],
        "recommended_lora": "AnyFlow2-H3-T2VA-33B-4step.pt",
        "task_overrides": {"ref2va": {"recommended_lora": "AnyFlow2-H3-Ref2VA-33B-4step.pt",
                                      "trajectory": "anyflow2_ref2va_4"}},
    },
    # The AdaLN table is baked for this task and these shifts only: no LoRA, no other schedule.
    TURBOH3_PROFILE: {
        "steps": 4, "video_shift": 12.0, "audio_shift": 3.0,
        "sampler": "euler", "scheduler": "simple",
        "sigma_preset": "scheduler_generated", "runtime_validated": False,
        "trajectory": "turboh3_i2va_dmd4", "supported_task_families": ["fl2va"],
    },
    FASTH3_V2_PROFILE: {
        "steps": 8, "video_shift": 10.0, "audio_shift": 3.0,
        "sampler": "res_multistep", "scheduler": "simple",
        "sigma_preset": "scheduler_generated", "runtime_validated": False,
        "trajectory": "fasth3_v2_comfy_native8", "supported_task_families": ["fl2va"],
    },
    FASTH3_OMNIREF_PROFILE: {
        "steps": 8, "video_shift": 12.0, "audio_shift": 3.0,
        "sampler": "euler", "scheduler": "simple",
        "sigma_preset": "scheduler_generated", "runtime_validated": False,
        "trajectory": "fasth3_omniref_comfy_native8", "supported_task_families": ["ref2va"],
    },
    FASTH3_PROFILE: {
        "steps": 6, "video_shift": 12.0, "audio_shift": 3.0,
        "sampler": "res_multistep", "scheduler": "simple",
        "sigma_preset": "scheduler_generated", "runtime_validated": False,
        "trajectory": "fasth3_dense_6",
    },
    STANDARD_PROFILE: {
        "steps": 20,
        "video_shift": 12.0,
        "audio_shift": 3.0,
        "sampler": "res_multistep",
        "scheduler": "simple",
        "sigma_preset": "scheduler_generated",
        "runtime_validated": True,
        "trajectory": "h3_base_20",
    },
    # VDN is an architecture/trajectory pair, not a generic attention backend.  These
    # presets intentionally do NOT load ordinary H3 Turbo LoRAs.  ApplyVDNH3 owns the
    # released VDN trajectory adapter for the DMD path.
    VDN_DMD_PROFILE: {
        "steps": 8,
        "video_shift": 12.0,
        "audio_shift": 3.0,
        "sampler": "res_multistep",
        "scheduler": "simple",
        "sigma_preset": "scheduler_generated",
        "runtime_validated": False,
        "trajectory": "vdn_dmd8",
        "vdn_required": True,
    },
    VDN_STAGE_B_PROFILE: {
        "steps": 50,
        "video_shift": 12.0,
        "audio_shift": 3.0,
        "sampler": "res_multistep",
        "scheduler": "simple",
        "sigma_preset": "scheduler_generated",
        "runtime_validated": False,
        "trajectory": "vdn_stage_b50",
        "vdn_required": True,
    },
    # A tuned community stack: Ref2VA Turbo plus TaoMate, Pika Flex and FL-into-Ref
    # adapters. H3 Engine applies "optimizations" when its Optimizations is Off.
    EINHORN_6_PROFILE: {
        "supported_task_families": ["fl2va", "ref2va"],
        "steps": 6, "video_shift": 10.0, "audio_shift": 3.0,
        "sampler": "res_multistep", "scheduler": "simple",
        "sigma_preset": "scheduler_generated", "runtime_validated": False,
        "trajectory": "einhorn_6",
        "recommended_lora": "minimax\\turbo\\minimax_h3_ref2va_turbo_4step_v1.0_768p_bf16.safetensors",
        "extra_loras": [
            {"name": "minimax\\turbo\\TaoMate-3step.safetensors", "strength": 0.3},
            {"name": "minimax\\custom\\pika_h3_flex_ref2va_v1_avg_rank_55_bf16.safetensors", "strength": 1.0},
            {"name": "minimax\\minimax_h3_fl_into_ref_lora_r256_bf16.safetensors", "strength": 0.25},
        ],
        "optimizations": {
            "attention": {"attention": "Sol (ComfyUI)", "sol_tau": 1.0, "sol_start_percent": 0.2, "sol_end_percent": 0.9,
                          "sol_min_tokens": 4096, "sol_extra_tokens": 256,
                          "sol_sink_conditioning": "exact_kv_and_rows", "sol_dense_blocks": ""},
            "fp16_accumulation": "Enabled", "sage_attention": "auto", "sage_allow_compile": False,
        },
    },
}
TURBO_RECIPES: dict[str, dict[str, Any]] = {
    TURBO_4_PROFILE: {
        "supported_task_families": ["fl2va", "ref2va"],
        "steps": 4,
        "video_shift": 6.0,
        "audio_shift": 3.0,
        "sampler": "euler",
        "scheduler": "simple",
        "sigma_preset": "scheduler_generated",
        "runtime_validated": True,
        "trajectory": "h3_turbo4",
        "recommended_lora": "minimax\\turbo\\minimax_h3_fl2v_turbo_4step_v1.3_768p_comfyui_bf16.safetensors",
        "alternative_loras": [
            "minimax\\turbo\\minimax_h3_fl2va_turbo_4step_v1.3_768p_bf16.safetensors",
        ],
        "task_overrides": {
            # lightx2v Ref2V keeps the 12/3 shifts (the shift-6 advice is FL2V-only, discussion #57).
            "ref2va": {
                "video_shift": 12.0,
                "recommended_lora": "minimax\\turbo\\minimax_h3_ref2v_turbo_4step_v1.0_768p_comfyui_bf16.safetensors",
                "alternative_loras": [
                    "minimax\\turbo\\minimax_h3_ref2va_turbo_4step_v1.0_768p_bf16.safetensors",
                ],
            },
        },
    },
    TURBO_8_PROFILE: {
        "supported_task_families": ["fl2va", "ref2va"],
        "steps": 8,
        "video_shift": 6.0,
        "audio_shift": 3.0,
        "sampler": "euler",
        "scheduler": "simple",
        "sigma_preset": "scheduler_generated",
        "runtime_validated": False,
        "trajectory": "h3_turbo8",
        "recommended_lora": "minimax\\turbo\\minimax_h3_fl2v_turbo_8step_v1.2_768p_comfyui_bf16.safetensors",
        "task_overrides": {
            "ref2va": {
                "video_shift": 12.0,
                "runtime_validated": True,
                "recommended_lora": "minimax\\turbo\\minimax_h3_ref2v_turbo_8step_v1.1_768p_comfyui_bf16.safetensors",
            },
        },
    },
}

for _profile in EXPRESS_PROFILES:
    PROFILE_PRESETS[_profile] = {
        "steps": 3, "video_shift": 12.0, "audio_shift": 3.0,
        "sampler": "euler", "scheduler": "simple", "sigma_preset": "explicit",
        "sigmas": [1.0, 0.96, 0.706, 0.0], "runtime_validated": False,
        "trajectory": "h3_express3", "supported_task_families": ["fl2va"],
        "recommended_lora": "minimax_h3_fl2v_lightx2v_turbo_4to8step_v0.1-v1.0_768p_v4_step600_dareties.safetensors",
        "lora_strength": 0.9,
        "extra_loras": [{"name": "SMD-MiniMax-H3-T2VA-4step.safetensors", "strength": 0.3}] if _profile == EXPRESS_SMD else [],
        "optimizations": {
            "attention": {"attention": "Sol (ComfyUI)", "sol_tau": 1.3,
                          "sol_start_percent": 0.1, "sol_end_percent": 1.0,
                          "sol_min_tokens": 12288, "sol_extra_tokens": 256,
                          "sol_sink_conditioning": "exact_kv_and_rows", "sol_dense_blocks": ""},
            "fp16_accumulation": "Default", "sage_attention": "disabled",
        },
    }

for _profile, (_steps, _sigmas, _strength, _tasks) in TAOMATE_RECIPES.items():
    PROFILE_PRESETS[_profile] = {
        "steps": _steps, "video_shift": 12.0, "audio_shift": 3.0,
        "sampler": "euler", "scheduler": "simple",
        "sigma_preset": "explicit" if _sigmas else "scheduler_generated",
        "sigmas": _sigmas, "lora_strength": _strength,
        "supported_task_families": _tasks, "recommended_lora": TAOMATE_LORA,
        "runtime_validated": False, "trajectory": f"taomate_experimental_{_steps}",
        "extra_loras": [{"name": "Motion_BoosterV2.safetensors", "strength": 0.6}] if _steps == 6 else [],
    }


@dataclass(frozen=True)
class SamplingPreset:
    profile: str
    task_family: str
    steps: int
    video_shift: float
    audio_shift: float
    sampler: str
    scheduler: str
    sigma_preset: str
    recommended_lora: str | None
    runtime_validated: bool
    trajectory: str
    vdn_required: bool = False
    sigmas: tuple[float, ...] | None = None
    lora_strength: float = 1.0
    extra_loras: tuple = ()
    alternative_loras: tuple[str, ...] = ()

    @property
    def lora_candidates(self) -> tuple[str, ...]:
        """Adapter files accepted for this recipe, most preferred first."""
        return (self.recommended_lora, *self.alternative_loras) if self.recommended_lora else ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": 2,
            "contract": SAMPLING_PRESET_CONTRACT,
            "profile": self.profile,
            "task_family": self.task_family,
            "steps": self.steps,
            "video_shift": self.video_shift,
            "audio_shift": self.audio_shift,
            "sampler": self.sampler,
            "scheduler": self.scheduler,
            "sigma_preset": self.sigma_preset,
            "recommended_lora": self.recommended_lora,
            "runtime_validated": self.runtime_validated,
            "trajectory": self.trajectory,
            "vdn_required": self.vdn_required,
            **({"sigmas": list(self.sigmas)} if self.sigmas else {}),
            "lora_strength": self.lora_strength,
            "extra_loras": deep_copy_json(list(self.extra_loras)),
            "alternative_loras": list(self.alternative_loras),
        }

    def summary(self) -> str:
        return (
            f"READY · H3 sampling · {self.profile} · {self.steps} steps · "
            f"{self.sampler}/{self.scheduler}"
        )


# Sampling preset labels shown in the UI, mapped to sampling_presets profile IDs.
UI_PROFILE_NAMES = {
    "Standard - 20 steps": "standard (20 steps)",
    "Turbo - 4 steps": "turbo (4 steps)",
    "Turbo - 8 steps": "turbo (8 steps)",
    "FastH3 V2 - 8 steps": FASTH3_V2_PROFILE,
    FASTH3_OMNIREF_LABEL: FASTH3_OMNIREF_PROFILE,
    "FastH3 dense - 6 steps (experimental)": "fasth3 dense experimental (6 steps)",
    "VDN-H3 DMD - 8 steps (experimental)": "vdn-h3 dmd (8 steps)",
    "VDN-H3 Stage-B - 50 steps (experimental)": "vdn-h3 stage-b (50 steps)",
    "Einhorn - 6 steps": EINHORN_6_PROFILE,
    TURBOH3_LABEL: TURBOH3_PROFILE,
    ANYFLOW2_PROFILE: ANYFLOW2_PROFILE,
    "Custom": "custom",
}


def is_turboh3_checkpoint(name) -> bool:
    """Kijai's Comfy conversion of TurboH3-FL2VA-I2VA (``*turboh3*.safetensors`` in diffusion_models)."""
    basename = str(name or "").replace("\\", "/").rsplit("/", 1)[-1].lower()
    return "turboh3" in basename and basename.endswith(".safetensors")


def preset_optimizations(label: str | None) -> dict[str, Any] | None:
    """Recommended H3 Engine optimizations of a UI preset, or None when it has none."""
    recipe = PROFILE_PRESETS.get(UI_PROFILE_NAMES.get(label, label))
    return deep_copy_json(recipe["optimizations"]) if recipe and recipe.get("optimizations") else None


def build_sampling_preset(
    *,
    profile: str,
    task_family: str,
    custom_steps: int = 20,
    custom_video_shift: float = 12.0,
    custom_audio_shift: float = 3.0,
    custom_sampler: str = "res_multistep",
    custom_scheduler: str = "simple",
    warn: bool = True,
) -> SamplingPreset:
    if task_family not in {"fl2va", "ref2va"}:
        raise MMH3ResourceError("H3 sampling task family must be fl2va or ref2va")
    if profile not in SAMPLING_PROFILES:
        raise MMH3ResourceError(f"Unknown H3 sampling preset {profile!r}")

    if profile == CUSTOM_PROFILE:
        if int(custom_steps) < 1:
            raise MMH3ResourceError("Custom H3 sampling steps must be positive")
        recipe = {
            "steps": int(custom_steps),
            "video_shift": float(custom_video_shift),
            "audio_shift": float(custom_audio_shift),
            "sampler": str(custom_sampler),
            "scheduler": str(custom_scheduler),
            "sigma_preset": "scheduler_generated",
            "runtime_validated": False,
            "trajectory": "custom",
        }
    else:
        recipe = deep_copy_json(PROFILE_PRESETS.get(profile) or TURBO_RECIPES[profile])
        supported = recipe.pop("supported_task_families", [task_family])
        overrides = recipe.pop("task_overrides", {})
        if task_family not in supported and warn:
            logging.getLogger(__name__).warning(
                "Sampling preset %r was not designed for task family %r; attempting the requested recipe.", profile, task_family
            )
        recipe.update(deep_copy_json(overrides.get(task_family, {})))

    return SamplingPreset(
        profile=profile,
        task_family=task_family,
        steps=int(recipe["steps"]),
        video_shift=float(recipe["video_shift"]),
        audio_shift=float(recipe["audio_shift"]),
        sampler=str(recipe["sampler"]),
        scheduler=str(recipe["scheduler"]),
        sigma_preset=str(recipe.get("sigma_preset", "scheduler_generated")),
        recommended_lora=(str(recipe["recommended_lora"]) if recipe.get("recommended_lora") else None),
        runtime_validated=bool(recipe.get("runtime_validated", False)),
        trajectory=str(recipe.get("trajectory") or "unknown"),
        vdn_required=bool(recipe.get("vdn_required", False)),
        sigmas=tuple(recipe["sigmas"]) if recipe.get("sigmas") else None,
        lora_strength=float(recipe.get("lora_strength", 1.0)),
        extra_loras=tuple(recipe.get("extra_loras", [])),
        alternative_loras=tuple(str(name) for name in recipe.get("alternative_loras", [])),
    )


def _basename(name: str) -> str:
    return name.replace("\\", "/").rsplit("/", 1)[-1]


def resolve_installed_lora(candidates, installed) -> str | None:
    """First candidate whose filename is installed exactly once (any subfolder), else None."""
    installed = list(installed)
    for candidate in candidates:
        if sum(_basename(name) == _basename(candidate) for name in installed) == 1:
            return candidate
    return None


def missing_lora_error(label: str, candidates, installed) -> MMH3ResourceError:
    """Explain why no accepted adapter file can be used for a selected preset."""
    installed = list(installed)
    details = []
    for candidate in candidates:
        count = sum(_basename(name) == _basename(candidate) for name in installed)
        details.append(f"{_basename(candidate)} ({'not installed' if count == 0 else f'{count} copies, keep one'})")
    return MMH3ResourceError(
        f"{label} needs one of these LoRA files in models/loras: {'; '.join(details)}. "
        "Install it, or choose another sampling preset."
    )


# Preset labels in the order H3 Sampling lists them.
PRESET_UI_LABELS = (
    "Turbo - 4 steps", "Standard - 20 steps", "Turbo - 8 steps", "FastH3 V2 - 8 steps", FASTH3_OMNIREF_LABEL,
    TAOMATE_3_PROFILE, TAOMATE_6_PROFILE, TAOMATE_8_PROFILE, "Einhorn - 6 steps", TURBOH3_LABEL, ANYFLOW2_PROFILE,
    *EXPRESS_PROFILES,
    "VDN-H3 DMD - 8 steps (experimental)", "VDN-H3 Stage-B - 50 steps (experimental)",
    "FastH3 dense - 6 steps (experimental)", "Custom",
)
TASK_FAMILIES = ("fl2va", "ref2va")


def preset_file_status(label: str, task_family: str, installed) -> dict[str, Any]:
    """Whether a UI preset's packaged LoRA stack is installed, without loading anything.

    ``state`` is ``ok`` (ready, ``files`` lists what will load), ``missing``
    (sampling would stop; ``message`` names the files) or ``manual`` (the file
    is selected in the node).
    """
    profile = UI_PROFILE_NAMES.get(label, label)
    if profile == CUSTOM_PROFILE:
        return {"state": "ok", "files": [], "designed": True, "message": "No packaged LoRA"}
    if profile == FASTH3_PROFILE:
        return {"state": "manual", "files": [], "designed": True, "message": "Select the converted dense LoRA in the node"}
    recipe = PROFILE_PRESETS.get(profile) or TURBO_RECIPES[profile]
    designed = task_family in recipe.get("supported_task_families", [task_family])
    if profile == FASTH3_V2_PROFILE:
        return {"state": "manual", "files": [], "designed": designed,
                "message": "Requires a complete FastH3 V2 checkpoint with native VSA, no LoRA"}
    if profile == FASTH3_OMNIREF_PROFILE:
        return {"state": "manual", "files": [], "designed": designed,
                "message": "Select a complete FastH3 OmniRef checkpoint for Ref2VA"}
    if profile == TURBOH3_PROFILE:
        return {"state": "manual", "files": [], "designed": designed,
                "message": "Select the complete TurboH3 FL2VA-I2VA checkpoint; first frame only (I2VA), no LoRA"}
    preset = build_sampling_preset(profile=profile, task_family=task_family, warn=False)
    note = "" if designed else f" (not designed for {task_family.upper()})"
    if profile == ANYFLOW2_PROFILE and task_family == "fl2va":
        note = " (T2VA, text only)"
    if not preset.recommended_lora:
        return {"state": "ok", "files": [], "designed": designed, "message": "No packaged LoRA" + note}
    installed = list(installed)
    stack = [preset.lora_candidates] + [(extra["name"],) for extra in preset.extra_loras]
    files = []
    for candidates in stack:
        name = resolve_installed_lora(candidates, installed)
        if name is None:
            error = missing_lora_error(f"{label} ({task_family.upper()})", candidates, installed)
            return {"state": "missing", "files": [], "designed": designed, "message": str(error)}
        files.append(_basename(name))
    return {"state": "ok", "files": files, "designed": designed, "message": ", ".join(files) + note}


# Turbo presets H3 Engine Auto tries for a base checkpoint, best first; Standard follows them.
AUTO_TURBO_ORDER = {"fl2va": ("Turbo - 4 steps",), "ref2va": ("Turbo - 8 steps", "Turbo - 4 steps")}


def auto_preset_label(task_family: str, installed, *, turbo_allowed: bool = True) -> str:
    """Preset H3 Engine Auto picks for a base checkpoint: the first turbo of ``AUTO_TURBO_ORDER``
    whose LoRA is installed (when the turbo LoRA mode allows packaged adapters), else Standard."""
    if turbo_allowed:
        installed = list(installed)
        for label in AUTO_TURBO_ORDER.get(task_family, AUTO_TURBO_ORDER["fl2va"]):
            if preset_file_status(label, task_family, installed)["state"] == "ok":
                return label
    return "Standard - 20 steps"


def preset_status_table(installed) -> dict[str, dict[str, dict[str, Any]]]:
    """``{label: {task_family: status}}`` for every preset, plus what H3 Engine Auto picks."""
    installed = list(installed)
    table = {label: {family: preset_file_status(label, family, installed) for family in TASK_FAMILIES}
             for label in PRESET_UI_LABELS}
    table["Auto"] = {}
    for family in TASK_FAMILIES:
        pick = auto_preset_label(family, installed)
        table["Auto"][family] = {"state": "ok", "files": table[pick][family]["files"], "designed": True,
                                 "message": f"Auto → {pick} (FastH3 V2, OmniRef and TurboH3 use their matching presets)"}
    return table


__all__ = [
    "ANYFLOW2_PROFILE",
    "AUTO_TURBO_ORDER",
    "auto_preset_label",
    "CUSTOM_PROFILE",
    "PRESET_UI_LABELS",
    "preset_file_status",
    "preset_status_table",
    "EINHORN_6_PROFILE",
    "PROFILE_PRESETS",
    "SAMPLING_PRESET_CONTRACT",
    "SAMPLING_PROFILES",
    "STANDARD_PROFILE",
    "SamplingPreset",
    "TURBO_4_PROFILE",
    "TURBO_8_PROFILE",
    "TURBO_RECIPES",
    "TURBOH3_LABEL",
    "TURBOH3_PROFILE",
    "is_turboh3_checkpoint",
    "VDN_DMD_PROFILE",
    "VDN_STAGE_B_PROFILE",
    "build_sampling_preset",
    "preset_optimizations",
]


def explicit_preset_sigmas(profile, steps, denoise=1.0):
    """Do not silently resample or truncate a distilled trajectory."""
    if profile is not None and not isinstance(profile, Mapping):
        raise MMH3ResourceError("H3 sampling profile must be a JSON object")
    if not profile or profile.get("sigma_preset") != "explicit":
        return None
    sigmas = profile.get("sigmas", [])
    if (not isinstance(sigmas, (list, tuple)) or type(steps) is not int or steps < 1 or len(sigmas) != steps + 1
            or type(profile.get("steps")) is not int or profile["steps"] != steps
            or type(denoise) not in (int, float) or denoise != 1.0
            or not all(type(s) in (int, float) and 0 <= s <= 1 for s in sigmas)
            or sigmas[0] != 1.0 or sigmas[-1] != 0.0
            or any(a <= b for a, b in zip(sigmas, sigmas[1:]))):
        raise MMH3ResourceError("Explicit H3 sigmas require the preset step count and denoise=1, with a descending 1-to-0 trajectory")
    return list(sigmas)
