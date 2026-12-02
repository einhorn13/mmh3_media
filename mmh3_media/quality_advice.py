"""Informational advice for valid but known-weak H3 settings; it never changes a value.

Only explicit choices are judged: the Auto preset and the shipped defaults never give advice.
Auto picks Turbo - 8 steps for Ref2VA (Turbo - 4 steps when only that LoRA is installed); the
reference advice below is the fidelity side of the 4-step trade-off, shown only when a user chooses it.
Thresholds come from the MiniMax H3 guides (one table, so a new distilled model updates one place):
https://docs.comfy.org/tutorials/video/minimax/minimax-h3 (audio needs 12+ steps, a 4-step turbo
barely applies references, trained range 124-362 frames; 362 = 17*21+5 is on the 17k+5 grid) and
https://docs.comfy.org/tutorials/video/minimax/minimax-h3-native (R2V: prefer 20-25 steps).
"""
from __future__ import annotations

REFERENCE_STEPS = 20
AUDIO_STEPS = 12
LONGEST_TRAINED_FRAMES = 362

# Most important first; ``quality_advice`` reports at most ``limit`` of them.
ADVICE = {
    "reference_turbo": "A 4-step turbo barely applies references; when they must hold, use Standard - 20 steps "
                       "or Custom with 20-25 steps.",
    "reference_steps": "References hold better with 20-25 steps.",
    "audio_steps": "Sound is the weak part below 12 steps; use 12 or more.",
    "long_clip": "H3 was trained on clips up to 362 frames (15 s); longer ones drift more. Use Continue for longer scenes.",
}


def quality_advice(*, mode, profile, frames, steps=20, distilled=False, audio=True, limit=2):
    """``[{"code", "message"}]``, most important first, at most ``limit`` items.

    ``profile`` is the H3 Engine preset label as chosen (``Auto`` is never judged), ``steps`` the
    Custom step count, ``distilled`` true for a distilled checkpoint whose steps follow its own recipe,
    ``audio`` false when the soundtrack is kept rather than generated.
    """
    custom = profile == "Custom" and not distilled
    references = mode == "ref2va"
    found = {
        "reference_turbo": references and profile == "Turbo - 4 steps",
        "reference_steps": references and custom and int(steps) < REFERENCE_STEPS,
        "audio_steps": audio and custom and int(steps) < AUDIO_STEPS,
        "long_clip": int(frames) > LONGEST_TRAINED_FRAMES,
    }
    return [{"code": code, "message": ADVICE[code]} for code in ADVICE if found[code]][:max(0, int(limit))]


__all__ = ["ADVICE", "quality_advice"]
