"""Head blip: a short burst of mumble or noise in the first ~0.5 s of a generated take.

H3 often opens a take with a fragment of speech or noise, then a short pause, then the
real content (the clip inherits the previous clip's "open mouth").  This module finds that
pattern on PCM and, only when asked, replaces the head with silence that fades back in
inside the pause.

Pattern: sound starts within ``ONSET_LIMIT_S``; it falls quiet (``MIN_PAUSE_S`` or longer)
before ``HEAD_WINDOW_S``; sound resumes after the pause; and the onsets are not a steady
rhythm (a beat whose hits are separated by short silences is music, not a blip).

Contract: detection is read-only.  :func:`clean_audio_head` returns a new tensor and never
writes the input; samples at and after ``fade_end`` are bit-identical; the gain is
continuous (zero, then a raised-cosine fade-in that ends inside the pause), so it adds no
click.  It is meant for the delivered copy of a *generated* track only: a protected
(user) soundtrack is never cleaned, and the archived PCM stays original.  Every result is
a report to record in provenance.  Thresholds are provisional until checked on real takes.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import torch

from .audio_finish import _rows, audio_qc_report

HEAD_CONTRACT = "mmh3_audio_head_v1"
HEAD_MODES = ("off", "detect", "clean")
HEAD_WINDOW_S = 0.6       # the pause must start within this head window
MIN_PAUSE_S = 0.12        # shortest pause that separates a blip from the content
ONSET_LIMIT_S = 0.1       # the blip starts at the very beginning of the take
MIN_BURST_S = 0.02
FRAME_S = 0.01            # envelope frame
QUIET_RELATIVE_DB = -30.0  # quiet = 30 dB under the take's 95th-percentile frame
QUIET_FLOOR_DB = -80.0
MIN_LEVEL_DB = -50.0      # a take quieter than this has nothing to detect
RHYTHM_TOLERANCE = 0.1
RHYTHM_REPEATS = 3
FADE_S = 0.05
GUARD_S = 0.005
HEAD_BLIP_HINT = ("generated take opens with a short burst before a pause (mumble / noise); "
                  "enable Clean head for delivery, or reroll / re-prompt the opening")


def _envelope_db(rows: torch.Tensor, hop: int) -> torch.Tensor:
    power = rows.double().square().mean(dim=0)
    frames = -(-int(power.shape[-1]) // hop)
    power = torch.nn.functional.pad(power, (0, frames * hop - int(power.shape[-1])))
    return 10.0 * torch.log10(power.reshape(frames, hop).mean(dim=1) + 1e-20)


def _runs(mask: list[bool], value: bool) -> list[tuple[int, int]]:
    """[start, end) runs of ``value`` in ``mask``."""
    runs, start = [], None
    for index, item in enumerate(mask + [not value]):
        if item == value and start is None:
            start = index
        elif item != value and start is not None:
            runs.append((start, index))
            start = None
    return runs


def _onsets(loud: list[bool], min_gap: int) -> list[int]:
    """Frames where sound starts after at least ``min_gap`` quiet frames (or at the start)."""
    onsets, quiet = [], min_gap
    for index, item in enumerate(loud):
        if item and quiet >= min_gap:
            onsets.append(index)
        quiet = 0 if item else quiet + 1
    return onsets


def _rhythmic(onsets: list[int], first: int, second: int) -> bool:
    """True when the first onset gap repeats ``RHYTHM_REPEATS`` more times (a steady beat)."""
    interval = second - first
    if interval <= 0:
        return False
    later = [b - a for a, b in zip(onsets, onsets[1:]) if a >= second][:RHYTHM_REPEATS]
    return len(later) == RHYTHM_REPEATS and all(abs(gap - interval) <= RHYTHM_TOLERANCE * interval for gap in later)


def detect_head_blip(waveform: torch.Tensor, sample_rate: int) -> dict[str, Any]:
    """Read-only: find a head blip; boundaries are PCM sample indices (one hop per channel)."""
    rows = _rows(waveform)
    rows = rows - rows.mean(dim=-1, keepdim=True)  # a DC offset would fill the pause; new tensor, input untouched
    total = int(rows.shape[-1])
    rate = int(sample_rate)
    hop = max(1, int(round(rate * FRAME_S)))
    report: dict[str, Any] = {"contract": HEAD_CONTRACT, "detected": False, "sample_rate": rate, "samples": total}
    if total < int(rate * (HEAD_WINDOW_S + MIN_PAUSE_S)):
        report["reason"] = "short"
        return report
    env = _envelope_db(rows, hop)
    reference = float(torch.quantile(env, 0.95))
    report["reference_db"] = round(reference, 2)
    if reference < MIN_LEVEL_DB:
        report["reason"] = "quiet"
        return report
    quiet_db = max(QUIET_FLOOR_DB, reference + QUIET_RELATIVE_DB)
    report["quiet_db"] = round(quiet_db, 2)
    loud = (env > quiet_db).tolist()
    pause_frames = int(math.ceil(MIN_PAUSE_S / FRAME_S - 1e-9))
    first = next((index for index, item in enumerate(loud) if item), None)
    if first is None or first * hop > ONSET_LIMIT_S * rate:
        report["reason"] = "no_head_sound"
        return report
    pause = next(((start, end) for start, end in _runs(loud, False)
                  if start > first and end - start >= pause_frames and start * hop <= HEAD_WINDOW_S * rate
                  and end < len(loud)), None)
    if pause is None:
        report["reason"] = "no_pause"
        return report
    burst = sum(loud[first:pause[0]])
    if burst * FRAME_S < MIN_BURST_S - 1e-9:
        report["reason"] = "burst_too_short"
        return report
    onsets = _onsets(loud, pause_frames)
    if _rhythmic(onsets, first, pause[1]):
        report["reason"] = "rhythmic"
        return report
    # Sample-accurate edges: last/first sample above the quiet level (+6 dB peak margin)
    # in the frame next to each envelope edge.
    amplitude = 10.0 ** ((quiet_db + 6.0) / 20.0)
    peak = rows.abs().amax(dim=0)
    lo, hi = max(0, (pause[0] - 1) * hop), min(total, pause[0] * hop)
    above = torch.nonzero(peak[lo:hi] > amplitude)
    burst_end = lo + int(above[-1]) + 1 if len(above) else lo
    lo, hi = max(burst_end, (pause[1] - 1) * hop), min(total, (pause[1] + 1) * hop)
    above = torch.nonzero(peak[lo:hi] > amplitude)
    pause_end = lo + int(above[0]) if len(above) else pause[1] * hop
    report.update({
        "detected": True,
        "burst_start": first * hop,
        "burst_end": burst_end,
        "pause_end": pause_end,
        "burst_s": round(burst_end / rate, 4),
        "pause_s": round((pause_end - burst_end) / rate, 4),
        "burst_peak_db": round(float(env[first:pause[0]].max()), 2),
    })
    return report


def head_blip_warning(detection: Mapping[str, Any]) -> dict[str, Any] | None:
    """The ``head_blip`` QC warning for a detection, in the ``audio_qc_report`` format."""
    if not detection.get("detected"):
        return None
    return {"code": "head_blip", "value": detection["burst_s"],
            "burst_end": detection["burst_end"], "pause_end": detection["pause_end"],
            "message": f"{detection['burst_s']:.2f} s burst, then {detection['pause_s']:.2f} s pause; {HEAD_BLIP_HINT}"}


def head_qc_report(waveform: torch.Tensor, sample_rate: int) -> dict[str, Any]:
    """``audio_qc_report`` plus the head check (``head`` and a ``head_blip`` warning)."""
    report = audio_qc_report(waveform, sample_rate)
    detection = detect_head_blip(waveform, sample_rate)
    report["head"] = detection
    warning = head_blip_warning(detection)
    if warning is not None:
        report["warnings"].append(warning)
    return report


def clean_audio_head(waveform: torch.Tensor, sample_rate: int,
                     detection: Mapping[str, Any] | None = None) -> tuple[torch.Tensor, dict[str, Any]]:
    """``(waveform, report)``: silence the blip and fade back in inside the pause.

    Returns the input object unchanged when nothing is detected or the pause is too short to
    fade in; otherwise a new tensor equal to the input from ``fade_end`` on.
    """
    rate = int(sample_rate)
    detection = dict(detection) if detection is not None else detect_head_blip(waveform, rate)
    report: dict[str, Any] = {"contract": HEAD_CONTRACT, "mode": "clean", "applied": False, "detection": detection}
    if not detection.get("detected"):
        return waveform, report
    burst_end, pause_end = int(detection["burst_end"]), int(detection["pause_end"])
    fade_end = pause_end - int(round(GUARD_S * rate))
    fade = min(int(round(FADE_S * rate)), fade_end - burst_end)
    if fade < int(round(GUARD_S * rate)) or fade_end > int(waveform.shape[-1]):
        report["reason"] = "pause_too_short"
        return waveform, report
    mute_end = fade_end - fade
    t = (torch.arange(fade, dtype=torch.float64) + 0.5) / fade
    gain = torch.cat([torch.zeros(mute_end, dtype=torch.float64), torch.sin(t * (math.pi / 2)).square()])
    out = waveform.clone()
    head = out[..., :fade_end]
    head.mul_(gain.to(device=head.device, dtype=head.dtype))
    report.update({"applied": True, "mute_end": mute_end, "fade_end": fade_end, "fade_samples": fade,
                   "curve": "raised_cosine", "sample_rate": rate, "cleaned_s": round(fade_end / rate, 4)})
    return out, report


def audio_is_protected(packet: Any) -> bool:
    """False only when the packet proves its audio was generated; anything else is protected.

    Protected: no packet; Keep source audio (``audio_preservation.enabled``, also the F18
    master/chunk soundtrack); a protected continuation clock (``audio_timeline``); or no
    primary H3 latent with ``origin == "sampler_output"`` (imported or user audio).
    """
    manifest = getattr(packet, "manifest", None)
    if not isinstance(manifest, Mapping):
        return True
    h3 = (manifest.get("extensions") or {}).get("minimax_h3") or {}
    saved = h3.get("audio_preservation") or {}
    if not isinstance(saved, Mapping) or saved.get("enabled") or h3.get("audio_timeline"):
        return True
    try:
        from .h3_contract import h3_latent_contract_from_resource
        latent = packet.get_primary("latent")
        return latent is None or h3_latent_contract_from_resource(latent).get("origin") != "sampler_output"
    except Exception:  # unreadable contract: never touch the audio
        return True


def delivery_audio_head(audio: Any, mode: str = "detect", *, protected: bool = True) -> tuple[Any, dict[str, Any]]:
    """``(audio, report)`` for a delivered Comfy AUDIO dict; the input is never modified.

    ``off`` skips the check, ``detect`` (default) only reports, ``clean`` returns a delivery
    copy with the head cleaned only when the caller passes ``protected=False`` (see
    :func:`audio_is_protected`); protected audio is reported, never changed.
    """
    if mode not in HEAD_MODES:
        raise ValueError(f"Unknown head mode {mode!r}; choose one of {', '.join(HEAD_MODES)}")
    if mode == "off":
        return audio, {"contract": HEAD_CONTRACT, "mode": "off"}
    if not isinstance(audio, Mapping) or audio.get("waveform") is None or not audio["waveform"].shape[-1]:
        return audio, {"contract": HEAD_CONTRACT, "mode": mode, "applied": False, "reason": "no_audio"}
    waveform, rate = audio["waveform"], int(audio["sample_rate"])
    detection = detect_head_blip(waveform, rate)
    warning = head_blip_warning(detection)
    if mode == "detect" or protected:
        report = {"contract": HEAD_CONTRACT, "mode": mode, "applied": False, "detection": detection, "warning": warning}
        if protected and mode == "clean":
            report["reason"] = "protected_audio"
        return audio, report
    cleaned, report = clean_audio_head(waveform, rate, detection)
    report["warning"] = warning
    return (audio if cleaned is waveform else {**audio, "waveform": cleaned}), report


__all__ = [
    "HEAD_CONTRACT",
    "HEAD_MODES",
    "audio_is_protected",
    "clean_audio_head",
    "delivery_audio_head",
    "detect_head_blip",
    "head_blip_warning",
    "head_qc_report",
]
