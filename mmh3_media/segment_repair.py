"""Repair a time interval of an H3 clip while the rest stays protected.

The plan reports the requested interval and the effective one after rounding out to
causal H3 VAE frame groups (1,4,4,...), because a partially masked group is
regenerated whole. Sampling uses the AV edit mask (``av_edit``); exact protection
is restored afterwards with MMH3 AV Protection Restore. The source is never edited
in place and the clip length never changes.

Audio ``new_line`` replaces one line of dialogue: the recording is spliced into the
source PCM on the requested 24 FPS interval (fades inside the new line, so PCM outside
it stays bit-exact), its encoding fills the 40 Hz audio cells under that span, and all
audio stays protected while the picture of the interval regenerates to follow it.
"""
from __future__ import annotations

import math
from typing import Any

import torch

from .av_edit import apply_av_edit_policy, video_frame_groups
from .errors import MMH3ResourceError
from .constants import AUDIO_LATENT_FPS, FPS
from .h3 import make_nested_tensor, nested_parts, pcm_boundary, validate_h3_av_latent

CONTRACT = "mmh3_segment_repair_v1"
# One 40 Hz audio cell lasts 25 ms; a 10 ms ramp keeps two fades inside one protected cell apart.
AUDIO_FADE_SECONDS = 0.01
REPAIR_MODES = ("replace", "masked", "seam")
AUDIO_MODES = ("preserve", "regenerate", "follow_video", "new_line")
LINE_FITS = ("cut", "stretch")
LINE_SILENCE_PEAK = 1e-4  # -80 dBFS: a recording this quiet is a wrong or empty input
_SEAM_BASELINE_RADIUS = 4


def _seconds(value: float, label: str) -> float:
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise MMH3ResourceError(f"{label} must be finite nonnegative seconds")
    return float(value)


def requested_interval(frames: int, mode: str, start_seconds: float, end_seconds: float,
                       seam_width_frames: int) -> tuple[int, int]:
    start = _seconds(start_seconds, "Repair start")
    if mode == "seam":
        if type(seam_width_frames) is not int or seam_width_frames < 2:
            raise MMH3ResourceError("Seam repair needs a width of at least 2 frames")
        center = round(start * FPS)
        first = center - seam_width_frames // 2
        first, last = max(0, first), min(frames, first + seam_width_frames)
    else:
        end = _seconds(end_seconds, "Repair end")
        if end <= start:
            raise MMH3ResourceError("Repair end must be after its start")
        first, last = math.floor(start * FPS + 1e-9), min(frames, math.ceil(end * FPS - 1e-9))
    if not 0 <= first < last <= frames:
        raise MMH3ResourceError(f"Repair interval is outside the clip (0–{frames / FPS:.3f} s)")
    return first, last


def effective_interval(frames: int, first: int, last: int) -> tuple[int, int, int]:
    """Round out to whole VAE groups; returns (start, end, latent_groups)."""
    touched = [(a, b) for a, b in video_frame_groups(frames) if a < last and b > first]
    return touched[0][0], touched[-1][1], len(touched)


def _spatial(mask: Any, frames: int, first: int, last: int, height: int, width: int) -> torch.Tensor:
    if not isinstance(mask, torch.Tensor) or mask.ndim not in (2, 3):
        raise MMH3ResourceError("Masked repair needs a MASK [H,W], [interval,H,W] or [frames,H,W]")
    batch = mask.unsqueeze(0) if mask.ndim == 2 else mask
    if tuple(batch.shape[-2:]) != (height, width):
        raise MMH3ResourceError(f"Repair mask must be {width}x{height}; got {batch.shape[-1]}x{batch.shape[-2]}")
    if batch.shape[0] == 1:
        return batch.expand(last - first, -1, -1)
    if batch.shape[0] == last - first:
        return batch
    if batch.shape[0] == frames:
        return batch[first:last]
    raise MMH3ResourceError(
        f"Repair mask has {batch.shape[0]} frames; expected 1, the interval ({last - first}) or the clip ({frames})")


def prompt_line_interval(prompt: str, frames: int, index: int) -> dict[str, Any]:
    """The interval of the ``index``-th (1-based) timed quoted line of the prompt, on the clip's clock."""
    from .prompt_timing import _CODE
    from .subtitles import prompt_cues
    cues = prompt_cues(prompt, frames=frames)[0]
    if type(index) is not int or not 1 <= index <= len(cues):
        raise MMH3ResourceError(f"Prompt line {index} does not exist: the prompt has {len(cues)} timed quoted line(s). "
                                'Write them like [1.5-3.0s] "new words", or set prompt_line to 0 and use seconds.')
    cue = cues[index - 1]
    # Only [Xs-Ys] states an end; other codes end where subtitles estimate it from the words.
    return {"index": index, "text": cue["text"], "code": cue["code"],
            "end_estimated": _CODE.fullmatch(cue["code"])["end"] is None,
            "start_seconds": float(cue["start"]), "end_seconds": float(cue["end"])}


def _interval(frames: int, mode: str, start_seconds: float, end_seconds: float, seam_width_frames: int,
              audio: str, prompt: str, prompt_line: int, line_fit: str) -> tuple[int, int, dict[str, Any] | None]:
    """Validated options and the requested frames, from seconds or from a prompt line."""
    if mode not in REPAIR_MODES:
        raise MMH3ResourceError(f"Repair mode must be one of {REPAIR_MODES}")
    if audio not in AUDIO_MODES:
        raise MMH3ResourceError(f"Repair audio must be one of {AUDIO_MODES}")
    if line_fit not in LINE_FITS:
        raise MMH3ResourceError(f"New line fit must be one of {LINE_FITS}")
    if mode == "seam" and (audio == "new_line" or prompt_line):
        raise MMH3ResourceError("A new line or prompt_line needs a replace or masked interval, not a seam window")
    line = prompt_line_interval(prompt, frames, prompt_line) if prompt_line else None
    if line:
        start_seconds, end_seconds = line["start_seconds"], line["end_seconds"]
    return *requested_interval(frames, mode, start_seconds, end_seconds, seam_width_frames), line


def _frames(latent: dict, info=None) -> int:
    info = info or validate_h3_av_latent(latent, strict_audio_length=True)
    if info.frames is None:
        raise MMH3ResourceError("Repair requires the H3 temporal grid")
    return info.frames


def plan_segment_repair(latent: dict, *, mode: str = "replace", start_seconds: float = 0.0,
                        end_seconds: float = 1.0, seam_width_frames: int = 16, audio: str = "preserve",
                        mask: Any = None, prompt: str = "", prompt_line: int = 0,
                        line_fit: str = "cut") -> tuple[dict, dict[str, Any]]:
    info = validate_h3_av_latent(latent, strict_audio_length=True)
    frames = _frames(latent, info)
    first, last, line = _interval(frames, mode, start_seconds, end_seconds, seam_width_frames, audio, prompt,
                                  prompt_line, line_fit)
    eff_first, eff_last, groups = effective_interval(frames, first, last)

    video_mask = torch.zeros((frames, info.height, info.width), dtype=torch.float32)
    if mode == "masked":
        if mask is None:
            raise MMH3ResourceError("Masked repair needs a mask input")
        region = _spatial(mask, frames, first, last, info.height, info.width).float()
        if not torch.isfinite(region).all() or (region < 0).any() or (region > 1).any():
            raise MMH3ResourceError("Repair mask values must be finite and within [0,1]")
        video_mask[first:last] = region.to(video_mask)
    else:
        video_mask[first:last] = 1.0
    if not video_mask.any():
        raise MMH3ResourceError("Repair mask selects nothing inside the interval")

    # A new line is protected audio: its encoding is written into the latent before sampling.
    audio_policy = {"preserve": "preserve", "regenerate": "intervals", "follow_video": "follow_video",
                    "new_line": "preserve"}[audio]
    intervals = [[eff_first, eff_last]] if audio == "regenerate" else []
    edited, edit_report = apply_av_edit_policy(latent, video_policy="mask", audio_policy=audio_policy,
                                               video_mask=video_mask, audio_intervals=intervals)
    seams = [boundary for boundary in (eff_first, eff_last) if 0 < boundary < frames]
    # New PCM is delivered exactly where the audio latent was editable, not on video frame edges.
    active = (nested_parts(edited["noise_mask"])[1] > 0).flatten(0, -2).any(0).tolist()
    edges = [i for i in range(len(active) + 1)
             if (i < len(active) and active[i]) != (i > 0 and active[i - 1])]
    audio_splice = {"grid_hz": AUDIO_LATENT_FPS, "cell_count": len(active),
                    "cells": [list(pair) for pair in zip(edges[::2], edges[1::2])],
                    "fade_seconds": AUDIO_FADE_SECONDS, "curve": "half_cosine",
                    "fade_placement": "protected side of each seam",
                    # Protected PCM changed by the fades; all other protected samples stay bit-exact.
                    "protected_pcm_crossfaded_seconds": round(AUDIO_FADE_SECONDS * sum(
                        (left > 0) + (right < len(active)) for left, right in zip(edges[::2], edges[1::2])), 6)}
    report = {
        "contract": CONTRACT, "mode": mode, "audio": audio, "frames": frames, "fps": FPS,
        "requested": {"start_frame": first, "end_frame": last,
                      "start_seconds": round(first / FPS, 4), "end_seconds": round(last / FPS, 4)},
        "effective": {"start_frame": eff_first, "end_frame": eff_last, "latent_groups": groups,
                      "start_seconds": round(eff_first / FPS, 4), "end_seconds": round(eff_last / FPS, 4)},
        "context_before_frames": eff_first, "context_after_frames": frames - eff_last,
        "seams": seams, "audio_splice": audio_splice, "duration_preserved": True, "av_edit": edit_report,
    }
    if line is not None:
        report["prompt_line"] = line
    if audio == "new_line":
        # The recording owns the requested frames exactly; every audio cell it touches carries its encoding.
        report["new_line"] = {"start_frame": first, "end_frame": last, "fit": line_fit,
                              "latent_cells": [first * AUDIO_LATENT_FPS // FPS,
                                               min(info.audio_shape[-1], -(-last * AUDIO_LATENT_FPS // FPS))],
                              "fade_placement": "inside the new line"}
    return edited, report


def _checked_line(new_audio: Any) -> tuple[torch.Tensor, int]:
    from .audio_preservation import checked_audio
    if new_audio is None:
        raise MMH3ResourceError("Repair audio new_line needs the recording: connect new_audio (new_line in H3 Edit)")
    try:
        wave, rate = checked_audio(new_audio)
    except MMH3ResourceError:
        raise MMH3ResourceError("The new line recording must be finite mono or stereo AUDIO with at least one sample "
                                "and a positive sample rate") from None
    if float(wave.abs().max()) < LINE_SILENCE_PEAK:
        raise MMH3ResourceError("The new line recording is silent (peak below -80 dBFS); connect the recorded line")
    return wave, rate


def splice_new_line(original: dict | None, new_audio: dict, report: dict[str, Any]) -> tuple[dict, dict[str, Any]]:
    """Source PCM with the new recording on the requested frames; samples outside them are bit-exact.

    The recording follows the source rate and channels and is cut (silence-padded) or stretched
    to the interval. The stitch seam crossfade of ``audio_finish`` runs inside the line.
    """
    from .audio_finish import seam_crossfade_delta, seam_samples
    from .audio_preservation import checked_audio, fit_audio_samples
    line = report["new_line"]
    new_wave, new_rate = _checked_line(new_audio)
    if original is None:
        waveform, rate = torch.zeros((1, new_wave.shape[1], pcm_boundary(report["frames"], new_rate))), new_rate
    else:
        waveform, rate = checked_audio(original)
    first, last = pcm_boundary(line["start_frame"], rate), pcm_boundary(line["end_frame"], rate)
    # A source that ends before the line is extended with silence only up to the line's end.
    extended = max(0, last - waveform.shape[-1])
    waveform = torch.nn.functional.pad(waveform, (0, extended))
    take = new_wave.double()
    if new_rate != rate:
        from torchaudio.functional import resample
        take = resample(take, new_rate, rate)
    if take.shape[1] != waveform.shape[1]:
        take = take.mean(dim=1, keepdim=True) if waveform.shape[1] == 1 else take.repeat(1, 2, 1)
    recorded = take.shape[-1]
    take = fit_audio_samples({"waveform": take, "sample_rate": rate}, last - first, line["fit"])["waveform"]
    take = take.to(waveform.dtype)
    out = waveform.clone()
    out[..., first:last] = take
    fade, seams = min(seam_samples(rate), (last - first) // 2), []
    if first > 0 and fade:
        delta, info = seam_crossfade_delta(waveform[..., first:first + fade], take[..., :fade])
        out[..., first:first + fade] = waveform[..., first:first + fade] + delta
        seams.append({"sample": first, **info})
    if last < waveform.shape[-1] and fade:
        delta, info = seam_crossfade_delta(take[..., -fade:], waveform[..., last - fade:last])
        out[..., last - fade:last] += delta
        seams.append({"sample": last, **info})
    cut = line["fit"] == "cut"
    record = {"sample_rate": rate, "start_sample": first, "end_sample": last, "seams": seams,
              "recording_sample_rate": new_rate, "recording_channels": int(new_wave.shape[1]),
              "recording_seconds": round(recorded / rate, 4), "interval_seconds": round((last - first) / rate, 4),
              "padded_seconds": round(max(0, last - first - recorded) / rate, 4) if cut else 0.0,
              "cut_seconds": round(max(0, recorded - (last - first)) / rate, 4) if cut else 0.0,
              "source": "silence" if original is None else "source_pcm",
              "source_extended_seconds": round(extended / rate, 4)}
    return {"waveform": out, "sample_rate": rate}, record


def check_repair_request(latent: dict, *, audio: str = "preserve", new_audio: Any = None, prompt: str = "",
                         prompt_line: int = 0, start_seconds: float = 0.0, end_seconds: float = 1.0,
                         line_fit: str = "cut") -> tuple[int, int]:
    """H3 Edit's checks of a replace repair before any model loads; returns the requested frames."""
    if audio == "new_line":
        _checked_line(new_audio)
    return _interval(_frames(latent), "replace", start_seconds, end_seconds, 2, audio, prompt, prompt_line, line_fit)[:2]


def _line_base(packet, report: dict[str, Any]) -> tuple[dict | None, str | None]:
    """The soundtrack the line goes into and its resource id.

    When the current track is the previous new-line splice and this interval covers that line,
    the track from before it is used, so replacing the same line again never stacks fades.
    """
    from .audio_preservation import select_source_audio
    primary = packet.get_primary("audio")
    previous = packet.manifest.get("extensions", {}).get("minimax_h3", {}).get("segment_repair") or {}
    prior = previous.get("new_line") if previous.get("audio") == "new_line" else None
    if primary and prior and packet.get_by_id(prior.get("resource_id") or "") is not None:
        current, base_id = packet.ref(primary["id"]).materialize(), prior.get("source_resource_id")
        rate = current["sample_rate"]
        covers = (prior.get("sample_rate") == rate and pcm_boundary(report["new_line"]["start_frame"], rate)
                  <= prior["start_sample"] and prior["end_sample"] <= pcm_boundary(report["new_line"]["end_frame"], rate))
        if (covers and (base_id is None or packet.get_by_id(base_id) is not None)
                and torch.equal(current["waveform"], packet.ref(prior["resource_id"]).materialize()["waveform"])):
            return (packet.ref(base_id).materialize() if base_id else None), base_id
    if primary:
        return packet.ref(primary["id"]).materialize(), primary["id"]
    audio, info = select_source_audio(packet, "auto")
    return audio, info.get("resource_id")


def apply_new_line(packet, latent: dict, report: dict[str, Any], new_audio: dict, audio_vae: Any):
    """Store the source, the recording and the spliced soundtrack and encode the line into the latent."""
    from .media_metadata import describe_media_payload
    from .resource_model import descriptor_from_media_metadata
    _checked_line(new_audio)
    if audio_vae is None:
        raise MMH3ResourceError("Repair audio new_line needs audio_vae to write the line into the latent")
    base, base_id = _line_base(packet, report)
    spliced, record = splice_new_line(base, new_audio, report)

    def put(value, name, **extra):
        return packet.put_with_id(value, kind="audio", role="auxiliary", name=name, **extra,
                                  descriptor=descriptor_from_media_metadata("audio", describe_media_payload(value, "audio")))
    if base is not None and (base_id is None or base_id in packet.manifest.get("primary", {}).values()):
        # Pack H3 Result overwrites the primary track with the delivery; the source PCM keeps its own resource.
        packet, base_id = put(base, "Soundtrack before new line", provenance={"copied_from_resource_id": base_id})
    packet, recording_id = put(new_audio, "New line recording")
    packet, resource_id = put(spliced, "Soundtrack with new line", provenance={
        "source_audio_resource_id": base_id, "new_line_resource_id": recording_id})
    report = {**report, "new_line": {**report["new_line"], **record, "source_resource_id": base_id,
                                     "recording_resource_id": recording_id, "resource_id": resource_id}}
    return packet, encode_new_line(latent, spliced, audio_vae, report), report


def encode_new_line(latent: dict, audio: dict, audio_vae: Any, report: dict[str, Any]) -> dict:
    """Write the spliced track's encoding into the new line's audio cells; every audio cell stays protected."""
    from .audio_preservation import protect_audio_target
    protected = protect_audio_target(latent, audio, audio_vae)
    video, source = nested_parts(latent["samples"])
    left, right = report["new_line"]["latent_cells"]
    target = source.clone()
    target[..., left:right] = nested_parts(protected["samples"])[1][..., left:right].to(target)
    return {**protected, "samples": make_nested_tensor([video, target])}


def _splice_note(splice: dict[str, Any] | None) -> str:
    if not splice or not splice["protected_pcm_crossfaded_seconds"]:
        return ""
    return (f" ({splice['protected_pcm_crossfaded_seconds'] * 1000:.0f} ms of protected PCM crossfaded "
            f"with {splice['curve']} fades)")


def _line_note(report: dict[str, Any]) -> str:
    line, cue = report.get("new_line"), report.get("prompt_line")
    note = f" (prompt line {cue['index']} {cue['code']}{', end estimated from its words' if cue['end_estimated'] else ''})" \
        if cue else ""
    if line:
        note += f" ({line['fit']} to {report['requested']['end_seconds'] - report['requested']['start_seconds']:.3f} s"
        if line.get("padded_seconds"):
            note += f", {line['padded_seconds']:.3f} s of silence after it"
        if line.get("cut_seconds"):
            note += f", {line['cut_seconds']:.3f} s of it cut"
        if line.get("source_extended_seconds"):
            note += f"; the source track ended {line['source_extended_seconds']:.3f} s early, filled with silence"
        note += "; the source background is replaced inside the line)"
    return note


def repair_summary(report: dict[str, Any]) -> str:
    req, eff = report["requested"], report["effective"]
    rounded = "" if (req["start_frame"], req["end_frame"]) == (eff["start_frame"], eff["end_frame"]) else \
        f" (requested {req['start_seconds']:.3f}–{req['end_seconds']:.3f} s, rounded to VAE groups)"
    return (f"Repair {report['mode']}: {eff['start_seconds']:.3f}–{eff['end_seconds']:.3f} s, "
            f"frames {eff['start_frame']}–{eff['end_frame']} of {report['frames']}{rounded}; "
            f"{eff['latent_groups']} latent groups regenerate; audio {report['audio']}"
            f"{_splice_note(report.get('audio_splice'))}{_line_note(report)}; "
            f"context {report['context_before_frames']} before / {report['context_after_frames']} after.")


def repair_audio_gain(splice: dict[str, Any], samples: int, rate: int) -> torch.Tensor:
    """Weight of the decoded track per sample: 1 in editable cells, half-cosine ramps outside them."""
    gain = torch.zeros(samples, dtype=torch.float64)
    fade = round(splice["fade_seconds"] * rate)
    ramp = 0.5 - 0.5 * torch.cos(math.pi * (torch.arange(fade, dtype=torch.float64) + 0.5) / max(fade, 1))
    for left, right in splice["cells"]:
        first = min(samples, round(left * rate / splice["grid_hz"]))
        # The last cell may end past the PCM or before it; the clip end has no protected side.
        last = samples if right == splice["cell_count"] else min(samples, round(right * rate / splice["grid_hz"]))
        gain[first:last] = 1.0
        lead = min(fade, first)
        gain[first - lead:first] = torch.maximum(gain[first - lead:first], ramp[fade - lead:])
        tail = min(fade, samples - last)
        gain[last:last + tail] = torch.maximum(gain[last:last + tail], ramp.flip(0)[:tail])
    return gain


def deliver_repaired_audio(packet, decoded, audio_source):
    """Keep the take's PCM outside the editable audio cells at its original sample rate."""
    from .audio_preservation import checked_audio, fit_audio_samples, select_source_audio
    report = packet.manifest["extensions"]["minimax_h3"]["segment_repair"]
    if report["audio"] == "new_line":
        return packet.ref(report["new_line"]["resource_id"]).materialize()
    primary = packet.get_primary("audio")
    original = packet.ref(primary["id"]).materialize() if primary else select_source_audio(packet, audio_source)[0]
    if original is None:
        if report["audio"] == "preserve":
            return {**decoded, "waveform": torch.zeros_like(decoded["waveform"])}
        original = {**decoded, "waveform": torch.zeros_like(decoded["waveform"])}
    if report["audio"] == "preserve":
        return original
    waveform, rate = checked_audio(original)
    audio, decoded_rate = checked_audio(decoded)
    if rate != decoded_rate:
        from torchaudio.functional import resample
        audio = resample(audio.float(), decoded_rate, rate)
    if waveform.shape[1] == 1:
        audio = audio.mean(dim=1, keepdim=True)
    audio = fit_audio_samples({"waveform": audio, "sample_rate": rate}, waveform.shape[-1])["waveform"]
    gain = repair_audio_gain(report["audio_splice"], waveform.shape[-1], rate).to(waveform)
    mixed = waveform * (1 - gain) + audio.to(waveform) * gain
    return {**original, "waveform": torch.where(gain > 0, mixed, waveform)}


def _frame_jump(video: torch.Tensor, index: int) -> float:
    return float((video[index] - video[index - 1]).abs().mean())


def compare_repair(original: torch.Tensor, repaired: torch.Tensor, report: dict[str, Any]) -> tuple[torch.Tensor, dict[str, Any]]:
    """Side-by-side IMAGE and seam metrics: the jump at each seam vs. nearby motion of the original."""
    for label, value in (("original", original), ("repaired", repaired)):
        if not isinstance(value, torch.Tensor) or value.ndim != 4:
            raise MMH3ResourceError(f"{label} must be an IMAGE batch [frames,H,W,C]")
    if original.shape != repaired.shape:
        raise MMH3ResourceError(f"Original {tuple(original.shape)} and repaired {tuple(repaired.shape)} differ; "
                                "a repair never changes duration or size")
    if report.get("contract") != CONTRACT or report.get("frames") != original.shape[0]:
        raise MMH3ResourceError("repair_info_json does not describe these frames")
    frames = original.shape[0]
    first, last = report["effective"]["start_frame"], report["effective"]["end_frame"]
    original_f, repaired_f = original.float(), repaired.float()
    seams = []
    for boundary in report.get("seams", []):
        lo, hi = max(1, boundary - _SEAM_BASELINE_RADIUS), min(frames, boundary + _SEAM_BASELINE_RADIUS + 1)
        baseline = sorted(_frame_jump(original_f, i) for i in range(lo, hi))
        median = baseline[len(baseline) // 2] if baseline else 0.0
        jump = _frame_jump(repaired_f, boundary)
        seams.append({"frame": boundary, "seconds": round(boundary / FPS, 4), "jump": round(jump, 6),
                      "original_motion": round(median, 6), "ratio": round(jump / median, 3) if median > 0 else None})
    outside = torch.ones(frames, dtype=torch.bool)
    outside[first:last] = False
    drift = float((repaired_f[outside] - original_f[outside]).abs().mean()) if outside.any() else 0.0
    metrics = {"contract": "mmh3_segment_repair_compare_v1", "seams": seams,
               "protected_mean_abs_diff": round(drift, 6),
               "worst_seam_ratio": max((s["ratio"] for s in seams if s["ratio"] is not None), default=None)}
    divider = original_f.new_ones((frames, original.shape[1], 4, original.shape[3]))
    return torch.cat([original_f, divider, repaired_f], dim=2).clamp(0, 1), metrics


__all__ = ["AUDIO_FADE_SECONDS", "AUDIO_MODES", "CONTRACT", "LINE_FITS", "REPAIR_MODES", "apply_new_line",
           "check_repair_request", "compare_repair", "deliver_repaired_audio", "effective_interval",
           "encode_new_line", "plan_segment_repair", "prompt_line_interval", "repair_audio_gain", "repair_summary",
           "requested_interval", "splice_new_line"]
