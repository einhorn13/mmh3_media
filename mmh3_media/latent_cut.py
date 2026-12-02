"""Cut a saved H3 AV result at an earlier point of its own grid, so Continue extends from there.

The kept prefix is the sampler's exact values, so a cut sampler output is still a sampler
output. The cut is recorded on the latent resource and its timelines end at the cut.
"""
from __future__ import annotations

import math

import torch

from .continuation import h3_video_t_from_frames
from .errors import MMH3ResourceError
from .h3 import (h3_expected_audio_t, h3_frame_count_from_video_t, is_nested_tensor, make_nested_tensor,
                 nested_parts, validate_h3_av_latent)
from .util import deep_copy_json

CONTRACT = "mmh3_latent_cut_v1"
CUT_MODES = ("end", "auto", "time")
_TIMELINES = ("audio_timeline", "video_reference_timeline")


def grid_frames_at_most(frames: int) -> int:
    """Longest H3 clip (17k+5 frames) that is not longer than ``frames``."""
    frames = int(frames)
    if frames < 5:
        raise MMH3ResourceError(f"An H3 clip has at least 5 frames; got {frames}")
    return h3_frame_count_from_video_t(h3_video_t_from_frames(5) + 5 * ((frames - 5) // 17))


def cut_h3_prefix(latent: dict, frames: int) -> dict:
    """First ``frames`` of a joint AV latent: video ``[:T(frames)]``, audio ``[:T40(frames)]``."""
    info = validate_h3_av_latent(latent, strict_audio_length=True)
    if info.frames is None:
        raise MMH3ResourceError("Cutting requires a latent on the H3 17k+5 grid")
    frames = int(frames)
    video_t = h3_video_t_from_frames(frames)
    if frames > info.frames:
        raise MMH3ResourceError(f"Cut at {frames} frames is past the end of a {info.frames}-frame latent")
    audio_t = h3_expected_audio_t(frames)

    def cut(value):
        video, audio = nested_parts(value)
        # Clones: a saved view would otherwise drag the whole source storage into the archive.
        return make_nested_tensor([video[:, :, :video_t].clone(), audio[..., :audio_t].clone()])

    out = {key: value for key, value in latent.items() if key not in ("samples", "noise_mask")}
    out["samples"] = cut(latent["samples"])
    if is_nested_tensor(latent.get("noise_mask")):
        out["noise_mask"] = cut(latent["noise_mask"])
    validate_h3_av_latent(out, strict_audio_length=True)
    return out


def _pcm_rms(audio, frames: int) -> float:
    """RMS of the delivered PCM within +-2 frames of a frame boundary."""
    from .stitch import pcm_boundary
    wave, rate = audio["waveform"], int(audio["sample_rate"])
    start, end = pcm_boundary(max(0, frames - 2), rate), pcm_boundary(frames + 2, rate)
    window = wave[..., start:end].to(dtype=torch.float32)
    return float(window.pow(2).mean().sqrt()) if window.numel() else 0.0


def choose_cut_frames(latent: dict, *, mode: str = "end", seconds: float = 0.0, context_frames: int = 39,
                      audio=None, own_context_frames: int = 0) -> tuple[int, dict | None]:
    """Frames to keep and the cut report; ``(source_frames, None)`` keeps the whole clip.

    ``own_context_frames`` is the context the source repeats from its own parent: a cut must
    keep at least one frame after it, or Video Stitch could not place the source at all.

    ``time`` keeps the longest grid clip that ends by ``seconds``. ``auto`` searches the
    second half of the clip for the grid point with the quietest PCM and the least latent
    motion across the cut, so the next segment starts in a pause and a still moment.
    """
    if mode not in CUT_MODES:
        raise MMH3ResourceError(f"Continue from must be one of {CUT_MODES}; got {mode!r}")
    info = validate_h3_av_latent(latent, strict_audio_length=True)
    if info.frames is None:
        raise MMH3ResourceError("Continue from a cut point requires a source on the H3 17k+5 grid")
    source, context, own = info.frames, int(context_frames), int(own_context_frames)
    if mode == "end":
        return source, None
    report = {"contract": CONTRACT, "mode": mode, "source_frames": source}
    if mode == "time":
        seconds = float(seconds)
        if not math.isfinite(seconds) or seconds <= 0:
            raise MMH3ResourceError("Continue from time needs a positive time in seconds")
        if seconds * 24 > source + 1:
            raise MMH3ResourceError(f"Continue from {seconds:.2f}s is past the end of this {source / 24:.2f}s source; "
                                    "choose an earlier time, or end.")
        frames = grid_frames_at_most(math.floor(seconds * 24 + 1e-6)) if seconds * 24 >= 5 else 0
        report["requested_seconds"] = seconds
        if frames >= source:
            return source, None
    else:
        video = nested_parts(latent["samples"])[0]
        candidates = [h3_frame_count_from_video_t(t) for t in range(h3_video_t_from_frames(5), info.video_shape[2], 5)]
        candidates = [f for f in candidates if f >= max(context, source / 2) and own < f < source]
        if not candidates:
            raise MMH3ResourceError(f"This {source}-frame clip has no cut point after its first half that keeps "
                                    f"{context} context frames and its own {own} repeated frames; choose end or a time.")
        motion = [float((video[:, :, h3_video_t_from_frames(f)] - video[:, :, h3_video_t_from_frames(f) - 1])
                        .to(dtype=torch.float32).abs().mean()) for f in candidates]
        loudness = [_pcm_rms(audio, f) for f in candidates] if audio is not None else [0.0] * len(candidates)
        top_motion, top_loudness = max(motion) or 1.0, max(loudness) or 1.0
        scores = [m / top_motion + a / top_loudness for m, a in zip(motion, loudness)]
        # Equal scores keep the longer prefix.
        best = min(range(len(candidates)), key=lambda i: (scores[i], -candidates[i]))
        frames = candidates[best]
        report.update(candidates=len(candidates), motion=motion[best], pcm_rms=loudness[best] if audio is not None else None)
    if frames < context:
        raise MMH3ResourceError(f"Continue from {frames / 24:.2f}s keeps {frames} frames, fewer than the "
                                f"{context} context frames; choose a later time.")
    if frames <= own:
        raise MMH3ResourceError(f"Continue from {frames / 24:.2f}s keeps only the {own} frames this take repeats from "
                                f"its parent; choose a time after {own / 24:.2f}s.")
    report.update(frames=frames, dropped_frames=source - frames, seconds=frames / 24)
    return frames, report


def cut_packet_latent(packet, frames: int, report: dict):
    """Replace the primary latent by its prefix and end its audio/video-reference timelines there."""
    resource = packet.get_primary("latent")
    if resource is None:
        raise MMH3ResourceError("Continue from a cut point requires a source with an H3 latent")
    from .h3_contract import build_h3_latent_contract, h3_latent_contract_from_resource
    contract = h3_latent_contract_from_resource(resource)
    cut = cut_h3_prefix(packet.ref(resource["id"]).materialize(), frames)
    rebuilt = build_h3_latent_contract(
        validate_h3_av_latent(cut), origin=contract["origin"], geometry_binding=contract["binding"]["geometry"],
        time_binding=contract["binding"]["time"], absolute_start_frame=contract["timeline"].get("absolute_start_frame"),
        noise_mask={"present": "noise_mask" in cut})
    old = {"resource_id": resource["id"], "revision": resource["content"]["revision"]}
    record = {**deep_copy_json(report), "source_latent_resource_id": old["resource_id"],
              "source_latent_revision": old["revision"]}
    extensions = deep_copy_json(resource.get("extensions") or {})
    extensions.setdefault("minimax_h3", {})["latent"] = rebuilt
    provenance = {**deep_copy_json(resource.get("provenance") or {}), "latent_cut": record}
    out, rid = packet.put_with_id(cut, kind="latent", role=resource["role"], order=resource.get("order"),
                                  mode="replace", resource_id=resource["id"], extensions=extensions,
                                  provenance=provenance, record_history=False)
    new = {"resource_id": rid, "revision": out.get_by_id(rid)["content"]["revision"]}
    # A later Pack that replaces this latent keeps its provenance; the revision tells a stale record apart.
    record["latent_revision"] = new["revision"]
    out = out.update_resource(rid, provenance={**provenance, "latent_cut": deep_copy_json(record)}, record_history=False)
    for key in _TIMELINES:
        clock = out.manifest.get("extensions", {}).get("minimax_h3", {}).get(key)
        if not isinstance(clock, dict) or clock.get("latent_binding") != old:
            continue
        if int(clock.get("context_frames") or 0) >= frames:
            raise MMH3ResourceError(f"The cut at {frames} frames falls inside this segment's own context; choose a later time.")
        clock = {**deep_copy_json(clock), "segment_end_frame": int(clock["segment_start_frame"]) + frames,
                 "latent_binding": new}
        out = out.set_extension_value("minimax_h3", key, clock)
    out = out.record_operation("latent_cut", resource_id=rid, source_frames=record["source_frames"], frames=frames)
    return out, record


def current_latent_cut(resource) -> dict | None:
    """The cut record of this latent revision, or None (no cut, or one inherited by a later revision)."""
    resource = resource if isinstance(resource, dict) else {}
    record = (resource.get("provenance") or {}).get("latent_cut")
    revision = (resource.get("content") or {}).get("revision")
    return deep_copy_json(record) if isinstance(record, dict) and revision and record.get("latent_revision") == revision else None


def recorded_cut(info) -> dict | None:
    """The well-formed cut a continuation's process info names, or None."""
    record = info.get("latent_cut") if isinstance(info, dict) else None
    if not isinstance(record, dict) or record.get("contract") != CONTRACT:
        return None
    numbers = [record.get(key) for key in ("source_frames", "frames", "dropped_frames")]
    if any(type(n) is not int for n in numbers) or not 0 < numbers[1] < numbers[0] or numbers[0] - numbers[1] != numbers[2]:
        return None
    if not all(isinstance(record.get(key), str) and record[key]
               for key in ("source_latent_resource_id", "source_latent_revision", "latent_revision")):
        return None
    return record


def cut_continuation_source(packet, *, mode: str = "end", seconds: float = 0.0, context_frames: int = 39):
    """Packet to continue from and the cut record, or ``(packet, None)`` to continue from the end."""
    if mode == "end":
        return packet, None
    resource = packet.get_primary("latent")
    if resource is None:
        raise MMH3ResourceError("Continue from a cut point requires a source with an H3 latent")
    latent = packet.ref(resource["id"]).materialize()
    pcm = packet.get_primary("audio")
    audio = packet.ref(pcm["id"]).materialize() if pcm is not None and mode == "auto" else None
    from .context_ownership import context_claims
    _, own, _, _, _, problem = context_claims(packet, validate_h3_av_latent(latent).frames or 0)
    frames, report = choose_cut_frames(latent, mode=mode, seconds=seconds, context_frames=context_frames, audio=audio,
                                       own_context_frames=0 if problem else own)
    if report is None:
        return packet, None
    return cut_packet_latent(packet, frames, report)
