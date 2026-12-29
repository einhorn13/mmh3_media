"""Bind Steppe's video-only result to its source soundtrack and playback clock."""
from __future__ import annotations

from dataclasses import replace

import torch

from .audio_preservation import fit_audio_samples, fit_source_audio, select_source_audio
from .errors import MMH3ResourceError
from .h3 import concat_h3_av_latent, pcm_boundary, split_h3_av_latent, validate_h3_av_latent
from .process_result import pack_h3_result


def deliver_steppe(packet, latent, *, temporal, preserve_audio, decode_video, decode_audio, make_video):
    source = packet.primary("latent")
    if source is None:
        raise MMH3ResourceError("Steppe requires a source packet with a primary joint H3 latent")
    joint = source.materialize()
    info = validate_h3_av_latent(joint)
    if info.frames is None or info.batch != 1:
        raise MMH3ResourceError("Steppe delivery requires one shot on the stock H3 frame grid")
    _, original_audio = split_h3_av_latent(joint)
    samples = latent["samples"]
    ext = packet.manifest["extensions"].get("mmh3_media", {})
    settings = ext.get("steppe", {})
    expected_ticks = 2 * info.video_shape[2] - 2 if temporal else info.video_shape[2]
    scale = 2 if settings.get("spatial", not temporal) else 1
    expected_shape = (1, 24, expected_ticks, info.video_shape[3] * scale, info.video_shape[4] * scale)
    if tuple(samples.shape) != expected_shape:
        raise MMH3ResourceError(f"Steppe returned video latent {tuple(samples.shape)}, expected {expected_shape}")

    # Spatial reuses the original audio latent verbatim. A 48 fps result cannot
    # be represented by the H3 joint latent contract, whose video clock is 24 fps.
    result_latent = None if temporal else concat_h3_av_latent(
        {"samples": samples}, {"samples": original_audio["samples"]})
    images = decode_video(samples)
    if images.ndim == 5 and images.shape[0] == 1:
        images = images[0]
    fps = 48 if temporal else 24
    frames = info.frames * (2 if temporal else 1)
    raw_frames = frames - 5 if temporal else frames
    if (images.ndim != 4 or tuple(images.shape[:3]) != (raw_frames, info.height * scale, info.width * scale)
            or images.shape[-1] != 3):
        raise MMH3ResourceError(f"Unexpected Steppe decoded video shape {tuple(images.shape)} for {raw_frames} frames")
    if temporal:
        images = torch.cat((images, images[-1:].expand(5, -1, -1, -1)))

    process = dict(steppe=settings, decoded_frames=raw_frames, held_tail_frames=frames - raw_frames)
    return deliver_frames(packet, info, images, original_audio, preserve_audio, decode_audio, make_video,
                          fps=fps, result_latent=result_latent, process=process,
                          operation="steppe_temporal" if temporal else "steppe_spatial")


def deliver_frames(packet, info, images, original_audio, preserve_audio, decode_audio, make_video, *,
                   fps, result_latent, process, operation):
    """Bind decoded playback to the source clock, never to an expanded audio latent."""
    source = packet.primary("latent")
    ext = packet.manifest["extensions"].get("mmh3_media", {})
    frames = images.shape[0]
    if preserve_audio:
        primary = packet.primary("audio")
        audio = primary.materialize() if primary else select_source_audio(packet)[0]
        if primary and primary.resource_id not in packet.payloads:
            # Pack compares protected PCM by storage identity. Bind the single
            # materialization of a lazy archive track for the rest of this operation.
            packet = replace(packet, payloads={**packet.payloads, primary.resource_id: audio})
    else:
        audio = decode_audio(original_audio)
    h3 = packet.manifest["extensions"].get("minimax_h3", {})
    clock = h3.get("audio_timeline") or {}
    if audio is not None:
        rate = audio["sample_rate"]
        start = clock.get("segment_start_frame", 0) if preserve_audio else 0
        audio = fit_audio_samples(audio, pcm_boundary(start + info.frames, rate) - pcm_boundary(start, rate))
    else:
        audio = fit_source_audio(None, info.frames)
    video = make_video(images, audio, fps)

    source_binding = source.descriptor
    process.update(source_frames=info.frames, source_fps=24, delivery_frames=frames, delivery_fps=fps,
                   audio_policy="source_pcm" if preserve_audio else "decoded_latent",
                   selected_resources=[{"id": source_binding["id"], "revision": source_binding["content"]["revision"]}])
    if ext.get("control"):
        process["source_control"] = ext["control"]
        process["source_control_proof"] = (ext.get("last_process") or {}).get("info", {}).get("control")
        packet = packet.set_extension_value("mmh3_media", "control", None)
    if result_latent is None:
        # The source revision must still be primary when we prove frame ownership.
        # A playback-only result drops it before pack_h3_result can perform this check.
        from .context_ownership import carried_timeline_claim
        claim = carried_timeline_claim(packet, operation)
        if claim is not None:
            process["timeline_claim"] = claim
        packet = packet.remove(resource_id=source_binding["id"])
        for key in ("audio_timeline", "video_reference_timeline"):
            if h3.get(key):
                process["source_" + key] = h3[key]
                packet = packet.set_extension_value("minimax_h3", key, None)
        packet = packet.edit_metadata(merge_patch_json={"generation": {
            "fps": fps, "frames": frames, "width": images.shape[2], "height": images.shape[1]}})
    packed = pack_h3_result(packet, latent=result_latent, video=video, audio=audio,
        first_frame=images[:1], last_frame=images[-1:], operation=operation,
        process_info=process, latent_origin="derived")
    return packed.packet, video
