"""Independent stream masks. White means regenerate; existing protection always wins."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .errors import MMH3ResourceError
from .h3 import make_nested_tensor, nested_parts, validate_h3_av_latent


def _checked(mask, shape, label):
    if not isinstance(mask, torch.Tensor) or tuple(mask.shape) != tuple(shape):
        raise MMH3ResourceError(f"{label} must have shape {tuple(shape)}")
    if not torch.isfinite(mask).all() or (mask < 0).any() or (mask > 1).any():
        raise MMH3ResourceError(f"{label} must contain finite values in [0,1]")
    return mask


def video_frame_groups(frames):
    """Causal H3 VAE groups: 1,4,4,4,4 repeated, ending with 1,4."""
    from .continuation import h3_video_t_from_frames
    count = h3_video_t_from_frames(frames)
    start = 0
    groups = []
    for index in range(count):
        end = start + (1 if index % 5 == 0 else 4)
        groups.append((start, end))
        start = end
    if start != frames:
        raise MMH3ResourceError("Invalid H3 frame grouping")
    return groups


# Carries the transplant record from Edit to the policy report (process info); never saved with a latent.
AUDIO_TRANSPLANT_KEY = "mmh3_audio_transplant"


def transplant_audio_stream(target, donor, *, provenance=None):
    """Target's video stream with the donor's audio stream, on the target's frame grid.

    A longer donor gives its first frames; a shorter one cannot cover the picture.
    """
    from .latent_cut import cut_h3_prefix
    target_info = validate_h3_av_latent(target, strict_audio_length=True)
    donor_info = validate_h3_av_latent(donor, strict_audio_length=True)
    if target_info.frames is None or donor_info.frames is None:
        raise MMH3ResourceError("Audio from Source B requires both latents on the H3 17k+5 grid")
    if target_info.batch != donor_info.batch:
        raise MMH3ResourceError(f"Source A and B batch sizes differ: {target_info.batch} and {donor_info.batch}")
    if donor_info.frames < target_info.frames:
        raise MMH3ResourceError(f"Source B has {donor_info.frames} frames, fewer than the {target_info.frames} of "
                                "Source A; its sound cannot cover the picture. Use a take at least as long.")
    if donor_info.frames > target_info.frames:
        donor = cut_h3_prefix(donor, target_info.frames)
    video = nested_parts(target["samples"])[0]
    audio = nested_parts(donor["samples"])[1].to(device=video.device)
    out = {key: value for key, value in target.items() if key not in ("samples", "noise_mask", AUDIO_TRANSPLANT_KEY)}
    out["samples"] = make_nested_tensor([video, audio])
    if target.get("noise_mask") is not None:
        # The target's audio protection described its own sound, not the donor's.
        out["noise_mask"] = make_nested_tensor([nested_parts(target["noise_mask"])[0], torch.ones_like(audio)])
    validate_h3_av_latent(out, strict_audio_length=True)
    out[AUDIO_TRANSPLANT_KEY] = {"contract": "mmh3_audio_transplant_v1", "frames": target_info.frames,
                                 "donor_frames": donor_info.frames, **dict(provenance or {})}
    return out


def transplant_packet_audio(packet, latent, donor_packet):
    """Put Source B's sound into Source A: returns (packet with B's PCM, joint latent, PCM resource id)."""
    from .media_metadata import describe_media_payload
    from .resource_model import descriptor_from_media_metadata
    donor_latent = donor_packet.get_primary("latent")
    if donor_latent is None:
        raise MMH3ResourceError("Source B has no H3 latent, so its sound cannot be kept in the joint latent. "
                                "Load its .mmh3 saved with Save archive on.")
    donor_pcm = donor_packet.get_primary("audio")
    if donor_pcm is None:
        raise MMH3ResourceError("Source B has no soundtrack to keep. Load the .mmh3 its Save wrote with the sound, "
                                "or set Audio from to Source A.")
    pcm = donor_packet.ref(donor_pcm["id"]).materialize()
    origin = {"donor_packet_id": donor_packet.manifest["id"],
              "donor_audio_resource_id": donor_pcm["id"], "donor_audio_revision": donor_pcm["content"]["revision"]}
    packet, rid = packet.put_with_id(pcm, kind="audio", role="auxiliary", name="Source B soundtrack", provenance=origin,
                                     descriptor=descriptor_from_media_metadata("audio", describe_media_payload(pcm, "audio")))
    joint = transplant_audio_stream(latent, donor_packet.ref(donor_latent["id"]).materialize(), provenance={
        **origin, "donor_latent_resource_id": donor_latent["id"],
        "donor_latent_revision": donor_latent["content"]["revision"], "delivery_audio_resource_id": rid})
    return packet, joint, rid


def apply_av_edit_policy(latent, *, video_policy="mask", audio_policy="preserve",
                         video_mask=None, audio_intervals=()):
    info = validate_h3_av_latent(latent, strict_audio_length=True)
    if info.frames is None:
        raise MMH3ResourceError("Editing requires the H3 temporal grid")
    if video_policy not in {"preserve", "all", "mask"}:
        raise MMH3ResourceError("video_policy must be preserve, all or mask")
    if audio_policy not in {"preserve", "all", "intervals", "follow_video"}:
        raise MMH3ResourceError("Invalid audio_policy")
    transplant = latent.get(AUDIO_TRANSPLANT_KEY)
    latent = {key: value for key, value in latent.items() if key != AUDIO_TRANSPLANT_KEY}
    video, audio = nested_parts(latent["samples"])
    vm = torch.full_like(video, float(video_policy == "all"))
    activity = torch.full((info.frames,), float(video_policy == "all"), device=video.device)
    if video_policy == "mask":
        if video_mask is None:
            raise MMH3ResourceError("video_policy=mask requires a video mask")
        mask = video_mask.unsqueeze(0) if video_mask.ndim == 2 else video_mask
        if mask.ndim != 3 or mask.shape[0] not in (1, info.frames):
            raise MMH3ResourceError("Video mask must be static [H,W]/[1,H,W] or full [frames,H,W]")
        _checked(mask, (mask.shape[0], info.height, info.width), "video_mask")
        mask = mask.to(device=video.device, dtype=torch.float32).expand(info.frames, -1, -1)
        activity = mask.amax(dim=(1, 2))
        # Max pooling aligns both latent pixels and the 2x2 DiT token footprint.
        pooled = F.adaptive_max_pool2d(mask[:, None], (video.shape[-2] // 2, video.shape[-1] // 2))
        pooled = pooled.repeat_interleave(2, -2).repeat_interleave(2, -1)
        for index, (start, end) in enumerate(video_frame_groups(info.frames)):
            vm[:, :, index] = pooled[start:end].amax(0)
    am = torch.full_like(audio, float(audio_policy == "all"))
    if audio_policy == "intervals":
        if not isinstance(audio_intervals, (list, tuple)):
            raise MMH3ResourceError("audio_intervals must be an array of [start_frame,end_frame)")
        for interval in audio_intervals:
            if not isinstance(interval, (list, tuple)) or len(interval) != 2:
                raise MMH3ResourceError("Each audio interval must contain two frame indices")
            start, end = interval
            if any(type(x) is not int for x in interval) or not 0 <= start < end <= info.frames:
                raise MMH3ResourceError("Audio interval is outside the target frame range")
            # Only wholly enclosed audio cells are editable: protection wins at boundaries.
            left, right = (start * 40 + 23) // 24, end * 40 // 24
            am[..., left:right] = 1
    elif audio_policy == "follow_video":
        for index in range(audio.shape[-1]):
            start = index * 24 // 40
            end = min(info.frames, ((index + 1) * 24 + 39) // 40)
            am[..., index] = activity[start:end].amin().to(audio)
    if latent.get("noise_mask") is not None:
        existing = nested_parts(latent["noise_mask"])
        if len(existing) != 2:
            raise MMH3ResourceError("Existing protection must contain both AV streams")
        vm *= _checked(existing[0], video.shape, "video protection").to(vm)
        am *= _checked(existing[1], audio.shape, "audio protection").to(am)
    report = {"contract": "mmh3_av_edit_v1", "video_policy": video_policy,
              "audio_policy": audio_policy, "audio_intervals": list(audio_intervals),
              "frames": info.frames, "semantics": "0=preserve,1=regenerate",
              "audio_preservation": "latent only; use original PCM for lossless delivery"}
    if transplant:
        report["audio_transplant"] = transplant
    return {**latent, "noise_mask": make_nested_tensor([vm, am])}, report


def restore_av_protection(source, sampled):
    """Enforce exact protected values after sampling; fractional cells remain sampled."""
    validate_h3_av_latent(source, strict_audio_length=True)
    validate_h3_av_latent(sampled, strict_audio_length=True)
    if source.get("noise_mask") is None:
        raise MMH3ResourceError("Source has no AV protection mask")
    result = []
    for original, generated, mask in zip(nested_parts(source["samples"]),
                                         nested_parts(sampled["samples"]),
                                         nested_parts(source["noise_mask"]), strict=True):
        _checked(mask, original.shape, "protection")
        if generated.shape != original.shape:
            raise MMH3ResourceError("Sampled geometry differs from protected source")
        result.append(torch.where(mask.to(generated.device) == 0, original.to(generated), generated))
    # A finalized result is reusable; do not carry this run's editing mask into the next run.
    return {**{key: value for key, value in sampled.items() if key != "noise_mask"},
            "samples": make_nested_tensor(result)}


def select_edit_delivery_audio(packet, decoded_audio, *, delivery_policy="original_when_preserved", audio_fit=None, audio_source="auto"):
    if delivery_policy not in {"original_when_preserved", "decoded_latent"}:
        raise MMH3ResourceError("Invalid audio delivery policy")
    policy = packet.manifest.get("extensions", {}).get("minimax_h3", {}).get("av_edit_policy")
    if policy is None:
        raise MMH3ResourceError("Packet has no AV edit policy")
    if delivery_policy == "decoded_latent" or policy["audio_policy"] != "preserve":
        return decoded_audio
    if audio_fit is not None:
        from .audio_preservation import prepare_preserved_audio
        return prepare_preserved_audio(packet, policy["frames"], fit=audio_fit, source=audio_source)[0]
    if packet.get_primary("audio") is None and packet.get_primary("video") is None:
        raise MMH3ResourceError("No original PCM: connect source audio or explicitly choose decoded_latent delivery")
    # Reuse the source-PCM contract, including the native 40 Hz audio boundary.
    from .upscale_execution import select_upscale_audio
    return select_upscale_audio(packet, decoded_audio, "source_pcm", policy["frames"])[0]
