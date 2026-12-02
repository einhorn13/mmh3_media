"""Choose one soundtrack, fit it once, and keep it outside the generated mix."""
from __future__ import annotations

import torch
import torch.nn.functional as F
import logging

from .errors import MMH3ResourceError
from .h3 import pcm_boundary


def checked_audio(audio):
    if not isinstance(audio, dict):
        raise MMH3ResourceError("Source audio must contain waveform and sample_rate")
    wave, rate = audio.get("waveform"), audio.get("sample_rate")
    if (not isinstance(wave, torch.Tensor) or wave.ndim != 3 or wave.shape[0] != 1
            or wave.shape[1] not in (1, 2) or wave.shape[-1] < 1
            or not wave.is_floating_point() or not torch.isfinite(wave).all()
            or type(rate) is not int or rate <= 0):
        raise MMH3ResourceError("Source audio must be finite mono/stereo [1,channels,samples] with a positive sample rate")
    return wave, rate


def select_source_audio(packet, source="auto", audio=None):
    """Explicit input > selected slot/id > primary > active audio > video sound.

    Independent tracks are never mixed. If several are available, the first in
    reference order is used with a warning. Explicit selection remains available.
    """
    if audio is not None:
        checked_audio(audio)
        return audio, {"source": "audio_input"}
    if not isinstance(source, str) or not source.strip():
        logging.getLogger(__name__).warning("Audio source is empty; selecting automatically")
        source = "auto"
    source = source.strip()
    resources = packet.manifest["resources"]
    active = [r for r in resources if r["kind"] in {"audio", "video"} and r.get("role") == "reference"
              and r.get("extensions", {}).get("minimax_h3", {}).get("reference", {}).get("enabled", True)]
    from .reference_cards import reference_slots
    slots = {key: r for key, r in reference_slots(packet)}
    active_ids = {r["id"] for r in active}
    active = [r for r in slots.values() if r["id"] in active_ids]

    def binding(resource):
        return resource.get("extensions", {}).get("minimax_h3", {}).get("reference", {}).get("binding", {}).get("video_resource_id")

    def follow_start_frame(resource):
        """None unless the video (or the video an audio is paired to) follows the timeline."""
        video = packet.get_by_id(binding(resource)) if resource["kind"] == "audio" and binding(resource) else resource
        if video is None or video.get("kind") != "video" or video.get("role") != "reference":
            return None
        from .video_reference_timeline import video_reference_timing
        timing = video_reference_timing(video)
        return timing["source_start_frame"] if timing["mode"] == "follow_timeline" else None

    def read(resource):
        # A separate paired soundtrack is authoritative over an embedded one.
        if resource["kind"] == "video":
            paired = [r for r in active if r["kind"] == "audio" and binding(r) == resource["id"]]
            if len(paired) > 1:
                ambiguous(paired)
            if paired:
                return read(paired[0])
        payload = packet.ref(resource["id"]).materialize()
        start_frame = follow_start_frame(resource)
        if resource["kind"] == "audio":
            result = payload
        elif start_frame is not None:
            from .video_reference_reader import read_video_soundtrack
            result = read_video_soundtrack(payload)
        else:
            result = getattr(payload.get_components(), "audio", None)
        key = next((k for k, r in slots.items() if r["id"] == resource["id"]), resource["id"])
        report = {"source": key, "resource_id": resource["id"], "kind": resource["kind"]}
        if result is not None:
            wave, rate = checked_audio(result)
            if start_frame:
                start_sample = pcm_boundary(start_frame, rate)
                report.update(source_start_frame=start_frame, source_start_sample=start_sample)
                if start_sample >= wave.shape[-1]:
                    logging.getLogger(__name__).warning("Audio source %r ends before its Follow timeline start", key)
                    return None, report
                result = {**result, "waveform": wave[..., start_sample:]}
        return result, report

    def ambiguous(candidates):
        choices = [next((k for k, r in slots.items() if r["id"] == c["id"]), c["id"]) for c in candidates]
        logging.getLogger(__name__).warning("Multiple source soundtracks (%s); using %s. Set Audio source to choose another; tracks are not mixed.",
                                            ", ".join(choices), choices[0])

    if source != "auto":
        resource = slots.get(source) or next((r for r in resources if r["id"] == source), None)
        if resource is None or resource["kind"] not in {"audio", "video"}:
            logging.getLogger(__name__).warning("Audio source %r is unavailable; selecting automatically", source)
        else:
            result, report = read(resource)
            if result is not None:
                return result, report
            logging.getLogger(__name__).warning("Audio source %r has no soundtrack; selecting automatically", source)
    # Refit the original on a new run, rather than stretching an already fitted
    # output repeatedly. The binding applies only to this protected output slot.
    saved = packet.manifest.get("extensions", {}).get("minimax_h3", {}).get("audio_preservation", {})
    primary = packet.get_primary("audio")
    if saved.get("enabled") and primary and primary["id"] == saved.get("output_resource_id"):
        original = next((r for r in resources if r["id"] == saved.get("resource_id")), None)
        if original is not None:
            result, report = read(original)
            if result is not None:
                return result, report
    for kind in ("audio", "video"):
        resource = packet.get_primary(kind)
        if resource is not None:
            result, report = read(resource)
            if result is not None:
                return result, report
    audios = [r for r in active if r["kind"] == "audio"]
    if len(audios) > 1:
        ambiguous(audios)
    if audios:
        return read(audios[0])
    videos = []
    for resource in active:
        if resource["kind"] == "video":
            result, report = read(resource)
            if result is not None:
                videos.append((resource, result, report))
    if len(videos) > 1:
        ambiguous([item[0] for item in videos])
    if videos:
        return videos[0][1:]
    return None, {"source": "none", "reason": "No source soundtrack; protected output is silent"}


def _stretch(wave, samples):
    """Phase-vocoder tempo change; rate metadata and pitch stay unchanged."""
    from torchaudio.functional import phase_vocoder
    # CPU float32 also supports hosts with half-precision source tensors.
    original_device, original_dtype = wave.device, wave.dtype
    flat = wave.detach().to(device="cpu", dtype=torch.float32).flatten(0, 1)
    n_fft, hop = 1024, 256
    window = torch.hann_window(n_fft)
    spec = torch.stft(flat, n_fft, hop_length=hop, window=window, return_complex=True, pad_mode="constant")
    phase = torch.linspace(0, torch.pi * hop, spec.shape[-2])[..., None]
    shifted = phase_vocoder(spec, wave.shape[-1] / samples, phase)
    result = torch.istft(shifted, n_fft, hop_length=hop, window=window, length=samples)
    return result.reshape(1, wave.shape[1], samples).to(device=original_device, dtype=original_dtype)


def fit_source_audio(audio, frames, fit="cut"):
    if type(frames) is not int or frames < 1 or fit not in {"cut", "stretch"}:
        raise MMH3ResourceError("Audio fit requires positive frames and cut or stretch")
    if audio is None:
        return {"waveform": torch.zeros(1, 2, pcm_boundary(frames)), "sample_rate": 32000}
    wave, rate = checked_audio(audio)
    samples = pcm_boundary(frames, rate)
    return fit_audio_samples(audio, samples, fit)


def fit_audio_samples(audio, samples, fit="cut"):
    wave, rate = checked_audio(audio)
    if type(samples) is not int or samples < 1 or fit not in {"cut", "stretch"}:
        raise MMH3ResourceError("Audio fit requires positive samples and cut or stretch")
    if wave.shape[-1] == samples:
        return audio
    if fit == "cut":
        wave = F.pad(wave[..., :samples], (0, max(0, samples - wave.shape[-1])))
    else:
        wave = _stretch(wave, samples)
    result = {"waveform": wave, "sample_rate": rate}
    checked_audio(result)
    return result


def canonical_audio(audio):
    wave, rate = checked_audio(audio)
    if rate != 32000:
        from torchaudio.functional import resample
        wave = resample(wave.to(dtype=torch.float32), rate, 32000)
    if wave.shape[1] == 1:
        wave = wave.repeat(1, 2, 1)
    return {"waveform": wave, "sample_rate": 32000}


def prepare_preserved_audio(packet, frames, *, fit="cut", source="auto", audio=None):
    selected, report = select_source_audio(packet, source, audio)
    model_audio = canonical_audio(selected) if selected is not None else None
    fitted = fit_source_audio(model_audio, frames, fit)
    report.update(contract="mmh3_audio_preservation_v1", enabled=True, fit=fit, frames=frames,
                  source_samples=int(selected["waveform"].shape[-1]) if selected else 0,
                  source_sample_rate=selected["sample_rate"] if selected else None,
                  output_samples=int(fitted["waveform"].shape[-1]), sample_rate=fitted["sample_rate"],
                  channels=int(fitted["waveform"].shape[1]), generated_audio="excluded")
    return fitted, report


def prepare_audio_packet(packet, frames, **options):
    """Keep original resources/aliases intact; generated output owns a new slot."""
    from .media_metadata import describe_media_payload
    from .resource_model import descriptor_from_media_metadata
    # A directly connected AUDIO must remain available after the input node is
    # gone, including the discarded tail in cut mode.
    explicit = options.get("audio")
    if explicit is not None:
        checked_audio(explicit)
        packet, source_id = packet.put_with_id(explicit, kind="audio", role="auxiliary", name="Source soundtrack",
            descriptor=descriptor_from_media_metadata("audio", describe_media_payload(explicit, "audio")))
        options = {**options, "audio": None, "source": source_id}
    audio, report = prepare_preserved_audio(packet, frames, **options)
    out, resource_id = packet.put_with_id(audio, kind="audio", role="auxiliary", name="Protected soundtrack",
        descriptor=descriptor_from_media_metadata("audio", describe_media_payload(audio, "audio")))
    out = out.set_primary("audio", resource_id)
    report["output_resource_id"] = resource_id
    return out.set_extension_value("minimax_h3", "audio_preservation", report), report


def protect_audio_target(latent, audio, audio_vae):
    """Use a separate 32 kHz/stereo model copy; never mutate delivery PCM."""
    from .h3 import H3_AUDIO_VAE_HOP, validate_h3_av_latent, nested_parts, make_nested_tensor
    from .audio_vae import preserve_h3_audio_onset
    info = validate_h3_av_latent(latent, strict_audio_length=True)
    video, target = nested_parts(latent["samples"])
    wave, rate = checked_audio(audio)
    wave = wave.to(dtype=torch.float32)
    if rate != 32000:
        from torchaudio.functional import resample
        wave = resample(wave, rate, 32000)
    if wave.shape[1] == 1:
        wave = wave.repeat(1, 2, 1)
    samples = target.shape[-1] * H3_AUDIO_VAE_HOP
    wave = F.pad(wave[..., :samples], (0, max(0, samples - wave.shape[-1])))
    encoded = preserve_h3_audio_onset(audio_vae).encode(wave.movedim(1, -1))
    if not isinstance(encoded, torch.Tensor) or tuple(encoded.shape) != info.audio_shape or not torch.isfinite(encoded).all():
        raise MMH3ResourceError("Audio VAE returned an incompatible protected target; generation stopped")
    encoded = encoded.to(target)
    video_mask = torch.ones_like(video)
    if latent.get("noise_mask") is not None:
        masks = nested_parts(latent["noise_mask"])
        if len(masks) != 2 or tuple(masks[0].shape) != tuple(video.shape):
            raise MMH3ResourceError("Invalid existing AV protection mask")
        video_mask = masks[0]
    return {**latent, "samples": make_nested_tensor([video, encoded]),
            "noise_mask": make_nested_tensor([video_mask, torch.zeros_like(encoded)])}


def has_source_soundtrack(packet) -> bool:
    """Whether Keep source has a track to choose from, without loading any media.

    Only audio and video resources (disabled references excluded) can carry one;
    a video without sound is still found later by ``select_source_audio``.
    """
    return any(r.get("kind") in {"audio", "video"}
               and r.get("extensions", {}).get("minimax_h3", {}).get("reference", {}).get("enabled", True)
               for r in packet.manifest["resources"])
