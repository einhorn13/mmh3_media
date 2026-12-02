from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import torch

from .archive import get_resource_payload, load_archive
from .audio_finish import LOUDNESS_TARGETS, normalize_loudness, protected_audio, seam_crossfade_ms, seam_samples, smooth_pcm_seam
from .automation_adapters import trim_audio_samples
from .constants import AUDIO_SAMPLE_RATE, FPS
from .errors import MMH3ResourceError
from .process_result import pack_h3_result
from .stitch import StitchPlan
from .streaming_stitch import StreamingStitchedVideo
from .util import deep_copy_json
from .h3_resource_semantics import find_context_resource
from .pcm_storage import allocate_pcm, copy_pcm, finite_pcm, limit_pcm, pcm_blocks


@dataclass(frozen=True)
class ChunkAssemblyResult:
    packet: Any
    video: Any
    audio: dict[str, Any] | None
    report: dict[str, Any]


def load_immutable_lipsync_audio(settings: Mapping[str, Any], output_samples: int) -> dict[str, Any]:
    source_packet = load_archive(Path(str(settings["source_archive"])).resolve(), verify="manifest")
    if source_packet.manifest.get("id") != settings.get("source_id"):
        raise MMH3ResourceError("Lipsync immutable-audio source packet ID changed")
    expected_audio = settings.get("source_audio", {})
    expected_resource_id = expected_audio.get("resource_id")
    source_audio_desc = (
        source_packet.get_by_id(str(expected_resource_id))
        if isinstance(expected_resource_id, str) and expected_resource_id
        else None
    )
    if source_audio_desc is None or source_packet.ref(source_audio_desc["id"]).kind != "audio":
        raise MMH3ResourceError("Lipsync immutable source audio resource changed")
    content = source_audio_desc.get("content") if isinstance(source_audio_desc.get("content"), Mapping) else {}
    revision = str(content.get("revision") or content.get("digest") or "unknown")
    if revision != str(expected_audio.get("revision") or "unknown"):
        raise MMH3ResourceError("Lipsync immutable source audio revision changed")
    source_audio = get_resource_payload(source_packet, source_audio_desc)
    if int(source_audio.get("sample_rate", 0)) != AUDIO_SAMPLE_RATE:
        raise MMH3ResourceError(f"Immutable master audio must be {AUDIO_SAMPLE_RATE} Hz")
    waveform = _normalize_audio_tensor(source_audio.get("waveform"), name="Immutable master audio")
    expected_channels = int(expected_audio.get("channels") or 0)
    if expected_channels and int(waveform.shape[-2]) != expected_channels:
        raise MMH3ResourceError("Immutable master audio channel count changed")
    expected_source_samples = int(expected_audio.get("samples") or 0)
    if expected_source_samples and int(waveform.shape[-1]) != expected_source_samples:
        raise MMH3ResourceError("Immutable master audio sample count changed")
    normalized = {"waveform": waveform, "sample_rate": AUDIO_SAMPLE_RATE}
    return trim_audio_samples(normalized, 0, int(output_samples))



def _db_gain(db: float) -> float:
    value = float(db)
    if value <= -120.0:
        return 0.0
    return 10.0 ** (value / 20.0)


def _audio_channels(waveform: torch.Tensor) -> int:
    if waveform.ndim < 2:
        return 1
    return int(waveform.shape[-2])


def _normalize_audio_tensor(waveform: torch.Tensor, *, name: str) -> torch.Tensor:
    if not isinstance(waveform, torch.Tensor) or waveform.ndim not in {2, 3}:
        raise MMH3ResourceError(f"{name} waveform must be [channels,samples] or [batch,channels,samples]")
    value = waveform.unsqueeze(0) if waveform.ndim == 2 else waveform
    if int(value.shape[0]) != 1:
        raise MMH3ResourceError(f"{name} waveform batch size must be 1; got {int(value.shape[0])}")
    if int(value.shape[-2]) not in {1, 2}:
        raise MMH3ResourceError(f"{name} waveform must be mono/stereo; got {int(value.shape[-2])} channels")
    if not finite_pcm(value):
        raise MMH3ResourceError(f"{name} waveform contains NaN or Inf")
    return value


def _match_audio_channels(waveform: torch.Tensor, target_channels: int) -> torch.Tensor:
    value = _normalize_audio_tensor(waveform, name="Generated H3 audio")
    channels = _audio_channels(value)
    target = int(target_channels)
    if target not in {1, 2}:
        raise MMH3ResourceError(f"F18 output requires mono/stereo master audio; got {target}")
    if channels == target:
        return value
    if channels == 1 and target == 2:
        return value.repeat_interleave(2, dim=-2)
    if channels == 2 and target == 1:
        return value.mean(dim=-2, keepdim=True)
    raise MMH3ResourceError(f"Cannot map generated H3 audio channels {channels} -> {target}")


def _trim_generated_audio(audio: Mapping[str, Any], start: int, end: int) -> tuple[torch.Tensor, int]:
    if int(audio.get("sample_rate", 0)) != AUDIO_SAMPLE_RATE:
        raise MMH3ResourceError(f"Generated H3 audio must be {AUDIO_SAMPLE_RATE} Hz")
    waveform = _normalize_audio_tensor(audio.get("waveform"), name="Generated H3 audio")
    start_i, end_i = int(start), int(end)
    if start_i < 0 or end_i <= start_i:
        raise MMH3ResourceError("Generated H3 audio ownership is invalid")
    length = int(waveform.shape[-1])
    available_end = min(end_i, length)
    trimmed = waveform[..., start_i:available_end] if start_i < length else waveform[..., 0:0]
    missing = max(0, end_i - max(start_i, available_end))
    # H3 audio decode can differ by a small codec/grid tail. Larger gaps are a
    # broken candidate and must not be hidden under silence.
    max_padding = AUDIO_SAMPLE_RATE // 4
    if missing > max_padding:
        raise MMH3ResourceError(
            f"Generated H3 audio is {missing} samples short for owned timeline (>250 ms)"
        )
    if missing:
        shape = list(trimmed.shape)
        shape[-1] = missing
        trimmed = torch.cat([trimmed, torch.zeros(shape, dtype=trimmed.dtype, device=trimmed.device)], dim=-1)
    expected = end_i - start_i
    if int(trimmed.shape[-1]) != expected:
        raise MMH3ResourceError("Generated H3 audio trim did not match owned PCM length")
    return trimmed, missing


def _verify_artifact(segment: Mapping[str, Any]) -> Path:
    path = Path(str(segment.get("packet_path") or "")).resolve()
    expected_hash = str(segment.get("sha256") or "")
    expected_size = segment.get("size")
    if path.suffix.casefold() != ".mmh3" or not path.is_file():
        raise MMH3ResourceError(f"Assembly artifact is missing: {path}")
    if not isinstance(expected_size, int) or path.stat().st_size != expected_size:
        raise MMH3ResourceError(f"Assembly artifact size changed: {path}")
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            hasher.update(block)
    if not expected_hash or hasher.hexdigest() != expected_hash:
        raise MMH3ResourceError(f"Assembly artifact SHA-256 mismatch: {path}")
    return path


def assemble_chunk_packets(assembly_map: Mapping[str, Any]) -> ChunkAssemblyResult:
    if not isinstance(assembly_map, Mapping) or assembly_map.get("contract") != "mmh3_chunk_assembly_map_v1":
        raise MMH3ResourceError("Expected an mmh3_chunk_assembly_map_v1 map")
    segments_raw = assembly_map.get("segments")
    if not isinstance(segments_raw, list) or not segments_raw:
        raise MMH3ResourceError("Chunk assembly map has no segments")
    effective_settings = assembly_map.get("effective_settings")
    lipsync_settings = (
        effective_settings
        if isinstance(effective_settings, Mapping)
        and effective_settings.get("contract") == "mmh3_long_video_audio_sync_settings_v2"
        else None
    )
    expected_samples = int(assembly_map.get("output_audio_samples") or 0)
    delivery = (lipsync_settings or {}).get("delivery_policy") or {}
    audio_output_mode = str(delivery.get("audio_output_mode") or "master_only")
    if audio_output_mode not in {"master_only", "master_plus_generated", "generated_only"}:
        raise MMH3ResourceError(f"Unsupported F18 audio output mode {audio_output_mode!r}")
    if audio_output_mode != "master_only" and not bool((lipsync_settings or {}).get("generated_audio_capture")):
        raise MMH3ResourceError("Selected F18 audio mode requires candidates that captured generated H3 audio")

    master_audio = load_immutable_lipsync_audio(lipsync_settings, expected_samples) if lipsync_settings is not None else None
    target_channels = _audio_channels(master_audio["waveform"]) if master_audio is not None else 0

    videos: list[Any] = []
    frame_counts: list[int] = []
    waveform = None
    audio_cursor = 0
    audio_chunks = 0
    master_gain = _db_gain(float(delivery.get("master_gain_db", 0.0)))
    generated_gain = _db_gain(float(delivery.get("generated_gain_db", -18.0)))
    if master_audio is not None:
        master_waveform = _normalize_audio_tensor(master_audio["waveform"], name="Immutable master audio")
        waveform = allocate_pcm(target_channels, expected_samples, dtype=master_waveform.dtype)
        if audio_output_mode != "generated_only":
            for position, block in pcm_blocks(master_waveform):
                waveform[..., position:position + block.shape[-1]].copy_(block if master_gain == 1.0 else block * master_gain)
    generated_padding_samples = 0
    # Seams are crossfaded into the incoming chunk's own pre-roll (its context
    # before audio_trim_start); 0 ms disables. Protected PCM (the immutable
    # master, a chunk's protected soundtrack) is never rewritten: only generated
    # audio receives the crossfade delta.
    seam_ms = seam_crossfade_ms(delivery.get("seam_crossfade_ms", assembly_map.get("seam_crossfade_ms")))
    # Optional delivery loudness (BS.1770, one static gain): only the returned VIDEO/AUDIO get it, once;
    # the packet keeps the assembled PCM and records the gain as Save Video does.
    loudness = str(delivery.get("loudness", assembly_map.get("loudness")) or "off")
    if loudness not in LOUDNESS_TARGETS:
        raise MMH3ResourceError(f"Unknown loudness target {loudness!r}; choose one of {', '.join(LOUDNESS_TARGETS)}")
    seam_max = seam_samples(AUDIO_SAMPLE_RATE, seam_ms)
    seams: list[dict[str, Any]] = []
    segment_start = 0
    previous_tail = None
    previous_protected = False
    packets = []
    dimensions: tuple[int, int] | None = None
    report_segments = []
    for index, raw in enumerate(segments_raw):
        if not isinstance(raw, Mapping):
            raise MMH3ResourceError("Chunk assembly segment is malformed")
        path = _verify_artifact(raw)
        packet = load_archive(path, verify="manifest")
        if raw.get("packet_id") and packet.manifest.get("id") != raw["packet_id"]:
            raise MMH3ResourceError(f"Assembly packet ID mismatch: {path}")
        video_desc = packet.get_primary("video")
        if video_desc is None:
            raise MMH3ResourceError(f"Assembly chunk {index} has no primary video")
        video = get_resource_payload(packet, video_desc)
        start_frame = int(raw["video_trim_start_frame"])
        end_frame = int(raw["video_trim_end_frame"])
        owned_frames = end_frame - start_frame
        if owned_frames < 1 or not hasattr(video, "as_trimmed"):
            raise MMH3ResourceError(f"Assembly chunk {index} has invalid video ownership/contract")
        fps = float(packet.manifest.get("generation", {}).get("fps") or FPS)
        if fps != float(FPS):
            raise MMH3ResourceError(f"Bounded assembly currently requires {FPS} FPS; got {fps}")
        owned_video = video.as_trimmed(start_frame / fps, owned_frames / fps, strict_duration=True)
        current_dimensions = tuple(int(value) for value in owned_video.get_dimensions())
        if dimensions is None:
            dimensions = current_dimensions
        elif current_dimensions != dimensions:
            raise MMH3ResourceError("Assembly chunk canvases do not match")
        videos.append(owned_video)
        frame_counts.append(owned_frames)

        audio_desc = packet.get_primary("audio")
        if lipsync_settings is None and audio_desc is not None:
            audio = get_resource_payload(packet, audio_desc)
            if int(audio.get("sample_rate", 0)) != AUDIO_SAMPLE_RATE:
                raise MMH3ResourceError(f"Assembly requires {AUDIO_SAMPLE_RATE} Hz audio")
            owned_audio = trim_audio_samples(audio, int(raw["audio_trim_start"]), int(raw["audio_trim_end"]))
            owned = _normalize_audio_tensor(owned_audio["waveform"], name="Chunk audio")
            if waveform is None:
                waveform = allocate_pcm(int(owned.shape[-2]), expected_samples, dtype=owned.dtype)
            copy_pcm(waveform, audio_cursor, owned)
            protected = protected_audio(packet, audio_desc)
            if audio_cursor > 0 and seam_max and (protected or previous_protected):
                seams.append({"boundary": audio_cursor, "mode": "skipped", "reason": "protected"})
            elif audio_cursor > 0 and seam_max:
                trim_start = int(raw["audio_trim_start"])
                preroll = audio["waveform"][..., max(0, trim_start - seam_max):trim_start]
                preroll = _normalize_audio_tensor(preroll, name="Chunk audio pre-roll")
                if preroll.shape[-2] == waveform.shape[-2]:
                    seams.append(smooth_pcm_seam(waveform, audio_cursor, preroll, max_samples=seam_max, floor=segment_start))
                else:
                    seams.append({"boundary": audio_cursor, "mode": "skipped", "reason": "channels"})
            previous_protected = protected
            segment_start = audio_cursor
            audio_cursor += owned.shape[-1]
            audio_chunks += 1
        elif lipsync_settings is None and waveform is not None:
            raise MMH3ResourceError("Assembly cannot mix chunks with and without audio")
        elif lipsync_settings is not None and audio_output_mode != "master_only":
            if audio_desc is None:
                raise MMH3ResourceError(f"F18 candidate chunk {index} has no captured generated audio")
            generated = get_resource_payload(packet, audio_desc)
            owned_generated, padded = _trim_generated_audio(
                generated, int(raw["audio_trim_start"]), int(raw["audio_trim_end"])
            )
            generated_padding_samples += padded
            for position, block in pcm_blocks(owned_generated):
                block = _match_audio_channels(block, target_channels).to(device="cpu", dtype=waveform.dtype)
                start = audio_cursor + position
                end = start + block.shape[-1]
                if end > expected_samples:
                    raise MMH3ResourceError("Generated H3 PCM exceeds assembly ownership")
                target = waveform[..., start:end]
                target.copy_(block * generated_gain if audio_output_mode == "generated_only"
                             else target + block * generated_gain)
            if audio_cursor > 0 and seam_max and previous_tail is not None and generated_gain:
                trim_start = int(raw["audio_trim_start"])
                preroll = _match_audio_channels(
                    generated["waveform"][..., max(0, trim_start - seam_max):trim_start], target_channels
                )
                seams.append(smooth_pcm_seam(
                    waveform, audio_cursor, preroll.to(device="cpu", dtype=waveform.dtype),
                    max_samples=seam_max, floor=segment_start, outgoing_tail=previous_tail, gain=generated_gain,
                ))
            previous_tail = _match_audio_channels(owned_generated[..., -seam_max:] if seam_max else owned_generated[..., :0],
                                                  target_channels).to(device="cpu", dtype=waveform.dtype)
            segment_start = audio_cursor
            audio_cursor += owned_generated.shape[-1]
            audio_chunks += 1

        packets.append(packet)
        report_segments.append(deep_copy_json(dict(raw)))

    output_audio = None
    limiter_scale = 1.0
    if lipsync_settings is not None:
        assert master_audio is not None
        if int(master_waveform.shape[-1]) != expected_samples:
            raise MMH3ResourceError("Immutable master audio length differs from assembly ownership")
        if audio_output_mode != "master_only":
            if audio_chunks != len(packets):
                raise MMH3ResourceError("Every selected F18 candidate must contain generated audio for this output mode")
            if audio_cursor != expected_samples:
                raise MMH3ResourceError("Generated H3 PCM length differs from exact assembly ownership")
        if audio_output_mode != "master_only" or master_gain != 1.0:
            limiter_scale = limit_pcm(waveform, bool(delivery.get("peak_limit", True)))
        output_audio = {"waveform": waveform, "sample_rate": AUDIO_SAMPLE_RATE}
    elif waveform is not None:
        if audio_chunks != len(packets):
            raise MMH3ResourceError("Assembly cannot mix chunks with and without audio")
        if audio_cursor != expected_samples:
            raise MMH3ResourceError("Assembled PCM length differs from exact ownership map")
        output_audio = {"waveform": waveform, "sample_rate": AUDIO_SAMPLE_RATE}

    total_frames = sum(frame_counts)
    if total_frames != int(assembly_map["output_frames"]):
        raise MMH3ResourceError("Assembled frame ownership differs from the declared output")
    plan = StitchPlan("cut", "cut", 0, total_frames, expected_samples, tuple(report_segments))
    output_video = StreamingStitchedVideo(tuple(videos), tuple(frame_counts), dimensions, output_audio, plan)
    report = deep_copy_json(dict(assembly_map))
    report.update({
        "assembly_mode": "bounded_streaming_ownership",
        "verified_artifacts": len(packets),
        "audio_source": (
            audio_output_mode if lipsync_settings is not None else "chunk_ownership"
        ),
        "audio_mix": {
            "mode": audio_output_mode if lipsync_settings is not None else "chunk_ownership",
            "master_gain_db": float(delivery.get("master_gain_db", 0.0)) if lipsync_settings is not None else None,
            "generated_gain_db": float(delivery.get("generated_gain_db", -18.0)) if lipsync_settings is not None else None,
            "peak_limit": bool(delivery.get("peak_limit", True)) if lipsync_settings is not None else None,
            "limiter_scale": limiter_scale,
            "generated_padding_samples": generated_padding_samples,
            "generated_audio_semantics": delivery.get("generated_audio_semantics") if lipsync_settings is not None else None,
            "seam_smoothing": {"crossfade_ms": seam_ms, "max_samples": seam_max, "seams": seams},
        },
    })
    delivered_video, delivered_audio, loudness_report = output_video, output_audio, None
    if LOUDNESS_TARGETS[loudness] is not None and output_audio is not None:
        gained, loudness_report = normalize_loudness(output_audio["waveform"], AUDIO_SAMPLE_RATE, loudness)
        loudness_report["target"] = loudness
        delivered_audio = {**output_audio, "waveform": gained}
        delivered_video = StreamingStitchedVideo(tuple(videos), tuple(frame_counts), dimensions, delivered_audio, plan)
        delivered_video.mmh3_delivery_loudness = loudness_report  # a later Save Video must not add another gain
        report["delivery_loudness"] = loudness_report
    from .process_result import prepare_assembly_packet
    base_packet, report["source_controls"] = prepare_assembly_packet(packets)
    primary_latent = base_packet.get_primary("latent")
    if primary_latent is not None:
        base_packet = base_packet.remove(resource_id=primary_latent["id"], missing="ignore", record_history=False)
    for usage in ("first_frame", "last_frame"):
        context = find_context_resource(base_packet, usage)
        if context is not None:
            base_packet = base_packet.remove(resource_id=context["id"], missing="ignore", record_history=False)
    packed = pack_h3_result(
        base_packet,
        video=output_video,
        audio=output_audio,
        operation="automation_assembly",
        mode="cut+exact_pcm",
        status=f"READY · automation assembly · {len(packets)} chunks · {total_frames}f",
        process_info=report,
    )
    packet = packed.packet.edit_metadata(
        merge_patch_json={
            "generation": {
                "frames": total_frames,
                "fps": float(FPS),
                "audio_sample_rate": AUDIO_SAMPLE_RATE if output_audio is not None else None,
                "automation_chunk": None,
            }
        }
    ).set_extension_value("mmh3_media", "automation_assembly", report)
    if loudness_report is not None:
        packet = packet.set_extension_value("mmh3_media", "delivery_loudness", loudness_report)
    return ChunkAssemblyResult(packet, delivered_video, delivered_audio, report)


__all__ = ["ChunkAssemblyResult", "assemble_chunk_packets", "load_immutable_lipsync_audio"]
