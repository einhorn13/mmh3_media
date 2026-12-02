from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Callable

from .automation import ChunkExecutionSelection
from .resource_model import CORE_RESOURCE_KINDS


@dataclass(frozen=True)
class VideoChunkExpansion:
    packet: Any
    video: Any
    audio: Any
    context_json: str
    status: str
    graph: Any


def trim_audio_samples(audio: Any, start_sample: int, end_sample: int) -> dict[str, Any]:
    if not isinstance(audio, dict) or "waveform" not in audio or "sample_rate" not in audio:
        raise ValueError("Expected ComfyUI AUDIO with waveform and sample_rate")
    waveform = audio["waveform"]
    if not hasattr(waveform, "shape") or len(waveform.shape) < 1:
        raise ValueError("AUDIO waveform has no sample dimension")
    start = int(start_sample)
    end = int(end_sample)
    length = int(waveform.shape[-1])
    if start < 0 or end <= start:
        raise ValueError("Audio sample boundaries must satisfy 0 <= start < end")
    if end > length:
        raise ValueError(f"Audio sample boundary {end} exceeds source length {length}")
    return {"waveform": waveform[..., start:end], "sample_rate": int(audio["sample_rate"])}


def _conditioning_audio(graph: Any, packet: Any, drive_resource_id: str) -> tuple[Any, str]:
    """Return the full-length conditioning AUDIO: the drive stem when given, else the primary master."""
    source = graph.node(
        "MMH3Get",
        packet=packet,
        kind="audio",
        role="auxiliary",
        order=-1,
        resource_id=drive_resource_id,
        missing="error",
    )
    return source.out(CORE_RESOURCE_KINDS.index("audio")), ",drive_audio_slice" if drive_resource_id else ""


def _drop_drive_stem(graph: Any, packet: Any, drive_resource_id: str) -> Any:
    """Keep the full-length drive stem out of chunk packets (it is neither a reference nor delivery audio)."""
    if not drive_resource_id:
        return packet
    return graph.node(
        "MMH3Remove", packet=packet, role="auxiliary", order=-1, resource_id=drive_resource_id, missing="error"
    ).out(0)


def _chunk_extensions(context: dict[str, Any], drive_resource_id: str) -> str:
    value: dict[str, Any] = {"automation_chunk": context}
    if drive_resource_id:
        value["conditioning_audio"] = {"role": "lipsync_drive_stem", "source_resource_id": drive_resource_id}
    return json.dumps({"mmh3_media": value}, ensure_ascii=False)


def build_video_chunk_expansion(
    selection: ChunkExecutionSelection,
    *,
    packet: Any,
    has_audio: bool,
    graph_builder_factory: Callable[[], Any] | None = None,
    drive_resource_id: str = "",
) -> VideoChunkExpansion:
    drive_resource_id = str(drive_resource_id or "").strip()
    if drive_resource_id and not has_audio:
        raise ValueError("A drive stem requires a primary master audio on the timeline")
    if graph_builder_factory is None:
        from comfy_execution.graph_utils import GraphBuilder  # type: ignore

        graph_builder_factory = GraphBuilder
    graph = graph_builder_factory()
    context = selection.context()
    context_json = json.dumps(context, ensure_ascii=False, indent=2)

    source_video = graph.node(
        "MMH3Get",
        packet=packet,
        kind="video",
        role="auxiliary",
        order=-1,
        resource_id="",
        missing="error",
    )
    trimmed_video = graph.node(
        "Video Slice",
        video=source_video.out(CORE_RESOURCE_KINDS.index("video")),
        start_time=selection.start_time_seconds,
        duration=selection.duration_seconds,
        strict_duration=True,
    )
    video_packet = graph.node(
        "MMH3Put",
        packet=packet,
        resource=trimmed_video.out(0),
        role="auxiliary",
        order=-1,
        mode="upsert",
        primary=True,
        resource_id="",
        name="",
        tags="automation_chunk",
        descriptor_json="{}",
        extensions_json=json.dumps({"mmh3_media": {"automation_chunk": context}}, ensure_ascii=False),
    )

    current_packet = video_packet.out(0)
    trimmed_audio: Any = None
    if has_audio:
        source_audio, drive_tag = _conditioning_audio(graph, packet, drive_resource_id)
        audio_trim = graph.node(
            "MMH3TrimAudioSamples",
            audio=source_audio,
            start_sample=int(selection.job["audio_read_start"]),
            end_sample=int(selection.job["audio_read_end"]),
        )
        trimmed_audio = audio_trim.out(0)
        audio_packet = graph.node(
            "MMH3Put",
            packet=current_packet,
            resource=trimmed_audio,
            role="auxiliary",
            order=-1,
            mode="upsert",
            primary=True,
            resource_id="",
            name="",
            tags="automation_chunk" + drive_tag,
            descriptor_json="{}",
            extensions_json=_chunk_extensions(context, drive_resource_id),
        )
        current_packet = _drop_drive_stem(graph, audio_packet.out(0), drive_resource_id)

    metadata = graph.node(
        "MMH3Metadata",
        packet=current_packet,
        name="",
        tags_action="keep",
        tags="",
        notes_action="keep",
        notes="",
        custom_json_merge_patch=json.dumps(
            {
                "generation": {
                    "frames": context["read_end_frame"] - context["read_start_frame"],
                    "fps": float(selection.fps),
                    "automation_chunk": context,
                }
            },
            ensure_ascii=False,
        ),
    )
    audio_label = ("with drive stem" if drive_resource_id else "with audio") if has_audio else "video only"
    status = f"READY · chunk {context['index']} · {context['read_end_frame'] - context['read_start_frame']}f · {audio_label}"
    return VideoChunkExpansion(
        metadata.out(0), trimmed_video.out(0), trimmed_audio, context_json, status, graph.finalize()
    )


__all__ = ["AudioTimelineChunkExpansion", "VideoChunkExpansion", "build_audio_timeline_chunk_expansion", "build_video_chunk_expansion", "trim_audio_samples", "trim_audio_samples_padded"]


@dataclass(frozen=True)
class AudioTimelineChunkExpansion:
    packet: Any
    audio: Any
    context_json: str
    generation_frames: int
    status: str
    graph: Any


def trim_audio_samples_padded(audio: Any, start_sample: int, end_sample: int) -> dict[str, Any]:
    """Trim AUDIO and right-pad with silence when a legal H3 conditioning window exceeds EOF."""
    if not isinstance(audio, dict) or "waveform" not in audio or "sample_rate" not in audio:
        raise ValueError("Expected ComfyUI AUDIO with waveform and sample_rate")
    waveform = audio["waveform"]
    if not hasattr(waveform, "shape") or len(waveform.shape) < 1:
        raise ValueError("AUDIO waveform has no sample dimension")
    start, end = int(start_sample), int(end_sample)
    length = int(waveform.shape[-1])
    if start < 0 or end <= start:
        raise ValueError("Audio sample boundaries must satisfy 0 <= start < end")
    if start >= length:
        trimmed = waveform[..., 0:0]
    else:
        trimmed = waveform[..., start:min(end, length)]
    missing = max(0, end - max(start, length)) if start >= length else max(0, end - length)
    if missing:
        import torch
        pad_shape = list(trimmed.shape)
        pad_shape[-1] = missing
        silence = torch.zeros(pad_shape, dtype=trimmed.dtype, device=trimmed.device)
        trimmed = torch.cat([trimmed, silence], dim=-1)
    expected = end - start
    if int(trimmed.shape[-1]) != expected:
        raise ValueError("Padded audio trim did not produce the requested sample count")
    return {"waveform": trimmed, "sample_rate": int(audio["sample_rate"])}


def build_audio_timeline_chunk_expansion(
    selection: ChunkExecutionSelection,
    *,
    packet: Any,
    graph_builder_factory: Callable[[], Any] | None = None,
    drive_resource_id: str = "",
) -> AudioTimelineChunkExpansion:
    """Build an audio-master chunk while preserving image/reference resources in the packet.

    With ``drive_resource_id`` the chunk is conditioned on the same sample window of the drive
    stem; the master mix is untouched and final assembly reloads it from the source archive.
    """
    drive_resource_id = str(drive_resource_id or "").strip()
    if graph_builder_factory is None:
        from comfy_execution.graph_utils import GraphBuilder  # type: ignore
        graph_builder_factory = GraphBuilder
    graph = graph_builder_factory()
    context = selection.context()
    generation_frames = int(selection.job.get("generation_frames") or (context["read_end_frame"] - context["read_start_frame"]))
    if generation_frames < 5 or (generation_frames - 5) % 17:
        raise ValueError("Audio timeline chunk generation_frames must use the H3 17n+5 grid")
    context["generation_frames"] = generation_frames
    context["conditioning_pad_samples"] = int(selection.job.get("conditioning_pad_samples") or 0)
    context["source_audio_samples"] = int(selection.job.get("source_audio_samples") or 0)
    context_json = json.dumps(context, ensure_ascii=False, indent=2)

    source_audio, drive_tag = _conditioning_audio(graph, packet, drive_resource_id)
    audio_trim = graph.node(
        "MMH3TrimAudioSamplesPadded",
        audio=source_audio,
        start_sample=int(selection.job["audio_read_start"]),
        end_sample=int(selection.job["audio_read_end"]),
    )
    trimmed_audio = audio_trim.out(0)
    audio_packet = graph.node(
        "MMH3Put",
        packet=packet,
        resource=trimmed_audio,
        role="auxiliary",
        order=-1,
        mode="upsert",
        primary=True,
        resource_id="",
        name="",
        tags="automation_chunk" + (drive_tag or ",master_audio_slice"),
        descriptor_json="{}",
        extensions_json=_chunk_extensions(context, drive_resource_id),
    )
    metadata = graph.node(
        "MMH3Metadata",
        packet=_drop_drive_stem(graph, audio_packet.out(0), drive_resource_id),
        name="",
        tags_action="keep",
        tags="",
        notes_action="keep",
        notes="",
        custom_json_merge_patch=json.dumps(
            {"generation": {"frames": generation_frames, "fps": 24.0, "automation_chunk": context}},
            ensure_ascii=False,
        ),
    )
    status = (
        f"READY · audio-master chunk {context['index']} · {generation_frames}f H3 window · "
        f"owned={context['write_end_frame'] - context['write_start_frame']}f · pad={context['conditioning_pad_samples']} samples"
        + (" · drive=stem" if drive_resource_id else "")
    )
    return AudioTimelineChunkExpansion(metadata.out(0), trimmed_audio, context_json, generation_frames, status, graph.finalize())
