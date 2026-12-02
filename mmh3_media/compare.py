from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .av_sync_score import latent_divergence
from .core import MMH3Media
from .errors import DATA_ERRORS, MMH3ResourceError


def _clean_manifest(packet: MMH3Media, *, include_preview: bool) -> dict[str, Any]:
    m = json.loads(json.dumps(packet.manifest))
    if not include_preview:
        m.pop("representations", None)
    # Volatile serialization/runtime fields do not define semantic equality.
    m.pop("updated_at", None)
    for r in m.get("resources", []):
        r.pop("path", None)
        r.pop("serializer", None)
        r.pop("media_type", None)
    return m


def compare_packets(a: MMH3Media, b: MMH3Media, *, include_preview: bool = False) -> dict[str, Any]:
    am = _clean_manifest(a, include_preview=include_preview)
    bm = _clean_manifest(b, include_preview=include_preview)

    packet_fields: dict[str, Any] = {}
    for key in sorted(set(am) | set(bm)):
        if key in {"resources", "history"}:
            continue
        av, bv = am.get(key), bm.get(key)
        if av != bv:
            packet_fields[key] = {"a": av, "b": bv}

    def index(m):
        return {str(r.get("id")): r for r in m.get("resources", [])}

    ai, bi = index(am), index(bm)
    resources = []
    for resource_id in sorted(set(ai) | set(bi)):
        ar, br = ai.get(resource_id), bi.get(resource_id)
        if ar is None:
            resources.append({"resource_id": resource_id, "status": "only_b", "b": br})
        elif br is None:
            resources.append({"resource_id": resource_id, "status": "only_a", "a": ar})
        elif ar != br:
            resources.append({"resource_id": resource_id, "status": "changed", "a": ar, "b": br})

    history_equal = am.get("history", []) == bm.get("history", [])
    equal = not packet_fields and not resources and history_equal
    return {
        "equal": equal,
        "include_preview": include_preview,
        "packet_fields": packet_fields,
        "resources": resources,
        "history_equal": history_equal,
        "summary": (
            "Packets are semantically equal."
            if equal
            else f"Differences: {len(packet_fields)} packet field(s), {len(resources)} resource(s), history_equal={history_equal}."
        ),
    }


def compare_packet_latents(a: MMH3Media, b: MMH3Media, *, tolerance: float = 1e-3) -> dict[str, Any]:
    """Where two takes differ along time, per stream; loads only the primary latents."""
    ra, rb = a.get_primary("latent"), b.get_primary("latent")
    if ra is None or rb is None:
        return {"ready": False, "reason": "both takes need a primary H3 latent"}
    try:
        return latent_divergence(a.ref(ra["id"]).materialize(), b.ref(rb["id"]).materialize(), tolerance=tolerance)
    except MMH3ResourceError as exc:
        return {"ready": False, "reason": str(exc)}


# ------------------------------------------------------------ take review scores
# Read-only, on request: nothing here runs until two takes are compared, and each
# heavy resource (latent, PCM, video file) is materialized only by the metric that
# reads it. A missing stream leaves its field absent; it is not an error.

TAKE_COMPARE_CONTRACT = "mmh3_take_compare_v1"
_SYNC_SIDE = 160  # av_sync_score analyses at most this many pixels per side
# Sync reads the first 30 s: av_sync_score keeps float64 frame differences, so RAM
# grows ~0.3 MB per frame at 160x90 (measured peak with PCM: 15 s 720p ~140 MB, cap ~290 MB).
_MAX_SCORE_FRAMES = 24 * 30
# Any failure of one metric leaves the other metrics and the other take readable.
_METRIC_ERRORS = (*DATA_ERRORS, OSError, RuntimeError)


def _video_path(packet: MMH3Media) -> Path | None:
    resource = packet.get_primary("video")
    if resource is None:
        return None
    if resource["id"] not in packet.payloads and packet.source_archive:
        from .archive import materialize_resource_file
        return materialize_resource_file(packet, resource)
    from .serializers import video_source_path
    return video_source_path(packet.ref(resource["id"]).materialize())[0]


def _decode_gray(path: Path) -> tuple[torch.Tensor, float]:
    """Grey frames downscaled while decoding: sync needs motion, not pixels."""
    import av

    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                raise MMH3ResourceError("Saved video has no picture stream")
            stream = container.streams.video[0]
            stream.thread_type = "AUTO"
            fps = float(stream.average_rate or stream.guessed_rate or 0)
            scale = min(1.0, _SYNC_SIDE / max(stream.width, stream.height, 1))
            size = {"width": max(2, round(stream.width * scale)), "height": max(2, round(stream.height * scale))}
            frames = []
            # One scaler for the whole clip; VideoFrame.reformat rebuilds it per frame.
            scaler = av.video.reformatter.VideoReformatter()
            for frame in container.decode(stream):
                frames.append(torch.from_numpy(scaler.reformat(frame, format="gray", **size).to_ndarray()))
                if len(frames) >= _MAX_SCORE_FRAMES:
                    break
    except MMH3ResourceError:
        raise
    except Exception as exc:  # PyAV errors share no base class
        raise MMH3ResourceError(f"Saved video could not be decoded: {exc}") from exc
    if not frames or not fps > 0:
        raise MMH3ResourceError("Saved video has no frames or no frame rate")
    return torch.stack(frames).float().div_(255.0), fps


def _decode_sound(path: Path) -> dict[str, Any] | None:
    import av

    try:
        with av.open(str(path)) as container:
            if not container.streams.audio:
                return None
            stream = container.streams.audio[0]
            resampler = av.AudioResampler(format="fltp")
            chunks = [out.to_ndarray() for frame in container.decode(stream) for out in resampler.resample(frame)]
            chunks += [out.to_ndarray() for out in resampler.resample(None)]
            rate = int(stream.rate or stream.sample_rate)
    except Exception as exc:  # PyAV errors share no base class
        raise MMH3ResourceError(f"Saved video sound could not be decoded: {exc}") from exc
    if not chunks:
        return None
    wave = torch.from_numpy(np.concatenate(chunks, axis=-1)).float()
    return {"waveform": wave.unsqueeze(0), "sample_rate": rate}


def _take_pcm(packet: MMH3Media, video: Path | None) -> dict[str, Any] | None:
    resource = packet.get_primary("audio")
    if resource is not None:
        from .audio_preservation import checked_audio
        wave, rate = checked_audio(packet.ref(resource["id"]).materialize())
        return {"waveform": wave, "sample_rate": rate}
    return _decode_sound(video) if video is not None else None


def take_review_scores(packet: MMH3Media) -> dict[str, Any]:
    """Sound QC and motion/loudness sync of one take; absent streams are skipped."""
    from .audio_finish import audio_qc_report
    from .av_sync_score import av_sync_score

    result: dict[str, Any] = {}
    unavailable: dict[str, str] = {}
    video = pcm = None
    try:
        video = _video_path(packet)
    except _METRIC_ERRORS as exc:
        unavailable["video"] = str(exc)
    try:
        pcm = _take_pcm(packet, video)
        if pcm is not None:
            result["audio_qc"] = audio_qc_report(pcm["waveform"][0], pcm["sample_rate"])
    except _METRIC_ERRORS as exc:
        unavailable["audio_qc"] = str(exc)
    if pcm is not None and video is not None:
        try:
            frames, fps = _decode_gray(video)
            result["av_sync"] = av_sync_score(frames, pcm, fps=fps)
        except _METRIC_ERRORS as exc:
            unavailable["av_sync"] = str(exc)
    if unavailable:
        result["unavailable"] = unavailable
    return result


def compare_takes(a: MMH3Media, b: MMH3Media) -> dict[str, Any]:
    """Two takes side by side: per-take scores plus latent divergence over time."""
    result: dict[str, Any] = {"contract": TAKE_COMPARE_CONTRACT,
                              "takes": [take_review_scores(a), take_review_scores(b)]}
    if a.get_primary("latent") is not None and b.get_primary("latent") is not None:
        try:
            result["divergence"] = compare_packet_latents(a, b)
        except _METRIC_ERRORS as exc:
            result["divergence"] = {"ready": False, "reason": str(exc)}
    return result
