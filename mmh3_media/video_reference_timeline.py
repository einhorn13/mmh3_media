"""Persistent, source-relative windows for opt-in Ref2VA video references."""
from copy import deepcopy
import math
from uuid import uuid4

from .errors import MMH3ResourceError

CONTRACT = "mmh3_video_reference_timeline_v1"


def apply_video_reference_settings(packet, mode="keep", start_seconds=-1.0, video=None):
    if mode not in {"keep", "full", "follow_timeline"}:
        raise MMH3ResourceError("Choose keep, full or follow_timeline")
    if type(start_seconds) not in (int, float) or not math.isfinite(start_seconds) or (start_seconds < 0 and start_seconds != -1):
        raise MMH3ResourceError("Video source start must be -1 or finite and nonnegative")
    if video is not None:
        from .media_metadata import describe_media_payload
        from .resource_model import descriptor_from_media_metadata
        from .h3_resource_semantics import make_reference_contract
        existing = next((r for r in packet.resources() if r['role'] == 'reference'
                         and r['kind'] == 'video' and r.get('order') == 0), None)
        extensions = deepcopy(existing['extensions']) if existing else {
            "minimax_h3": {"reference": make_reference_contract(kind="video")}}
        packet, _ = packet.put_with_id(video, kind="video", role="reference", order=0, mode="upsert",
            descriptor=descriptor_from_media_metadata("video", describe_media_payload(video, "video")),
            extensions=extensions)
    for resource in packet.resources():
        if resource["role"] == "reference" and resource["kind"] == "video":
            packet = configure_video_reference_timing(packet, resource["id"], mode,
                None if start_seconds == -1 else start_seconds)
    if mode == "full":
        packet = packet.set_extension_value("minimax_h3", "video_reference_timeline", None)
    return packet


def video_reference_timing(resource):
    value = resource.get("extensions", {}).get("minimax_h3", {}).get("reference_timing")
    if value is None:
        return {"mode": "full", "source_start_frame": 0}
    if (not isinstance(value, dict) or value.get("mode") not in {"full", "follow_timeline"}
            or type(value.get("source_start_frame")) is not int or value["source_start_frame"] < 0
            or resource.get("kind") != "video" or resource.get("role") != "reference"):
        raise MMH3ResourceError("Invalid video reference timing configuration")
    return deepcopy(value)


def configure_video_reference_timing(packet, resource_id, mode="keep", start_seconds=None):
    if mode not in {"keep", "full", "follow_timeline"}:
        raise MMH3ResourceError("Video timing must be keep, full or follow_timeline")
    resource = packet.get_by_id(resource_id)
    if resource is None:
        raise MMH3ResourceError("Video reference does not exist")
    if mode == "keep" and start_seconds is None:
        return packet
    if resource.get("kind") != "video" or resource.get("role") != "reference":
        raise MMH3ResourceError("Follow timeline is available only for video references")
    value = video_reference_timing(resource)
    if mode != "keep":
        value["mode"] = mode
    if start_seconds is not None:
        if type(start_seconds) not in (int, float) or not math.isfinite(start_seconds) or start_seconds < 0:
            raise MMH3ResourceError("Video source start must be finite and nonnegative")
        value["source_start_frame"] = round(start_seconds * 24)
    extensions = deepcopy(resource["extensions"])
    extensions.setdefault("minimax_h3", {})["reference_timing"] = value
    return packet.update_resource(resource_id, extensions=extensions, record_history=False)


def video_timeline_from_packet(packet):
    value = packet.manifest.get("extensions", {}).get("minimax_h3", {}).get("video_reference_timeline")
    if value is None:
        return None
    if (not isinstance(value, dict) or value.get("contract") != CONTRACT or value.get("fps") != 24
            or not isinstance(value.get("sequence_id"), str) or not value["sequence_id"]):
        raise MMH3ResourceError("Unknown video reference timeline")
    start, end, context = (value.get(k) for k in ("segment_start_frame", "segment_end_frame", "context_frames"))
    sources = value.get("sources")
    if (any(type(v) is not int for v in (start, end, context)) or start < 0 or end <= start
            or not 0 <= context < end - start or not isinstance(sources, list) or not sources
            or type(value.get("pending")) is not bool):
        raise MMH3ResourceError("Invalid video reference timeline bounds")
    ids = set()
    for source in sources:
        if (not isinstance(source, dict) or not isinstance(source.get("resource_id"), str)
                or source["resource_id"] in ids or not isinstance(source.get("revision"), str)
                or type(source.get("source_start_frame")) is not int or source["source_start_frame"] < 0):
            raise MMH3ResourceError("Invalid video reference timeline source")
        ids.add(source["resource_id"])
    if not value["pending"]:
        binding = value.get("latent_binding")
        if (not isinstance(binding, dict) or not isinstance(binding.get("resource_id"), str)
                or not isinstance(binding.get("revision"), str)):
            raise MMH3ResourceError("Video reference timeline has no committed latent binding")
    return deepcopy(value)


def _sources(packet):
    result = []
    for resource in packet.resources():
        if resource.get("kind") == "video" and resource.get("role") == "reference":
            timing = video_reference_timing(resource)
            if timing["mode"] == "follow_timeline":
                result.append({"resource_id": resource["id"], "revision": resource["content"]["revision"],
                               "source_start_frame": timing["source_start_frame"]})
    return sorted(result, key=lambda s: s["resource_id"])


def prepare_video_reference_timeline(packet, frames, handover=None, *, reuse=False):
    """A draft never advances its parent. Only Pack binds the cursor to a result."""
    sources = _sources(packet)
    if not sources:
        previous = video_timeline_from_packet(packet)
        if handover is not None and previous and any(
                packet.get_by_id(s["resource_id"]) is None for s in previous["sources"]):
            raise MMH3ResourceError("Video reference source was removed; restore it or start a new F01 timeline")
        return (packet.set_extension_value("minimax_h3", "video_reference_timeline", None)
                if previous else packet)
    if type(frames) is not int or frames < 5 or (frames - 5) % 17:
        raise MMH3ResourceError("Video reference timeline requires H3 17n+5 frames")
    if reuse:
        record = video_timeline_from_packet(packet)
        if (record is None or record["sources"] != sources
                or record["segment_end_frame"] - record["segment_start_frame"] != frames):
            raise MMH3ResourceError("Refinement must retain the saved video reference window and source")
        return packet
    if handover is None:
        record = {"contract": CONTRACT, "sequence_id": str(uuid4()), "fps": 24,
                  "sources": sources, "segment_start_frame": 0, "segment_end_frame": frames, "context_frames": 0}
    else:
        record = video_timeline_from_packet(packet)
        if record is None:
            raise MMH3ResourceError("Video reference has no timeline; enable Follow timeline in F01 and load its saved result")
        source = packet.get_primary("latent")
        binding = {"resource_id": source["id"], "revision": source["content"]["revision"]} if source else None
        context = handover.get("video_handover_frames")
        if (handover.get("contract") != "minimax_h3_joint_av_continuation_v1"
                or type(context) is not int or not 0 < context < frames
                or handover.get("target_frames") != frames
                or handover.get("source_frames") != record["segment_end_frame"] - record["segment_start_frame"]
                or source is None or handover.get("source_packet_id") != packet.manifest["id"]
                or handover.get("source_latent_resource_id") != source["id"]
                or handover.get("source_latent_revision") != source["content"]["revision"]
                or record.get("latent_binding") != binding or record.get("pending") is True):
            raise MMH3ResourceError("Video reference clock does not match the committed continuation parent")
        if sources != record["sources"]:
            raise MMH3ResourceError("Video reference source or start changed; restart its timeline from F01")
        parent_end = record["segment_end_frame"]
        start = parent_end - context
        if start < record["segment_start_frame"]:
            raise MMH3ResourceError("Video reference context exceeds the parent segment")
        record.update(segment_start_frame=start, segment_end_frame=start + frames, context_frames=context,
                      parent_packet_id=packet.manifest["id"], parent_latent_binding=binding, parent_end_frame=parent_end)
        record.pop("latent_binding", None)
    record["pending"] = True
    return packet.set_extension_value("minimax_h3", "video_reference_timeline", record)


def video_reference_window(packet, resource_id):
    resource = packet.get_by_id(resource_id)
    timing = video_reference_timing(resource)
    if timing["mode"] != "follow_timeline":
        return None
    clock = video_timeline_from_packet(packet)
    if clock is None:
        raise MMH3ResourceError("Follow timeline requires Prepare H3 Generation or Prepare H3 Continuation")
    current = {"resource_id": resource_id, "revision": resource["content"]["revision"],
               "source_start_frame": timing["source_start_frame"]}
    if current not in clock["sources"]:
        raise MMH3ResourceError("Video reference source changed after timeline preparation")
    offset = timing["source_start_frame"]
    return (offset + clock["segment_start_frame"], offset + clock["segment_end_frame"])


def bind_video_reference_timeline(packet, output_ids, frames=None):
    clock = video_timeline_from_packet(packet)
    if clock is None:
        return packet
    if frames is not None and clock["segment_end_frame"] - clock["segment_start_frame"] != frames:
        if clock.get("pending"):
            raise MMH3ResourceError("Video reference window differs from sampled video length")
        return packet.set_extension_value("minimax_h3", "video_reference_timeline", None)
    if _sources(packet) != clock["sources"]:
        raise MMH3ResourceError("Video reference changed before committing the result")
    audio = packet.manifest.get("extensions", {}).get("minimax_h3", {}).get("audio_timeline")
    if audio and any(clock[k] != audio[k] for k in ("segment_start_frame", "segment_end_frame", "context_frames")):
        raise MMH3ResourceError("Video reference and preserved audio timeline windows differ")
    rid = output_ids.get("latent")
    if rid:
        resource = packet.get_by_id(rid)
        clock["latent_binding"] = {"resource_id": rid, "revision": resource["content"]["revision"]}
        clock["pending"] = False
    elif clock.get("pending"):
        raise MMH3ResourceError("Follow timeline requires saving the sampled latent in Pack H3 Result")
    return packet.set_extension_value("minimax_h3", "video_reference_timeline", clock)


def video_timeline_conditioning_state(packet):
    """Only window/content affect conditioning; sequence IDs and bindings do not."""
    clock = video_timeline_from_packet(packet)
    if clock is None:
        return None
    return {k: clock[k] for k in ("segment_start_frame", "segment_end_frame", "sources")}
