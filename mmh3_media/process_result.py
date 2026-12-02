from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from .archive import get_resource_payload
from .core import MMH3Media
from .errors import MMH3ResourceError
from .h3 import validate_h3_av_latent, validate_h3_latent_origin
from .media_metadata import describe_media_payload
from .resource_model import descriptor_from_media_metadata
from .h3_contract import build_h3_latent_contract
from .h3_resource_semantics import find_context_resource, make_context_contract
from .lora_provenance import normalize_generation_loras
from .control_contract import H3_CONTROLNET_ALGORITHMS, get_control_configuration
from .control_provider import normalize_control_apply_process_info
from .util import deep_copy_json, is_jsonable


PROCESS_RESULT_VERSION = 1


@dataclass(frozen=True)
class PackedH3Result:
    packet: MMH3Media
    resource_ids: Mapping[str, str]
    operation: str
    mode: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": PROCESS_RESULT_VERSION,
            "operation": self.operation,
            "mode": self.mode,
            "resource_ids": dict(self.resource_ids),
        }

    def summary(self) -> str:
        resources = ", ".join(f"{role}={resource_id}" for role, resource_id in self.resource_ids.items())
        return f"PACKED · {self.operation} · mode={self.mode or 'unspecified'} · {resources}"


@dataclass(frozen=True)
class PrimaryPacketView:
    latent: Any
    video: Any
    audio: Any
    first_frame: Any
    last_frame: Any
    resource_ids: Mapping[str, str]
    generation: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "resource_ids": dict(self.resource_ids),
            "has": {key: key in self.resource_ids for key in ("latent", "video", "audio", "first_frame", "last_frame")},
            "generation": deep_copy_json(dict(self.generation)),
        }


def _selected_input_resource_ids(process_info: Mapping[str, Any]) -> list[str]:
    selected = process_info.get("selected_resources")
    if not isinstance(selected, list):
        return []
    output: list[str] = []
    for item in selected:
        if not isinstance(item, dict):
            continue
        resource_id = item.get("id", item.get("resource_id"))
        if isinstance(resource_id, str):
            output.append(resource_id)
    return output


def _resolved_generation_provenance(process_info: Mapping[str, Any]) -> dict[str, Any]:
    values = process_info.get("values")
    if not isinstance(values, Mapping):
        return {}
    generation: dict[str, Any] = {}
    prompt = values.get("prompt")
    if isinstance(prompt, Mapping) and isinstance(prompt.get("value"), str):
        generation["prompt"] = prompt["value"]
    seed = values.get("seed")
    if isinstance(seed, Mapping):
        value = seed.get("value")
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            generation["seed"] = value
    return generation


def prepare_assembly_packet(packets):
    """Archive per-source control provenance without applying it to an assembly."""
    if not packets:
        raise MMH3ResourceError("Assembly requires source packets")
    sources = []
    for packet in packets:
        config = get_control_configuration(packet)
        if config is None:
            continue
        namespace = packet.manifest.get("extensions", {}).get("mmh3_media", {})
        proof = (namespace.get("last_process") or {}).get("info", {}).get("control")
        sources.append({"packet_id": packet.manifest["id"], "configuration": config.to_dict(),
                        "process_control": deep_copy_json(proof)})
    # A source's control stream has source-local geometry/time. It is historical
    # provenance, not an instruction to reapply control to the stitched timeline.
    base = packets[-1].set_extension_value("mmh3_media", "control", None)
    if base.manifest.get("extensions", {}).get("minimax_h3", {}).get("video_reference_timeline"):
        base = base.set_extension_value("minimax_h3", "video_reference_timeline", None)
    if base.manifest.get("extensions", {}).get("minimax_h3", {}).get("audio_timeline"):
        # A segment's cursor cannot describe a newly assembled latent/video.
        base = base.set_extension_value("minimax_h3", "audio_timeline", None)
        base = base.set_extension_value("minimax_h3", "audio_preservation", {"enabled": False})
    return base, sources


def pack_h3_result(
    packet: MMH3Media,
    *,
    latent: Any = None,
    video: Any = None,
    audio: Any = None,
    first_frame: Any = None,
    last_frame: Any = None,
    operation: str = "generate",
    mode: str = "",
    status: str = "",
    process_info: Mapping[str, Any] | None = None,
    latent_origin: str = "sampler_output",
    applied_loras: Any = None,
    control_process_info: Mapping[str, Any] | None = None,
) -> PackedH3Result:
    if not isinstance(packet, MMH3Media):
        raise MMH3ResourceError("Expected an MMH3_MEDIA packet")
    operation = str(operation or "").strip()
    if not operation:
        raise MMH3ResourceError("Process operation must be a non-empty string")
    redecoding = operation == "redecode"
    decode_source = packet.get_primary("latent") if redecoding else None
    if redecoding and (decode_source is None or latent is not None):
        raise MMH3ResourceError("Re-decode must reuse the existing primary latent")
    process_info = deep_copy_json(dict(process_info or {}))
    if decode_source is not None:
        process_info["source_latent_binding"] = {
            "resource_id": decode_source["id"], "revision": decode_source["content"]["revision"],
        }
    if not redecoding:
        # A refine re-renders the frames: their context, cut and assembly clock stay.
        from .context_ownership import carried_timeline_claim
        claim = carried_timeline_claim(packet, operation)
        if claim is not None:
            process_info.setdefault("timeline_claim", claim)
    h3_extensions = packet.manifest.get("extensions", {}).get("minimax_h3", {})
    preservation = h3_extensions.get("audio_preservation", {})
    if audio is not None and preservation.get("enabled"):
        resource = packet.get_primary("audio")
        current = packet.ref(resource["id"]).materialize() if resource and resource["id"] == preservation.get("output_resource_id") else None
        same_soundtrack = (isinstance(current, dict) and isinstance(audio, dict)
                           and audio.get("waveform") is current.get("waveform")
                           and audio.get("sample_rate") == current.get("sample_rate"))
        if not same_soundtrack:
            # A later continuation/edit can generate a different track. Do not
            # let its next refinement resurrect an earlier protected song.
            packet = packet.set_extension_value("minimax_h3", "audio_preservation", {"enabled": False})
            packet = packet.set_extension_value("minimax_h3", "audio_timeline", None)
            h3_extensions = packet.manifest.get("extensions", {}).get("minimax_h3", {})
    if h3_extensions.get("audio_timeline") and not h3_extensions.get("audio_preservation", {}).get("enabled"):
        packet = packet.set_extension_value("minimax_h3", "audio_timeline", None)
        h3_extensions = packet.manifest.get("extensions", {}).get("minimax_h3", {})
    clock = h3_extensions.get("audio_timeline") or {}
    if (clock.get("audio_binding") and h3_extensions.get("audio_preservation", {}).get("output_resource_id")
            != clock["audio_binding"].get("resource_id")):
        # A separate edit/refit selected a new delivery resource without moving
        # the timeline's tracks. Only the continuation author may move that clock.
        packet = packet.set_extension_value("minimax_h3", "audio_timeline", None)
        h3_extensions = packet.manifest.get("extensions", {}).get("minimax_h3", {})
    for key in ("av_edit_policy", "av_bridge", "compiled_references", "audio_preservation", "audio_timeline"):
        if key in h3_extensions:
            process_info.setdefault(key, deep_copy_json(h3_extensions[key]))
    if not is_jsonable(process_info):
        raise MMH3ResourceError("process_info must be JSON serializable")
    if "control" in process_info:
        raise MMH3ResourceError(
            "process_info.control is reserved; pass the dedicated control_process_info argument"
        )
    configured_control = get_control_configuration(packet)
    requires_control_proof = bool(
        configured_control is not None
        and configured_control.effective_algorithm in H3_CONTROLNET_ALGORITHMS
    )
    normalized_control_info = None
    bound_control = None
    if control_process_info is not None:
        normalized_control_info, bound_control = normalize_control_apply_process_info(
            packet, control_process_info
        )
        process_info["control"] = normalized_control_info
    elif requires_control_proof and not redecoding:
        raise MMH3ResourceError(
            "A capability-bound ControlNet packet requires control_process_info from MMH3 H3 Control Apply"
        )
    outputs = {"latent": latent, "video": video, "audio": audio, "first_frame": first_frame, "last_frame": last_frame}
    from .video_output import video_decode_metadata
    decode_metadata = video_decode_metadata(video) if video is not None else None
    if decode_metadata is not None:
        process_info['video_decode'] = decode_metadata
    if all(payload is None for payload in outputs.values()):
        raise MMH3ResourceError("Pack H3 Result requires at least one connected result resource")

    out = packet
    resource_ids: dict[str, str] = {}
    if latent is not None:
        origin = validate_h3_latent_origin(latent_origin)
        latent_info = validate_h3_av_latent(latent)
        clock = h3_extensions.get("audio_timeline") or h3_extensions.get("video_reference_timeline") or {}
        if (not h3_extensions.get("audio_timeline") and not clock.get("pending")
                and clock and clock["segment_end_frame"] - clock["segment_start_frame"] != latent_info.frames):
            clock = {}
        extensions = {"minimax_h3": {"latent": build_h3_latent_contract(latent_info, origin=origin,
            absolute_start_frame=clock.get("segment_start_frame", 0))}}
        existing = out.get_primary("latent")
        out, resource_ids["latent"] = out.put_with_id(
            latent, kind="latent", role="auxiliary", mode="replace" if existing else "add",
            resource_id=existing["id"] if existing else "", extensions=extensions, record_history=False,
        )
        out = out.set_primary("latent", resource_ids["latent"])
        generation_patch = {
            "width": latent_info.width, "height": latent_info.height, "fps": latent_info.fps,
            "audio_sample_rate": latent_info.audio_sample_rate, "audio_latent_rate": latent_info.audio_latent_rate,
        }
        if latent_info.frames is not None:
            generation_patch["frames"] = latent_info.frames
        out = out.edit_metadata(merge_patch_json={"generation": generation_patch})

    for key, payload, kind in (("video", video, "video"), ("audio", audio, "audio")):
        if payload is None:
            continue
        existing = out.get_primary(kind)
        facts = describe_media_payload(payload, kind)
        out, resource_ids[key] = out.put_with_id(
            payload, kind=kind, role="auxiliary", mode="replace" if existing else "add",
            resource_id=existing["id"] if existing else "", descriptor=descriptor_from_media_metadata(kind, facts),
            tags=["output"], record_history=False,
            extensions={"minimax_h3": {"video_decode": decode_metadata}} if kind == 'video' and decode_metadata is not None else {},
        )
        out = out.set_primary(kind, resource_ids[key])

    if video is not None or audio is not None:
        from .decoded_upscale import discard_stale_delivery
        out = discard_stale_delivery(out)

    for key, payload, usage, order in (("first_frame", first_frame, "first_frame", 0), ("last_frame", last_frame, "last_frame", 1)):
        if payload is None:
            continue
        existing = find_context_resource(out, usage)
        facts = describe_media_payload(payload, "image")
        extensions = {"minimax_h3": {"context": make_context_contract(usage=usage)}}
        out, resource_ids[key] = out.put_with_id(
            payload, kind="image", role="context", order=order, mode="replace" if existing else "add",
            resource_id=existing["id"] if existing else "", descriptor=descriptor_from_media_metadata("image", facts),
            extensions=extensions, tags=[usage.replace("_", "-")], record_history=False,
        )

    mode = str(mode or "").strip()
    if not redecoding:
        generation_provenance = _resolved_generation_provenance(process_info)
        if mode:
            generation_provenance["task"] = mode
        if process_info.get("contract") == "mmh3_f07_latent_upscale_refine_v1":
            source_mode = process_info.get("refine", {}).get("source_aware_sampling", {}).get("conditioning_mode")
            if source_mode in {"t2va", "i2va", "l2va", "fl2va", "ref2va"}:
                generation_provenance["task"] = source_mode
        if generation_provenance:
            out = out.edit_metadata(merge_patch_json={"generation": generation_provenance})
    if applied_loras is not None and not redecoding:
        normalized_applied_loras = normalize_generation_loras(applied_loras)
        out = out.edit_metadata(merge_patch_json={"generation": {"loras": normalized_applied_loras}})
        process_info["applied_loras"] = deep_copy_json(normalized_applied_loras)
    if bound_control is not None:
        out = out.set_extension_value("mmh3_media", "control", bound_control.to_dict())
    from .audio_timeline import bind_audio_timeline, timeline_from_packet
    out = bind_audio_timeline(out, resource_ids, latent_info.frames if latent is not None else None)
    from .video_reference_timeline import bind_video_reference_timeline, video_timeline_from_packet
    out = bind_video_reference_timeline(out, resource_ids, latent_info.frames if latent is not None else None)
    video_clock = video_timeline_from_packet(out)
    if video_clock is not None:
        process_info["video_reference_timeline"] = video_clock
    clock = timeline_from_packet(out)
    if clock is not None:
        process_info["audio_timeline"] = clock
    process_record = {
        "version": PROCESS_RESULT_VERSION,
        "operation": operation,
        "mode": mode,
        "status": str(status or ""),
        "input_resource_ids": [decode_source["id"]] if decode_source is not None else _selected_input_resource_ids(process_info),
        "output_resource_ids": dict(resource_ids),
        "output_content": {key: deep_copy_json(out.ref(rid).descriptor["content"]) for key, rid in resource_ids.items()},
        "info": process_info,
    }
    if redecoding:
        # The latent producer still owns its sampling and lineage. Refresh only the
        # delivery resource bindings while recording the decode as a separate event.
        out = out.set_extension_value("mmh3_media", "last_decode", process_record)
        producer = packet.manifest.get("extensions", {}).get("mmh3_media", {}).get("last_process")
        if (isinstance(producer, dict) and isinstance(producer.get("info"), dict)
                and isinstance(producer.get("output_resource_ids"), dict)
                and isinstance(producer.get("output_content"), dict)
                and producer["output_resource_ids"].get("latent") == decode_source["id"]
                and isinstance(producer["output_content"].get("latent"), dict)
                and producer["output_content"]["latent"].get("revision") == decode_source["content"]["revision"]):
            producer = deep_copy_json(producer)
            producer["output_resource_ids"].update(resource_ids)
            producer["output_content"].update(process_record["output_content"])
            producer_info = producer["info"]
            if video is not None:
                producer_info.pop("video_decode", None)
                if decode_metadata is not None:
                    producer_info["video_decode"] = decode_metadata
            if audio is not None:
                for key in ("audio_preservation", "audio_timeline"):
                    if key in process_info:
                        producer_info[key] = process_info[key]
                    else:
                        producer_info.pop(key, None)
            out = out.set_extension_value("mmh3_media", "last_process", producer)
    else:
        out = out.set_extension_value("mmh3_media", "last_process", process_record)
    out = out.record_operation(
        "process_result",
        operation=operation,
        mode=mode,
        input_resource_ids=process_record["input_resource_ids"],
        output_resource_ids=resource_ids,
    )
    from .save_previews import cache_materialized_previews

    out = cache_materialized_previews(out, result_ids=resource_ids)
    return PackedH3Result(out, resource_ids, operation, mode)


def unpack_primary(packet: MMH3Media) -> PrimaryPacketView:
    """Materialize explicit primary AV resources and H3 first/last context resources."""
    if not isinstance(packet, MMH3Media):
        raise MMH3ResourceError("Expected an MMH3_MEDIA packet")
    payloads: dict[str, Any] = {"latent": None, "video": None, "audio": None, "first_frame": None, "last_frame": None}
    resource_ids: dict[str, str] = {}
    for kind in ("latent", "video", "audio"):
        descriptor = packet.get_primary(kind)
        if descriptor is not None:
            payloads[kind] = get_resource_payload(packet, descriptor)
            resource_ids[kind] = descriptor["id"]
    for key in ("first_frame", "last_frame"):
        descriptor = find_context_resource(packet, key)
        if descriptor is not None:
            payloads[key] = get_resource_payload(packet, descriptor)
            resource_ids[key] = descriptor["id"]
    return PrimaryPacketView(
        latent=payloads["latent"], video=payloads["video"], audio=payloads["audio"],
        first_frame=payloads["first_frame"], last_frame=payloads["last_frame"],
        resource_ids=resource_ids, generation=deep_copy_json(packet.manifest.get("generation", {})),
    )
