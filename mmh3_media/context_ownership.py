"""Frame ownership for decoded assembly: drop context a segment copied from its neighbour."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from .errors import MMH3ResourceError
from .latent_cut import recorded_cut
from .stitch import pcm_boundary


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _positive(value: Any) -> int:
    return value if type(value) is int and value > 0 else 0


def _resource_key(descriptor: Any) -> tuple[Any, Any] | None:
    descriptor = _mapping(descriptor)
    return (descriptor.get("id"), _mapping(descriptor.get("content")).get("revision")) if descriptor.get("id") else None


# Processes that re-render a latent frame for frame: its timeline (repeated context, cuts,
# assembly clock) still belongs to the record that produced the source latent. (Decoded upscale
# and re-decode keep ``last_process`` itself, so they need no carried record.)
TIMELINE_KEEPING_OPERATIONS = frozenset({
    "latent_upscale_refine", "latent_upscale_native_tile_refine", "steppe_spatial", "desmear_v3",
})
ASSEMBLY_OPERATIONS = frozenset({"video_stitch", "latent_stitch", "latent_stitch_decode"})
_CLAIM_KEYS = ("source_packet_id", "source_latent_resource_id", "source_latent_revision",
               "video_handover_frames", "target_frames", "latent_cut")


def _last_process(packet) -> Mapping[str, Any]:
    return _mapping(_mapping(_mapping(packet.manifest.get("extensions")).get("mmh3_media")).get("last_process"))


def _outputs_current(packet, process: Mapping[str, Any]) -> bool:
    """The latent/video the process recorded are still this packet's primary resources."""
    ids, content = _mapping(process.get("output_resource_ids")), _mapping(process.get("output_content"))
    kinds = [kind for kind in ("latent", "video") if ids.get(kind)]
    return bool(kinds) and all(
        _resource_key(packet.get_primary(kind)) == (ids[kind], _mapping(content.get(kind)).get("revision"))
        for kind in kinds)


def timeline_claim(packet) -> dict[str, Any] | None:
    """The record that owns this packet's frame timeline: its continuation or assembly, or the one
    a timeline-keeping process (refine) carried over from its source."""
    process = _last_process(packet)
    operation, info = process.get("operation"), _mapping(process.get("info"))
    if operation == "continuation" or operation in ASSEMBLY_OPERATIONS:
        return {"operation": operation, **{key: info[key] for key in _CLAIM_KEYS if key in info}}
    claim = _mapping(info.get("timeline_claim"))
    return dict(claim) if claim else None


def current_timeline_claim(packet) -> dict[str, Any] | None:
    """``timeline_claim`` while the packet's latent/video are still the ones its last process recorded."""
    return timeline_claim(packet) if _outputs_current(packet, _last_process(packet)) else None


def carried_timeline_claim(source_packet, operation: str) -> dict[str, Any] | None:
    """The claim a timeline-keeping ``operation`` packed onto ``source_packet`` inherits, or None.

    Only a record whose outputs are still the source's primary resources is carried: a refine
    re-renders those frames, so it repeats their context and cut, never another clip's. A source
    without a continuation or assembly carries ``operation: ""``. ``refined_latents`` lists the
    latent revisions the timeline was carried through: a neighbour that recorded one of them as
    its source is still proven by the refined packet.
    """
    process = _last_process(source_packet)
    if operation not in TIMELINE_KEEPING_OPERATIONS or not _outputs_current(source_packet, process):
        return None
    claim = timeline_claim(source_packet) or {"operation": ""}
    latent = _resource_key(source_packet.get_primary("latent"))
    lineage = [list(key) for key in claim.get("refined_latents") or () if isinstance(key, list)]
    return {**claim, "refined_latents": lineage + ([list(latent)] if latent else [])}


def _latent_keys(packet) -> set[tuple[Any, Any]]:
    """The packet's primary latent and the revisions a refine carried its timeline through."""
    keys = {tuple(key) for key in _mapping(current_timeline_claim(packet)).get("refined_latents") or ()
            if isinstance(key, list) and len(key) == 2}
    return keys | {_resource_key(packet.get_primary("latent"))}


def _decoded_context(packet) -> Mapping[str, Any]:
    # The packet normalizes tags, so match through its own tag filter.
    refs = packet.filter_resource_refs(role="auxiliary", kind="json", tags=["continuation_context"])
    return _mapping(refs[-1].materialize()) if refs else {}


def context_claims(packet, frames: int) -> tuple[str, int, int, Any, Any, str]:
    """Return (kind, left, right, left_source_test, right_source_test, problem) recorded by the packet."""
    process = _last_process(packet)
    info = _mapping(process.get("info"))
    extensions = _mapping(packet.manifest.get("extensions"))
    bridge = _mapping(info.get("av_bridge") or _mapping(extensions.get("minimax_h3")).get("av_bridge"))
    if bridge.get("contract") == "mmh3_two_clip_av_bridge_v1":
        keep = _mapping(bridge.get("assembly")).get("bridge_keep_frames")
        sources = bridge.get("provenance")
        if not (isinstance(keep, list) and len(keep) == 2 and isinstance(sources, list) and len(sources) == 2):
            return "bridge", 0, 0, None, None, "bridge report has no keep range or source provenance"
        # bridge: A tail + new + B head; loop: A tail + new + A head; prepend: new + B head.
        mode = bridge.get("mode", "bridge")
        if mode not in ("bridge", "loop", "prepend"):
            return "bridge", 0, 0, None, None, f"unknown bridge mode {mode!r}"
        if (bridge.get("frames") != frames or type(keep[0]) is not int or (keep[0] == 0) != (mode == "prepend")
                or not 0 <= keep[0] < _positive(keep[1]) < frames):
            return mode, 0, 0, None, None, "decoded video no longer matches the recorded bridge timeline"

        def source(record):
            record = _mapping(record)
            return lambda other: (other.manifest["id"] == record.get("packet_id")
                                  or _mapping(other.get_primary("video")).get("id") == record.get("video_resource_id"))
        return mode, keep[0], frames - keep[1], source(sources[0]) if keep[0] else None, source(sources[1]), ""
    claim = _mapping(timeline_claim(packet))
    if claim.get("operation") == "continuation":
        # Older continuation records may have no video binding. When present, it
        # must still identify the clip whose prefix the continuation repeated.
        video_id = _mapping(process.get("output_resource_ids")).get("video")
        revision = _mapping(_mapping(process.get("output_content")).get("video")).get("revision")
        if video_id and revision and _resource_key(packet.get_primary("video")) != (video_id, revision):
            return "continuation", 0, 0, None, None, "decoded video no longer matches the continuation output"
        cut = recorded_cut(claim)
        # A source cut for this continuation is also proven by the latent it was cut from.
        latents = {key for key in ((claim.get("source_latent_resource_id"), claim.get("source_latent_revision")),
                                   (cut["source_latent_resource_id"], cut["source_latent_revision"]) if cut else None)
                   if key and all(key)}
        target = claim.get("target_frames")
        if target is not None and target != frames:
            return "continuation", 0, 0, None, None, "decoded video no longer matches the continuation target"
        return ("continuation", _positive(claim.get("video_handover_frames")), 0,
                lambda other: (other.manifest["id"] == claim.get("source_packet_id")
                               or bool(_latent_keys(other) & latents)), None, "")
    context = _decoded_context(packet)
    if context.get("contract") == "minimax_h3_decoded_continuation_v1":
        video_id = _mapping(context.get("source_resource_ids")).get("video")
        target = _mapping(context.get("target")).get("target_frames")
        if target is not None and target != frames:
            return "decoded_continuation", 0, 0, None, None, "decoded video no longer matches the continuation target"
        return ("decoded_continuation", _positive(context.get("prefix_frames")), 0,
                lambda other: bool(video_id) and _mapping(other.get_primary("video")).get("id") == video_id, None, "")
    return "", 0, 0, None, None, ""


def _source_cut(packet) -> Mapping[str, Any] | None:
    """The cut a continuation made to its source latent before extending it, if any."""
    claim = timeline_claim(packet)
    return recorded_cut(claim) if claim and claim["operation"] == "continuation" else None


def context_stitch_windows(packets: Sequence[Any], frame_counts: Sequence[int],
                           overlap_frames: int = 0) -> list[dict[str, Any]]:
    """Per-segment source windows that count frames copied from an adjacent source once.

    A context is removed only when the adjacent packet is provably the clip it was copied
    from; otherwise the segment keeps its full length and ``note`` says why. A crossfade
    keeps ``overlap_frames`` of each removed context so the transition runs between two
    renderings of the same frames and the assembled timeline is not shortened. A Loop as the
    last segment wraps onto the first one: its copy of the clip head is dropped outright.
    A Prepend keeps its own frames and drops its copy of the next clip's head. A continuation
    of a source cut at an earlier point (Continue from) also ends the previous window at the cut.
    """
    overlap = int(overlap_frames)
    windows = []
    for index, (packet, frames) in enumerate(zip(packets, frame_counts)):
        frames = int(frames)
        kind, left, right, left_source, right_source, note = context_claims(packet, frames)
        wraps = kind == "loop" and index + 1 == len(packets) and index > 0
        following = 0 if wraps else index + 1
        proven_left = bool(left and index and left_source(packets[index - 1]))
        proven_right = bool(right and following < len(packets) and right_source(packets[following]))
        cut = _source_cut(packet) if left and index else None
        kept = cut["frames"] if cut else int(frame_counts[index - 1]) if index else 0
        if (left or right) and not note:
            if left + right >= frames:
                note = "context is longer than the clip"
            elif left and not proven_left:
                note = "previous segment is not the recorded source"
            elif cut and int(frame_counts[index - 1]) != cut["source_frames"]:
                note = "previous segment is not the length the continuation cut from"
            elif cut and (windows[-1]["end_frame"] != cut["source_frames"] or kept <= windows[-1]["start_frame"]):
                note = "the cut falls outside the previous segment's own frames"
            elif left and left > kept:
                note = "previous segment is shorter than the recorded context"
            elif right and not proven_right:
                note = "next segment is not the recorded bridge target"
            elif right and right > int(frame_counts[following]):
                note = "next segment is shorter than the recorded context"
        applied = bool((left or right) and not note)
        shared = min(n for n in (left, right) if n) if applied else 0
        if applied and overlap >= shared:
            raise MMH3ResourceError(
                f"Segment {index} shares {shared} context frames with its source; "
                f"the transition ({overlap} frames) must be shorter")
        if applied and cut:
            # Frames after the cut are the source's other future; the continuation replaces them.
            windows[-1].update(end_frame=kept, cut_frames=cut["dropped_frames"])
        start = left - overlap if applied and left else 0
        end = frames - right + (0 if wraps else overlap) if applied and right else frames
        windows.append({"index": index, "kind": kind or None, "applied": applied, "note": note or None,
                        "context_frames": [left, right], "start_frame": start, "end_frame": end})
    # PCM follows the absolute output clock: each slice has exactly the length its output span needs.
    # Anchoring the slice at its source end keeps nominal-length PCM unresampled; at 32 kHz / 24 FPS the
    # integer slice then sits at most 2/3 sample off the exact clock, and the offset never accumulates.
    position = 0
    for index, window in enumerate(windows):
        count = window["end_frame"] - window["start_frame"]
        output_start = position - (overlap if index else 0)
        position = output_start + count
        full = window["end_frame"] == int(frame_counts[index])
        if not window["start_frame"] and full:
            window["sample_start"], window["sample_end"] = 0, None
            continue
        length = pcm_boundary(position) - pcm_boundary(output_start)
        sample_start = max(0, pcm_boundary(window["end_frame"]) - length)
        window["sample_start"], window["sample_end"] = sample_start, None if full else sample_start + length
    return windows
