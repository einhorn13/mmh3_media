"""Frame ownership for decoded assembly: drop context a segment copied from its neighbour."""
from __future__ import annotations

from typing import Any, Mapping, Sequence

from .errors import MMH3ResourceError
from .stitch import pcm_boundary


def _mapping(value: Any) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _positive(value: Any) -> int:
    return value if type(value) is int and value > 0 else 0


def _resource_key(descriptor: Any) -> tuple[Any, Any] | None:
    descriptor = _mapping(descriptor)
    return (descriptor.get("id"), _mapping(descriptor.get("content")).get("revision")) if descriptor.get("id") else None


def _decoded_context(packet) -> Mapping[str, Any]:
    # The packet normalizes tags, so match through its own tag filter.
    refs = packet.filter_resource_refs(role="auxiliary", kind="json", tags=["continuation_context"])
    return _mapping(refs[-1].materialize()) if refs else {}


def _claims(packet, frames: int) -> tuple[str, int, int, Any, Any, str]:
    """Return (kind, left, right, left_source_test, right_source_test, problem) recorded by the packet."""
    extensions = _mapping(packet.manifest.get("extensions"))
    process = _mapping(_mapping(extensions.get("mmh3_media")).get("last_process"))
    info = _mapping(process.get("info"))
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
    if process.get("operation") == "continuation":
        latent = (info.get("source_latent_resource_id"), info.get("source_latent_revision"))
        target = info.get("target_frames")
        if target is not None and target != frames:
            return "continuation", 0, 0, None, None, "decoded video no longer matches the continuation target"
        return ("continuation", _positive(info.get("video_handover_frames")), 0,
                lambda other: (other.manifest["id"] == info.get("source_packet_id")
                               or (all(latent) and _resource_key(other.get_primary("latent")) == latent)), None, "")
    context = _decoded_context(packet)
    if context.get("contract") == "minimax_h3_decoded_continuation_v1":
        video_id = _mapping(context.get("source_resource_ids")).get("video")
        target = _mapping(context.get("target")).get("target_frames")
        if target is not None and target != frames:
            return "decoded_continuation", 0, 0, None, None, "decoded video no longer matches the continuation target"
        return ("decoded_continuation", _positive(context.get("prefix_frames")), 0,
                lambda other: bool(video_id) and _mapping(other.get_primary("video")).get("id") == video_id, None, "")
    return "", 0, 0, None, None, ""


def context_stitch_windows(packets: Sequence[Any], frame_counts: Sequence[int], overlap_frames: int = 0, *,
                           tail_trim: bool = False) -> list[dict[str, Any]]:
    """Per-segment source windows that count frames copied from an adjacent source once.

    A context is removed only when the adjacent packet is provably the clip it was copied
    from; otherwise the segment keeps its full length and ``note`` says why. A crossfade
    keeps ``overlap_frames`` of each removed context so the transition runs between two
    renderings of the same frames and the assembled timeline is not shortened. A Loop as the
    last segment wraps onto the first one: its copy of the clip head is dropped outright.

    ``tail_trim`` declares that the consumer trims a window starting at frame 0 (a Prepend);
    streaming_stitch still plays such a source from 0 to its end, so the default refuses it.
    """
    overlap = int(overlap_frames)
    windows = []
    for index, (packet, frames) in enumerate(zip(packets, frame_counts)):
        frames = int(frames)
        kind, left, right, left_source, right_source, note = _claims(packet, frames)
        wraps = kind == "loop" and index + 1 == len(packets) and index > 0
        following = 0 if wraps else index + 1
        proven_left = bool(left and index and left_source(packets[index - 1]))
        proven_right = bool(right and following < len(packets) and right_source(packets[following]))
        if (left or right) and not note:
            if left + right >= frames:
                note = "context is longer than the clip"
            elif left and not proven_left:
                note = "previous segment is not the recorded source"
            elif left and left > int(frame_counts[index - 1]):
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
        start = left - overlap if applied and left else 0
        end = frames - right + (0 if wraps else overlap) if applied and right else frames
        if start == 0 and end < frames and not tail_trim:
            raise MMH3ResourceError(
                f"Segment {index} is a Prepend result, and Video Stitch cannot yet drop its copy of the next clip's "
                "head. Use the H3 Edit video output, which already joins the new frames and the clip.")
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
