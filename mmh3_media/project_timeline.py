"""Resolve accepted revisions to saved artifacts and prepare exact AV ownership."""
from __future__ import annotations

import hashlib
import os
import re
import tempfile
from pathlib import Path

from .archive import load_archive
from .project_index import load_project_archive
from .errors import MMH3Error, MMH3ResourceError
from .latent_cut import recorded_cut
from .project_actions import _managed_directory, _require_digest, project_archive_lock
from .project_facts import cached_fact
from .project_review import build_project_review_state
from .stitch import inspect_stitch_packet, pcm_boundary
from .util import json_dumps_canonical, sha256_file


def _archive_facts(path):
    """Review head and decoded length of one saved archive, or None when it is not a valid packet."""
    try:
        packet = load_archive(path, verify="manifest")
        saved = build_project_review_state(packet)
        fact, _ = inspect_stitch_packet(packet)
    except MMH3Error:
        return None
    head = next((s for s in saved.segments if s.segment_id == saved.head_segment_id), None)
    return {"chain_id": saved.chain_id, "head_state_matches": bool(saved.head_state_matches),
            "head": (head.segment_id, head.active_revision, head.packet_state_fingerprint) if head else None,
            "frame_count": fact.get("frame_count"), "fps": fact.get("fps")}


def _facts(path):
    return cached_fact("project_archive", path, _archive_facts)


def accepted_sources(manager, project_id, *, packet=None):
    current = manager.current(project_id)
    packet = packet or load_project_archive(current, verify="manifest")
    namespace = packet.manifest["extensions"]["mmh3_media"]
    token = hashlib.sha256(os.path.normcase(str(current)).encode()).hexdigest()[:24]
    history = current.parent / ".mmh3_review" / token
    paths = [current]
    for receipt in namespace.get("project_publications", []):
        name = receipt.get("previous_snapshot", "")
        if not re.fullmatch(r"[0-9a-f]{64}\.mmh3", name):
            raise MMH3ResourceError("Invalid project snapshot reference")
        paths.append(history / name)
    for digest in namespace.get("project_segment_sources", []):
        if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise MMH3ResourceError("Invalid saved segment reference")
        paths.append(current.parent / "segments" / (digest + ".mmh3"))
    view = build_project_review_state(packet)
    sources = {}
    for path in dict.fromkeys(paths):
        if path.resolve() != path or not path.is_file():
            continue
        try:
            saved = _facts(path)
        except OSError:
            continue
        if saved and saved["head_state_matches"] and saved["chain_id"] == view.chain_id and saved["head"]:
            sources.setdefault(saved["head"], path)
    return packet, view, sources


def _source_cut(row, previous):
    """Continue from cut of ``previous`` recorded by the continuation ``row``: (cut, problem)."""
    cut = recorded_cut(row["record"].get("segment_plan"))
    if cut is None:
        return None, ""
    if previous["count"] != cut["source_frames"]:
        return cut, "continues from a cut of a take with a different length than the saved previous segment"
    if cut["frames"] <= previous["context"]:
        return cut, "the source cut falls inside the previous segment's own context"
    if row["context"] > cut["frames"]:
        return cut, "continuation context reaches past the source cut"
    return cut, ""


def _ownership(rows):
    """Set each accepted row's ``end`` (exclusive source frame) and the cut problems.

    A continuation of a source cut at an earlier point (Continue from) ends the previous
    segment at the cut, as Video Stitch context ownership does: the frames and PCM after
    it are the source's other future and never reach the timeline, export or editor package.
    """
    problems = {}
    for index, row in enumerate(rows):
        row["end"], row["cut_frames"] = row["count"], 0
        if not index or not row["context_applied"] or type(rows[index - 1]["count"]) is not int:
            continue
        previous = rows[index - 1]
        cut, problem = _source_cut(row, previous)
        if problem:
            problems[index] = problem
        elif cut:
            previous["end"], previous["cut_frames"] = cut["frames"], cut["dropped_frames"]
    return problems


def project_timeline(manager, project_id, *, packet=None):
    packet, view, sources = accepted_sources(manager, project_id, packet=packet)
    items, slots, rows = [], [], []
    for segment in sorted(view.segments, key=lambda s: s.index):
        record = segment.to_dict()["record"]
        path = sources.get((segment.segment_id, segment.active_revision, segment.packet_state_fingerprint))
        timing = (record.get("segment_plan") or {}).get("timing") or {}
        applied = bool(items) and record.get("handover") == "continuation"
        context = timing.get("context_frames", 0) if applied else 0
        fact = (_facts(path) or {}) if path else {}
        count, fps = fact.get("frame_count"), fact.get("fps")
        known = (fps == 24 and type(count) is int and count > 0 and type(context) is int and 0 <= context < count
                 and (not applied or "context_frames" in timing))
        item = {"segment_id": segment.segment_id, "revision": segment.active_revision,
            "index": segment.index, "scene_id": segment.scene_id,
            "parent_segment_id": segment.parent_segment_id,
            "file": manager.selector(path) if path else None, "available": path is not None,
            "status": segment.status, "handover": record.get("handover"),
            "context_frames": context if known else None, "owned_frames": None,
            "duration_seconds": None, "start_seconds": None}
        slots.append(item)
        if segment.status == "accepted":
            items.append(item)
            rows.append({"item": item, "record": record, "known": known, "context_applied": applied,
                         "count": count if known else None, "context": context if known else 0})
        elif known:
            item.update(owned_frames=count - context, duration_seconds=(count - context) / 24)
    problems = _ownership(rows)
    cursor, complete = 0, True
    for index, row in enumerate(rows):
        item = row["item"]
        if index in problems:
            row["known"] = False
            item["timing_problem"] = problems[index]
        if not row["known"]:
            complete = False
            item["context_frames"] = None
            continue
        owned = row["end"] - row["context"]
        item.update(owned_frames=owned, duration_seconds=owned / 24, start_seconds=cursor / 24 if complete else None)
        if row["cut_frames"]:
            item["cut_frames"] = row["cut_frames"]
        cursor += owned
    return {"state_digest": view.state_digest, "segments": items, "slots": slots,
            "duration_seconds": cursor / 24 if complete else None, "timing_complete": complete}


def segment_media_path(manager, project_id, segment_id):
    _, view, sources = accepted_sources(manager, project_id)
    segment = next((s for s in view.segments if s.segment_id == segment_id and s.status == "accepted"), None)
    path = sources.get((segment.segment_id, segment.active_revision, segment.packet_state_fingerprint)) if segment else None
    if path is None:
        raise MMH3ResourceError("Attach this accepted segment archive to preview it")
    return path


def assembly_preview(manager, project_id, expected):
    packet, view, sources = accepted_sources(manager, project_id)
    _require_digest(view.state_digest, expected)
    rows, errors, dimensions = [], [], None
    previous_id = ""
    for segment in sorted(view.segments, key=lambda s: s.index):
        if segment.status != "accepted":
            continue
        record = segment.to_dict()["record"]
        path = sources.get((segment.segment_id, segment.active_revision, segment.packet_state_fingerprint))
        if path is None:
            errors.append(f"Segment {segment.index + 1}: attach its saved accepted archive before assembly")
            previous_id = segment.segment_id
            continue
        source = load_archive(path, verify="manifest")
        fact, reasons = inspect_stitch_packet(source, index=segment.index, expected_dimensions=dimensions)
        errors.extend(reasons)
        if dimensions is None and fact.get("dimensions"):
            dimensions = tuple(fact["dimensions"])
        context = 0
        applied = bool(rows) and record.get("handover") == "continuation"
        if applied:
            timing = (record.get("segment_plan") or {}).get("timing") or {}
            context = timing.get("context_frames")
            if type(context) is not int or context < 1:
                errors.append(f"Segment {segment.index + 1}: continuation context is not recorded; refusing to guess trim")
                context = 0
            if segment.parent_segment_id != previous_id:
                errors.append(f"Segment {segment.index + 1}: continuation parent is not the preceding accepted segment")
        count = fact.get("frame_count") or 0
        if count <= context:
            errors.append(f"Segment {segment.index + 1}: no new video frames after context")
        rows.append({"segment": segment, "record": record, "path": path, "source": source, "fact": fact,
                     "count": count, "context": context, "context_applied": applied})
        previous_id = segment.segment_id
    for index, problem in _ownership(rows).items():
        errors.append(f"Segment {rows[index]['segment'].index + 1}: {problem}; refusing to guess trim")
    items, frames = [], 0
    for row in rows:
        segment, path, context = row["segment"], row["path"], row["context"]
        owned = max(0, row["end"] - context)
        audio_start = pcm_boundary(context)
        audio_end = audio_start + pcm_boundary(frames + owned) - pcm_boundary(frames)
        if audio_end > (row["fact"].get("audio_samples") or 0):
            errors.append(f"Segment {segment.index + 1}: decoded audio is too short for exact assembly; resave with complete audio")
        digest, size = sha256_file(path)
        if re.fullmatch(r"[0-9a-f]{64}", path.stem) and digest != path.stem:
            errors.append(f"Segment {segment.index + 1}: saved artifact hash differs from its registered identity")
        item = {"segment_id": segment.segment_id, "revision": segment.active_revision,
            "index": segment.index, "file": manager.selector(path), "sha256": digest, "size": size,
            "packet_id": row["source"].manifest["id"], "video_trim_start_frame": context,
            "video_trim_end_frame": row["end"], "audio_trim_start": audio_start, "audio_trim_end": audio_end,
            "output_start_frame": frames, "owned_frames": owned}
        if row["cut_frames"]:  # only a cut adds keys: an uncut plan (and its digest) stays as it was
            item.update(source_frames=row["count"], cut_frames=row["cut_frames"])
        items.append(item)
        frames += owned
    if not items:
        errors.append("No accepted saved segments to assemble")
    result = {"state_digest": expected, "ready": not errors, "errors": errors,
        "segments": items, "output_frames": frames, "output_audio_samples": pcm_boundary(frames),
        "duration_seconds": frames / 24, "policy": "Accepted revisions only. Repeated continuation context is removed from video and audio. "
                  + ("A segment continued from an earlier point of its parent ends that parent at the cut. "
                     if any(row["cut_frames"] for row in rows) else "") + "Scene changes use cuts."}
    result["assembly_digest"] = hashlib.sha256(json_dumps_canonical(result).encode()).hexdigest()
    return result


def _project_subtitles(staged, segments):
    """``final.srt``/``final.vtt`` from each segment's window prompt, moved to its owned output range."""
    from .subtitles import place_cues, prompt_cues, write_subtitles
    cues, warnings = [], []
    for item in segments:
        packet = load_archive(Path(item["packet_path"]), verify="manifest")
        window, report = prompt_cues(packet.manifest.get("generation", {}).get("prompt"),
                                     frames=item["video_trim_end_frame"])
        cues += place_cues(window, offset_frames=item["output_start_frame"],
                           window_start_frame=item["video_trim_start_frame"],
                           window_end_frame=item["video_trim_end_frame"])
        warnings += [f"Segment {item['index'] + 1}: {text}" for text in report["warnings"]]
    files = [path.name for path in write_subtitles(staged / "final.mp4", sorted(cues, key=lambda c: (c["start"], c["end"])))]
    return {"source": "prompt", "files": files, "cues": len(cues), "warnings": warnings}


def _write_extras(staged, preview, assembly_map, result, *, editor_package, subtitles):
    """Opt-in hand-off files written into ``staged``; their paths are relative to the export folder."""
    from .editor_export import write_editor_package
    extras = {}
    if editor_package:
        extras["editor"] = write_editor_package(
            staged / "editor", assembly_map["segments"], output_frames=preview["output_frames"],
            output_audio_samples=preview["output_audio_samples"], master_audio=getattr(result, "audio", None),
            audio_mix=(getattr(result, "report", None) or {}).get("audio_mix"),
            title=f"MMH3 {preview['state_digest'][:12]}")
    if subtitles:
        extras["subtitles"] = _project_subtitles(staged, assembly_map["segments"])
    return extras


def _extras_reply(manager, destination, extras):
    reply = {}
    if (destination / "editor" / "timeline.otio").is_file() and "editor" in extras:
        reply["editor_package"] = str((destination / "editor").relative_to(manager.roots["output"]))
    if "subtitles" in extras:
        reply["subtitles"] = [str((destination / name).relative_to(manager.roots["output"]))
                              for name in extras["subtitles"].get("files", [])]
    return reply


def export_project(manager, project_id, expected, expected_assembly, *, editor_package=False, subtitles=False):
    """Publish ``final.mp4``; ``editor_package`` adds ``editor/`` (clips, WAV, OTIO, EDL) and
    ``subtitles`` adds prompt-timed ``final.srt``/``final.vtt``. Both are off by default."""
    from .automation_assembly import assemble_chunk_packets
    import json
    with project_archive_lock(manager.current(project_id)):
        preview = assembly_preview(manager, project_id, expected)
        _require_digest(preview["assembly_digest"], expected_assembly, "Assembly inputs")
        if not preview["ready"]:
            raise MMH3ResourceError("; ".join(preview["errors"]))
        base = _managed_directory(manager.directory(project_id), "exports")
        destination = base / expected_assembly
        assembly_map = {"contract": "mmh3_chunk_assembly_map_v1", "output_frames": preview["output_frames"],
            "output_audio_samples": preview["output_audio_samples"],
            "segments": [{**item, "packet_path": str(manager.resolve(item["file"]))} for item in preview["segments"]]}
        if destination.exists():
            path = export_path(manager, project_id, expected_assembly)
            receipt_path = destination / "export.json"
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
            wanted = {"editor_package": editor_package and "editor" not in receipt,
                      "subtitles": subtitles and "subtitles" not in receipt}
            if any(wanted.values()):
                # An earlier export lacked the requested hand-off: add only the missing parts.
                result = assemble_chunk_packets(assembly_map) if wanted["editor_package"] else None
                with tempfile.TemporaryDirectory(prefix=".export_", dir=base) as temporary:
                    staged = Path(temporary)
                    added = _write_extras(staged, preview, assembly_map, result, **wanted)
                    stale = staged / ".stale"
                    stale.mkdir()
                    for entry in [e for e in staged.iterdir() if e != stale]:
                        target = destination / entry.name
                        if target.exists():  # left by an interrupted add; the receipt never named it
                            os.rename(target, stale / entry.name)
                        os.rename(entry, target)
                    receipt.update(added)
                    staged_receipt = staged / "export.json"
                    staged_receipt.write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
                    os.replace(staged_receipt, receipt_path)
            reply = {"export_id": expected_assembly, "filename": str(path.relative_to(manager.roots["output"])),
                     "duration_seconds": preview["duration_seconds"]}
            shown = {k: receipt[k] for k in ("editor", "subtitles") if k in receipt and
                     (editor_package if k == "editor" else subtitles)}
            return {**reply, **_extras_reply(manager, destination, shown)}
        result = assemble_chunk_packets(assembly_map)
        with tempfile.TemporaryDirectory(prefix=".export_", dir=base) as temporary:
            staged = Path(temporary)
            result.video.save_to(str(staged / "final.mp4"), format="mp4", codec="h264")
            digest, size = sha256_file(staged / "final.mp4")
            if size == 0:
                raise MMH3ResourceError("Video encoder produced an empty file")
            extras = _write_extras(staged, preview, assembly_map, result,
                                   editor_package=editor_package, subtitles=subtitles)
            _require_digest(assembly_preview(manager, project_id, expected)["assembly_digest"], expected_assembly, "Assembly inputs")
            (staged / "export.json").write_text(json.dumps({"preview": preview, "video_sha256": digest, "audio_mix": result.report["audio_mix"], **extras}, ensure_ascii=False, indent=2), encoding="utf-8")
            os.rename(staged, destination)
        return {"export_id": expected_assembly, "filename": str((destination / "final.mp4").relative_to(manager.roots["output"])),
                "duration_seconds": preview["duration_seconds"], **_extras_reply(manager, destination, extras)}


def export_path(manager, project_id, export_id):
    import json
    if not isinstance(export_id, str) or not re.fullmatch(r"[0-9a-f]{64}", export_id):
        raise MMH3ResourceError("Invalid export ID")
    directory = manager.directory(project_id) / "exports" / export_id
    path, receipt = directory / "final.mp4", directory / "export.json"
    if any(p.resolve() != p or not p.is_file() for p in (path, receipt)):
        raise MMH3ResourceError("Export is missing or unsafe")
    metadata = json.loads(receipt.read_text(encoding="utf-8"))
    _require_digest(sha256_file(path)[0], metadata.get("video_sha256"), "Export video")
    return path
