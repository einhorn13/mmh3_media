"""Read-only post-run summaries of resumable automation ledgers: artifact integrity, timeline coverage and timings."""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from datetime import datetime, timezone
from typing import Any, Mapping
from .errors import MMH3ResourceError
from .util import deep_copy_json
from .automation_execution import (
    JOB_STATES,
    _sha256_file,
    _validate_ledger,
    build_chunk_assembly_map,
)


EXECUTION_SUMMARY_CONTRACT = "mmh3_execution_summary_v1"


def _parse_utc(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip().replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _interval_diagnostics(intervals: list[tuple[int, int, str]], expected_end: int) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    gaps: list[dict[str, Any]] = []
    overlaps: list[dict[str, Any]] = []
    cursor = 0
    previous_id = ""
    for start, end, job_id in sorted(intervals, key=lambda item: (item[0], item[1], item[2])):
        if start > cursor:
            gaps.append({"start": cursor, "end": start})
        elif start < cursor:
            overlaps.append({"start": start, "end": min(cursor, end), "job_id": job_id, "previous_job_id": previous_id})
        if end > cursor:
            cursor = end
            previous_id = job_id
    if cursor < expected_end:
        gaps.append({"start": cursor, "end": expected_end})
    return gaps, overlaps


def build_execution_summary(
    ledger: Mapping[str, Any], *, now: datetime | None = None, verify_artifacts: bool = True
) -> dict[str, Any]:
    _validate_ledger(ledger)
    instant = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    grouped: dict[str, list[dict[str, Any]]] = {state: [] for state in JOB_STATES}
    issues: list[dict[str, Any]] = []
    completed_frame_intervals: list[tuple[int, int, str]] = []
    completed_audio_intervals: list[tuple[int, int, str]] = []
    plan_frame_intervals: list[tuple[int, int, str]] = []
    plan_audio_intervals: list[tuple[int, int, str]] = []

    for entry in ledger["jobs"]:
        state = str(entry["state"])
        artifact = entry.get("artifact") if isinstance(entry.get("artifact"), Mapping) else None
        artifact_report = None
        if artifact is not None:
            path_text = str(artifact.get("packet_path") or "")
            path = Path(path_text) if path_text else None
            exists = bool(path and path.is_file())
            actual_size = path.stat().st_size if exists else None
            actual_sha = _sha256_file(path) if exists and verify_artifacts else None
            expected_size = artifact.get("size")
            expected_sha = str(artifact.get("sha256") or "") or None
            size_matches = None if not exists or expected_size is None else actual_size == int(expected_size)
            sha_matches = None if not exists or not expected_sha or actual_sha is None else actual_sha == expected_sha
            valid = exists and size_matches is not False and sha_matches is not False
            artifact_report = {
                "packet_path": path_text,
                "packet_id": str(artifact.get("packet_id") or ""),
                "expected_size": expected_size,
                "expected_sha256": expected_sha,
                "exists": exists,
                "verified_size": actual_size,
                "verified_sha256": actual_sha,
                "size_matches": size_matches,
                "sha256_matches": sha_matches,
                "valid": bool(valid),
            }
            if not valid:
                code = "artifact_missing" if not exists else "artifact_corrupt"
                issues.append({"code": code, "severity": "error", "job_id": entry["job_id"], "message": f"Artifact verification failed for {entry['job_id']}"})
        elif state == "completed":
            issues.append({"code": "artifact_missing_metadata", "severity": "error", "job_id": entry["job_id"], "message": "Completed job has no artifact metadata"})

        lease = None
        if state == "running":
            acquired = _parse_utc(entry.get("lease_acquired_at"))
            expires = _parse_utc(entry.get("lease_expires_at"))
            stale = bool(expires and instant >= expires)
            age_unknown = acquired is None or expires is None
            lease = {
                "lease_id": str(entry.get("lease_id") or ""),
                "acquired_at": entry.get("lease_acquired_at"),
                "expires_at": entry.get("lease_expires_at"),
                "stale": stale,
                "age_unknown": age_unknown,
            }
            if stale:
                issues.append({"code": "stale_lease", "severity": "error", "job_id": entry["job_id"], "message": "Running job lease has expired"})
            elif age_unknown:
                issues.append({"code": "lease_age_unknown", "severity": "warning", "job_id": entry["job_id"], "message": "Legacy running lease has no expiry metadata"})

        candidate_reports = []
        for candidate in entry.get("candidates", []):
            path_text = str(candidate.get("packet_path") or "")
            path = Path(path_text) if path_text else None
            exists = bool(path and path.is_file())
            candidate_reports.append({
                "candidate_id": str(candidate.get("candidate_id") or ""),
                "attempt": int(candidate.get("attempt") or 0),
                "label": str(candidate.get("label") or ""),
                "notes": str(candidate.get("notes") or ""),
                "packet_path": path_text,
                "packet_id": str(candidate.get("packet_id") or ""),
                "exists": exists,
                "selected": str(candidate.get("candidate_id") or "") == str(entry.get("selected_candidate_id") or ""),
            })
        job_report = {
            "job_id": entry["job_id"],
            "attempts": int(entry["attempts"]),
            "last_error": entry.get("last_error", entry.get("error")),
            "artifact": artifact_report,
            "lease": lease,
            "candidates": candidate_reports,
            "selected_candidate_id": entry.get("selected_candidate_id"),
        }
        grouped[state].append(job_report)

        job = entry["job"]
        if ledger.get("plan_contract") == "mmh3_long_video_chunk_plan_v1":
            frame_interval = (int(job["write_start_frame"]), int(job["write_end_frame"]), entry["job_id"])
            audio_interval = (int(job["audio_write_start"]), int(job["audio_write_end"]), entry["job_id"])
            plan_frame_intervals.append(frame_interval)
            plan_audio_intervals.append(audio_interval)
            if state == "completed" and artifact_report and artifact_report["valid"]:
                completed_frame_intervals.append(frame_interval)
                completed_audio_intervals.append(audio_interval)

    total = len(ledger["jobs"])
    completed = len(grouped["completed"])
    aggregates: dict[str, Any] = {
        "jobs_total": total,
        "jobs_completed": completed,
        "success_rate": (completed / total) if total else 0.0,
        "frames_processed": None,
        "pcm_samples_processed": None,
        "skipped_frame_ranges": [],
        "skipped_pcm_ranges": [],
    }
    assembly_reasons: list[str] = []
    if ledger.get("plan_contract") == "mmh3_long_video_chunk_plan_v1":
        excluded = ledger["plan"].get("excluded_tail")
        plan_settings = ledger["plan"].get("settings") or {}
        interactive_open = plan_settings.get("planner") == "h3_audio_interactive" and not bool(plan_settings.get("finalized"))
        if interactive_open:
            expected_frame_end = int(plan_settings.get("sequence_cursor_frame") or 0)
        else:
            expected_frame_end = int(excluded["start_frame"]) if isinstance(excluded, Mapping) else int(ledger["plan"]["total_frames"])
        fps_value = ledger["plan"].get("fps", {})
        try:
            fps_num = int(fps_value["numerator"])
            fps_den = int(fps_value["denominator"])
            sample_rate = int(ledger["plan"]["audio_sample_rate"])
            master_samples = int(plan_settings.get("master_audio_samples") or 0)
            if plan_settings.get("planner") == "h3_audio_interactive":
                expected_audio_end = int(plan_settings.get("sequence_cursor_audio_sample") or 0)
            else:
                expected_audio_end = master_samples or int((expected_frame_end * sample_rate * fps_den / fps_num) + 0.5)
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            expected_audio_end = max((end for _, end, _ in plan_audio_intervals), default=0)
        plan_frame_gaps, plan_frame_overlaps = _interval_diagnostics(plan_frame_intervals, expected_frame_end)
        plan_audio_gaps, plan_audio_overlaps = _interval_diagnostics(plan_audio_intervals, expected_audio_end)
        completed_frame_gaps, _ = _interval_diagnostics(completed_frame_intervals, expected_frame_end)
        completed_audio_gaps, _ = _interval_diagnostics(completed_audio_intervals, expected_audio_end)
        aggregates.update({
            "frames_processed": sum(end - start for start, end, _ in completed_frame_intervals),
            "pcm_samples_processed": sum(end - start for start, end, _ in completed_audio_intervals),
            "skipped_frame_ranges": completed_frame_gaps,
            "skipped_pcm_ranges": completed_audio_gaps,
            "excluded_tail": deep_copy_json(excluded),
        })
        for code, values, dimension in (("plan_gap", plan_frame_gaps, "frames"), ("plan_overlap", plan_frame_overlaps, "frames"), ("plan_gap", plan_audio_gaps, "pcm"), ("plan_overlap", plan_audio_overlaps, "pcm")):
            for value in values:
                issues.append({"code": code, "severity": "error", "dimension": dimension, "range": value, "message": f"{dimension} ownership {code.replace('plan_', '')}"})
        if plan_frame_gaps or plan_audio_gaps:
            assembly_reasons.append("gaps")
        if plan_frame_overlaps or plan_audio_overlaps:
            assembly_reasons.append("overlaps")
        if interactive_open:
            assembly_reasons.append("interactive_not_finalized")

    counts = {state: len(grouped[state]) for state in ("completed", "review", "failed", "cancelled", "pending", "running")}
    if any(counts[state] for state in ("review", "failed", "cancelled", "pending", "running")):
        assembly_reasons.append("jobs_not_completed")
    if any(issue["code"].startswith("artifact_") for issue in issues):
        assembly_reasons.append("artifact_verification_failed")
    if any(issue["code"] in {"stale_lease", "lease_age_unknown"} for issue in issues):
        assembly_reasons.append("lease_requires_inspection")

    ready = not assembly_reasons and ledger.get("plan_contract") == "mmh3_long_video_chunk_plan_v1"
    if ready:
        try:
            build_chunk_assembly_map(ledger)
        except MMH3ResourceError as exc:
            ready = False
            assembly_reasons.append("assembly_contract_error")
            issues.append({"code": "assembly_impossible", "severity": "error", "message": str(exc)})
    if ledger.get("plan_contract") != "mmh3_long_video_chunk_plan_v1":
        assembly_reasons.append("assembly_not_applicable")

    hard_inspect = any(issue["code"] in {"artifact_missing", "artifact_corrupt", "artifact_missing_metadata", "plan_gap", "plan_overlap", "stale_lease", "lease_age_unknown", "assembly_impossible"} for issue in issues)
    if ready:
        recommendation = "assemble"
    elif counts["review"]:
        recommendation = "review_candidates"
    elif "interactive_not_finalized" in assembly_reasons and not any(counts[state] for state in ("failed", "cancelled", "pending", "running")):
        recommendation = "append_next_or_finalize"
    elif hard_inspect or counts["cancelled"] or counts["running"]:
        recommendation = "inspect"
    elif counts["failed"]:
        recommendation = "retry_failed_only"
    elif counts["pending"]:
        recommendation = "resume_pending"
    else:
        recommendation = "inspect"

    return {
        "contract": EXECUTION_SUMMARY_CONTRACT,
        "generated_at": instant.isoformat().replace("+00:00", "Z"),
        "ledger": {
            "contract": ledger["contract"],
            "revision": int(ledger.get("revision", 0)),
            "status": ledger.get("status"),
            "operation": ledger.get("operation"),
            "plan_contract": ledger.get("plan_contract"),
            "plan_sha256": ledger.get("plan_sha256"),
        },
        "counts": counts,
        "jobs": {state: grouped[state] for state in ("completed", "review", "failed", "cancelled", "pending", "running")},
        "aggregates": aggregates,
        "issues": issues,
        "assembly": {"ready": bool(ready), "reasons": list(dict.fromkeys(assembly_reasons))},
        "recommendation": recommendation,
    }


def save_execution_summary(summary: Mapping[str, Any], path: str | Path) -> Path:
    if summary.get("contract") != EXECUTION_SUMMARY_CONTRACT:
        raise MMH3ResourceError("Unsupported execution summary contract")
    target = Path(path).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(summary, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, target)
    finally:
        Path(temporary_name).unlink(missing_ok=True)
    return target
