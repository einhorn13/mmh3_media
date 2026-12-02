"""Read-only progress of F18 runner checkpoints under the output directory.

The CLI runner (``automation_runner.py``) rewrites its checkpoint ledger after every
job and polls ``<checkpoint>.control.json``. The browser panel lists those
checkpoints and writes the same control file, so pause drains the current segment
and cancel stops only that runner's own prompt, exactly as from a second terminal.
"""
from __future__ import annotations

import os
import stat
import time
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from statistics import median
from typing import Any

from .automation_execution import (
    JOB_STATES, lease_timestamp, load_execution_ledger, reopen_execution_job, save_execution_ledger,
)
from .errors import DATA_ERRORS, MMH3ResourceError
from .runner_control import read_runner_control, write_runner_control
from .runner_index import discard_missing, indexed_paths

_MAX_LEDGER_BYTES = 64 * 1024 * 1024
_SKIP_SUFFIXES = (".summary.json", ".control.json")


def control_path(checkpoint: Path) -> Path:
    return checkpoint.with_name(checkpoint.name + ".control.json")


def _job_label(job: dict[str, Any]) -> str:
    payload = job.get("job") if isinstance(job.get("job"), dict) else {}
    # Batch plans name an input file; long-video plans number their chunks.
    if payload.get("path"):
        return Path(str(payload["path"])).name
    index = payload.get("index")
    return f"#{int(index) + 1}" if isinstance(index, int) else str(job.get("job_id", ""))


def _frames(job: dict[str, Any]) -> int | None:
    payload = job.get("job") if isinstance(job.get("job"), dict) else {}
    value = payload.get("generation_frames")
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def _measured_takes(job: dict[str, Any]):
    takes = [job.get("artifact"), *(job.get("candidates") or [])]
    seen = set()
    for take in takes:
        if not isinstance(take, dict) or id(take) in seen:
            continue
        seen.add(id(take))
        seconds = take.get("elapsed_seconds")
        if isinstance(seconds, (int, float)) and not isinstance(seconds, bool) and seconds > 0:
            yield take.get("candidate_id") or take.get("sha256") or id(take), float(seconds)


def estimate_remaining_seconds(jobs: list[dict[str, Any]], *, now: datetime | None = None) -> float | None:
    """Median measured generation pace times the work still to run; ``None`` before the first measurement."""
    estimate = _estimate(jobs, now=now)
    return None if estimate is None else estimate[0]


def _estimate(jobs: list[dict[str, Any]], *, now: datetime | None = None) -> tuple[float, float] | None:
    """Return (total remaining, part owed by the running job) in seconds."""
    per_frame, per_job, seen = [], [], set()
    for job in jobs:
        frames = _frames(job)
        for key, seconds in _measured_takes(job):
            if (job.get("job_id"), key) in seen:
                continue
            seen.add((job.get("job_id"), key))
            per_job.append(seconds)
            if frames:
                per_frame.append(seconds / frames)
    if not per_job:
        return None
    todo = [job for job in jobs if job.get("state") in {"pending", "failed", "running"}]
    use_frames = bool(per_frame) and all(_frames(job) for job in todo)
    now = now or datetime.now(timezone.utc)
    total = running_part = 0.0
    for job in todo:
        cost = median(per_frame) * _frames(job) if use_frames else median(per_job)
        if job.get("state") == "running":
            try:
                cost -= (now - lease_timestamp(job.get("lease_acquired_at"))).total_seconds()
            except MMH3ResourceError:
                pass
            running_part += max(0.0, cost)
        total += max(0.0, cost)
    return round(total, 1), round(running_part, 1)


def _aged_eta(summary: dict[str, Any], now: float) -> float | None:
    """Advance a cached estimate: only the running job's share shrinks between ledger writes."""
    eta = summary.get("eta_seconds")
    if eta is None:
        return None
    running_part = float(summary.get("eta_running_seconds") or 0.0)
    waited = max(0.0, now - float(summary.get("eta_measured_at") or now))
    return round(eta - running_part + max(0.0, running_part - waited), 1)


def summarize_checkpoint(path: Path, ledger: dict[str, Any]) -> dict[str, Any]:
    jobs = ledger.get("jobs") if isinstance(ledger.get("jobs"), list) else []
    jobs = [job for job in jobs if isinstance(job, dict)]
    counts = {state: 0 for state in sorted(JOB_STATES)}
    running = None
    last_error = None
    for job in jobs:
        if not isinstance(job, dict):
            continue
        state = job.get("state")
        if state in counts:
            counts[state] += 1
        if state == "running" and running is None:
            running = {"job_id": job.get("job_id"), "label": _job_label(job), "attempts": job.get("attempts"),
                       "since": job.get("lease_acquired_at"),
                       "prompt_id": (job.get("submission") or {}).get("prompt_id")}
        if job.get("last_error") or job.get("error"):
            last_error = {"job_id": job.get("job_id"), "label": _job_label(job),
                          "message": str(job.get("error") or job.get("last_error"))[:400]}
    finished = counts["completed"] + counts["cancelled"]
    measured_at = time.time()
    estimate = _estimate(jobs, now=datetime.fromtimestamp(measured_at, timezone.utc))
    # Studio projects own their ledger under `.studio.lock` and keep `final_path`; retakes stay there.
    studio = isinstance(ledger.get("studio"), dict)
    retakeable = [] if studio else [{"job_id": job.get("job_id"), "label": _job_label(job)}
                                    for job in jobs if job.get("state") == "completed"]
    return {"status": ledger.get("status"), "revision": ledger.get("revision"), "operation": ledger.get("operation"),
            "total": len(jobs), "finished": finished, "counts": counts, "running": running, "last_error": last_error,
            "progress": round(finished / len(jobs), 4) if jobs else 0.0, "retakeable": retakeable[:500],
            "eta_seconds": None if estimate is None else estimate[0],
            "eta_running_seconds": None if estimate is None else estimate[1], "eta_measured_at": measured_at}


@lru_cache(maxsize=1024)
def _read_summary(path: Path, mtime_ns: int, size: int) -> dict[str, Any] | None:
    # mtime and size invalidate the cached summary after the runner replaces its ledger.
    if size > _MAX_LEDGER_BYTES:
        return None
    try:
        ledger = load_execution_ledger(path)
        if not isinstance(ledger.get("status"), str):
            return None
        return summarize_checkpoint(path, ledger)
    except (RecursionError, *DATA_ERRORS):
        return None


def _discover_checkpoints(root: Path):
    for directory, subdirs, files in os.walk(root):
        subdirs[:] = [d for d in subdirs if not d.startswith(".")]
        for name in files:
            if not name.endswith(".json") or name.endswith(_SKIP_SUFFIXES):
                continue
            path = Path(directory) / name
            try:
                path = path.resolve()
                if not path.is_relative_to(root):
                    continue
                info = path.stat()
                if stat.S_ISREG(info.st_mode) and _read_summary(path, info.st_mtime_ns, info.st_size) is not None:
                    yield path.relative_to(root).as_posix()
            except (OSError, RuntimeError, ValueError):
                continue


def list_runner_checkpoints(output_root: str | Path, *, limit: int = 30, rescan: bool = False) -> list[dict[str, Any]]:
    root = Path(output_root).resolve()
    if limit <= 0 or not root.is_dir():
        return []
    found = []
    missing = []
    for relative in indexed_paths(root, _discover_checkpoints, rescan=rescan):
        try:
            path = _checkpoint_path(root, relative)
            info = path.stat()
            if stat.S_ISREG(info.st_mode):
                found.append((info.st_mtime_ns, path, info))
        except FileNotFoundError:
            missing.append(relative)
        except (OSError, RuntimeError, ValueError, MMH3ResourceError):
            continue
    if missing:
        discard_missing(root, missing)
    now = time.time()
    result = []
    for _, path, info in sorted(found, key=lambda item: (-item[0], item[1])):
        try:
            summary = _read_summary(path, info.st_mtime_ns, info.st_size)
        except OSError:
            continue
        if summary is None:
            continue
        try:
            control = read_runner_control(_panel_control_path(path.resolve(), root))
        except (OSError, MMH3ResourceError):
            control = "unknown"
        public = {key: value for key, value in summary.items() if key not in {"eta_running_seconds", "eta_measured_at"}}
        result.append({**public, "eta_seconds": _aged_eta(summary, now), "path": path.relative_to(root).as_posix(),
                       "control": control, "updated_seconds_ago": round(max(0.0, now - info.st_mtime), 1)})
        if len(result) >= limit:
            break
    return result


def _checkpoint_path(root: Path, relative: str) -> Path:
    text = str(relative or "").replace("\\", "/").strip()
    if not text or text.startswith("/") or ":" in text or any(part in ("", ".", "..") for part in text.split("/")):
        raise MMH3ResourceError("Checkpoint path must be a relative path inside the output directory")
    path = (root / text).resolve()
    try:
        path.relative_to(root)
    except ValueError as exc:
        raise MMH3ResourceError("Checkpoint path escapes the output directory") from exc
    return path


def resolve_checkpoint(output_root: str | Path, relative: str) -> Path:
    path = _checkpoint_path(Path(output_root).resolve(), relative)
    if not path.is_file():
        raise MMH3ResourceError("Not an MMH3 runner checkpoint")
    stat = path.stat()
    if _read_summary(path, stat.st_mtime_ns, stat.st_size) is None:
        raise MMH3ResourceError("Not an MMH3 runner checkpoint")
    return path


def _panel_control_path(checkpoint: Path, root: Path) -> Path:
    path = control_path(checkpoint)
    if not path.resolve().is_relative_to(root):
        raise MMH3ResourceError("Control path escapes the output directory")
    return path


def request_runner_action(output_root: str | Path, relative: str, action: str) -> dict[str, Any]:
    if action not in {"pause", "cancel", "resume"}:
        raise MMH3ResourceError("Runner action must be pause, cancel or resume")
    path = resolve_checkpoint(output_root, relative)
    target = _panel_control_path(path, Path(output_root).resolve())
    write_runner_control(target, "run" if action == "resume" else action)
    return {"path": Path(relative).as_posix(), "control": read_runner_control(target)}


def reopen_runner_job(output_root: str | Path, relative: str, job_id: str) -> dict[str, Any]:
    """Retake one accepted job of a stopped runner; the next runner start generates only that job.

    The runner's own lock makes the read-transition-write atomic and refuses while a
    runner process owns the checkpoint, so its in-memory ledger never overwrites the retake.
    """
    from .project_actions import ProjectPublicationBusy, _publication_lock

    root = Path(output_root).resolve()
    path = resolve_checkpoint(root, relative)
    try:
        with _publication_lock(path.with_name(path.name + ".runner.lock")):
            ledger = load_execution_ledger(path)
            if isinstance(ledger.get("studio"), dict):
                raise MMH3ResourceError("Studio project scenes cannot be retaken from the runner panel")
            updated = reopen_execution_job(ledger, str(job_id or ""))
            save_execution_ledger(updated, path, output_root=root)
    except ProjectPublicationBusy as exc:
        raise MMH3ResourceError("A runner is still working on this checkpoint; pause it and wait until it exits") from exc
    job = next(item for item in updated["jobs"] if item["job_id"] == job_id)
    return {"path": Path(relative).as_posix(), "job_id": job_id, "state": job["state"], "status": updated["status"]}


__all__ = ["control_path", "estimate_remaining_seconds", "list_runner_checkpoints", "reopen_runner_job",
           "request_runner_action", "resolve_checkpoint", "summarize_checkpoint"]
