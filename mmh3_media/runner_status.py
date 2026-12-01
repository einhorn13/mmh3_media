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
from functools import lru_cache
from pathlib import Path
from typing import Any

from .automation_execution import JOB_STATES, load_execution_ledger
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


def summarize_checkpoint(path: Path, ledger: dict[str, Any]) -> dict[str, Any]:
    jobs = ledger.get("jobs") if isinstance(ledger.get("jobs"), list) else []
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
    return {"status": ledger.get("status"), "revision": ledger.get("revision"), "operation": ledger.get("operation"),
            "total": len(jobs), "finished": finished, "counts": counts, "running": running, "last_error": last_error,
            "progress": round(finished / len(jobs), 4) if jobs else 0.0}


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
        result.append({**summary, "path": path.relative_to(root).as_posix(), "control": control,
                       "updated_seconds_ago": round(max(0.0, now - info.st_mtime), 1)})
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


__all__ = ["control_path", "list_runner_checkpoints", "request_runner_action", "resolve_checkpoint", "summarize_checkpoint"]
