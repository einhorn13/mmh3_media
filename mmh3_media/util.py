from __future__ import annotations

import atexit
import copy
import hashlib
import json
import os
import re
import shutil
import tempfile
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, BinaryIO

from .errors import MMH3FormatError

_ID_SAFE = re.compile(r"[^A-Za-z0-9_.-]+")


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def deep_copy_json(value: Any) -> Any:
    return copy.deepcopy(value)


def json_dumps_canonical(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def is_jsonable(value: Any) -> bool:
    try:
        json.dumps(value, ensure_ascii=False)
        return True
    except (TypeError, ValueError):
        return False


def sha256_file(path: str | os.PathLike, chunk_size: int = 8 * 1024 * 1024) -> tuple[str, int]:
    h = hashlib.sha256()
    size = 0
    with open(path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
            size += len(chunk)
    return h.hexdigest(), size


def copy_and_hash(src: BinaryIO, dst: BinaryIO, chunk_size: int = 8 * 1024 * 1024) -> tuple[str, int]:
    h = hashlib.sha256()
    size = 0
    while True:
        chunk = src.read(chunk_size)
        if not chunk:
            break
        dst.write(chunk)
        h.update(chunk)
        size += len(chunk)
    return h.hexdigest(), size


_WINDOWS_RESERVED = frozenset(
    {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
    | {f"{prefix}{digit}" for prefix in ("COM", "LPT") for digit in "0123456789¹²³"}
)


def is_windows_reserved_name(name: str) -> bool:
    """True for CON, NUL, COM1, LPT1.txt and similar names that address devices on Windows."""
    return name.split(".", 1)[0].rstrip(" ").upper() in _WINDOWS_RESERVED


def _unsafe_path_part(part: str) -> bool:
    return (
        part in ("", ".", "..")
        or part != part.rstrip(". ")
        or ":" in part
        or any(ord(ch) < 32 for ch in part)
        or is_windows_reserved_name(part)
    )


def safe_member_path(path: str) -> str:
    """Return a portable ZIP member path or raise for anything that could address a host path.

    Backslashes, absolute and drive paths, ``..``, ``:`` (drive or NTFS stream), control
    characters and Windows device names are rejected; ``./`` segments are dropped.
    """
    if not isinstance(path, str) or not path.strip():
        raise MMH3FormatError("Resource path must be a non-empty string")
    if "\\" in path:
        raise MMH3FormatError(f"Unsafe archive member path (backslash): {path!r}")
    p = PurePosixPath(path)
    if not p.parts or p.is_absolute() or any(_unsafe_path_part(part) for part in p.parts):
        raise MMH3FormatError(f"Unsafe archive member path: {path!r}")
    return p.as_posix()


# Windows briefly denies access while another handle (preview, Load card, project poll)
# has the file open or while a replace is in flight; retry for about one second.
SHARING_RETRIES = 20
SHARING_DELAY = 0.05


def retry_sharing(operation, *, retries: int = SHARING_RETRIES, delay: float = SHARING_DELAY):
    """Run ``operation`` and retry it on PermissionError; the last error is re-raised.

    Only Windows has transient sharing violations; elsewhere EACCES/EPERM is a real
    permission error and is raised at once.
    """
    if os.name != "nt":
        return operation()
    for attempt in range(retries):
        try:
            return operation()
        except PermissionError:
            if attempt == retries - 1:
                raise
            time.sleep(delay)


def safe_filename_component(text: str, fallback: str = "resource") -> str:
    out = _ID_SAFE.sub("_", (text or "").strip()).strip("._")
    return out[:120] or fallback


_CACHE_SESSION_ROOT: Path | None = None
_CACHE_STALE_SECONDS = 7 * 24 * 60 * 60


def _cache_base_root() -> Path:
    env = os.getenv("MMH3_MEDIA_CACHE")
    if env:
        return Path(env)
    try:
        import folder_paths  # type: ignore

        return Path(folder_paths.get_temp_directory()) / "mmh3_media_cache"
    except (ImportError, AttributeError):
        return Path(tempfile.gettempdir()) / "mmh3_media_cache"


def _cleanup_stale_cache_sessions(base: Path) -> None:
    # Never prune a fresh session directory: VideoFromFile may retain a path and read it later.
    # Only abandoned/old process caches are eligible here.
    now = datetime.now(timezone.utc).timestamp()
    try:
        entries = list(base.iterdir())
    except OSError:
        return
    for entry in entries:
        if not entry.is_dir() or not entry.name.startswith("session-"):
            continue
        try:
            age = now - entry.stat().st_mtime
            if age >= _CACHE_STALE_SECONDS:
                shutil.rmtree(entry, ignore_errors=True)
        except OSError:
            continue


def get_cache_root() -> Path:
    global _CACHE_SESSION_ROOT
    if _CACHE_SESSION_ROOT is not None:
        return _CACHE_SESSION_ROOT
    base = _cache_base_root()
    base.mkdir(parents=True, exist_ok=True)
    _cleanup_stale_cache_sessions(base)
    session = base / f"session-{os.getpid()}-{uuid.uuid4().hex[:10]}"
    session.mkdir(parents=True, exist_ok=True)
    _CACHE_SESSION_ROOT = session

    def _cleanup_current_session() -> None:
        shutil.rmtree(session, ignore_errors=True)

    atexit.register(_cleanup_current_session)
    return session


def merge_patch(target: Any, patch: Any) -> Any:
    """RFC 7396 JSON Merge Patch."""
    if not isinstance(patch, dict):
        return deep_copy_json(patch)
    if not isinstance(target, dict):
        target = {}
    else:
        target = deep_copy_json(target)
    for key, value in patch.items():
        if value is None:
            target.pop(key, None)
        elif isinstance(value, dict):
            target[key] = merge_patch(target.get(key), value)
        else:
            target[key] = deep_copy_json(value)
    return target
