"""ComfyUI input/output file selectors for MMH3 archives and batch media.

Selectors look like ``input::folder/name.mmh3``. Directory listings are cached per
root and revalidated by the mtimes of every directory seen during the last walk, so
older directories can be checked with one ``stat``. For directories scanned within
the filesystem timestamp resolution, entry names also distinguish rapid changes.
``folder_paths`` is imported lazily so this module (and its
tests) work without a running ComfyUI.
"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

from .errors import MMH3ResourceError

AREAS = ("input", "output")
NONE_OPTION = "(none)"
LATEST_OPTION = "(latest)"
PROJECTS_DIRECTORY = "mmh3_projects"
LATEST_SCAN_LIMIT = 20
MMH3_SUFFIXES = frozenset({".mmh3"})
BATCH_MEDIA_SUFFIXES = frozenset({".mmh3", ".mp4", ".mov", ".mkv", ".webm", ".avi"})

# Some volumes only distinguish writes two seconds apart.
_TIMESTAMP_RESOLUTION_NS = 2_000_000_000
_DirectoryStamps = dict[str, tuple[int, frozenset[tuple[str, bool]] | None]]
_listing_cache: dict[tuple[str, frozenset[str]], tuple[_DirectoryStamps, tuple[str, ...]]] = {}
_listing_lock = threading.Lock()


def comfy_roots() -> dict[str, Path]:
    import folder_paths  # type: ignore

    return {
        "input": Path(folder_paths.get_input_directory()),
        "output": Path(folder_paths.get_output_directory()),
    }


def _walk(base: Path, suffixes: frozenset[str]) -> tuple[_DirectoryStamps, tuple[str, ...]]:
    stamps: _DirectoryStamps = {}
    recent = time.time_ns() - _TIMESTAMP_RESOLUTION_NS
    files: list[str] = []

    def on_error(_error: OSError) -> None:
        # An unreadable subdirectory is skipped, like the previous rglob scan.
        return None

    for directory, dirs, names in os.walk(base, onerror=on_error):
        try:
            mtime = os.stat(directory).st_mtime_ns
        except OSError:
            continue
        entries = None
        if mtime >= recent:
            entries = frozenset((n, True) for n in dirs) | frozenset((n, False) for n in names)
        stamps[directory] = (mtime, entries)
        for name in names:
            if os.path.splitext(name)[1].casefold() in suffixes:
                path = Path(directory, name)
                if path.is_file():
                    files.append(path.relative_to(base).as_posix())
    return stamps, tuple(files)


def _unchanged(stamps: _DirectoryStamps) -> bool:
    for directory, (mtime, entries) in stamps.items():
        try:
            if os.stat(directory).st_mtime_ns != mtime:
                return False
            if entries is not None:
                with os.scandir(directory) as scan:
                    if frozenset((entry.name, entry.is_dir()) for entry in scan) != entries:
                        return False
        except OSError:
            return False
    return bool(stamps)


def list_relative_files(root: str | os.PathLike, suffixes: frozenset[str]) -> tuple[str, ...]:
    """Return relative POSIX paths under ``root`` whose suffix is in ``suffixes``."""
    base = Path(root)
    if not base.is_dir():
        return ()
    key = (str(base.resolve()), suffixes)
    with _listing_lock:
        cached = _listing_cache.get(key)
    if cached is not None and _unchanged(cached[0]):
        return cached[1]
    stamps, files = _walk(base, suffixes)
    with _listing_lock:
        _listing_cache[key] = (stamps, files)
    return files


def clear_listing_cache() -> None:
    with _listing_lock:
        _listing_cache.clear()


def _selectors(suffixes: frozenset[str]) -> list[str]:
    values = [
        f"{area}::{relative}"
        for area, root in comfy_roots().items()
        for relative in list_relative_files(root, suffixes)
    ]
    return sorted(set(values), key=str.casefold)


def archive_options() -> list[str]:
    # Keep the portable automation placeholder valid even after archives appear.
    # Canonical API workflows deliberately pair it with ``path_override``; if it
    # disappears from the COMBO choices, ComfyUI rejects the prompt before the
    # node can honor that override.
    # ``(latest)`` comes first, so a new MMH3 Load opens the clip that was just saved.
    return [LATEST_OPTION, NONE_OPTION, *_selectors(MMH3_SUFFIXES)]


def latest_archive() -> Path:
    """The most recently written clip ``.mmh3`` in the ComfyUI output directory.

    A clip has a primary latent or video in its manifest; source packets (Studio
    ``scene_sources``, ``source.mmh3``) do not. Project Manager archives
    (``output/mmh3_projects``) are skipped: they change on every review action, not
    when a clip is made. The listing is cached; only the listed archives are
    stat-ed, and at most ``LATEST_SCAN_LIMIT`` newest manifests are read (memoized
    by mtime), only when ``(latest)`` is resolved.
    """
    from .archive import load_archive_manifest
    from .errors import DATA_ERRORS
    root = comfy_roots()["output"]
    root_resolved = root.resolve()
    stamped = []
    for relative in list_relative_files(root, MMH3_SUFFIXES):
        if relative.split("/", 1)[0] == PROJECTS_DIRECTORY:
            continue
        try:
            stamped.append(((root / relative).stat().st_mtime_ns, relative))
        except OSError:
            continue
    for _, relative in sorted(stamped, reverse=True)[:LATEST_SCAN_LIMIT]:
        resolved = (root / relative).resolve()
        if not resolved.is_relative_to(root_resolved):
            continue  # A link out of the output folder is never (latest).
        try:
            primary = load_archive_manifest(resolved).manifest.get("primary") or {}
        except (*DATA_ERRORS, OSError):
            continue
        if "latent" in primary or "video" in primary:
            return resolved
    if len(stamped) > LATEST_SCAN_LIMIT:
        raise MMH3ResourceError(f"(latest) checked the {LATEST_SCAN_LIMIT} newest .mmh3 archives in the ComfyUI output "
                                "folder: none is a readable clip (with an H3 latent or video). Choose a file in MMH3 Load.")
    raise MMH3ResourceError("(latest) found no clip .mmh3 (with an H3 latent or video) in the ComfyUI output folder. "
                            "Run Quick start first, or choose a file in MMH3 Load.")


def batch_media_options() -> list[str]:
    return _selectors(BATCH_MEDIA_SUFFIXES)


def file_selector(path: str | os.PathLike) -> str | None:
    """Return the ``area::relative`` selector for a path inside input/output, else None."""
    resolved = Path(path).resolve()
    for area, root in comfy_roots().items():
        try:
            return f"{area}::{resolved.relative_to(root.resolve()).as_posix()}"
        except ValueError:
            continue
    return None


def resolve_load_path(file: str, path_override: str = "") -> Path:
    """Resolve a selector (or an explicit node-side override) to an absolute path.

    Selector paths must stay inside their ComfyUI directory. ``path_override`` is a
    node input only; HTTP routes always pass an empty override.
    """
    if path_override and path_override.strip():
        return Path(path_override).expanduser().resolve()
    if file == LATEST_OPTION:
        return latest_archive()
    if not file or file == NONE_OPTION:
        raise MMH3ResourceError("No .mmh3 file selected. In MMH3 Load choose (latest) or a file (press R to "
                                "refresh the list), or set path_override.")
    try:
        area, rel = file.split("::", 1)
    except ValueError as e:
        raise MMH3ResourceError(f"Invalid MMH3 file selector: {file!r}") from e
    root = comfy_roots().get(area)
    if root is None:
        raise MMH3ResourceError(f"Unknown MMH3 file area {area!r}")
    root_resolved = root.resolve()
    candidate = (root / rel).resolve()
    try:
        candidate.relative_to(root_resolved)
    except ValueError as e:
        raise MMH3ResourceError("MMH3 file selector escapes its ComfyUI directory") from e
    return candidate
