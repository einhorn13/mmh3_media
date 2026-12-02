"""Small atomic review index; accepted .mmh3 files remain portable snapshots.

Also the two filesystem primitives every project writer shares: the waiting
publication lock and immutable hard-link import.
"""
from __future__ import annotations

import errno
import json
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from .archive import _durable_replace, load_archive
from .errors import MMH3ResourceError
from .project_review import build_project_review_state
from .file_hash import operation_sha256
from .util import deep_copy_json

# Contention errnos: msvcrt reports EACCES/EDEADLOCK, flock EWOULDBLOCK/EAGAIN.
_CONTENDED = {errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK, getattr(errno, "EDEADLOCK", errno.EDEADLK), errno.EDEADLK}
_held = threading.local()


@contextmanager
def file_lock(path, timeout=0.0, *, busy=MMH3ResourceError, message="Another project publication is in progress"):
    """Exclusive OS lock on byte 0 of ``path``, released by process exit.

    Waits up to ``timeout`` seconds for another thread or process, then raises
    ``busy``. Re-entry from the thread already holding it fails at once instead of
    waiting for itself. The lock file's inode stays stable (never replaced).
    """
    key = os.path.normcase(str(Path(path).absolute()))
    held = _held.__dict__.setdefault("paths", set())
    if key in held:
        raise busy(message)
    with Path(path).open("a+b") as handle:
        if handle.seek(0, os.SEEK_END) == 0:
            handle.write(b"\0")
            handle.flush()
        deadline = time.monotonic() + max(0.0, float(timeout))
        delay = 0.02
        while True:
            handle.seek(0)
            try:
                if os.name == "nt":
                    import msvcrt
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except OSError as exc:
                remaining = deadline - time.monotonic()
                if exc.errno not in _CONTENDED or remaining <= 0:
                    raise busy(message) from exc
                time.sleep(min(delay, remaining))
                delay = min(delay * 2, 0.25)
        held.add(key)
        try:
            yield
        finally:
            held.discard(key)
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def link_or_copy(source, destination, digest):
    """Create ``destination`` holding exactly the bytes of ``source`` (sha256 ``digest``).

    A hard link when the volume supports it, else a staged copy renamed into place.
    Returns "link" or "copy". Callers hold the project lock and ensure ``destination``
    does not exist. Sharing an inode is safe only for files nobody rewrites in place:
    every .mmh3 writer in this package stages a temporary file and os.replace()s it
    (archive.save_archive, archive._durable_replace), which leaves the other link
    holding the old bytes; managed copies are only renamed, read or unlinked.
    """
    source, destination = Path(source), Path(destination)
    try:
        os.link(source, destination)
        mode = "link"
    except FileExistsError:
        raise
    except (OSError, NotImplementedError, AttributeError):
        # Other volume (EXDEV / ERROR_NOT_SAME_DEVICE), FAT/exFAT, link limit, policy.
        temporary = destination.with_name(f".{uuid.uuid4().hex}.tmp")
        try:
            with temporary.open("xb") as output, source.open("rb") as input_file:
                shutil.copyfileobj(input_file, output, 8 * 1024 * 1024)
            _durable_replace(temporary, destination)
        finally:
            temporary.unlink(missing_ok=True)
        mode = "copy"
    if operation_sha256(destination)[0] != digest:
        destination.unlink(missing_ok=True)
        raise MMH3ResourceError("Archive changed while importing; save it again")
    return mode


def file_identity(path):
    """(device, inode, links, bytes) without following links; equal ids mean shared bytes."""
    stat = os.lstat(path)
    return stat.st_dev, stat.st_ino, stat.st_nlink, stat.st_size

CONTRACT = "mmh3_project_index_v1"
FIELDS = ("project_candidates", "project_segment_sources")


def index_path(archive):
    path = Path(archive).with_suffix(".index.json")
    if path.resolve() != path:
        raise MMH3ResourceError("Project index must stay inside its managed directory")
    return path


def _anchor(packet):
    for key in FIELDS:
        packet = packet.set_extension_value("mmh3_media", key, None)
    return build_project_review_state(packet).state_digest


def load_project_archive(path, *, verify="manifest"):
    packet = load_archive(path, verify=verify)
    sidecar = index_path(path)
    if not sidecar.exists():
        return packet  # No review overlay since creation or the last atomic publication.
    try:
        value = json.loads(sidecar.read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        raise MMH3ResourceError("Project index cannot be read; preserve it before recovery") from exc
    if (not isinstance(value, dict) or value.get("contract") != CONTRACT
            or not isinstance(value.get("anchor"), str) or not re.fullmatch(r"[0-9a-f]{64}", value["anchor"])):
        raise MMH3ResourceError("Unsupported project review index")
    # Acceptance atomically publishes an archive containing the latest index state.
    # A crash before removing/updating the old index cannot undo that publication.
    if value.get("anchor") != _anchor(packet):
        return packet
    fields = value.get("fields")
    if not isinstance(fields, dict) or set(fields) != set(FIELDS):
        raise MMH3ResourceError("Malformed project index fields")
    records = fields["project_candidates"]
    refs = fields["project_segment_sources"]
    if (not isinstance(records, list) or any(not isinstance(r, dict)
            or not re.fullmatch(r"[0-9a-f]{64}", str(r.get("id", "")))
            or r.get("status") not in {"review", "rejected", "accepted", "trashed"}
            or type(r.get("selected")) is not bool for r in records)
            or len({r["id"] for r in records}) != len(records)
            or not isinstance(refs, list)
            or any(not isinstance(r, str) or not re.fullmatch(r"[0-9a-f]{64}", r) for r in refs)):
        raise MMH3ResourceError("Malformed project review index")
    for key in FIELDS:
        packet = packet.set_extension_value("mmh3_media", key, fields[key])
    return packet


def save_project_index(path, packet):
    """Caller holds the same publication lock as archive acceptance."""
    target = index_path(path)
    namespace = packet.manifest.get("extensions", {}).get("mmh3_media", {})
    value = {"contract": CONTRACT, "anchor": _anchor(packet),
             "fields": {key: deep_copy_json(namespace.get(key) or []) for key in FIELDS}}
    fd, temporary = tempfile.mkstemp(prefix=".review_", suffix=".tmp", dir=target.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        _durable_replace(Path(temporary), target)
    finally:
        Path(temporary).unlink(missing_ok=True)
