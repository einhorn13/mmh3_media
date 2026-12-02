"""Small JSON facts of saved project archives, cached by the identity of the file's bytes.

Project Manager reads the same review snapshots and segment archives on every ``state``
poll and every timeline thumbnail. Their facts (chain head, frame count) depend only on
the file content, so they are kept in a bounded, thread-safe LRU keyed by
``(path, size, mtime_ns, digest of the ZIP central directory)``. The central directory
holds the CRC-32 and size of every member, so a rewrite in place is a miss even when it
keeps size and mtime (``shutil.copy2`` onto a hard-linked project file does). Only plain
JSON facts are cached, never packets or payloads.
"""
from __future__ import annotations

import copy
import hashlib
import os
import struct
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable

LIMIT = 512
_EOCD = b"PK\x05\x06"
_LOCATOR = b"PK\x06\x07"  # ZIP64 end-of-central-directory locator, 20 bytes before the EOCD
_EOCD64 = b"PK\x06\x06"
_TAIL = 65536 + 22 + 20  # largest ZIP comment, the EOCD record and a ZIP64 locator
_lock = threading.Lock()
_cache: OrderedDict[tuple, Any] = OrderedDict()


def _hash_all(handle, digest) -> None:
    handle.seek(0)
    for block in iter(lambda: handle.read(8 << 20), b""):
        digest.update(block)


def _directory(handle, tail: bytes, end: int, size: int) -> tuple[int, int] | None:
    """``(offset, size)`` of the central directory named by the EOCD at ``tail[end]``, or None."""
    directory_size, directory_offset = struct.unpack_from("<II", tail, end + 12)
    if 0xFFFFFFFF in (directory_size, directory_offset):  # ZIP64 (archives over 4 GiB): read the 64-bit record
        locator = end - 20
        if locator < 0 or tail[locator:locator + 4] != _LOCATOR:
            return None
        (record_offset,) = struct.unpack_from("<Q", tail, locator + 8)
        if record_offset + 56 > size:
            return None
        handle.seek(record_offset)
        record = handle.read(56)
        if len(record) != 56 or record[:4] != _EOCD64:
            return None
        directory_size, directory_offset = struct.unpack_from("<QQ", record, 40)
    if directory_offset + directory_size > size:
        return None
    return directory_offset, directory_size


def file_identity(path: str | os.PathLike) -> tuple:
    """``(path, size, mtime_ns, central-directory digest)``; raises OSError when unreadable.

    The digest covers the last 64 KiB of the file and the whole ZIP central directory
    (ZIP64 included), so it costs a few small reads whatever the archive size. Files that
    are not a readable ZIP are hashed whole.
    """
    path = os.fspath(path)
    with open(path, "rb") as handle:
        status = os.fstat(handle.fileno())
        size = status.st_size
        handle.seek(max(0, size - _TAIL))
        tail = handle.read()
        tail_start = size - len(tail)
        digest = hashlib.blake2b(tail, digest_size=16)
        end = tail.rfind(_EOCD)
        directory = _directory(handle, tail, end, size) if 0 <= end and end + 22 <= len(tail) else None
        if directory is None:
            _hash_all(handle, digest)
        elif directory[0] < tail_start:  # a directory larger than the tail: hash the part before it
            handle.seek(directory[0])
            digest.update(handle.read(tail_start - directory[0]))
    return (os.path.normcase(path), size, status.st_mtime_ns, digest.hexdigest())


def cached_fact(kind: str, path: str | os.PathLike, compute: Callable[[Path], Any]) -> Any:
    """``compute(path)`` for this exact file content, from the cache when it is unchanged.

    The result is stored only if the file identity is the same before and after computing,
    so a file rewritten meanwhile is never cached under the old key. Every call returns its
    own deep copy, so a caller changing the result cannot change the cache.
    """
    before = (kind, *file_identity(path))
    with _lock:
        if before in _cache:
            _cache.move_to_end(before)
            return copy.deepcopy(_cache[before])
    value = compute(Path(path))
    try:
        after = (kind, *file_identity(path))
    except OSError:
        return value
    if after == before:
        with _lock:
            _cache[before] = copy.deepcopy(value)
            _cache.move_to_end(before)
            while len(_cache) > LIMIT:
                _cache.popitem(last=False)
    return value


def clear() -> None:
    with _lock:
        _cache.clear()


def cache_size() -> int:
    with _lock:
        return len(_cache)


__all__ = ["LIMIT", "cache_size", "cached_fact", "clear", "file_identity"]
