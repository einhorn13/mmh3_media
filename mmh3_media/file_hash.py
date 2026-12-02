"""Digest reuse for unchanged files: adapters per process, project archives per operation."""
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
import hashlib
import os
from pathlib import Path
from threading import RLock

from .errors import MMH3ResourceError
from .project_facts import file_identity
from . import util

_cache = OrderedDict()
_lock = RLock()
_MAX_ENTRIES = 128


def _stamp(stat):
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def sha256_file(path, *, verify=False):
    """Hash a stable file, reusing a digest when its filesystem identity is unchanged.

    ``verify=True`` bypasses the cache for callers that need a fresh content check.
    Filesystem metadata cannot protect against deliberate metadata-preserving edits.
    """
    source = Path(path).resolve()
    before = _stamp(source.stat())
    key = (str(source), before)
    if not verify:
        with _lock:
            digest = _cache.get(key)
            if digest is not None:
                _cache.move_to_end(key)
                return digest
    with source.open("rb") as handle:
        opened = _stamp(os.fstat(handle.fileno()))
        # Windows can report different ctime values through a path and handle
        # immediately after a file is written. Compare it only on one handle.
        if opened[:4] != before[:4]:
            raise MMH3ResourceError(f"File changed while opening: {source}")
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if _stamp(os.fstat(handle.fileno())) != opened:
            raise MMH3ResourceError(f"File changed while hashing: {source}")
    after = _stamp(source.stat())
    if after[:4] != before[:4]:
        raise MMH3ResourceError(f"File changed while hashing: {source}")
    key = (str(source), after)
    with _lock:
        _cache[key] = digest
        _cache.move_to_end(key)
        while len(_cache) > _MAX_ENTRIES:
            _cache.popitem(last=False)
    return digest


_operation = ContextVar("mmh3_hash_operation", default=None)


@contextmanager
def hash_operation():
    """Within one project operation, read each unchanged file's bytes for sha256 only once.

    Nested scopes share the outer one; outside any scope ``operation_sha256`` always rehashes,
    so a take is still checked afresh every time a new operation uses it. A ContextVar keeps
    scopes of concurrent operations (``asyncio.to_thread`` workers) apart. The identity cannot
    see a same-size rewrite of payload bytes with mtime put back, so the last check before a
    file is published or replaced must call ``util.sha256_file``.
    """
    if _operation.get() is not None:
        yield
        return
    token = _operation.set({})
    try:
        yield
    finally:
        _operation.reset(token)


def _operation_key(path):
    # Hard links share (device, inode); file_identity adds size, mtime_ns and a digest of the
    # ZIP central directory, so rewriting the archive misses, but corrupting payload bytes does not.
    status = os.stat(path)
    return (status.st_dev, status.st_ino, *file_identity(path)[1:])


def operation_sha256(path):
    """``(sha256, size)`` like ``util.sha256_file``; reused inside ``hash_operation`` while unchanged."""
    memo = _operation.get()
    if memo is None:
        return util.sha256_file(path)
    key = _operation_key(path)
    if key not in memo:
        result = util.sha256_file(path)
        if _operation_key(path) != key:
            raise MMH3ResourceError(f"File changed while hashing: {path}")
        memo[key] = result
    return memo[key]
