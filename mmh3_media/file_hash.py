"""Bounded digest reuse for unchanged adapter files within this process."""
from collections import OrderedDict
import hashlib
import os
from pathlib import Path
from threading import RLock

from .errors import MMH3ResourceError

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
