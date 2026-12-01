"""Persistent checkpoint discovery shared by ComfyUI and the standalone runner."""
from __future__ import annotations

import logging
import sqlite3
import threading
from contextlib import closing, contextmanager
from pathlib import Path


INDEX_NAME = ".mmh3-runs.sqlite3"
_scan_lock = threading.Lock()


@contextmanager
def _database(root):
    path = root / INDEX_NAME
    for suffix in ("", "-journal", "-wal", "-shm"):
        if Path(str(path) + suffix).is_symlink():
            raise OSError("Runner index cannot be a symlink")
    try:
        with closing(sqlite3.connect(path, timeout=10)) as db:
            db.execute("CREATE TABLE IF NOT EXISTS checkpoints (path TEXT PRIMARY KEY)")
            db.execute("CREATE TABLE IF NOT EXISTS discovery (version INTEGER PRIMARY KEY)")
            yield db
            db.commit()
    except sqlite3.Error as exc:
        if getattr(exc, "sqlite_errorcode", None) in (sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB):
            raise OSError(f"Damaged runner index {path}. Stop ComfyUI and active runners, move the index "
                          "and its SQLite sidecar files aside, then reopen MMH3 Runs to rebuild from checkpoints.") from exc
        raise OSError(f"Runner index unavailable: {exc}") from exc


def register_checkpoint(path: Path, output_root=None):
    """Index a successful save without making checkpoint durability depend on discovery."""
    try:
        if output_root is not None:
            root = Path(output_root).resolve()
        else:
            root = next((parent for parent in path.parents if (parent / INDEX_NAME).is_file()), None)
        if root is not None and path.is_relative_to(root):
            with _database(root) as db:
                db.execute("INSERT OR IGNORE INTO checkpoints VALUES (?)", (path.relative_to(root).as_posix(),))
    except OSError as exc:
        logging.getLogger(__name__).warning("Checkpoint saved but runner index unavailable: %s", exc)


def indexed_paths(root, discover, *, rescan=False):
    with _scan_lock, _database(root) as db:
        if rescan or not db.execute("SELECT 1 FROM discovery WHERE version=1").fetchone():
            # Discover files copied into the output folder before taking a write lock.
            paths = list(discover(root))
            db.executemany("INSERT OR IGNORE INTO checkpoints VALUES (?)", ((p,) for p in paths))
            db.execute("INSERT OR IGNORE INTO discovery VALUES (1)")
        return [row[0] for row in db.execute("SELECT path FROM checkpoints")]


def discard_missing(root, missing):
    with _database(root) as db:
        # Recheck under the write lock so a concurrent re-publication cannot lose its registration.
        db.execute("BEGIN IMMEDIATE")
        db.executemany("DELETE FROM checkpoints WHERE path=?", ((p,) for p in missing if not (root / p).exists()))
