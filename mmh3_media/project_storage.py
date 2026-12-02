"""Storage inventory, reversible trash and explicit permanent cleanup of rejected takes.

Accepted revisions, selected takes, publication receipts, snapshots and unknown
files are never deleted. Trash is a whole-file rename. Only ``empty_trash`` frees
space, and only for take IDs the caller names against a fresh storage digest.
Managed takes may be hard links to the saved file in ``output/``: their bytes are
freed only when the last link goes, so the report counts disk bytes per inode.
"""
from __future__ import annotations

import hashlib
import os

from .archive import load_archive
from .project_index import file_identity, load_project_archive, save_project_index
from .errors import MMH3ResourceError
from .project_actions import _managed_directory, _require_digest, project_archive_lock
from .project_review import build_project_review_state
from .util import json_dumps_canonical, retry_sharing, sha256_file

_SNAPSHOT_KEEP = {"accepted"}


def _inventory(directory, current):
    """Stat-only walk (no hashing); refuses junctions and symlinks anywhere inside."""
    files, pending = [], [directory]
    while pending:
        parent = pending.pop()
        for path in sorted(parent.iterdir()):
            if path.resolve() != path or path.is_symlink():
                raise MMH3ResourceError("Storage inventory contains an unsafe link; no cleanup is permitted")
            if path.is_dir():
                pending.append(path)
                continue
            if not path.is_file():
                continue
            relative = path.relative_to(directory).as_posix()
            if relative.startswith(".mmh3_review/") and path.name == "publication.lock":
                continue  # OS coordination, not project data; its first byte may be locked.
            category = ("current" if path == current else "candidates" if path.parent == directory / "candidates"
                        else "trash" if path.parent == directory / "trash"
                        else "segments" if path.parent == directory / "segments"
                        else "snapshots" if (relative.startswith(".mmh3_review/") or path.parent == directory / "portable")
                        and path.suffix == ".mmh3" else "other")
            device, inode, links, size = file_identity(path)
            files.append({"file": relative, "path": path, "bytes": size, "category": category,
                          "inode": (device, inode), "links": links, "mtime_ns": path.stat().st_mtime_ns})
    return files


def storage_report(manager, project_id):
    directory = manager.directory(project_id)
    current = manager.current(project_id)
    packet = load_project_archive(current, verify="manifest")
    records = manager._records(packet)
    namespace = packet.manifest["extensions"]["mmh3_media"]
    # Protection: what the project uses or published. A rejected take merely listed in
    # an older snapshot's index is not a reference; trash keeps it restorable anyway.
    protected = {item["id"] for item in records if item.get("selected") or item["status"] == "accepted"}
    for receipt in namespace.get("project_publications", []):
        protected.add(receipt.get("request", {}).get("candidate_sha256"))
    files = _inventory(directory, current)
    totals = {"current": 0, "candidates": 0, "segments": 0, "snapshots": 0, "trash": 0, "other": 0}
    inside = {}
    for item in files:
        totals[item["category"]] += item["bytes"]
        inside[item["inode"]] = inside.get(item["inode"], 0) + 1
        if item["category"] == "snapshots":
            saved = load_archive(item["path"], verify="manifest")
            protected.update(r["id"] for r in manager._records(saved) if r.get("selected") or r.get("status") in _SNAPSHOT_KEEP)
    unique = {item["inode"]: item for item in files}
    disk = sum(item["bytes"] for item in unique.values())
    # Bytes the project alone holds; the rest is shared with files outside (output/ takes).
    exclusive = sum(item["bytes"] for key, item in unique.items() if item["links"] <= inside[key])
    by_name = {item["file"]: item for item in files}

    def freed(item):
        return item["bytes"] if item and item["links"] <= inside[item["inode"]] else 0

    candidates = []
    for record in records:
        cid = record["id"]
        active = by_name.get(f"candidates/{cid}.mmh3")
        trash = by_name.get(f"trash/{cid}.mmh3")
        if active and trash:
            raise MMH3ResourceError("Candidate exists in both active storage and trash; resolve duplicate before cleanup")
        artifact = active or trash
        candidates.append({"id": cid, "name": record["name"], "status": record["status"],
            "bytes": artifact["bytes"] if artifact else 0, "freed_bytes": freed(artifact),
            "linked_outside": bool(artifact and artifact["links"] > inside[artifact["inode"]]),
            "in_trash": bool(trash), "protected": cid in protected,
            "can_trash": bool(active and record["status"] == "rejected" and cid not in protected),
            "can_restore": bool(trash), "can_purge": record["status"] == "trashed" and cid not in protected and not active,
            # Content hashes are checked by the action that touches the file, not by every refresh.
            "integrity_ok": artifact is not None})
    state_digest = build_project_review_state(packet).state_digest
    fingerprint = [[item["file"], item["bytes"], item["mtime_ns"], list(item["inode"]), item["links"]] for item in files]
    digest = hashlib.sha256(json_dumps_canonical({"state": state_digest, "files": fingerprint}).encode()).hexdigest()
    return {"state_digest": state_digest, "storage_digest": digest, "bytes": totals,
            "disk_bytes": disk, "exclusive_bytes": exclusive, "candidates": candidates,
            "rejected_ids": [item["id"] for item in candidates if item["can_trash"]],
            "rejected_bytes": sum(item["freed_bytes"] for item in candidates if item["can_trash"]),
            "trash_ids": [item["id"] for item in candidates if item["can_purge"]],
            "reclaimable_bytes": sum(item["freed_bytes"] for item in candidates if item["can_purge"]),
            "policy": "Trash is reversible and frees no space. Empty trash permanently deletes only the listed takes; "
                      "a take still saved in output/ shares its bytes and frees nothing until that file is removed too. "
                      "Accepted, selected and published takes, snapshots and other files are never deleted."}


def _verified(path, candidate_id):
    if sha256_file(path)[0] != candidate_id:
        raise MMH3ResourceError("This take's file changed on disk after it was added (for example, its saved file "
                                "in output/ was overwritten in place), so it cannot be restored. Empty it from the trash.")


def _locked_report(manager, project_id, expected, expected_storage):
    report = storage_report(manager, project_id)
    _require_digest(report["state_digest"], expected)
    _require_digest(report["storage_digest"], expected_storage, "Storage inventory")
    return report


def _move(manager, project_id, candidate_ids, expected, expected_storage, restore):
    current = manager.current(project_id)
    with project_archive_lock(current):
        report = _locked_report(manager, project_id, expected, expected_storage)
        items = {item["id"]: item for item in report["candidates"]}
        flag = "can_restore" if restore else "can_trash"
        if not candidate_ids or any(not items.get(cid, {}).get(flag) for cid in candidate_ids):
            raise MMH3ResourceError("Candidate cannot be restored" if restore else "Only unreferenced rejected candidates can be moved to trash")
        directory = manager.directory(project_id)
        origin = directory / ("trash" if restore else "candidates")
        target = _managed_directory(directory, "candidates" if restore else "trash")
        for cid in candidate_ids:
            source, destination = origin / (cid + ".mmh3"), target / (cid + ".mmh3")
            if destination.exists() or destination.is_symlink():
                raise MMH3ResourceError("Storage destination already exists")
            if restore:  # A take changed on disk may still be trashed, never brought back into review.
                _verified(source, cid)
        packet = load_project_archive(current, verify="manifest")
        records = manager._records(packet)
        for record in records:
            if record["id"] in candidate_ids:
                record.update(status="rejected" if restore else "trashed", selected=False)
        # A crash between renames leaves every archive complete in exactly one location.
        # Lookup and inventory inspect both locations, so Restore stays available.
        for cid in candidate_ids:
            source, destination = origin / (cid + ".mmh3"), target / (cid + ".mmh3")
            retry_sharing(lambda source=source, destination=destination: os.rename(source, destination))
        save_project_index(current, packet.set_extension_value("mmh3_media", "project_candidates", records))
    return manager.state(project_id)


def move_candidate(manager, project_id, candidate_id, expected, expected_storage, *, restore=False):
    return _move(manager, project_id, [candidate_id], expected, expected_storage, restore)


def trash_rejected(manager, project_id, expected, expected_storage):
    """Move every unreferenced rejected take to the project trash in one index write."""
    report = storage_report(manager, project_id)
    _require_digest(report["storage_digest"], expected_storage, "Storage inventory")
    if not report["rejected_ids"]:
        raise MMH3ResourceError("No rejected takes can be moved to trash")
    return _move(manager, project_id, report["rejected_ids"], expected, expected_storage, False)


def empty_trash(manager, project_id, candidate_ids, expected, expected_storage):
    """Permanently delete the named trashed takes; returns state and freed disk bytes.

    The caller must pass exactly the IDs the user confirmed and the storage digest of
    the report they saw; that digest pins each file's inode, size and mtime, so no
    content hash is needed to delete (a take changed on disk can be removed too).
    Only ``trash/<id>.mmh3`` names are unlinked: another hard link to the same bytes,
    such as the saved file in output/, keeps them. Files go before their records, so a
    crash or a file held open elsewhere leaves trashed records that a repeated call completes.
    """
    if not isinstance(candidate_ids, list) or not candidate_ids or len(set(candidate_ids)) != len(candidate_ids):
        raise MMH3ResourceError("Name the trashed takes to delete")
    current = manager.current(project_id)
    with project_archive_lock(current):
        report = _locked_report(manager, project_id, expected, expected_storage)
        items = {item["id"]: item for item in report["candidates"]}
        if any(not items.get(cid, {}).get("can_purge") for cid in candidate_ids):
            raise MMH3ResourceError("Only unreferenced takes already in trash can be deleted")
        trash = manager.directory(project_id) / "trash"
        deleted, held = [], None
        for cid in candidate_ids:
            path = trash / (cid + ".mmh3")
            try:
                if path.exists():
                    retry_sharing(lambda path=path: path.unlink())
                deleted.append(cid)
            except PermissionError:
                held = cid
                break
        packet = load_project_archive(current, verify="manifest")
        records = [record for record in manager._records(packet) if record["id"] not in deleted]
        save_project_index(current, packet.set_extension_value("mmh3_media", "project_candidates", records))
        if held:
            raise MMH3ResourceError(f"{len(deleted)} take(s) deleted. Take {held[:12]} is open in another program "
                                    "(player, preview or antivirus); close it and empty the trash again.")
        freed = sum(items[cid]["freed_bytes"] for cid in deleted)
    return {**manager.state(project_id), "deleted_ids": deleted, "freed_bytes": freed}


__all__ = ["storage_report", "move_candidate", "trash_rejected", "empty_trash"]
