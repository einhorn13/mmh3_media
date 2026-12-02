"""Rescue archive of a sampled H3 result, written before the decode.

A decode that runs out of memory, is cancelled or crashes the server would otherwise lose the
sampler's work: the latent reaches disk only with the final archive. The rescue file holds the
latent, the audio and the generation metadata, enough for H3 Re-decode. It is named by the
latent's content and the writing process, so the Save that writes the final archive of the same
latent removes it. The folder stays bounded without a Save: the newest ``KEEP`` files survive,
and files of a process that is gone are swept after ``MAX_AGE`` seconds.
"""
from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

import torch

from .h3 import nested_parts
from .util import sweep_stale

FOLDER = ("MMH3", "_recovery")
KEEP = 8
MAX_AGE = 3 * 24 * 60 * 60
_NAME = re.compile(r"(?P<digest>[0-9a-f]{20})_(?P<pid>\d{1,10})\.mmh3")


def latent_digest(latent: dict) -> str:
    digest = hashlib.sha256()
    for part in nested_parts(latent["samples"]):
        digest.update(part.detach().to("cpu").contiguous().reshape(-1).view(torch.uint8).numpy())
    return digest.hexdigest()[:20]


def _rescues(folder: Path) -> list[os.DirEntry]:
    try:
        with os.scandir(folder) as entries:
            return [e for e in entries if _NAME.fullmatch(e.name) and e.is_file(follow_symlinks=False)]
    except OSError:
        return []


def write_recovery(output_dir, packet, latent: dict, audio=None, *, operation: str,
                   latent_origin: str = "sampler_output") -> Path:
    from .archive import save_archive
    from .core import MMH3Media
    from .process_result import pack_h3_result
    from .util import deep_copy_json
    folder = Path(output_dir, *FOLDER)
    sweep_stale(folder, _NAME, kind="file", max_age=MAX_AGE)
    rescue = MMH3Media.create(packet.manifest.get("name") or "recovery",
                              generation=deep_copy_json(packet.manifest.get("generation") or {}))
    rescue = pack_h3_result(rescue, latent=latent, audio=audio, operation=operation, latent_origin=latent_origin,
                            status="Recovery: sampled but not decoded; open it in H3 Re-decode").packet
    path = Path(save_archive(rescue, folder / f"{latent_digest(latent)}_{os.getpid()}.mmh3")[1])
    # Graphs without a Save never discard: keep only the newest rescues.
    try:
        for entry in sorted(_rescues(folder), key=lambda e: e.stat().st_mtime, reverse=True)[KEEP:]:
            Path(entry.path).unlink(missing_ok=True)
    except OSError:
        pass  # another process is pruning the same folder
    return path


def discard_recovery(output_dir, packet) -> None:
    """Remove the rescue files of the packet's primary latent once its final archive or video exists."""
    folder = Path(output_dir, *FOLDER)
    resource = packet.get_primary("latent")
    rescues = _rescues(folder) if resource is not None else []
    if not rescues:
        return
    digest = latent_digest(packet.ref(resource["id"]).materialize())
    for entry in rescues:
        if _NAME.fullmatch(entry.name).group("digest") == digest:
            try:
                Path(entry.path).unlink(missing_ok=True)
            except OSError:
                pass  # open elsewhere; the folder cap removes it later
