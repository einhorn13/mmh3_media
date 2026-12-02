from __future__ import annotations

import copy
import errno
import hashlib
import io
import json
import logging
import os
import re
import shutil
import struct
import sys
import tempfile
import threading
import uuid
import zipfile
import zlib
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .core import MMH3Media
from .errors import MMH3FormatError, MMH3IntegrityError, MMH3ResourceError
from .schema import validate_manifest, validate_verify_mode
from .validation import require_valid_manifest
from .serializers import (
    canonical_v03_archive_path,
    deserialize_payload,
    serialize_payload,
    video_source_path,
    _has_h3_latent_contract,
    latent_from_tensors,
    latent_stream_parts, can_stream_latent, write_latent_stream,
    image_stream_descriptor, write_image_stream,
)
from .util import (
    copy_and_hash, get_cache_root, require_free_space, retry_sharing, safe_member_path, scratch_args,
    sha256_file, sweep_stale, utc_now_iso,
)
from .representations import (
    MAX_REPRESENTATION_BYTES,
    PACKET_TARGET,
    canonical_representation_path,
    encode_representation_payload,
    validate_representation_record,
)

PACKET_JSON = "packet.json"
MAX_PACKET_JSON = 16 * 1024 * 1024
# Extraction budget for archives from elsewhere. The pack writes resources STORED (ratio 1),
# so only crafted members (a few MiB inflating to GiB) reach these limits.
MAX_JSON_RESOURCE_BYTES = 64 * 1024 * 1024
MAX_COMPRESSION_RATIO_SIZE = 64 * 1024 * 1024
MAX_COMPRESSION_RATIO = 200
MAX_FILE_NAME_CHARS = 255
_SHA256_HEX = frozenset("0123456789abcdef")
_LOGGER = logging.getLogger(__name__)
_TEMPORARY_ARCHIVE = re.compile(r"\.mmh3_(?P<pid>\d{1,10})_[0-9a-f]{8}\.tmp")  # see save_archive


def _open_zip(path: str | os.PathLike) -> zipfile.ZipFile:
    """Open an archive for reading, waiting out a brief Windows sharing violation."""
    return retry_sharing(lambda: zipfile.ZipFile(path, "r", allowZip64=True))


def _open_archive_for_load(archive_path: Path) -> zipfile.ZipFile:
    try:
        return _open_zip(archive_path)
    except PermissionError as exc:
        raise MMH3ResourceError(
            f"MMH3 archive is in use by another process and could not be opened; retry: {archive_path}"
        ) from exc
    except (zipfile.BadZipFile, EOFError, ValueError, OSError) as exc:
        try:
            with open(archive_path, "rb") as handle:
                signature = handle.read(4)
        except OSError:
            signature = b""
        if signature == b"PK\x03\x04":
            raise MMH3FormatError(
                "MMH3 archive is incomplete: the ZIP directory at the end of the file is missing "
                f"(copying or saving was interrupted): {archive_path}"
            ) from exc
        raise MMH3FormatError(f"Not a ZIP/MMH3 archive: {archive_path}") from exc


def _check_member_budget(info: zipfile.ZipInfo, res: dict[str, Any]) -> None:
    """Refuse members that would inflate far beyond their archive footprint (ZIP bombs)."""
    if res.get("kind") == "json" and info.file_size > MAX_JSON_RESOURCE_BYTES:
        raise MMH3FormatError(
            f"Resource {res.get('id')} is a {info.file_size // 2**20} MiB JSON document; "
            f"the limit is {MAX_JSON_RESOURCE_BYTES // 2**20} MiB"
        )
    if (
        info.file_size > MAX_COMPRESSION_RATIO_SIZE
        and info.file_size > MAX_COMPRESSION_RATIO * max(int(info.compress_size), 1)
    ):
        raise MMH3FormatError(
            f"Resource {res.get('id')} would inflate {info.compress_size} archive bytes to "
            f"{info.file_size // 2**20} MiB (ratio above {MAX_COMPRESSION_RATIO}:1); refusing to extract"
        )


def _read_manifest(zf: zipfile.ZipFile) -> dict[str, Any]:
    try:
        info = zf.getinfo(PACKET_JSON)
    except KeyError as e:
        raise MMH3FormatError("Archive is missing packet.json") from e
    if info.file_size > MAX_PACKET_JSON:
        raise MMH3FormatError(f"packet.json is unreasonably large ({info.file_size} bytes)")
    try:
        raw = zf.read(info)
        manifest = json.loads(raw.decode("utf-8"))
    except (OSError, EOFError, NotImplementedError, zipfile.BadZipFile, zlib.error, ValueError) as e:
        raise MMH3FormatError("packet.json is not valid UTF-8 JSON") from e
    validate_manifest(manifest)
    return manifest


def _iter_representation_records(manifest: dict[str, Any]):
    index = manifest.get("representations", {})
    if index is None:
        return
    if not isinstance(index, dict):
        raise MMH3FormatError("Manifest representations must be an object")
    for target, records in index.items():
        if not isinstance(records, list):
            raise MMH3FormatError(f"Representations for {target!r} must be an array")
        for record in records:
            try:
                validate_representation_record(record)
            except MMH3ResourceError as exc:
                raise MMH3FormatError(str(exc)) from exc
            if record.get("target") != target:
                raise MMH3FormatError(
                    f"Representation {record.get('id')!r} target does not match index key {target!r}"
                )
            yield record


def _resource_declared_size(res: dict[str, Any]) -> int | None:
    content = res.get("content")
    return content.get("size") if isinstance(content, dict) else None


def _resource_expected_sha256(res: dict[str, Any]) -> str | None:
    content = res.get("content")
    digest = content.get("digest") if isinstance(content, dict) else None
    return digest[7:] if isinstance(digest, str) and digest.startswith("sha256:") else None


def _resource_debug_label(res: dict[str, Any]) -> str:
    order = res.get("order")
    suffix = f" order={order}" if order is not None else ""
    return f"{res.get('role')}/{res.get('kind')}{suffix} ({res.get('id')})"


def _validate_zip_members(zf: zipfile.ZipFile, manifest: dict[str, Any]) -> None:
    listed = zf.namelist()
    if len(listed) != len(set(listed)):
        raise MMH3FormatError("Archive contains duplicate member names")
    for info in zf.infolist():
        if info.is_dir():
            continue
        safe_member_path(info.filename)
    names = set(listed)
    inflated = stored = 0
    for res in manifest["resources"]:
        path = safe_member_path(res["path"])
        if path not in names:
            raise MMH3FormatError(f"Resource {res['id']} points to missing archive member {path!r}")
        info = zf.getinfo(path)
        if info.is_dir():
            raise MMH3FormatError(f"Resource {res['id']} points to a directory, not a file")
        declared_size = _resource_declared_size(res)
        if declared_size is not None and int(declared_size) != int(info.file_size):
            raise MMH3IntegrityError(
                f"Resource {res['id']} size mismatch: manifest={declared_size}, archive={info.file_size}"
            )
        _check_member_budget(info, res)
        inflated += int(info.file_size)
        stored += int(info.compress_size)
    # Many members just under the per-member threshold must not add up to a bomb either.
    if inflated > MAX_COMPRESSION_RATIO_SIZE and inflated > MAX_COMPRESSION_RATIO * max(stored, 1):
        raise MMH3FormatError(
            f"Archive resources would inflate {stored} archive bytes to {inflated // 2**20} MiB "
            f"(ratio above {MAX_COMPRESSION_RATIO}:1); refusing to extract"
        )
    resource_ids = {res["id"] for res in manifest["resources"]}
    resource_paths = {safe_member_path(res["path"]) for res in manifest["resources"]}
    representation_ids: set[str] = set()
    representation_paths: set[str] = set()
    for record in _iter_representation_records(manifest):
        rep_id = record["id"]
        if rep_id in representation_ids:
            raise MMH3FormatError(f"Duplicate representation id {rep_id!r}")
        representation_ids.add(rep_id)
        target = record["target"]
        if target != PACKET_TARGET and target not in resource_ids:
            raise MMH3FormatError(
                f"Representation {rep_id} targets missing resource {target!r}"
            )
        path = record.get("path")
        if path is None:
            continue
        path = safe_member_path(path)
        if path in representation_paths or path in resource_paths:
            raise MMH3FormatError(f"Duplicate representation archive path {path!r}")
        representation_paths.add(path)
        if path not in names:
            raise MMH3FormatError(
                f"Representation {record['id']} points to missing archive member {path!r}"
            )
        info = zf.getinfo(path)
        if info.is_dir():
            raise MMH3FormatError(f"Representation {record['id']} points to a directory")
        if info.file_size > MAX_REPRESENTATION_BYTES:
            raise MMH3FormatError(
                f"Representation {record['id']} exceeds preview safety limit ({info.file_size} bytes)"
            )
        declared_size = record.get("size")
        if declared_size is not None and int(declared_size) != int(info.file_size):
            raise MMH3IntegrityError(
                f"Representation {record['id']} size mismatch: manifest={declared_size}, archive={info.file_size}"
            )


def _hash_member(zf: zipfile.ZipFile, path: str) -> tuple[str, int]:
    h = hashlib.sha256()
    size = 0
    try:
        with zf.open(path, "r") as src:
            while True:
                chunk = src.read(8 * 1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
                size += len(chunk)
    except zipfile.BadZipFile as exc:
        raise MMH3IntegrityError(f"Corrupt ZIP member {path!r}: {exc}") from exc
    return h.hexdigest(), size


def load_archive(path: str | os.PathLike, verify: str = "on_access") -> MMH3Media:
    validate_verify_mode(verify)
    archive_path = Path(path).expanduser().resolve()
    if not archive_path.is_file():
        raise MMH3FormatError(f"MMH3 file does not exist: {archive_path}")
    with _open_archive_for_load(archive_path) as zf:
        archive_manifest = _read_manifest(zf)
        _validate_zip_members(zf, archive_manifest)
        if verify == "full":
            for res in archive_manifest["resources"]:
                expected = _resource_expected_sha256(res)
                actual, size = _hash_member(zf, res["path"])
                if expected is not None and actual != expected:
                    raise MMH3IntegrityError(
                        f"Checksum mismatch for {_resource_debug_label(res)}: expected {expected}, got {actual}"
                    )
                declared_size = _resource_declared_size(res)
                if declared_size is not None and int(declared_size) != size:
                    raise MMH3IntegrityError(f"Size mismatch for resource {res['id']}")
            for record in _iter_representation_records(archive_manifest):
                if not record.get("path"):
                    continue
                actual, size = _hash_member(zf, record["path"])
                expected = record.get("sha256")
                if expected is not None and actual != expected:
                    raise MMH3IntegrityError(
                        f"Checksum mismatch for representation {record['id']}: expected {expected}, got {actual}"
                    )
                if record.get("size") is not None and int(record["size"]) != size:
                    raise MMH3IntegrityError(f"Size mismatch for representation {record['id']}")
    manifest = archive_manifest
    require_valid_manifest(manifest)
    origins = {res["id"]: res["path"] for res in manifest["resources"]}
    representation_origins = {
        record["id"]: record["path"]
        for record in _iter_representation_records(archive_manifest)
        if isinstance(record.get("path"), str) and record.get("path")
    }
    return MMH3Media(
        manifest=manifest,
        source_archive=str(archive_path),
        payloads={},
        origins=origins,
        verify_mode=verify,
        dirty=False,
        representation_origins=representation_origins,
    )


_MANIFEST_CACHE_SIZE = 64
_manifest_cache: OrderedDict[tuple[str, int, int], MMH3Media] = OrderedDict()
_manifest_cache_lock = threading.Lock()


def load_archive_manifest(path: str | os.PathLike) -> MMH3Media:
    """Manifest-verified ``load_archive`` memoized by archive path, mtime and size.

    For read-only callers such as browser previews and file cards that may open the
    same archive many times. Packets are immutable, so a cached instance is shared;
    any overwrite changes mtime/size and therefore the key.
    """
    archive_path = Path(path).expanduser().resolve()
    try:
        stat = archive_path.stat()
    except OSError as exc:
        raise MMH3FormatError(f"MMH3 file does not exist: {archive_path}") from exc
    key = (str(archive_path), stat.st_mtime_ns, stat.st_size)
    with _manifest_cache_lock:
        packet = _manifest_cache.get(key)
        if packet is not None:
            _manifest_cache.move_to_end(key)
            return packet
    packet = load_archive(archive_path, verify="manifest")
    with _manifest_cache_lock:
        _manifest_cache[key] = packet
        _manifest_cache.move_to_end(key)
        while len(_manifest_cache) > _MANIFEST_CACHE_SIZE:
            _manifest_cache.popitem(last=False)
    return packet


_CACHE_SUFFIXES = {
    "latent": frozenset({".safetensors"}),
    "mask": frozenset({".safetensors"}),
    "image": frozenset({".png", ".jpg", ".jpeg", ".webp"}),
    "audio": frozenset({".wav"}),
    "json": frozenset({".json"}),
    "video": frozenset({
        ".mp4", ".m4v", ".mov", ".webm", ".mkv", ".avi", ".gif", ".mpg", ".mpeg", ".ts", ".wmv", ".flv", ".ogv",
    }),
}


def _cache_path_for(packet: MMH3Media, res: dict[str, Any]) -> Path:
    """Extraction target: a hex token plus a per-kind whitelisted suffix, always inside the cache root.

    Nothing from the manifest reaches the file name verbatim, so a foreign archive cannot
    address another directory, a device name or an executable extension.
    """
    suffix = Path(str(res.get("path") or "")).suffix.lower()
    if suffix not in _CACHE_SUFFIXES.get(str(res.get("kind")), ()):
        suffix = ".bin"
    token = _resource_expected_sha256(res)
    if token is None or len(token) != 64 or not set(token) <= _SHA256_HEX:
        # Without a digest the entry is private to this archive file: another archive that
        # copies the same ids must not be served these bytes from the cache.
        identity = f"{packet.source_archive}\0{packet.manifest.get('id')}\0{res.get('id')}".encode(
            "utf-8", "surrogatepass"
        )
        token = hashlib.sha256(identity).hexdigest()
    root = get_cache_root()
    target = root / f"{token}{suffix}"
    try:
        target.resolve().relative_to(root.resolve())
    except ValueError as exc:
        raise MMH3FormatError(f"Resource {res.get('id')!r} cache path escapes the MMH3 cache") from exc
    return target


def materialize_resource_file(packet: MMH3Media, res: dict[str, Any]) -> Path:
    rid = res["id"]
    if rid in packet.payloads:
        raise MMH3ResourceError("In-memory resources are materialized by the serializer, not archive extraction")
    if not packet.source_archive:
        raise MMH3ResourceError(f"Resource {rid} has no in-memory payload and no source archive")
    origin = packet.origins.get(rid, res["path"])
    origin = safe_member_path(origin)
    target = _cache_path_for(packet, res)
    expected_size = _resource_declared_size(res)
    expected_hash = _resource_expected_sha256(res)
    if target.is_file() and (expected_size is None or target.stat().st_size == expected_size):
        if packet.verify_mode not in ("on_access", "full") or expected_hash is None:
            return target
        cached_hash, cached_size = sha256_file(target)
        if (expected_size is None or cached_size == expected_size) and cached_hash == expected_hash:
            return target
        # A same-sized stale/corrupt cache entry must never bypass on-access verification.
        # Remove it and recover from the archive below; archive bytes are verified while copying.
        target.unlink(missing_ok=True)

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + f".{uuid.uuid4().hex}.tmp")
    h = hashlib.sha256()
    size = 0
    try:
        try:
            with _open_zip(packet.source_archive) as zf:
                try:
                    info = zf.getinfo(origin)
                except KeyError as e:
                    raise MMH3FormatError(f"Archive no longer contains resource member {origin!r}") from e
                # The archive may have been replaced since load; re-check the budget on the member
                # actually read, then make sure the declared size fits before writing anything.
                _check_member_budget(info, res)
                if expected_size is not None and int(info.file_size) != int(expected_size):
                    raise MMH3IntegrityError(
                        f"Resource {rid} size mismatch on access: expected {expected_size}, got {info.file_size}"
                    )
                require_free_space(target.parent, info.file_size, f"extract resource {rid}")
                with zf.open(info, "r") as src, open(tmp, "wb") as dst:
                    while True:
                        chunk = src.read(8 * 1024 * 1024)
                        if not chunk:
                            break
                        size += len(chunk)
                        if size > info.file_size:
                            raise MMH3IntegrityError(f"Resource {rid} inflates beyond its declared size")
                        dst.write(chunk)
                        h.update(chunk)
        except zipfile.BadZipFile as exc:
            raise MMH3IntegrityError(f"Corrupt ZIP member {origin!r}: {exc}") from exc
        if expected_size is not None and size != expected_size:
            raise MMH3IntegrityError(f"Resource {rid} size mismatch on access: expected {expected_size}, got {size}")
        # The digest names the shared cache entry, so it is checked in every mode (the hash is
        # computed while copying anyway): otherwise a manifest-mode load of a foreign archive could
        # plant other bytes under a digest that a genuine archive later reuses from the cache.
        if expected_hash is not None and h.hexdigest() != expected_hash:
            raise MMH3IntegrityError(
                f"Resource {rid} checksum mismatch on access: expected {expected_hash}, got {h.hexdigest()}"
            )
        os.replace(tmp, target)
        return target
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


# Direct materialization: STORED members are read at their local-header offset straight into
# the final buffers (safetensors -> torch.frombuffer, WAV -> PCM), skipping the extraction file,
# the zipfile CRC pass and the tensor clone. Video and compressed members use the file path.
_DIRECT_KINDS = frozenset({"latent", "mask", "audio", "image"})
_READ_CHUNK = 8 * 1024 * 1024
_MAX_SAFETENSORS_HEADER = 100 * 1024 * 1024
_SAFETENSORS_DTYPES = {
    name: getattr(torch, attr)
    for name, attr in {
        "F64": "float64", "F32": "float32", "F16": "float16", "BF16": "bfloat16",
        "I64": "int64", "I32": "int32", "I16": "int16", "I8": "int8", "U8": "uint8", "BOOL": "bool",
        "U16": "uint16", "U32": "uint32", "U64": "uint64",
        "F8_E4M3": "float8_e4m3fn", "F8_E5M2": "float8_e5m2",
    }.items()
    if hasattr(torch, attr)
}


class _DirectFallback(Exception):
    """The member is valid for the generic loader but not for the direct reader."""


class _MemberReader:
    """Sequential reader over one STORED ZIP member that checks exactly the bytes it consumes.

    With ``sha`` the member is verified against the manifest digest; otherwise against the
    ZIP CRC-32, as zipfile extraction did, so no verify mode is weaker than the file path.
    """

    def __init__(self, handle, info: zipfile.ZipInfo, sha):
        self.handle = handle
        self.info = info
        self.remaining = info.file_size
        self.sha = sha
        self.crc = 0

    def readinto(self, view: memoryview) -> int:
        count = min(len(view), self.remaining)
        done = 0
        while done < count:
            got = self.handle.readinto(view[done:count])
            if not got:
                raise MMH3IntegrityError("Corrupt ZIP member: archive ends inside member data")
            done += got
        if count:
            if self.sha is not None:
                self.sha.update(view[:count])
            else:
                self.crc = zlib.crc32(view[:count], self.crc)
        self.remaining -= count
        return count

    def read(self, size: int) -> bytes:
        buf = bytearray(min(size, self.remaining))
        self.readinto(memoryview(buf))
        return bytes(buf)

    def skip(self, size: int) -> None:
        size = min(size, self.remaining)
        scratch = memoryview(bytearray(min(size, _READ_CHUNK) or 1))
        while size:
            size -= self.readinto(scratch[:min(size, len(scratch))])

    def verify(self, res: dict[str, Any]) -> None:
        """Consume the rest of the member and raise MMH3IntegrityError on a digest/CRC mismatch."""
        self.skip(self.remaining)
        if self.sha is not None:
            expected, actual = _resource_expected_sha256(res), self.sha.hexdigest()
            if actual != expected:
                raise MMH3IntegrityError(
                    f"Resource {res['id']} checksum mismatch on access: expected {expected}, got {actual}"
                )
        elif self.crc != self.info.CRC:
            raise MMH3IntegrityError(f"Corrupt ZIP member {self.info.filename!r}: Bad CRC-32")


def _open_stored_member(packet: MMH3Media, res: dict[str, Any]):
    """Return (handle positioned at member data, ZipInfo) or None when the member is not plain STORED."""
    origin = safe_member_path(packet.origins.get(res["id"], res["path"]))
    try:
        with _open_zip(packet.source_archive) as zf:
            try:
                info = zf.getinfo(origin)
            except KeyError as e:
                raise MMH3FormatError(f"Archive no longer contains resource member {origin!r}") from e
    except zipfile.BadZipFile as exc:
        raise MMH3IntegrityError(f"Corrupt ZIP member {origin!r}: {exc}") from exc
    if info.compress_type != zipfile.ZIP_STORED or info.flag_bits & 0x1 or info.compress_size != info.file_size:
        return None
    expected_size = _resource_declared_size(res)
    if expected_size is not None and info.file_size != expected_size:
        raise MMH3IntegrityError(
            f"Resource {res['id']} size mismatch on access: expected {expected_size}, got {info.file_size}"
        )
    handle = retry_sharing(lambda: open(packet.source_archive, "rb", buffering=0))
    try:
        handle.seek(info.header_offset)
        local = handle.read(30)
        if len(local) != 30 or local[:4] != b"PK\x03\x04":
            raise MMH3IntegrityError(f"Corrupt ZIP member {origin!r}: bad local file header")
        name_len, extra_len = struct.unpack("<HH", local[26:30])
        name = handle.read(name_len)
        encoding = "utf-8" if info.flag_bits & 0x800 else "cp437"
        if name.decode(encoding, errors="replace") != info.orig_filename:
            raise MMH3IntegrityError(f"Corrupt ZIP member {origin!r}: local header name differs")
        start = info.header_offset + 30 + name_len + extra_len
        if start + info.file_size > os.fstat(handle.fileno()).st_size:
            raise MMH3IntegrityError(f"Corrupt ZIP member {origin!r}: data extends past end of archive")
        handle.seek(start)
        return handle, info
    except BaseException:
        handle.close()
        raise


def _tensors_from_safetensors(buf: bytearray) -> dict[str, torch.Tensor]:
    """Parse safetensors over ``buf``; returned tensors share (and keep alive) that owned buffer."""
    try:
        if len(buf) < 8:
            raise _DirectFallback
        (header_len,) = struct.unpack_from("<Q", buf, 0)
        if header_len > min(_MAX_SAFETENSORS_HEADER, len(buf) - 8):
            raise _DirectFallback
        header = json.loads(bytes(memoryview(buf)[8:8 + header_len]))
        if not isinstance(header, dict):
            raise _DirectFallback
        base = 8 + header_len
        out: dict[str, torch.Tensor] = {}
        for name, spec in header.items():
            if name == "__metadata__":
                continue
            dtype = _SAFETENSORS_DTYPES.get(spec.get("dtype")) if isinstance(spec, dict) else None
            shape, offsets = (spec.get("shape"), spec.get("data_offsets")) if dtype is not None else (None, None)
            if not isinstance(shape, list) or not isinstance(offsets, list) or len(offsets) != 2:
                raise _DirectFallback
            begin, end = (int(v) for v in offsets)
            itemsize = torch.empty((), dtype=dtype).element_size()
            numel = 1
            for dim in shape:
                numel *= int(dim)
            if not 0 <= begin <= end <= len(buf) - base or numel * itemsize != end - begin:
                raise _DirectFallback
            if numel == 0:
                out[name] = torch.empty([int(d) for d in shape], dtype=dtype)
            elif (base + begin) % itemsize:
                raise _DirectFallback
            else:
                out[name] = torch.frombuffer(buf, dtype=dtype, count=numel, offset=base + begin).view(
                    [int(d) for d in shape]
                )
        return out
    except (_DirectFallback, ValueError, TypeError, AttributeError, OverflowError):
        # Odd but possibly valid files (alignment, dtype) and malformed ones go through
        # safetensors itself, which copies once and raises the library's usual errors.
        from safetensors.torch import load as safetensors_load
        return safetensors_load(bytes(buf))


def _read_wav_member(reader: _MemberReader) -> dict:
    """Stream the plugin's float32 WAV into file-backed PCM (same checks as serializers._read_float32_wav)."""
    from .pcm_storage import PCM_BLOCK_SAMPLES, allocate_pcm

    if reader.read(4) != b"RIFF":
        raise MMH3ResourceError("Unsupported WAV: expected RIFF")
    reader.read(4)
    if reader.read(4) != b"WAVE":
        raise MMH3ResourceError("Unsupported WAV: expected WAVE")
    fmt = None
    waveform = None
    sample_rate = 0
    while True:
        chunk_id = reader.read(4)
        if not chunk_id:
            break
        raw_size = reader.read(4)
        if len(raw_size) != 4:
            break
        size = struct.unpack("<I", raw_size)[0]
        if chunk_id == b"fmt ":
            if size > 65536:
                raise MMH3ResourceError("Invalid WAV fmt size")
            if waveform is not None:
                raise _DirectFallback  # fmt after data: the generic reader applies the last fmt
            fmt = reader.read(size)
        elif chunk_id == b"data":
            if fmt is None or waveform is not None:
                raise _DirectFallback
            if len(fmt) < 16:
                raise MMH3ResourceError("Invalid WAV: missing fmt/data chunk")
            audio_format, channels, sample_rate, _, block_align, bits = struct.unpack("<HHIIHH", fmt[:16])
            if audio_format != 3 or bits != 32 or not 1 <= channels <= 32 or sample_rate < 1 or block_align != channels * 4:
                raise MMH3ResourceError(
                    "This MMH3 audio loader expects the plugin's IEEE float32 WAV. "
                    f"Got format={audio_format}, bits={bits}."
                )
            if size % block_align or size > reader.remaining:
                raise MMH3ResourceError("Invalid WAV data length")
            if size == 0:
                waveform = torch.empty((1, channels, 0), dtype=torch.float32)
            else:
                waveform = allocate_pcm(channels, size // block_align)
                block = bytearray(min(PCM_BLOCK_SAMPLES, waveform.shape[-1]) * block_align)
                view = memoryview(block)
                for position in range(0, waveform.shape[-1], PCM_BLOCK_SAMPLES):
                    count = min(PCM_BLOCK_SAMPLES, waveform.shape[-1] - position)
                    reader.readinto(view[:count * block_align])
                    arr = np.frombuffer(block, dtype="<f4", count=count * channels).reshape(count, channels)
                    waveform[0, :, position:position + count].copy_(torch.from_numpy(arr).transpose(0, 1))
        else:
            reader.skip(size)
        if size & 1:
            reader.skip(1)
    if fmt is None or waveform is None or len(fmt) < 16:
        raise MMH3ResourceError("Invalid WAV: missing fmt/data chunk")
    return {"waveform": waveform, "sample_rate": int(sample_rate)}


def _direct_resource_payload(packet: MMH3Media, res: dict[str, Any]) -> Any:
    """Load a STORED latent/mask/audio/image member without an extraction file; raise _DirectFallback otherwise."""
    kind = res["kind"]
    if kind not in _DIRECT_KINDS or sys.byteorder != "little" or not packet.source_archive:
        raise _DirectFallback
    if kind == "audio" and res.get("serializer") != "mmh3.wav.float32.v1":
        raise _DirectFallback  # the generic loader reports the unsupported serializer
    opened = _open_stored_member(packet, res)
    if opened is None:
        raise _DirectFallback
    handle, info = opened
    # Same checks as the extraction path: on_access/full hash every access (the archive may
    # have been replaced since a full load); manifest, or a resource without a digest, gets
    # the ZIP CRC-32 that zipfile extraction verified.
    sha = packet.verify_mode in ("on_access", "full") and _resource_expected_sha256(res) is not None
    reader = _MemberReader(handle, info, hashlib.sha256() if sha else None)
    with handle:
        if kind == "audio":
            try:
                payload = _read_wav_member(reader)
            except _DirectFallback:
                raise
            except Exception:
                reader.verify(res)  # corruption beats a parse error
                raise
            reader.verify(res)
            return payload
        buf = bytearray(info.file_size)
        reader.readinto(memoryview(buf))
        reader.verify(res)
    if kind == "image":
        from .serializers import deserialize_image
        return deserialize_image(io.BytesIO(buf))
    tensors = _tensors_from_safetensors(buf)
    if kind == "mask":
        if "mask" not in tensors:
            raise MMH3ResourceError("Mask safetensors is missing 'mask'")
        return tensors["mask"]
    return latent_from_tensors(tensors, res)


def get_resource_payload(packet: MMH3Media, res: dict[str, Any]) -> Any:
    rid = res["id"]
    if rid in packet.payloads:
        payload = packet.payloads[rid]
        # Validate H3 now too; a mutable upstream tensor/dict may have changed since Put.
        h3 = res.get("extensions", {}).get("minimax_h3", {}) if isinstance(res.get("extensions"), dict) else {}
        if res["kind"] == "latent" and isinstance(h3, dict) and isinstance(h3.get("latent"), dict):
            from .h3 import validate_h3_av_latent
            validate_h3_av_latent(payload)
        return payload
    try:
        return _direct_resource_payload(packet, res)
    except _DirectFallback:
        pass
    path = materialize_resource_file(packet, res)
    if res["kind"] == "video":
        # VideoFromFile may retain and lazily reopen the path, so keep it for the process session.
        return deserialize_payload(path, res)
    try:
        return deserialize_payload(path, res)
    finally:
        # Tensor/image/audio/json payloads are fully loaded by deserialize_payload; the extracted
        # member is no longer needed and must not accumulate in the temp cache.
        try:
            path.unlink(missing_ok=True)
        except OSError as exc:
            # An external reader (e.g. on SMB) can still hold the cache file.
            # Session/stale-cache cleanup will retry; never mask a load error
            # or discard a successful payload because optional cleanup failed.
            _LOGGER.warning("Could not remove extracted MMH3 cache file %s; deferring cleanup: %s", path, exc)


def get_representation_bytes(packet: MMH3Media, record: dict[str, Any]) -> bytes:
    """Return one bounded representation payload without materializing its source."""
    validate_representation_record(record, packet=packet)
    rep_id = record["id"]
    if rep_id in packet.representation_payloads:
        body, _media_type, _metadata = encode_representation_payload(
            packet.representation_payloads[rep_id], record
        )
        return body
    if not packet.source_archive:
        raise MMH3ResourceError(f"Representation {rep_id} has no payload and no source archive")
    origin = packet.representation_origins.get(rep_id) or record.get("path")
    if not isinstance(origin, str) or not origin:
        raise MMH3ResourceError(f"Representation {rep_id} has no stored archive path")
    origin = safe_member_path(origin)
    with _open_zip(packet.source_archive) as zf:
        try:
            info = zf.getinfo(origin)
        except KeyError as exc:
            raise MMH3FormatError(f"Archive no longer contains representation {origin!r}") from exc
        if info.file_size > MAX_REPRESENTATION_BYTES:
            raise MMH3ResourceError(
                f"Representation {rep_id} exceeds preview safety limit ({info.file_size} bytes)"
            )
        expected_size = record.get("size")
        if expected_size is not None and int(expected_size) != int(info.file_size):
            raise MMH3IntegrityError(
                f"Representation {rep_id} size mismatch on access: expected {expected_size}, got {info.file_size}"
            )
        try:
            body = zf.read(info)
        except zipfile.BadZipFile as exc:
            raise MMH3IntegrityError(f"Corrupt representation ZIP member {origin!r}: {exc}") from exc
    expected = record.get("sha256")
    if packet.verify_mode in ("on_access", "full") and expected is not None:
        actual = hashlib.sha256(body).hexdigest()
        if actual != expected:
            raise MMH3IntegrityError(
                f"Representation {rep_id} checksum mismatch: expected {expected}, got {actual}"
            )
    return body


def _staged_resource(
    packet: MMH3Media,
    res: dict[str, Any],
    stage_dir: Path,
) -> tuple[Path | None, Path | None, str | None, dict[str, Any] | None]:
    """Return (direct_source, staged_file, video_suffix, serializer_result)."""
    rid = res["id"]
    payload = packet.payloads[rid]
    if res["kind"] == "video":
        source, suffix = video_source_path(payload)
        if source is not None:
            return source, None, suffix, {
                "serializer": "source.video.bytecopy.v1",
                "media_type": None,
                "descriptor_patch": {"source_byte_copy": True},
            }
    suffix = ".mp4" if res["kind"] == "video" else Path(canonical_v03_archive_path(res)).suffix
    # The stage file name never carries the resource id (which may come from a foreign archive).
    staged = stage_dir / f"{hashlib.sha256(str(rid).encode('utf-8', 'surrogatepass')).hexdigest()[:32]}{suffix}"
    result = serialize_payload(payload, res, staged)
    return None, staged, suffix if res["kind"] == "video" else None, result


class _DigestWriter:
    """Hash the bytes actually written to one ZIP member."""
    def __init__(self, target):
        self.target = target
        self.digest = hashlib.sha256()
        self.size = 0

    def write(self, data):
        written = self.target.write(data)
        self.digest.update(memoryview(data)[:written])
        self.size += written
        return written

    def tell(self):
        return self.size

    def flush(self):
        self.target.flush()


def _merge_serialization_descriptor(res: dict[str, Any], patch: dict[str, Any]) -> None:
    descriptor = copy.deepcopy(res.get("descriptor", {}))
    storage = descriptor.get("serialization")
    if not isinstance(storage, dict):
        storage = {}
    storage.update(copy.deepcopy(patch))
    descriptor["serialization"] = storage
    res["descriptor"] = descriptor


def _durable_replace(tmp_path: Path, final_path: Path) -> None:
    """Persist a completed archive before and after the atomic rename when supported."""
    # Windows implements fsync via the writable-handle-only CRT _commit call.
    # The temporary archive is complete and owned by us, so opening it read/write
    # preserves the same durability contract on both Windows and POSIX.
    with tmp_path.open("r+b") as handle:
        os.fsync(handle.fileno())
    # On Windows a reader (Load card, preview, project poll) briefly holding the target makes
    # the replace fail with a sharing violation; wait for it instead of failing the save.
    try:
        retry_sharing(lambda: os.replace(tmp_path, final_path))
    except PermissionError as exc:
        raise MMH3ResourceError(
            f"Cannot replace {final_path}: the file is open in another process "
            "(preview, Load node or Project Manager). Close it and retry."
        ) from exc

    # On POSIX, syncing the parent directory makes the rename durable across a crash.
    # Some filesystems/platforms do not allow directory fsync; the archive is already
    # atomically replaced at that point, so treat that durability enhancement as best-effort.
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    try:
        directory_fd = os.open(str(final_path.parent), flags)
    except OSError:
        return
    try:
        try:
            os.fsync(directory_fd)
        except OSError:
            pass
    finally:
        os.close(directory_fd)


def save_archive(packet: MMH3Media, path: str | os.PathLike) -> tuple[MMH3Media, str]:
    from .save_previews import cache_materialized_previews, cache_file_preview

    packet = cache_materialized_previews(packet)
    final_path = Path(path).expanduser().resolve()
    final_path.parent.mkdir(parents=True, exist_ok=True)
    if final_path.suffix.lower() != ".mmh3":
        final_path = final_path.with_suffix(".mmh3")
    name_chars = len(final_path.name.encode("utf-16-le")) // 2
    if name_chars > MAX_FILE_NAME_CHARS:
        raise MMH3FormatError(
            f"Archive file name is {name_chars} characters; at most {MAX_FILE_NAME_CHARS} "
            f"including '.mmh3' are allowed: {final_path.name[:40]}..."
        )
    # Short temporary name in the target directory: the rename stays atomic and any name
    # that fits the file system as the final archive also fits as the temporary one.
    # A killed save leaves its temporary archive behind; the owner PID in the name lets later saves
    # drop such leftovers once that process is gone and the file is stale, never a live writer's.
    sweep_stale(final_path.parent, _TEMPORARY_ARCHIVE, kind="file")
    tmp_path = final_path.with_name(f".mmh3_{os.getpid()}_{uuid.uuid4().hex[:8]}.tmp")
    stage_dir = Path(tempfile.mkdtemp(**scratch_args("mmh3_stage_")))
    manifest = copy.deepcopy(packet.manifest)
    source_zf: zipfile.ZipFile | None = None
    try:
        if packet.source_archive:
            source_zf = _open_zip(packet.source_archive)

        # Stage changed resources first because serializer metadata/path may affect packet.json.
        staged: dict[str, tuple[Path | None, Path | None, str | None, dict[str, Any] | None]] = {}
        streamed = {}
        for res in manifest["resources"]:
            rid = res["id"]
            if rid in packet.payloads:
                if res["kind"] == "latent":
                    parts, result = latent_stream_parts(packet.payloads[rid], h3=_has_h3_latent_contract(res))
                    if can_stream_latent(parts):
                        staged[rid] = (None, None, None, result)
                        streamed[rid] = ("latent", parts)
                elif res["kind"] == "image":
                    result = image_stream_descriptor(packet.payloads[rid])
                    staged[rid] = (None, None, None, result)
                    streamed[rid] = ("image", packet.payloads[rid])
                if rid not in staged:
                    staged[rid] = _staged_resource(packet, res, stage_dir)
                direct, staged_file, video_suffix, serializer_result = staged[rid]
                if rid not in streamed:
                    packet = cache_file_preview(packet, rid, direct or staged_file, res["kind"])
                res["path"] = canonical_v03_archive_path(res, video_suffix=video_suffix)
                if serializer_result:
                    if serializer_result.get("serializer"):
                        res["serializer"] = serializer_result["serializer"]
                    if serializer_result.get("media_type"):
                        res["media_type"] = serializer_result["media_type"]
                    _merge_serialization_descriptor(res, serializer_result.get("descriptor_patch", {}))
            else:
                # Keep a readable canonical path after Move while remembering the old member through packet.origins.
                suffix = Path(packet.origins.get(rid, res["path"])).suffix if res["kind"] == "video" else None
                if res["kind"] in {"latent", "image", "video", "audio", "mask", "json"}:
                    res["path"] = canonical_v03_archive_path(res, video_suffix=suffix or None)

        manifest["representations"] = copy.deepcopy(packet.manifest.get("representations", {}))
        seen_paths: set[str] = set()
        for res in manifest["resources"]:
            res["path"] = safe_member_path(res["path"])
            if res["path"] in seen_paths:
                # Should be impossible with stable resource IDs, but fail before writing ambiguous ZIPs.
                raise MMH3FormatError(f"Two resources resolve to the same archive path {res['path']!r}")
            seen_paths.add(res["path"])

        needed = 0  # known member sizes only: the check refuses a certain shortage, nothing else
        for res in manifest["resources"]:
            rid = res["id"]
            if rid in streamed:
                if streamed[rid][0] == "latent":
                    needed += sum(t.numel() * t.element_size() for t in streamed[rid][1].values())
            elif rid in staged:
                src_path = staged[rid][0] or staged[rid][1]
                needed += src_path.stat().st_size if src_path is not None else 0
            elif source_zf is not None:
                origin = packet.origins.get(rid, res.get("path", ""))
                needed += source_zf.getinfo(origin).file_size if origin in source_zf.NameToInfo else 0
        require_free_space(final_path.parent, needed, f"save {final_path.name}")

        with zipfile.ZipFile(tmp_path, "w", allowZip64=True) as out_zf:
            for res in manifest["resources"]:
                rid = res["id"]
                dest_path = res["path"]
                size = 0
                if rid in staged:
                    direct, staged_file, _, _ = staged[rid]
                    src_path = direct or staged_file
                    if rid in streamed:
                        kind, value = streamed[rid]
                        with out_zf.open(dest_path, "w", force_zip64=True) as dst:
                            writer = _DigestWriter(dst)
                            if kind == "latent":
                                write_latent_stream(value, writer)
                            else:
                                write_image_stream(value, writer)
                            hhex, size = writer.digest.hexdigest(), writer.size
                    elif src_path is None:
                        raise MMH3FormatError(f"Internal error: no staged source for {rid}")
                    else:
                        with open(src_path, "rb") as src, out_zf.open(
                            dest_path, "w", force_zip64=True
                        ) as dst:
                            hhex, size = copy_and_hash(src, dst)
                    res.setdefault("content", {})["digest"] = "sha256:" + hhex
                    res["content"]["size"] = size
                else:
                    if source_zf is None:
                        raise MMH3FormatError(f"Resource {rid} has no payload and no source archive")
                    origin = safe_member_path(packet.origins.get(rid, res.get("path", "")))
                    try:
                        src = source_zf.open(origin, "r")
                    except KeyError as e:
                        raise MMH3FormatError(f"Source archive is missing unchanged resource {origin!r}") from e
                    with src, out_zf.open(dest_path, "w", force_zip64=True) as dst:
                        hhex, size = copy_and_hash(src, dst)
                    expected = _resource_expected_sha256(res)
                    if packet.verify_mode in ("on_access", "full") and expected is not None and hhex != expected:
                        raise MMH3IntegrityError(
                            f"Checksum mismatch while copying unchanged resource {rid}: expected {expected}, got {hhex}"
                        )
                    res.setdefault("content", {})["digest"] = "sha256:" + hhex
                    res["content"]["size"] = size

            # Representations are derived cache artifacts outside resources[].  Bind their
            # freshness token to the final source digest when the source is a resource.
            resource_by_id = {res["id"]: res for res in manifest["resources"]}
            for record in _iter_representation_records(manifest):
                target = record["target"]
                if target in resource_by_id:
                    source = resource_by_id[target]
                    content = source.get("content", {}) if isinstance(source.get("content"), dict) else {}
                    if record.get("source_revision") == content.get("revision") and content.get("digest"):
                        record["source_digest"] = content["digest"]

                rep_id = record["id"]
                if rep_id in packet.representation_payloads:
                    body, media_type, metadata = encode_representation_payload(
                        packet.representation_payloads[rep_id], record
                    )
                    record["media_type"] = media_type
                    record["metadata"] = metadata
                    record["path"] = canonical_representation_path(record)
                    record["size"] = len(body)
                    record["sha256"] = hashlib.sha256(body).hexdigest()
                    out_zf.writestr(record["path"], body, compress_type=zipfile.ZIP_STORED)
                elif record.get("path"):
                    if source_zf is None:
                        raise MMH3FormatError(
                            f"Representation {rep_id} has no in-memory payload and no source archive"
                        )
                    origin = safe_member_path(
                        packet.representation_origins.get(rep_id, record["path"])
                    )
                    try:
                        src = source_zf.open(origin, "r")
                    except KeyError as exc:
                        raise MMH3FormatError(
                            f"Source archive is missing unchanged representation {origin!r}"
                        ) from exc
                    dest_path = safe_member_path(record["path"])
                    with src, out_zf.open(dest_path, "w", force_zip64=True) as dst:
                        hhex, size = copy_and_hash(src, dst)
                    if size > MAX_REPRESENTATION_BYTES:
                        raise MMH3FormatError(
                            f"Representation {rep_id} exceeds preview safety limit ({size} bytes)"
                        )
                    expected = record.get("sha256")
                    if packet.verify_mode in ("on_access", "full") and expected is not None and hhex != expected:
                        raise MMH3IntegrityError(
                            f"Checksum mismatch while copying representation {rep_id}: expected {expected}, got {hhex}"
                        )
                    record["sha256"] = hhex
                    record["size"] = size

            manifest["updated_at"] = utc_now_iso()
            require_valid_manifest(manifest)
            validate_manifest(manifest)
            packet_bytes = json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=False).encode("utf-8")
            if len(packet_bytes) > MAX_PACKET_JSON:
                raise MMH3FormatError("packet.json exceeds the 16 MiB safety limit")
            info = zipfile.ZipInfo(PACKET_JSON)
            info.compress_type = zipfile.ZIP_DEFLATED
            out_zf.writestr(info, packet_bytes)

        if source_zf is not None:
            source_zf.close()
            source_zf = None

        # Validate the completed temporary archive before the atomic replace.
        with zipfile.ZipFile(tmp_path, "r", allowZip64=True) as check:
            check_manifest = _read_manifest(check)
            _validate_zip_members(check, check_manifest)
        _durable_replace(tmp_path, final_path)
        saved = packet.with_saved_state(manifest=manifest, source_archive=str(final_path))
        return saved, str(final_path)
    except OSError as exc:
        if exc.errno != errno.ENOSPC:
            raise
        places = []
        for place in dict.fromkeys((final_path.parent, stage_dir.parent)):
            try:
                places.append(f"{shutil.disk_usage(place).free // 2**20} MiB free in {place}")
            except OSError:
                places.append(f"free space unknown in {place}")
        raise MMH3ResourceError(
            f"Disk full while saving {final_path.name}: {'; '.join(places)}. "
            "The partial file was removed; free up space or save to another drive."
        ) from exc
    finally:
        if source_zf is not None:
            source_zf.close()
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        shutil.rmtree(stage_dir, ignore_errors=True)
