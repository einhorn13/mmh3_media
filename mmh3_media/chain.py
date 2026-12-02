from __future__ import annotations

import hashlib
import re
import uuid
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any, Mapping

import torch

from .core import MMH3Media
from .errors import MMH3ResourceError
from .util import deep_copy_json, json_dumps_canonical, utc_now_iso
from .h3_resource_semantics import find_context_resource
from .chain_drift import (
    SUGGESTED_AUDIO_DRIFT_THRESHOLD, audio_drift_warning, latent_audio_stats, latent_video_stats,
    pcm_active_ticks, scene_drift, scene_root,
)
from .constants import AUDIO_LATENT_FPS


CHAIN_VERSION = 1
_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,120}$")
KEYSTONE_TAG = "chain-keystone"
KEYSTONE_CONTRACT = "mmh3_chain_keystone_v1"


@dataclass(frozen=True)
class ChainValidation:
    ready: bool
    chain_id: str
    head_segment_id: str
    active_segments: int
    invalidated_segments: int
    should_reanchor: bool
    reasons: tuple[str, ...] = ()
    drift: float | None = None
    drift_threshold: float | None = None
    audio_drift: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ready": self.ready,
            "contract": "mmh3_chain_v1",
            "chain_id": self.chain_id,
            "head_segment_id": self.head_segment_id,
            "active_segments": self.active_segments,
            "invalidated_segments": self.invalidated_segments,
            "should_reanchor": self.should_reanchor,
            "drift": self.drift,
            "drift_threshold": self.drift_threshold,
            "audio_drift": self.audio_drift,
            "audio_drift_threshold": SUGGESTED_AUDIO_DRIFT_THRESHOLD,
            "audio_drift_warning": audio_drift_warning(self.audio_drift),
            "reasons": list(self.reasons),
        }

    def summary(self) -> str:
        status = "READY" if self.ready else "BLOCKED"
        suffix = f" · drift={self.drift:.3f}" if self.drift is not None else ""
        suffix += f"/{self.drift_threshold:g}" if self.drift is not None and self.drift_threshold else ""
        suffix += f" · voice drift={self.audio_drift:.3f}" if self.audio_drift is not None else ""
        suffix += " · re-anchor recommended" if self.should_reanchor else ""
        warning = audio_drift_warning(self.audio_drift)
        suffix += f" · {warning}" if warning else ""
        return (
            f"{status} · F04 chain {self.chain_id or '(missing)'} · "
            f"active={self.active_segments} invalidated={self.invalidated_segments}{suffix}"
        )


@dataclass(frozen=True)
class ChainCommitResult:
    packet: MMH3Media
    segment_id: str
    scene_id: str
    revision: int
    filename_prefix: str
    validation: ChainValidation


@dataclass(frozen=True)
class ChainRerollImpact:
    target_segment_id: str
    current_revision: int
    invalidated_segment_ids: tuple[str, ...]


def _reroll_target_and_descendants(chain: dict[str, Any], target_segment_id: str):
    """One owner for chain-v1 invalidation: active segments after the target index."""
    target_segment_id = _clean_id(target_segment_id, label="target_segment_id")
    target = next((item for item in chain["segments"] if item.get("segment_id") == target_segment_id), None)
    if target is None:
        raise MMH3ResourceError(f"Reroll target {target_segment_id!r} does not exist")
    if target.get("status") != "active":
        raise MMH3ResourceError(f"Reroll target {target_segment_id!r} is not active")
    affected = tuple(item["segment_id"] for item in chain["segments"]
                     if item["index"] > target["index"] and item.get("status") == "active")
    return target, affected


def _state_of(chain: dict[str, Any], segment_id: str) -> str:
    """Recorded state fingerprint of a segment, or of the chain root for ""."""
    item = (next((s for s in chain["segments"] if s.get("segment_id") == segment_id), None) if segment_id
            else chain.get("root_state"))
    return str((item or {}).get("packet_state_fingerprint") or "")


def restorable_continuations(chain: dict[str, Any], segment_id: str) -> tuple[str, ...]:
    """Invalidated segments that continue exactly the current state of ``segment_id``.

    A segment qualifies only when its recorded ``parent_state`` (the parent fingerprint
    at its commit) equals the parent's current one and it is the only such child; the
    walk then continues from it. Legacy records without ``parent_state`` never qualify.
    """
    restored, current = [], segment_id
    while True:
        state = _state_of(chain, current)
        children = [s for s in chain["segments"] if s.get("status") == "invalidated"
                    and (s.get("parent_segment_id") or "") == current and state and s.get("parent_state") == state]
        if len(children) != 1:
            return tuple(restored)
        current = children[0]["segment_id"]
        restored.append(current)


def restore_continuations(chain: dict[str, Any], segment_ids: tuple[str, ...]) -> dict[str, Any]:
    """Copy of ``chain`` with ``segment_ids`` active again and the head on the last of them."""
    chain = deep_copy_json(chain)
    by_id = {s["segment_id"]: s for s in chain["segments"]}
    for segment_id in segment_ids:
        segment = by_id[segment_id]
        segment["status"] = "active"
        segment.pop("invalidated_by", None)
        segment.pop("invalidated_at", None)
    if segment_ids:
        chain["head_segment_id"] = segment_ids[-1]
        chain["active_scene_id"] = by_id[segment_ids[-1]]["scene_id"]
    return chain


def carry_restored_keystone(packet: MMH3Media) -> MMH3Media:
    """Re-point a restored head's keystone at its scene root's new revision of the same state.

    Switching a scene root back gives it a new revision with the fingerprint of the
    revision the keystone slot was taken from; any other mismatch stays stale.
    """
    resource = _keystone_resource(packet)
    record = _keystone_record(resource)
    root = scene_root(_chain_from_packet(packet)["segments"], record.get("scene_id"))
    if root is None or root["segment_id"] != record.get("segment_id") or root.get("revision") == record.get("segment_revision"):
        return packet
    states = {item.get("revision"): item.get("packet_state_fingerprint") for item in root.get("superseded_revisions", [])}
    if states.get(record.get("segment_revision")) != root.get("packet_state_fingerprint"):
        return packet
    extensions = deep_copy_json(resource["extensions"])
    extensions["mmh3_media"]["chain_keystone"]["segment_revision"] = root["revision"]
    return packet.update_resource(resource["id"], extensions=extensions, record_history=False)


def inspect_chain_reroll(packet: MMH3Media, *, target_segment_id: str) -> ChainRerollImpact:
    """Inspect exactly the invalidation set used by commit_chain_segment, without I/O."""
    report = validate_chain(packet, require_head_state=True)
    if not report.ready:
        raise MMH3ResourceError("Cannot inspect invalid chain: " + "; ".join(report.reasons))
    chain = _chain_from_packet(packet)
    target, affected = _reroll_target_and_descendants(chain, target_segment_id)
    revision = target.get("revision")
    if type(revision) is not int or revision < 1:
        raise MMH3ResourceError("Invalid reroll target revision")
    return ChainRerollImpact(target["segment_id"], revision, affected)


@dataclass(frozen=True)
class RerollSourceValidation:
    ready: bool
    target_segment_id: str
    expected_parent_segment_id: str
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "ready": self.ready,
            "contract": "mmh3_chain_reroll_source_v1",
            "target_segment_id": self.target_segment_id,
            "expected_parent_segment_id": self.expected_parent_segment_id,
            "reasons": list(self.reasons),
        }


def _clean_id(value: str, *, label: str) -> str:
    value = str(value or "").strip()
    if not _ID_RE.fullmatch(value):
        raise MMH3ResourceError(
            f"{label} must contain only letters, digits, '.', '_' or '-' and be at most 120 characters"
        )
    return value


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex}"


def _derived_id(prefix: str, *parts: Any) -> str:
    seed = ":".join(str(part) for part in parts)
    return f"{prefix}_{uuid.uuid5(uuid.NAMESPACE_URL, seed).hex}"


def _chain_from_packet(packet: MMH3Media) -> dict[str, Any] | None:
    namespace = packet.manifest.get("extensions", {}).get("mmh3_media")
    if not isinstance(namespace, dict):
        return None
    chain = namespace.get("chain")
    return deep_copy_json(chain) if isinstance(chain, dict) else None


def _packet_state_fingerprint(packet: MMH3Media, output_resource_ids: dict[str, str]) -> str:
    resources: list[dict[str, Any]] = []
    for role, resource_id in sorted(output_resource_ids.items()):
        descriptor = packet.get_by_id(resource_id)
        if descriptor is None:
            raise MMH3ResourceError(
                f"Last process output {role} points to missing resource {resource_id!r}"
            )
        resources.append(
            {
                "role": role,
                "id": resource_id,
                "kind": descriptor.get("kind"),
                "revision": (descriptor.get("content") or {}).get("revision"),
            }
        )
    payload = {
        "packet_id": packet.manifest["id"],
        "generation": packet.manifest.get("generation", {}),
        "resources": resources,
    }
    return hashlib.sha256(json_dumps_canonical(payload).encode("utf-8")).hexdigest()


def _last_process(packet: MMH3Media) -> dict[str, Any]:
    namespace = packet.manifest.get("extensions", {}).get("mmh3_media")
    process = namespace.get("last_process") if isinstance(namespace, dict) else None
    if not isinstance(process, dict):
        raise MMH3ResourceError("F04 segment commit requires extensions.mmh3_media.last_process")
    outputs = process.get("output_resource_ids")
    if not isinstance(outputs, dict) or not outputs:
        raise MMH3ResourceError("F04 segment commit requires last_process output_resource_ids")
    if not all(isinstance(key, str) and isinstance(value, str) for key, value in outputs.items()):
        raise MMH3ResourceError("last_process output_resource_ids must be a string map")
    return deep_copy_json(process)


def _primary_resource_ids(packet: MMH3Media) -> dict[str, str]:
    output: dict[str, str] = {}
    for kind in ("latent", "video", "audio"):
        descriptor = packet.get_primary(kind)
        if descriptor is not None:
            output[kind] = descriptor["id"]
    for usage in ("first_frame", "last_frame"):
        descriptor = find_context_resource(packet, usage)
        if descriptor is not None:
            output[usage] = descriptor["id"]
    return output


def _safe_archive_prefix(value: str) -> str:
    normalized = str(value).strip().replace("\\", "/")
    path = PurePosixPath(normalized)
    if (
        not normalized
        or path.is_absolute()
        or ".." in path.parts
        or any(part in {"", "."} for part in path.parts)
        or ":" in path.parts[0]
    ):
        raise MMH3ResourceError("archive_prefix must be a safe portable relative path")
    if path.suffix.lower() == ".mmh3":
        path = path.with_suffix("")
    return path.as_posix()


def start_chain(
    packet: MMH3Media,
    *,
    name: str = "",
    chain_id: str = "",
    scene_id: str = "",
    reanchor_every_segments: int = 4,
    reanchor_drift_threshold: float | None = None,
) -> MMH3Media:
    if not isinstance(packet, MMH3Media):
        raise MMH3ResourceError("Expected an MMH3_MEDIA packet")
    existing = _chain_from_packet(packet)
    if existing is not None:
        report = validate_chain(packet, require_head_state=False)
        if not report.ready:
            raise MMH3ResourceError("Existing chain manifest is invalid: " + "; ".join(report.reasons))
        return packet
    reanchor_every_segments = int(reanchor_every_segments)
    if reanchor_every_segments < 1:
        raise MMH3ResourceError("reanchor_every_segments must be at least one")
    if reanchor_drift_threshold is not None:
        reanchor_drift_threshold = float(reanchor_drift_threshold)
        if not reanchor_drift_threshold > 0:
            raise MMH3ResourceError("reanchor_drift_threshold must be positive; omit it to only record drift")
    resolved_chain_id = _clean_id(chain_id, label="chain_id") if chain_id else _new_id("chain")
    resolved_scene_id = (
        _clean_id(scene_id, label="scene_id")
        if scene_id
        else _derived_id("scene", resolved_chain_id, 0)
    )
    chain = {
        "version": CHAIN_VERSION,
        "chain_id": resolved_chain_id,
        "name": str(name or packet.manifest.get("name") or "untitled chain"),
        "active_scene_id": resolved_scene_id,
        "head_segment_id": "",
        "policy": {
            "reanchor_every_segments": reanchor_every_segments,
            "primary_payload_retention": "latest_packet_only",
            "prior_segment_retention": "manifest_and_archive_reference",
        },
        "segments": [],
    }
    if reanchor_drift_threshold is not None:
        # Opt-in: measured head drift then replaces the segment counter.
        chain["policy"]["reanchor_drift_threshold"] = reanchor_drift_threshold
    root_outputs = _primary_resource_ids(packet)
    if root_outputs:
        chain["root_state"] = {
            "packet_manifest_id": packet.manifest["id"],
            "output_resource_ids": root_outputs,
            "packet_state_fingerprint": _packet_state_fingerprint(packet, root_outputs),
        }
    return packet.set_extension_value("mmh3_media", "chain", chain).record_operation(
        "chain_start", chain_id=resolved_chain_id, scene_id=resolved_scene_id
    )


def _default_archive_prefix(chain_id: str, scene_id: str, segment_id: str, revision: int) -> str:
    return f"mmh3/chains/{chain_id}/{scene_id}/{segment_id}_r{revision:03d}"


def validate_chain(packet: MMH3Media, *, require_head_state: bool = True) -> ChainValidation:
    if not isinstance(packet, MMH3Media):
        raise MMH3ResourceError("Expected an MMH3_MEDIA packet")
    chain = _chain_from_packet(packet)
    if chain is None:
        return ChainValidation(False, "", "", 0, 0, False, ("Packet has no chain manifest.",))
    reasons: list[str] = []
    if chain.get("version") != CHAIN_VERSION:
        reasons.append(f"Unsupported chain version {chain.get('version')!r}.")
    chain_id = str(chain.get("chain_id") or "")
    try:
        _clean_id(chain_id, label="chain_id")
        _clean_id(str(chain.get("active_scene_id") or ""), label="active_scene_id")
    except MMH3ResourceError as exc:
        reasons.append(str(exc))
    segments = chain.get("segments")
    if not isinstance(segments, list):
        segments = []
        reasons.append("chain.segments must be an array.")
    ids: set[str] = set()
    indexes: set[int] = set()
    by_id: dict[str, dict[str, Any]] = {}
    for item in segments:
        if not isinstance(item, dict):
            reasons.append("Every chain segment must be an object.")
            continue
        segment_id = str(item.get("segment_id") or "")
        try:
            _clean_id(segment_id, label="segment_id")
        except MMH3ResourceError as exc:
            reasons.append(str(exc))
        if segment_id in ids:
            reasons.append(f"Duplicate segment_id {segment_id!r}.")
        ids.add(segment_id)
        by_id[segment_id] = item
        index = item.get("index")
        if not isinstance(index, int) or isinstance(index, bool) or index < 0:
            reasons.append(f"Segment {segment_id!r} has invalid index.")
        elif index in indexes:
            reasons.append(f"Duplicate segment index {index}.")
        else:
            indexes.add(index)
        if item.get("status") not in {"active", "invalidated"}:
            reasons.append(f"Segment {segment_id!r} has invalid status.")
        parent = item.get("parent_segment_id")
        if parent and parent not in ids:
            reasons.append(f"Segment {segment_id!r} parent is missing or not earlier in the chain.")
    head = str(chain.get("head_segment_id") or "")
    if head:
        head_item = by_id.get(head)
        if head_item is None:
            reasons.append("head_segment_id does not exist.")
        elif head_item.get("status") != "active":
            reasons.append("head_segment_id is not active.")
        elif require_head_state:
            outputs = head_item.get("output_resource_ids")
            if not isinstance(outputs, dict):
                reasons.append("Head segment has no output_resource_ids.")
            else:
                try:
                    actual = _packet_state_fingerprint(packet, outputs)
                    if actual != head_item.get("packet_state_fingerprint"):
                        reasons.append("Current packet resources do not match the recorded chain head state.")
                except MMH3ResourceError as exc:
                    reasons.append(str(exc))
    elif segments:
        reasons.append("Non-empty chain has no head_segment_id.")

    active = [item for item in segments if isinstance(item, dict) and item.get("status") == "active"]
    invalidated = [item for item in segments if isinstance(item, dict) and item.get("status") == "invalidated"]
    policy = chain.get("policy") if isinstance(chain.get("policy"), dict) else {}
    interval = policy.get("reanchor_every_segments", 4)
    try:
        interval = max(1, int(interval))
    except (TypeError, ValueError):
        interval = 4
        reasons.append("reanchor_every_segments is invalid.")
    threshold = policy.get("reanchor_drift_threshold")
    if threshold is not None:
        try:
            threshold = float(threshold)
            if not threshold > 0:
                raise ValueError
        except (TypeError, ValueError):
            threshold = None
            reasons.append("reanchor_drift_threshold is invalid.")
    drift = (by_id.get(head) or {}).get("drift") if head else None
    drift = float(drift) if isinstance(drift, (int, float)) and not isinstance(drift, bool) else None
    if threshold is not None and drift is not None:
        # Opt-in policy: measured head drift replaces the segment counter.
        should_reanchor = drift >= threshold
    else:
        since_reanchor = 0
        for item in reversed(active):
            if item.get("handover") == "reanchor":
                break
            since_reanchor += 1
        should_reanchor = bool(active) and since_reanchor >= interval
    audio_drift = (by_id.get(head) or {}).get("audio_drift") if head else None
    audio_drift = (float(audio_drift) if isinstance(audio_drift, (int, float)) and not isinstance(audio_drift, bool)
                   else None)
    return ChainValidation(
        not reasons,
        chain_id,
        head,
        len(active),
        len(invalidated),
        should_reanchor,
        tuple(reasons),
        drift,
        threshold,
        audio_drift,
    )


def validate_reroll_source(
    chain_packet: MMH3Media,
    source_packet: MMH3Media,
    *,
    target_segment_id: str,
) -> RerollSourceValidation:
    target_segment_id = _clean_id(target_segment_id, label="target_segment_id")
    chain_report = validate_chain(chain_packet, require_head_state=True)
    reasons = list(chain_report.reasons)
    chain = _chain_from_packet(chain_packet)
    if chain is None:
        reasons.append("Authoritative packet has no chain manifest.")
        return RerollSourceValidation(False, target_segment_id, "", tuple(reasons))
    target = next(
        (item for item in chain.get("segments", []) if item.get("segment_id") == target_segment_id),
        None,
    )
    if target is None:
        reasons.append(f"Reroll target {target_segment_id!r} does not exist.")
        return RerollSourceValidation(False, target_segment_id, "", tuple(reasons))
    if target.get("status") != "active":
        reasons.append(f"Reroll target {target_segment_id!r} is not active.")
    parent_id = str(target.get("parent_segment_id") or "")
    if parent_id:
        expected = next(
            (item for item in chain.get("segments", []) if item.get("segment_id") == parent_id),
            None,
        )
    else:
        expected = chain.get("root_state")
    if not isinstance(expected, dict):
        reasons.append("The target parent/root state is not recorded in the chain manifest.")
    else:
        outputs = expected.get("output_resource_ids")
        if not isinstance(outputs, dict):
            reasons.append("The target parent/root state has no output_resource_ids.")
        else:
            try:
                actual = _packet_state_fingerprint(source_packet, outputs)
                if actual != expected.get("packet_state_fingerprint"):
                    reasons.append("Selected reroll source packet does not match the target parent state.")
            except MMH3ResourceError as exc:
                reasons.append(str(exc))
    return RerollSourceValidation(not reasons, target_segment_id, parent_id, tuple(reasons))


def _primary_h3_parts(packet: MMH3Media) -> tuple[list[torch.Tensor] | None, dict[str, Any] | None]:
    """[video, audio] parts of the primary latent when it is a sampler H3 latent."""
    from .h3 import nested_parts
    from .h3_contract import h3_latent_contract_from_resource

    resource = packet.get_primary("latent")
    if resource is None:
        return None, None
    try:
        if h3_latent_contract_from_resource(resource).get("origin") != "sampler_output":
            return None, resource
    except MMH3ResourceError:
        return None, resource
    return nested_parts(packet.ref(resource["id"]).materialize()["samples"]), resource


def _primary_h3_video(packet: MMH3Media) -> tuple[torch.Tensor | None, dict[str, Any] | None]:
    """Video part of the primary latent when it is a sampler H3 latent."""
    parts, resource = _primary_h3_parts(packet)
    return (parts[0] if parts else None), resource


def _voice_stats(packet: MMH3Media, parts: list[torch.Tensor]) -> dict[str, Any] | None:
    """Voice statistics of the audio latent; silence is masked out by the primary PCM when it spans the same ticks."""
    audio = parts[1] if len(parts) > 1 else None
    if not isinstance(audio, torch.Tensor) or audio.ndim != 4:
        return None
    ticks = int(audio.shape[-1])
    active = None
    pcm_resource = packet.get_primary("audio")
    if pcm_resource is not None:
        try:
            pcm = packet.ref(pcm_resource["id"]).materialize()
            waveform, rate = pcm["waveform"], int(pcm["sample_rate"])
            if abs(int(waveform.shape[-1]) * AUDIO_LATENT_FPS / rate - ticks) <= 1.0:
                active = pcm_active_ticks(waveform, rate, ticks)
        except (MMH3ResourceError, KeyError, TypeError, ValueError, AttributeError):
            active = None
    return latent_audio_stats(audio, active)


def _keystone_resource(packet: MMH3Media) -> dict[str, Any] | None:
    return next((item for item in packet.resources() if KEYSTONE_TAG in (item.get("tags") or [])), None)


def _keystone_record(resource: dict[str, Any] | None) -> dict[str, Any]:
    extensions = (resource or {}).get("extensions")
    record = (extensions.get("mmh3_media") or {}).get("chain_keystone") if isinstance(extensions, dict) else None
    return record if isinstance(record, dict) else {}


def _record_scene_measurements(packet: MMH3Media, chain: dict[str, Any], segment: dict[str, Any]) -> MMH3Media:
    """Record the drift of the accepted segment; a scene root also keeps its statistics and keystone slot.

    The packet holds at most one keystone resource: the root slot of the scene it belongs to.
    """
    root = segment.get("scene_index") == 0
    for key in ("latent_stats", "drift", "audio_latent_stats", "audio_drift"):
        segment.pop(key, None)
    existing = _keystone_resource(packet)
    parts, resource = _primary_h3_parts(packet)
    video = parts[0] if parts else None
    if video is None:
        if root and existing is not None:
            # A stale keystone of the previous scene must not anchor this one.
            packet = packet.remove(resource_id=existing["id"], record_history=False)
        return packet
    stats = latent_video_stats(video)
    drift = scene_drift(chain["segments"], segment, stats)
    if drift is not None:
        segment["drift"] = drift
    root_voice = None if root else (scene_root(chain["segments"], segment.get("scene_id")) or {}).get("audio_latent_stats")
    # Without root voice statistics there is nothing to compare: skip the PCM read entirely.
    voice = _voice_stats(packet, parts) if root or isinstance(root_voice, Mapping) else None
    # Root and segment must mask silence the same way (PCM vs. every tick), or the distance mixes both.
    comparable = root or (voice is not None and root_voice.get("active_source") == voice.get("active_source"))
    audio_drift = scene_drift(chain["segments"], segment, voice, key="audio_latent_stats") if voice and comparable else None
    if audio_drift is not None:
        segment["audio_drift"] = audio_drift
    if not root:
        return packet
    segment["latent_stats"] = stats
    if voice is not None:
        segment["audio_latent_stats"] = voice
    record = {
        "contract": KEYSTONE_CONTRACT,
        "chain_id": chain["chain_id"],
        "scene_id": segment["scene_id"],
        "segment_id": segment["segment_id"],
        "segment_revision": segment["revision"],
        "source_latent_resource_id": resource["id"],
        "source_latent_revision": (resource.get("content") or {}).get("revision"),
    }
    packet, _ = packet.put_with_id(
        {"samples": video[:1, :, :1].detach().to("cpu").clone()}, kind="latent", role="auxiliary",
        name="Chain keystone", tags=[KEYSTONE_TAG], extensions={"mmh3_media": {"chain_keystone": record}},
        mode="replace" if existing is not None else "add",
        resource_id=existing["id"] if existing is not None else "", record_history=False,
    )
    return packet


def chain_keystone(packet: MMH3Media) -> tuple[torch.Tensor, dict[str, Any]]:
    """First video-latent slot [1,C,1,H,W] of the scene root the next continuation extends.

    That scene is the scene of the prepared segment's parent (Reroll) or of the chain head.
    Before any accepted segment the source itself is the root. Pass the result to
    ``build_h3_continuation_handover(keystone_video=..., keystone_info=...)``. Only this
    call reads the stored slot.
    """
    if not isinstance(packet, MMH3Media):
        raise MMH3ResourceError("Expected an MMH3_MEDIA packet")
    chain = _chain_from_packet(packet)
    segments = [item for item in (chain or {}).get("segments") or [] if isinstance(item, dict)]
    if not segments:
        video, resource = _primary_h3_video(packet)
        if video is None:
            raise MMH3ResourceError("Keystone needs a source with a sampler H3 latent; turn Keystone off")
        return video[:1, :, :1].detach().clone(), {
            "source": "source_latent",
            "latent_resource_id": resource["id"],
            "latent_revision": (resource.get("content") or {}).get("revision"),
        }
    namespace = packet.manifest.get("extensions", {}).get("mmh3_media") or {}
    plan = namespace.get("segment_plan") if isinstance(namespace.get("segment_plan"), dict) else {}
    parent_id = str(plan.get("parent_segment_id") or "") if plan.get("state") == "draft" else ""
    parent_id = parent_id or str(chain.get("head_segment_id") or "")
    parent = next((item for item in segments if item.get("segment_id") == parent_id), None)
    root = scene_root(segments, parent.get("scene_id")) if parent is not None else None
    if root is None:
        raise MMH3ResourceError("Keystone: the continued segment has no active scene root; turn Keystone off")
    resource = _keystone_resource(packet)
    record = _keystone_record(resource)
    if resource is None or "latent_stats" not in root:
        raise MMH3ResourceError(
            "Keystone: the scene root has no stored sampler H3 latent slot; turn Keystone off or start a new scene"
        )
    if (record.get("segment_id"), record.get("segment_revision")) != (root["segment_id"], root.get("revision")):
        raise MMH3ResourceError("Keystone of the chain root is stale; continue from the accepted chain head")
    return packet.ref(resource["id"]).materialize()["samples"], {
        "source": "chain_root",
        "scene_id": record["scene_id"],
        "segment_id": record["segment_id"],
        "segment_revision": record["segment_revision"],
        "resource_id": resource["id"],
        "revision": (resource.get("content") or {}).get("revision"),
    }


def commit_chain_segment(
    packet: MMH3Media,
    *,
    action: str = "append",
    target_segment_id: str = "",
    archive_prefix: str = "",
    chain_packet: MMH3Media | None = None,
) -> ChainCommitResult:
    if action not in {"append", "reroll", "reanchor"}:
        raise MMH3ResourceError("Chain action must be append, reroll or reanchor")
    ledger_packet = chain_packet if chain_packet is not None else packet
    ledger_packet = start_chain(ledger_packet)
    validation = validate_chain(ledger_packet, require_head_state=chain_packet is not None)
    if not validation.ready:
        raise MMH3ResourceError("Cannot commit invalid chain: " + "; ".join(validation.reasons))
    if action == "reroll" and chain_packet is None:
        raise MMH3ResourceError(
            "Reroll commit requires the authoritative chain_packet separately from the regenerated result packet"
        )
    chain = _chain_from_packet(ledger_packet)
    assert chain is not None
    packet = packet.set_extension_value("mmh3_media", "chain", chain)
    process = _last_process(packet)
    outputs = process["output_resource_ids"]
    fingerprint = _packet_state_fingerprint(packet, outputs)
    segments = chain["segments"]
    now = utc_now_iso()

    if action == "reroll":
        target, invalidated_ids = _reroll_target_and_descendants(chain, target_segment_id)
        invalidated_id_set = set(invalidated_ids)
        target_segment_id = target["segment_id"]
        old_revision = {
            key: deep_copy_json(target.get(key))
            for key in (
                "revision",
                "packet_state_fingerprint",
                "output_resource_ids",
                "operation",
                "mode",
                "archive_prefix",
                "parent_state",
                "updated_at",
            )
        }
        target.setdefault("superseded_revisions", []).append(old_revision)
        revision = int(target.get("revision", 1)) + 1
        scene_id = target["scene_id"]
        for item in segments:
            if item["segment_id"] in invalidated_id_set:
                item["status"] = "invalidated"
                item["invalidated_by"] = target_segment_id
                item["invalidated_at"] = now
        segment = target
        handover = target.get("handover", "continuation")
    else:
        revision = 1
        next_index = max((int(item.get("index", -1)) for item in segments), default=-1) + 1
        if action == "reanchor":
            scene_ordinal = len({item.get("scene_id") for item in segments})
            scene_id = _derived_id("scene", chain["chain_id"], scene_ordinal)
            chain["active_scene_id"] = scene_id
            scene_index = 0
            handover = "reanchor"
        else:
            scene_id = chain["active_scene_id"]
            scene_index = 1 + max(
                (int(item.get("scene_index", -1)) for item in segments if item.get("scene_id") == scene_id),
                default=-1,
            )
            handover = "initial" if not segments else "continuation"
        target_segment_id = _derived_id("seg", chain["chain_id"], scene_id, next_index)
        segment = {
            "segment_id": target_segment_id,
            "scene_id": scene_id,
            "index": next_index,
            "scene_index": scene_index,
            "parent_segment_id": chain.get("head_segment_id") or "",
            "created_at": now,
            "superseded_revisions": [],
        }
        segments.append(segment)

    resolved_prefix = _safe_archive_prefix(
        archive_prefix
        or _default_archive_prefix(chain["chain_id"], scene_id, target_segment_id, revision)
    )
    segment.update(
        {
            "revision": revision,
            "status": "active",
            "handover": handover,
            "packet_manifest_id": packet.manifest["id"],
            "packet_state_fingerprint": fingerprint,
            "operation": str(process.get("operation") or ""),
            "mode": str(process.get("mode") or ""),
            "output_resource_ids": deep_copy_json(outputs),
            "archive_prefix": resolved_prefix,
            # The exact parent state this result continues; lets a reverted parent take it back.
            "parent_state": _state_of(chain, segment.get("parent_segment_id") or ""),
            "updated_at": now,
        }
    )
    segment.pop("invalidated_by", None)
    segment.pop("invalidated_at", None)
    packet = _record_scene_measurements(packet, chain, segment)
    chain["head_segment_id"] = target_segment_id
    chain["active_scene_id"] = scene_id
    out = packet.set_extension_value("mmh3_media", "chain", chain).record_operation(
        "chain_segment_commit",
        chain_id=chain["chain_id"],
        scene_id=scene_id,
        segment_id=target_segment_id,
        revision=revision,
        action=action,
        invalidated_segment_ids=[
            item["segment_id"]
            for item in segments
            if item.get("status") == "invalidated" and item.get("invalidated_by") == target_segment_id
        ],
        archive_prefix=resolved_prefix,
    )
    final_validation = validate_chain(out, require_head_state=True)
    if not final_validation.ready:
        raise MMH3ResourceError("Committed chain failed validation: " + "; ".join(final_validation.reasons))
    return ChainCommitResult(
        out,
        target_segment_id,
        scene_id,
        revision,
        resolved_prefix,
        final_validation,
    )
