from __future__ import annotations

import json
import logging
from typing import Any
from .node_support import CATEGORY, MMH3, _packet, _parse_object, _resolve_save_path, folder_paths, io
from .archive import load_archive, save_archive
from .core import MMH3Media
from .errors import MMH3ResourceError
from .lora_provenance import get_generation_loras, set_generation_loras
from .lora_reapply import build_high_sigma_lora_plan, build_lora_reapply_expansion
from .media_metadata import describe_media_payload
from .serializers import infer_kind

from .errors import DATA_ERRORS
from .file_library import LATEST_OPTION, archive_options, file_selector, resolve_load_path
from .h3_resource_semantics import make_context_contract, make_reference_contract
from .constants import REFERENCE_PURPOSES
from .file_hash import sha256_file
from .resource_model import CORE_RESOURCE_ROLES, descriptor_from_media_metadata
from .resolution import _keyframe_mode


def _task_value(task: str | dict[str, Any]) -> tuple[str, dict[str, Any]]:
    value = task if isinstance(task, dict) else {"task": task}
    label = str(value.get("task") or "")
    if label == "Video (optional frames)":
        return _keyframe_mode(value.get("first_frame") is not None, value.get("last_frame") is not None), value
    if label == "References to video":
        return "ref2va", value
    raise MMH3ResourceError(f"Unsupported H3 generation task {label!r}")


def _dynamic_media(group: Any) -> list[Any]:
    if not isinstance(group, dict):
        return []
    return [group[key] for key in sorted(group, key=lambda name: int(name.rsplit("_", 1)[-1]))
            if group[key] is not None]


def _single_image(value):
    if getattr(value, "ndim", 0) == 4 and value.shape[0] > 1:
        import logging
        logging.getLogger(__name__).warning("An image input contains %s frames; using the first frame for this resource", value.shape[0])
        return value[:1]
    return value


def _require_metadata_action(field: str, action: str) -> None:
    if action not in {"keep", "set", "clear"}:
        raise MMH3ResourceError(f"Unsupported {field} action {action!r}")


def _validate_metadata_merge_patch(patch: dict[str, Any]) -> None:
    conflicts = sorted({"name", "notes", "tags"}.intersection(patch))
    generation_patch = patch.get("generation")
    if "generation" in patch and not isinstance(generation_patch, dict):
        conflicts.append("generation")
    elif isinstance(generation_patch, dict):
        conflicts.extend(
            f"generation.{key}"
            for key in sorted({"task", "prompt", "seed"}.intersection(generation_patch))
        )
    if conflicts:
        raise MMH3ResourceError(
            "custom JSON patch touches protected fields; use MMH3 Create or generation overrides for generation intent: "
            + ", ".join(conflicts)
        )


class MMH3Create(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MMH3Create",
            display_name="MMH3 Create",
            category=CATEGORY + "/Start", essentials_category="MMH3",
            description="Describe an H3 generation and attach only the inputs required by the selected task.",
            inputs=[
                io.String.Input(
                    "prompt",
                    default="",
                    multiline=True,
                    dynamic_prompts=False,
                    placeholder="Describe the shot, motion, camera, lighting and sound...",
                    tooltip="Main H3 generation prompt.",
                ),
                io.DynamicCombo.Input(
                    "task",
                    display_name="Generation type",
                    options=[
                        io.DynamicCombo.Option(
                            "Video (optional frames)",
                            [],
                        ),
                        io.DynamicCombo.Option(
                            "References to video",
                            [
                                io.Autogrow.Input(
                                    "reference_images",
                                    template=io.Autogrow.TemplatePrefix(io.Image.Input("image"), prefix="image_", min=0, max=10),
                                    optional=True,
                                    display_name="Reference images",
                                ),
                                io.Autogrow.Input(
                                    "reference_videos",
                                    template=io.Autogrow.TemplatePrefix(io.Video.Input("video"), prefix="video_", min=0, max=10),
                                    optional=True,
                                    display_name="Reference videos",
                                ),
                                io.Autogrow.Input(
                                    "reference_audios",
                                    template=io.Autogrow.TemplatePrefix(io.Audio.Input("audio"), prefix="audio_", min=0, max=10),
                                    optional=True,
                                    display_name="Reference audio",
                                ),
                            ],
                        ),
                    ],
                    tooltip="The selected task controls which media inputs are shown. Connected references are labeled <Picture 1>, <Video 1>, <Audio 1>, etc., matching prompt tags; empty slots do not consume a number.",
                ),
                io.Int.Input(
                    "seed",
                    display_name="Seed",
                    default=0,
                    min=0,
                    max=0xFFFFFFFFFFFFFFFF,
                    control_after_generate=True,
                    tooltip="Generation seed. ComfyUI can randomize or increment it after each run.",
                ),
                io.String.Input(
                    "name",
                    default="",
                    advanced=True,
                    tooltip="Optional archive label. If empty, a concise task-based name is used.",
                ),
                io.String.Input(
                    "notes",
                    default="",
                    multiline=True,
                    advanced=True,
                    placeholder="Optional notes...",
                    tooltip="Optional human note stored in the archive.",
                ),
                io.String.Input("media_json", default="[]", multiline=True, advanced=True, optional=True,
                                tooltip="Input-folder media managed by the media tray."),
                # Keep the default DynamicCombo branch socket-free: older frontends
                # create its children before creating the combo's input socket.
                io.Image.Input("first_frame", display_name="First frame", optional=True, tooltip="Video mode: optional first frame. Ignored in References mode."),
                io.Image.Input("last_frame", display_name="Last frame", optional=True, tooltip="Video mode: optional last frame. Connect either, both, or neither frame. Ignored in References mode."),
            ],
            outputs=[MMH3.Output("packet", tooltip="New in-memory packet containing the recorded intent and connected resources.")],
        )

    @classmethod
    def execute(
        cls,
        prompt: str,
        task: dict[str, Any] | str,
        seed: int,
        name: str = "",
        notes: str = "",
        first_frame: Any = None,
        last_frame: Any = None,
        media_json: str = "[]",
    ) -> io.NodeOutput:
        from .media_tray import load_tray_entry, tray_entries
        entries = tray_entries(media_json)
        label = task.get("task") if isinstance(task, dict) else task
        active = {"first_frame", "last_frame"} if label == "Video (optional frames)" else {"reference"}
        loaded = [(entry, load_tray_entry(entry, folder_paths.get_input_directory())) for entry in entries
                  if entry.get("role", "reference") in active]
        for entry, media in loaded:
            if entry.get("role") in {"first_frame", "last_frame"} and entry["kind"] == "image" and (
                    first_frame is not None if entry["role"] == "first_frame" else last_frame is not None):
                import logging
                logging.getLogger(__name__).warning("Media tray %s is ignored because that frame is already supplied", entry["role"])
            if entry.get("role") == "first_frame" and first_frame is None and entry["kind"] == "image":
                first_frame = media
            elif entry.get("role") == "last_frame" and last_frame is None and entry["kind"] == "image":
                last_frame = media
        task = dict(task) if isinstance(task, dict) else {"task": task}
        if task.get("task") == "Video (optional frames)":
            task.update(first_frame=first_frame, last_frame=last_frame)
        selected_task, task_inputs = _task_value(task)
        generation: dict[str, Any] = {"task": selected_task, "seed": int(seed)}
        if prompt:
            generation["prompt"] = prompt
        packet = MMH3Media.create(name=name.strip() or selected_task.upper(), generation=generation)
        if notes:
            packet = packet.edit_metadata(notes=notes)
        first_frame = task_inputs.get("first_frame")
        last_frame = task_inputs.get("last_frame")
        if first_frame is not None:
            first_frame = _single_image(first_frame)
            facts = describe_media_payload(first_frame, "image")
            packet = packet.put(
                first_frame, kind="image", role="context", order=0,
                descriptor=descriptor_from_media_metadata("image", facts),
                extensions={"minimax_h3": {"context": make_context_contract(usage="first_frame")}},
                tags=["first-frame"], record_history=False,
            )
        if last_frame is not None:
            last_frame = _single_image(last_frame)
            facts = describe_media_payload(last_frame, "image")
            packet = packet.put(
                last_frame, kind="image", role="context", order=1,
                descriptor=descriptor_from_media_metadata("image", facts),
                extensions={"minimax_h3": {"context": make_context_contract(usage="last_frame")}},
                tags=["last-frame"], record_history=False,
            )
        reference_order = 0
        for kind, key in (("image", "reference_images"), ("video", "reference_videos"), ("audio", "reference_audios")):
            for media in _dynamic_media(task_inputs.get(key)):
                if kind == "image":
                    media = _single_image(media)
                facts = describe_media_payload(media, kind)
                packet = packet.put(
                    media,
                    kind=kind,
                    role="reference",
                    order=reference_order,
                    descriptor=descriptor_from_media_metadata(kind, facts),
                    extensions={"minimax_h3": {"reference": make_reference_contract(kind=kind)}},
                    tags=["reference"],
                    record_history=False,
                )
                reference_order += 1
        if selected_task == "ref2va":
            from .video_reference_timeline import configure_video_reference_timing
            for entry, media in loaded:
                if entry.get("role", "reference") != "reference":
                    continue
                kind = entry["kind"]
                if kind == "image":
                    media = _single_image(media)
                purpose = entry.get("purpose", "unknown")
                facts = describe_media_payload(media, kind)
                packet, rid = packet.put_with_id(media, kind=kind, role="reference", order=reference_order,
                    descriptor=descriptor_from_media_metadata(kind, facts),
                    extensions={"minimax_h3": {"reference": make_reference_contract(kind=kind, purposes=[purpose])}},
                    name=str(entry.get("name") or ""), tags=["reference"], record_history=False)
                if kind == "video" and entry.get("timing") == "follow_timeline":
                    packet = configure_video_reference_timing(packet, rid, "follow_timeline", 0.0)
                reference_order += 1
        return io.NodeOutput(packet)

    @classmethod
    def fingerprint_inputs(cls, media_json="[]", **_kwargs):
        from .media_tray import tray_fingerprint
        return tray_fingerprint(media_json, folder_paths.get_input_directory())


class MMH3Load(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MMH3Load",
            display_name="MMH3 Load",
            category=CATEGORY + "/Start", essentials_category="MMH3",
            description="Load packet.json and the ZIP directory only. Heavy media/latents remain lazy.",
            inputs=[
                io.Combo.Input(
                    "file",
                    options=archive_options(),
                    tooltip="Archives in ComfyUI input/output; press R (Refresh) to rescan. (latest) opens the newest .mmh3 "
                            "in output (Project Manager folders excluded) and is re-resolved on every Run: after a graph "
                            "that saves, the next Run loads that new save, so an Edit -> Save graph edits its own last "
                            "result. Choose the file itself to repeat an edit on the same source. The console logs "
                            "which file (latest) opened.",
                ),
                io.Combo.Input("verify", options=["on_access", "manifest", "full"], default="on_access", advanced=True),
                io.String.Input(
                    "path_override",
                    default="",
                    advanced=True,
                    tooltip="Optional absolute/local path for automation. The file selector is ignored when set.",
                ),
            ],
            outputs=[MMH3.Output("packet")],
        )

    @classmethod
    def execute(cls, file: str, verify: str, path_override: str) -> io.NodeOutput:
        path = resolve_load_path(file, path_override)
        if file == LATEST_OPTION and not (path_override and path_override.strip()):
            logging.getLogger(__name__).info("MMH3 Load (latest): %s", path)
        return io.NodeOutput(load_archive(path, verify=verify))

    @classmethod
    def fingerprint_inputs(cls, file: str, verify: str, path_override: str):
        try:
            path = resolve_load_path(file, path_override)
            if path.name == "current.mmh3" and path.parent.parent.name == "mmh3_projects":
                from .project_review import build_project_review_state
                stat = path.stat()
                return (str(path), stat.st_mtime_ns, stat.st_size,
                        build_project_review_state(load_archive(path, verify="manifest")).state_digest, verify)
            stat = path.stat()
            return (str(path), stat.st_mtime_ns, stat.st_size, verify)
        except (*DATA_ERRORS, OSError):
            return (file, path_override, verify, "missing")


class MMH3Save(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MMH3Save",
            display_name="MMH3 Save",
            category=CATEGORY + "/Generate", essentials_category="MMH3",
            description="Save a self-contained MMH3 archive with image/video previews. Existing media are byte-copied when possible.",
            inputs=[
                MMH3.Input("packet"),
                io.String.Input(
                    "filename_prefix",
                    display_name="Filename",
                    default="mmh3/MMH3",
                    tooltip="Output-relative folder and filename. Extension is added automatically; existing names get a numeric suffix unless overwrite is enabled.",
                ),
                io.Combo.Input(
                    "target",
                    options=["output", "source (in-place)"],
                    default="output",
                    advanced=True,
                    tooltip="Output creates an archive. Source replaces the original file, ignores Filename and requires overwrite.",
                ),
                io.Boolean.Input(
                    "overwrite",
                    default=False,
                    advanced=True,
                    tooltip="Allow replacing an existing archive at the resolved path. Keep off for safer iterative work.",
                ),
            ],
            outputs=[MMH3.Output("packet"), io.String.Output("path")],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, packet, filename_prefix: str, target: str, overwrite: bool) -> io.NodeOutput:
        saved, saved_path, card = save_archive_result(packet, filename_prefix, target, overwrite)
        return io.NodeOutput(saved, saved_path, ui=card)


def save_archive_result(packet, filename_prefix: str, target: str = "output", overwrite: bool = False):
    """Write the archive; return (packet, path, archive-card UI) shared by both save nodes."""
    packet = _packet(packet)
    path = _resolve_save_path(packet, filename_prefix, target, overwrite)
    saved, saved_path = save_archive(packet, path)
    segment = saved.manifest.get("extensions", {}).get("mmh3_media", {}).get("segment_plan") or {}
    return saved, saved_path, {
        "text": [str(saved_path)],
        "mmh3_saved": [{"file": file_selector(saved_path), "path": str(saved_path), "size_bytes": path.stat().st_size,
                        "segment_state": segment.get("state")}],
    }


class MMH3AddReference(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MMH3AddReference", display_name="MMH3 Add Reference", category=CATEGORY + "/References",
            description="Add an image, video or audio reference to a packet. Its position is chosen automatically.",
            inputs=[
                MMH3.Input("packet"),
                io.MultiType.Input("resource", types=[io.Image, io.Video, io.Audio],
                                   tooltip="Connect an image, video or audio to add it as a reference."),
                io.Combo.Input("purpose", options=list(REFERENCE_PURPOSES), default="unknown", advanced=True,
                               tooltip="Optional classification for reference filtering presets."),
                io.String.Input("name", default="", advanced=True, tooltip="Optional name stored in the packet."),
                io.String.Input("tags", default="", advanced=True, tooltip="Comma-separated resource tags. Blank uses 'reference'."),
            ],
            outputs=[MMH3.Output("packet"), io.String.Output("resource_id", tooltip="Connect to reference settings when needed.")],
        )

    @classmethod
    def execute(cls, packet, resource, purpose: str = "unknown", name: str = "", tags: str = "") -> io.NodeOutput:
        packet = _packet(packet)
        kind = infer_kind(resource)
        if kind not in {"image", "video", "audio"}:
            raise MMH3ResourceError("A reference must be an image, video or audio")
        if kind == "image":
            resource = _single_image(resource)
        if purpose not in REFERENCE_PURPOSES:
            raise MMH3ResourceError(f"Unsupported reference purpose {purpose!r}")
        facts = describe_media_payload(resource, kind)
        out, rid = packet.put_with_id(
            resource, kind=kind, role="reference",
            descriptor=descriptor_from_media_metadata(kind, facts),
            extensions={"minimax_h3": {"reference": make_reference_contract(kind=kind, purposes=[purpose])}},
            name=name, tags=[tag.strip() for tag in tags.split(",") if tag.strip()] or ["reference"],
        )
        return io.NodeOutput(out, rid)


class MMH3Put(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MMH3Put", display_name="MMH3 Put · Advanced", category=CATEGORY + "/Advanced",
            description="Advanced resource editor. To add an H3 reference, use MMH3 Add Reference.",
            inputs=[
                MMH3.Input("packet"),
                io.MultiType.Input("resource", types=[io.Latent, io.Image, io.Video, io.Audio, io.Mask]),
                io.Combo.Input("role", options=list(CORE_RESOURCE_ROLES), default="auxiliary",
                               tooltip="How the packet uses this resource. Choose reference for H3 prompt references; auxiliary stores general-purpose media."),
                io.Int.Input("order", display_name="Resource order (0-based)", default=-1, min=-1, max=9999,
                             advanced=True, tooltip="Stored order. -1 appends a new reference or keeps its order when replacing by ID. Other resources remain unordered."),
                io.Combo.Input("mode", options=["add", "upsert", "replace"], default="add", advanced=True,
                               tooltip="Add creates a resource; replace requires a matching resource; upsert replaces a match or adds a new one."),
                io.Boolean.Input(
                    "primary",
                    default=False,
                    advanced=True,
                    tooltip=(
                        "For video/audio/image/latent/mask, atomically replace and bind the primary resource. "
                        "When enabled, role/order/mode are ignored and the resource is stored as auxiliary with no order."
                    ),
                ),
                io.String.Input("resource_id", default="", advanced=True, tooltip="Required for deterministic replace; blank lets MMH3 select by role/kind/order for upsert."),
                io.String.Input("name", default="", advanced=True),
                io.String.Input("tags", default="", advanced=True, tooltip="Comma-separated canonical tags."),
                io.String.Input("descriptor_json", default="", multiline=True, advanced=True,
                                tooltip="Optional JSON object overriding detected media metadata; leave blank to detect it automatically."),
                io.String.Input("extensions_json", default="", multiline=True, advanced=True,
                                tooltip="Optional JSON object with resource-specific extensions. Leave blank for automatic reference settings."),
            ],
            outputs=[MMH3.Output("packet"), io.String.Output("resource_id")],
        )

    @classmethod
    def execute(cls, packet, resource, role: str, order: int, mode: str, primary: bool, resource_id: str, name: str, tags: str, descriptor_json: str, extensions_json: str) -> io.NodeOutput:
        packet = _packet(packet)
        resource_id = resource_id.strip()
        order = None if int(order) < 0 else int(order)
        kind = infer_kind(resource)
        observed = descriptor_from_media_metadata(kind, describe_media_payload(resource, kind))
        supplied = _parse_object(descriptor_json, "descriptor_json")
        observed.update(supplied)
        extensions = _parse_object(extensions_json, "extensions_json")
        if not primary and role == "reference" and kind in {"image", "video", "audio"}:
            from copy import deepcopy
            existing = None
            if resource_id:
                existing = packet.get_by_id(resource_id)
            elif mode in {"replace", "upsert"} and order is not None:
                existing = next((ref.descriptor for ref in packet.filter_resource_refs(role=role)
                                 if ref.descriptor.get("kind") == kind
                                 and ref.descriptor.get("order") == order), None)
            old_extensions = (existing or {}).get("extensions", {})
            if not extensions_json.strip():
                extensions = deepcopy(old_extensions)
            h3 = extensions.setdefault("minimax_h3", {})
            if not isinstance(h3, dict):
                raise MMH3ResourceError("extensions.minimax_h3 must be an object")
            if "reference" not in h3:
                old_h3 = old_extensions.get("minimax_h3", {})
                old_reference = old_h3.get("reference") if isinstance(old_h3, dict) else None
                h3["reference"] = (deepcopy(old_reference)
                                   if old_reference is not None and existing.get("kind") == kind
                                   and existing.get("role") == role
                                   else make_reference_contract(kind=kind))
        parsed_tags = [item.strip() for item in tags.split(",") if item.strip()]
        if primary:
            out, rid = packet.put_primary(
                resource, kind=kind, resource_id=resource_id, name=name, tags=parsed_tags,
                descriptor=observed, extensions=extensions,
            )
        else:
            out, rid = packet.put_with_id(
                resource, kind=kind, role=role, order=order, mode=mode,
                resource_id=resource_id, name=name, tags=parsed_tags, descriptor=observed, extensions=extensions,
            )
        return io.NodeOutput(out, rid)


class MMH3Remove(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MMH3Remove", display_name="MMH3 Remove", category=CATEGORY + "/References",
            description="Remove one resource and its derived caches. Numbered resources in the same role are compacted from zero; unordered resources and other roles keep their order. Save to write a clean archive.",
            inputs=[
                MMH3.Input("packet"),
                io.Combo.Input("role", options=list(CORE_RESOURCE_ROLES), default="auxiliary"),
                io.Int.Input("order", display_name="Resource order (0-based)", default=-1, min=-1, max=9999,
                             tooltip="Stored order, not a prompt tag. -1 selects an unordered resource. Use resource_id when several resources match."),
                io.String.Input("resource_id", default="", advanced=True, tooltip="If set, overrides role/order."),
                io.Combo.Input("missing", options=["error", "ignore"], default="error", advanced=True),
            ], outputs=[MMH3.Output("packet")],
        )

    @classmethod
    def execute(cls, packet, role: str, order: int, resource_id: str, missing: str) -> io.NodeOutput:
        return io.NodeOutput(_packet(packet).remove(
            role=role, order=None if int(order) < 0 else int(order), resource_id=resource_id.strip(), missing=missing
        ))


class MMH3Metadata(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MMH3Metadata",
            display_name="MMH3 Metadata",
            category=CATEGORY + "/References",
            description="Edit packet name, tags, notes and advanced descriptive metadata without changing generation intent or media resources.",
            inputs=[
                MMH3.Input("packet"),
                io.String.Input("name", default="", tooltip="New packet name. Blank keeps the current name."),
                io.Combo.Input(
                    "tags_action",
                    options=["keep", "set", "clear"],
                    default="keep",
                    advanced=True,
                    tooltip="Keep, replace or clear packet-level tags.",
                ),
                io.String.Input(
                    "tags",
                    default="",
                    advanced=True,
                    tooltip="Comma-separated packet tags. Applied only when tags action is set.",
                ),
                io.Combo.Input(
                    "notes_action",
                    options=["keep", "set", "clear"],
                    default="keep",
                    advanced=True,
                    tooltip="Keep, replace or clear the human-readable packet note.",
                ),
                io.String.Input(
                    "notes",
                    default="",
                    multiline=True,
                    advanced=True,
                    placeholder="Your comment here...",
                    tooltip="Creator/user comment. Applied only when notes_action is set.",
                ),
                io.String.Input(
                    "custom_json_merge_patch",
                    default="",
                    multiline=True,
                    advanced=True,
                    tooltip="Advanced RFC 7396-style patch for descriptive or measured geometry/timing metadata. Name, tags, notes and generation task/prompt/seed are protected.",
                ),
            ],
            outputs=[MMH3.Output("packet", tooltip="Packet with updated metadata and unchanged media resources.")],
        )

    @classmethod
    def execute(
        cls,
        packet,
        name: str,
        tags_action: str,
        tags: str,
        notes_action: str,
        notes: str,
        custom_json_merge_patch: str,
    ) -> io.NodeOutput:
        patch = _parse_object(custom_json_merge_patch, "custom_json_merge_patch") if custom_json_merge_patch.strip() else None
        for field, action in (
            ("tags", tags_action),
            ("notes", notes_action),
        ):
            _require_metadata_action(field, action)
        if patch:
            _validate_metadata_merge_patch(patch)

        out = _packet(packet).edit_metadata(
            name=name,
            notes=(None if notes_action == "keep" else ("" if notes_action == "clear" else notes)),
        )
        if tags_action == "set":
            out = out.edit_metadata(tags=tags)
            if not tags.strip():
                out = out.edit_metadata(merge_patch_json={"tags": []})
        elif tags_action == "clear":
            out = out.edit_metadata(merge_patch_json={"tags": []})
        if patch:
            out = out.edit_metadata(merge_patch_json=patch)
        return io.NodeOutput(out)


class MMH3H3RefineLoRAs(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="MMH3H3RefineLoRAs",
            display_name="MMH3 H3 Refine Source LoRAs",
            category=CATEGORY + "/Advanced",
            description=(
                "Reapply the packet's recorded source-generation LoRAs to standard MODEL/CLIP outputs "
                "in exact order before high-sigma refine. Missing/unknown overrides are explicit; hash mismatch blocks."
            ),
            inputs=[
                MMH3.Input("packet"),
                io.Model.Input("model"),
                io.Clip.Input("clip"),
                io.Combo.Input("unknown_policy", options=["error", "continue_without_source_loras"], default="error"),
                io.Combo.Input("missing_policy", options=["error", "skip_missing"], default="error"),
                io.Combo.Input("acceleration_policy", options=["preserve", "drop"], default="preserve", optional=True, advanced=True,
                               tooltip="drop removes source Turbo/PDD/FastH3 acceleration adapters but preserves creative/style/content LoRAs. Required when changing to a trajectory-owning architecture such as VDN."),
                io.String.Input("turbo_loras_json", display_name="LoRAs", default="", optional=True, force_input=True),
            ],
            outputs=[
                io.Model.Output("model"),
                io.Clip.Output("clip"),
                io.Int.Output("applied_count"),
                io.String.Output("summary"),
                io.String.Output("process_info_json"),
                io.String.Output("applied_loras_json"),
            ],
            enable_expand=True,
        )

    @classmethod
    def execute(
        cls,
        packet,
        model,
        clip,
        unknown_policy: str,
        missing_policy: str,
        acceleration_policy: str = "preserve",
        turbo_loras_json: str = "",
    ) -> io.NodeOutput:
        packet = _packet(packet)
        from .upscale_overrides import drop_upscale_acceleration_loras
        if acceleration_policy not in {"preserve", "drop"}:
            raise MMH3ResourceError(f"Unknown acceleration_policy {acceleration_policy!r}")
        if acceleration_policy == "drop":
            packet = drop_upscale_acceleration_loras(packet)
        from .turbo_loras import parse_turbo_loras, replace_source_turbo_loras, turbo_lora_mode
        selection = parse_turbo_loras(turbo_loras_json)
        if selection is not None:
            if acceleration_policy != "preserve":
                raise MMH3ResourceError("Use either Load LoRAs or acceleration_policy=drop, not both")
            packet = replace_source_turbo_loras(packet, selection, extension=turbo_lora_mode(turbo_loras_json) == "extension")
        selected_names = {e["name"] for e in selection or []}
        recorded = get_generation_loras(packet) or ()
        wanted_hash_names = {
            entry["name"]
            for entry in recorded
            if entry.get("reapply_for_high_sigma", True) and entry.get("sha256")
        }
        inventory: dict[str, str | None] = {}
        for catalog_name in folder_paths.get_filename_list("loras"):
            normalized = str(catalog_name).replace("\\", "/")
            digest = None
            if normalized in wanted_hash_names or normalized in selected_names:
                full = folder_paths.get_full_path("loras", catalog_name)
                if full:
                    digest = sha256_file(full)
            inventory[normalized] = digest
        if selection is not None:
            unavailable = [name for name in selected_names if not inventory.get(name)]
            if unavailable:
                raise MMH3ResourceError("Selected Turbo LoRA files are unavailable: " + ", ".join(unavailable))
            packet = set_generation_loras(packet, [
                {**entry, "sha256": inventory[entry["name"]]} if entry["name"] in selected_names and not entry.get("sha256") else entry
                for entry in get_generation_loras(packet) or ()])
        plan = build_high_sigma_lora_plan(
            packet,
            lora_inventory=inventory,
            allow_unknown=unknown_policy == "continue_without_source_loras",
            allow_missing=missing_policy == "skip_missing",
        )
        if not plan.ready:
            details = "; ".join(item.message for item in plan.diagnostics if item.severity == "error")
            raise MMH3ResourceError(f"{plan.summary()}: {details}")
        expansion = build_lora_reapply_expansion(plan, model=model, clip=clip)
        info = plan.to_dict()
        info["operation"] = "high_sigma_refine_lora_reapply"
        if selection is not None:
            info["turbo_loras_override"] = json.loads(turbo_loras_json)
        info['acceleration_policy'] = acceleration_policy
        applied_loras = [
            {key: value for key, value in entry.items() if key != "source_index"}
            for entry in plan.applied
        ]
        summary = plan.summary()
        return io.NodeOutput(
            expansion.model,
            expansion.clip,
            len(plan.applied),
            summary,
            json.dumps(info, ensure_ascii=False, indent=2),
            json.dumps(applied_loras, ensure_ascii=False, indent=2),
            expand=expansion.graph,
        )
