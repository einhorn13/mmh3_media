"""Thin ComfyUI HTTP adapter; blocking archive work stays off the event loop."""
import asyncio
import os
from urllib.parse import urlsplit

from aiohttp import web

from .errors import DATA_ERRORS, MMH3Error
from .project_actions import ProjectPublicationBusy, ProjectStateConflict
from .project_manager import ProjectManager
from .archive import load_archive, materialize_resource_file
from .compare import compare_takes
from .project_frame_timing import video_frame_timing
from .archive_preview import read_archive_preview
from .project_storage import empty_trash, move_candidate, storage_report, trash_rejected
from .project_timeline import project_timeline, assembly_preview, export_project, export_path, segment_media_path
from . import studio_projects


def is_cross_origin_mutation(request) -> bool:
    """Reject cross-origin mutations, including form POSTs; same-origin fetch sends JSON.

    Compare only host:port, like ComfyUI's own origin middleware. Behind a TLS
    reverse proxy aiohttp sees ``http`` while the browser sends an ``https`` Origin,
    so a scheme comparison would reject every legitimate same-site request.
    """
    if request.content_type != "application/json":
        return True
    origin = request.headers.get("Origin")
    if not origin:
        return False
    try:
        origin_host = urlsplit(origin).netloc
    except ValueError:
        return True
    return not origin_host or origin_host.casefold() != str(request.host or "").casefold()


def register_project_routes(routes, input_root, output_root):
    manager = ProjectManager(input_root, output_root)
    slots = asyncio.Semaphore(2)
    scoring, scores = asyncio.Semaphore(1), {}

    async def call(fn, *args, **kwargs):
        async with slots:
            return await asyncio.to_thread(fn, *args, **kwargs)

    async def write(fn, *args, **kwargs):
        # Project writers wait up to 30 s for the project lock in their thread; they skip the
        # read slots so previews and state polls are not queued behind a waiting writer.
        return await asyncio.to_thread(fn, *args, **kwargs)

    cross_origin = is_cross_origin_mutation

    @routes.get("/mmh3_media/projects")
    async def projects(request):
        projects = await call(manager.list_projects)
        projects.extend(await call(studio_projects.list_projects, output_root))
        return web.json_response(projects, headers={"Cache-Control": "no-store"})

    @routes.post("/mmh3_media/project")
    async def action(request):
        if cross_origin(request):
            return web.json_response({"error": "Same-origin JSON request required"}, status=403)
        try:
            body = await request.json()
            if not isinstance(body, dict):
                raise ValueError("Expected a JSON object")
            operation, project_id = body.get("action"), body.get("project_id")
            expected = body.get("expected_state_digest")
            if isinstance(project_id, str) and project_id.startswith("studio::"):
                if operation == "state":
                    result = await call(studio_projects.state, output_root, project_id)
                elif operation == "studio_edit":
                    result = await call(studio_projects.edit, output_root, project_id, expected,
                        body.get("job_id"), body.get("prompt"), body.get("duration"), body.get("references"))
                elif operation in {"studio_accept", "studio_reroll"}:
                    result = await call(studio_projects.review, output_root, project_id, expected,
                        body.get("job_id"), operation.removeprefix("studio_"), body.get("candidate_id", ""))
                elif operation == "studio_shot_list":
                    result = await call(studio_projects.paste_shot_list, output_root, project_id, expected, body.get("text"))
                else:
                    raise ValueError("This action is unavailable for a Studio project")
            elif operation == "create":
                result = await call(manager.create, body.get("file"))
            elif operation == "state":
                result = await call(manager.state, project_id)
            elif operation == "add":
                result = await write(manager.add_candidate, project_id, body.get("file"), expected)
            elif operation in {"select", "reject"}:
                result = await write(manager.choose, project_id, body.get("candidate_id"), expected, operation)
            elif operation == "annotate":
                result = await write(manager.annotate, project_id, body.get("candidate_id"), expected,
                    body.get("rating", 0), body.get("note", ""))
            elif operation == "impact":
                result = await call(manager.impact, project_id, body.get("candidate_id"), expected)
            elif operation == "accept":
                result = await write(manager.accept, project_id, body.get("candidate_id"), expected, body.get("operation_id"))
            elif operation == "handoff":
                result = await call(manager.handoff, project_id, expected, body.get("target_segment_id", ""),
                    body.get("parent_file", ""), body.get("prompts", ""), body.get("seed", 0))
            elif operation == "branch_preview":
                result = await call(manager.branch_preview, project_id, expected,
                    body.get("candidate_id", ""), body.get("source_file", ""))
            elif operation == "branch":
                result = await write(manager.branch, project_id, expected, body.get("source_sha256"),
                    body.get("operation_id"), body.get("candidate_id", ""), body.get("source_file", ""), body.get("name", ""))
            elif operation == "repair_preview":
                result = await call(manager.repair_preview, project_id, expected, body)
            elif operation == "storage":
                result = await call(storage_report, manager, project_id)
            elif operation == "timeline":
                result = await call(project_timeline, manager, project_id)
            elif operation == "attach_segment":
                result = await write(manager.attach_segment, project_id, body.get("file"), expected)
            elif operation == "assembly_preview":
                result = await call(assembly_preview, manager, project_id, expected)
            elif operation == "export":
                result = await write(export_project, manager, project_id, expected, body.get("assembly_digest"),
                    editor_package=body.get("editor_package") is True, subtitles=body.get("subtitles") is True)
            elif operation == "snapshot":
                result = await write(manager.snapshot, project_id, expected)
            elif operation in {"trash", "restore"}:
                result = await write(move_candidate, manager, project_id, body.get("candidate_id"), expected,
                    body.get("storage_digest"), restore=operation == "restore")
            elif operation == "trash_rejected":
                result = await write(trash_rejected, manager, project_id, expected, body.get("storage_digest"))
            elif operation == "empty_trash":
                # Permanent: only the take IDs the user confirmed, against the inventory they saw.
                result = await write(empty_trash, manager, project_id, body.get("candidate_ids"), expected,
                    body.get("storage_digest"))
            else:
                raise ValueError("Unknown project action")
            return web.json_response(result, headers={"Cache-Control": "no-store"})
        except (ProjectStateConflict, ProjectPublicationBusy) as exc:
            return web.json_response({"error": str(exc)}, status=409)
        except (MMH3Error, ValueError, TypeError, KeyError) as exc:
            return web.json_response({"error": str(exc)}, status=400)
        except OSError:
            return web.json_response({"error": "Project archive could not be read or written"}, status=400)

    @routes.get("/mmh3_media/project_media")
    async def media(request):
        try:
            project_id, candidate_id = request.query.get("project_id"), request.query.get("candidate_id")
            segment_id = request.query.get("segment_id")
            path = (await call(manager.candidate, project_id, candidate_id) if candidate_id else
                    await call(segment_media_path, manager, project_id, segment_id) if segment_id else
                    await call(manager.current, project_id))
            kind = request.query.get("kind")
            if kind in ("video", "audio", "timing"):
                def saved_media():
                    packet = load_archive(path, verify="on_access")
                    resource = packet.get_primary("audio" if kind == "audio" else "video")
                    if resource is None:
                        raise ValueError("No saved media of the requested kind")
                    media_path = materialize_resource_file(packet, resource)
                    if kind == "timing":
                        timing = video_frame_timing(media_path)
                        timing["separate_audio"] = packet.get_primary("audio") is not None
                        return timing
                    return media_path
                result = await call(saved_media)
                if kind == "timing":
                    return web.json_response(result, headers={"Cache-Control": "no-store"})
                # Cache files carry a per-kind whitelisted suffix; nosniff keeps the browser on it.
                return web.FileResponse(result, headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})
            data, mime, _ = await call(read_archive_preview, path)
            return web.Response(body=data, content_type=mime,
                                headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})
        except (*DATA_ERRORS, OSError):
            return web.json_response({"error": "Preview unavailable; no generation or decoding was performed"}, status=404)

    @routes.get("/mmh3_media/project_compare")
    async def compare(request):
        """Review scores of two takes; computed only when a comparison is opened."""
        try:
            query, project_id = request.query, request.query.get("project_id")

            async def take_path(side):
                candidate_id, segment_id = query.get(side + "_candidate_id"), query.get(side + "_segment_id")
                return (await call(manager.candidate, project_id, candidate_id) if candidate_id else
                        await call(segment_media_path, manager, project_id, segment_id) if segment_id else
                        await call(manager.current, project_id))

            paths = [await take_path("a"), await take_path("b")]
            # A take archive changes only by replacement, so path+mtime+size names its scores.
            stats = [await call(os.stat, p) for p in paths]
            key = tuple((str(p), s.st_mtime_ns, s.st_size) for p, s in zip(paths, stats))
            result = scores.get(key)
            if result is None:
                # One scoring at a time and outside the I/O slots: decoding two takes takes
                # seconds and must not queue the comparison's own media requests behind it.
                async with scoring:
                    result = scores.get(key)  # an identical request may have finished meanwhile
                    if result is None:
                        result = await asyncio.to_thread(
                            lambda: compare_takes(*(load_archive(p, verify="on_access") for p in paths)))
                        scores[key] = result
                        while len(scores) > 16:
                            scores.pop(next(iter(scores)))
            return web.json_response(result, headers={"Cache-Control": "no-store"})
        except (*DATA_ERRORS, OSError):
            return web.json_response({"error": "Take scores unavailable"}, status=404)

    @routes.get("/mmh3_media/studio_reference")
    async def studio_reference(request):
        try:
            content = await call(studio_projects.reference_thumbnail, output_root, request.query.get("project_id"), request.query.get("key"))
            return web.Response(body=content, content_type="image/png", headers={"Cache-Control": "no-store"})
        except (*DATA_ERRORS, OSError):
            return web.json_response({"error": "Reference thumbnail unavailable"}, status=404)

    @routes.get("/mmh3_media/project_export")
    async def download(request):
        try:
            path = await call(export_path, manager, request.query.get("project_id"), request.query.get("export_id"))
            return web.FileResponse(path, headers={"Content-Disposition": 'attachment; filename="final.mp4"', "Cache-Control": "no-store"})
        except (*DATA_ERRORS, OSError):
            return web.json_response({"error": "Export unavailable"}, status=404)

    @routes.get("/mmh3_media/project_snapshot")
    async def snapshot(request):
        try:
            path = await call(manager.snapshot_path, request.query.get("project_id"), request.query.get("snapshot_id"))
            return web.FileResponse(path, headers={"Content-Disposition": 'attachment; filename="project.mmh3"', "Cache-Control": "no-store"})
        except (*DATA_ERRORS, OSError):
            return web.json_response({"error": "Snapshot unavailable"}, status=404)

    @routes.get("/mmh3_media/conditioning_memory")
    async def memory_stats(request):
        from .conditioning_reuse import conditioning_memory
        return web.json_response(conditioning_memory.stats(), headers={"Cache-Control": "no-store"})

    @routes.post("/mmh3_media/conditioning_memory")
    async def clear_memory(request):
        if cross_origin(request):
            return web.json_response({"error": "Same-origin JSON request required"}, status=403)
        from .conditioning_reuse import conditioning_memory
        conditioning_memory.clear()
        return web.json_response(conditioning_memory.stats(), headers={"Cache-Control": "no-store"})
