"""HTTP routes for browsing MMH3 archives in ComfyUI input/output.

Every handler resolves a safe ``area::path`` selector (or ``(latest)``) and runs
archive I/O in a worker thread behind a small semaphore so the event loop never blocks on ZIP reads.
"""
from __future__ import annotations

import asyncio

from aiohttp import web

from .archive import get_representation_bytes, load_archive_manifest
from .archive_preview import build_archive_card, read_archive_preview
from .errors import DATA_ERRORS, MMH3ResourceError
from .file_library import batch_media_options, resolve_load_path
from .preview import preview_info
from .representations import representation_is_fresh

_preview_slots = asyncio.Semaphore(2)


def archive_resource_info(path, resource_id):
    return preview_info(load_archive_manifest(path), target=resource_id)


def archive_representation(path, representation_id):
    packet = load_archive_manifest(path)
    record = packet.get_representation(representation_id)
    if record is None or not representation_is_fresh(packet, record):
        raise MMH3ResourceError("Representation is missing or stale")
    return get_representation_bytes(packet, record), str(record.get("media_type") or "application/octet-stream")


async def _off_loop(fn, *args):
    async with _preview_slots:
        return await asyncio.to_thread(fn, *args)


async def _on_selected(request, fn, *args):
    """Run ``fn(path, *args)`` off the loop; resolving ``(latest)`` reads the disk too."""
    selector = str(request.query.get("file") or "")
    return await _off_loop(lambda: fn(resolve_load_path(selector, ""), *args))


def _required(request, name):
    value = str(request.query.get(name) or "").strip()
    if not value:
        raise MMH3ResourceError(f"{name} is required")
    return value


# Types the browser may render inline from the ComfyUI origin. Anything else in a foreign
# archive's manifest (text/html, image/svg+xml, ...) could run script with that origin.
INLINE_MEDIA_TYPES = frozenset({
    "image/png", "image/jpeg", "image/webp", "application/json", "video/mp4", "audio/wav",
})


def _binary(body, media_type):
    media = str(media_type or "").split(";", 1)[0].strip().lower()
    headers = {"Cache-Control": "private, max-age=60", "X-Content-Type-Options": "nosniff"}
    if media not in INLINE_MEDIA_TYPES:
        media = "application/octet-stream"
        headers["Content-Disposition"] = "attachment"
    return web.Response(body=body, content_type=media, headers=headers)


async def batch_files(_request):
    return web.json_response(await _off_loop(batch_media_options))


async def file_info(request):
    """Return a bounded manifest-only card for one safe input/output selector value."""
    try:
        return web.json_response(await _on_selected(request, build_archive_card))
    except DATA_ERRORS as exc:
        return web.json_response({"error": str(exc)}, status=400)
    except OSError:
        return web.json_response({"error": "The selected MMH3 archive could not be read"}, status=400)


async def file_preview(request):
    """Serve cached images or CPU source thumbnails off the server's event loop."""
    try:
        body, media_type, _resource_id = await _on_selected(
            request, read_archive_preview, request.query.get("representation_id"), request.query.get("resource_id"),
        )
        return _binary(body, media_type)
    except DATA_ERRORS as exc:
        return web.json_response({"error": str(exc)}, status=404)
    except OSError:
        return web.json_response({"error": "The selected MMH3 preview could not be read"}, status=404)


async def file_resource_info(request):
    """Return descriptor-first preview info for one archived resource, without payload I/O."""
    try:
        resource_id = _required(request, "resource_id")
        return web.json_response(await _on_selected(request, archive_resource_info, resource_id))
    except DATA_ERRORS as exc:
        return web.json_response({"error": str(exc)}, status=400)
    except OSError:
        return web.json_response({"error": "The selected MMH3 archive could not be read"}, status=400)


async def file_representation(request):
    """Serve one explicitly selected fresh cached representation; never execute the graph."""
    try:
        representation_id = _required(request, "representation_id")
        body, media_type = await _on_selected(request, archive_representation, representation_id)
        return _binary(body, media_type)
    except DATA_ERRORS as exc:
        return web.json_response({"error": str(exc)}, status=404)
    except OSError:
        return web.json_response({"error": "The selected MMH3 representation could not be read"}, status=404)


def register_file_routes(routes) -> None:
    routes.get("/mmh3_media/batch_files")(batch_files)
    routes.get("/mmh3_media/file_info")(file_info)
    routes.get("/mmh3_media/file_preview")(file_preview)
    routes.get("/mmh3_media/file_resource_info")(file_resource_info)
    routes.get("/mmh3_media/file_representation")(file_representation)
