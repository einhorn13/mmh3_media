"""HTTP route reporting which sampling presets have their LoRA files installed."""
from __future__ import annotations

from aiohttp import web

from .sampling_presets import preset_status_table


async def preset_status(_request):
    import folder_paths  # type: ignore

    # get_filename_list is ComfyUI's own mtime-validated cache; Refresh (R) rescans.
    return web.json_response(preset_status_table(folder_paths.get_filename_list("loras")))


def register_preset_routes(routes) -> None:
    routes.get("/mmh3_media/preset_status")(preset_status)
