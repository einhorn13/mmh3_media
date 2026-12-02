"""HTTP routes for the F18 runner progress panel; filesystem work stays off the event loop."""
from __future__ import annotations

import asyncio

from aiohttp import web

from .errors import DATA_ERRORS
from .routes_project import is_cross_origin_mutation
from .runner_status import list_runner_checkpoints, reopen_runner_job, request_runner_action


def register_runner_routes(routes, output_root) -> None:
    @routes.get("/mmh3_media/runners")
    async def runners(_request):
        return await runner_list()

    @routes.post("/mmh3_media/runners/rescan")
    async def rescan_runners(request):
        if is_cross_origin_mutation(request):
            return web.json_response({"error": "Cross-origin MMH3 mutation refused"}, status=403)
        return await runner_list(rescan=True)

    async def runner_list(rescan=False):
        try:
            items = await asyncio.to_thread(list_runner_checkpoints, output_root, rescan=rescan)
        except OSError as exc:
            return web.json_response({"error": str(exc)}, status=500)
        return web.json_response({"runners": items})

    @routes.post("/mmh3_media/runners/control")
    async def runner_control(request):
        if is_cross_origin_mutation(request):
            return web.json_response({"error": "Cross-origin MMH3 mutation refused"}, status=403)
        try:
            body = await request.json()
            if not isinstance(body, dict):
                raise ValueError("Request body must be a JSON object")
            action = str(body.get("action") or "")
            if action == "reopen":
                result = await asyncio.to_thread(reopen_runner_job, output_root,
                                                 str(body.get("path") or ""), str(body.get("job_id") or ""))
            else:
                result = await asyncio.to_thread(request_runner_action, output_root, str(body.get("path") or ""), action)
        except DATA_ERRORS as exc:
            return web.json_response({"error": str(exc)}, status=400)
        except OSError as exc:
            return web.json_response({"error": str(exc)}, status=500)
        return web.json_response(result)
