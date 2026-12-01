"""HTTP route for the global MMH3 validation policy (Strict / Permissive)."""
from __future__ import annotations

from functools import wraps

from aiohttp import web

from .errors import DATA_ERRORS
from .routes_project import is_cross_origin_mutation
from .validation_policy import (
    POLICIES, PROMPT_POLICY_KEY, configured_policy, policy_status, set_policy, use_prompt_policy,
)


def capture_prompt_policy(request):
    """Pin a recognized per-prompt policy or the configured server default."""
    if "prompt" in request:
        extra_data = request.get("extra_data")
        if extra_data is None:
            extra_data = request["extra_data"] = {}
        if isinstance(extra_data, dict):
            requested = extra_data.get(PROMPT_POLICY_KEY)
            extra_data[PROMPT_POLICY_KEY] = requested if requested in POLICIES else configured_policy()
    return request


def _policy_for_execution(extra_data):
    policy = (extra_data or {}).get(PROMPT_POLICY_KEY)
    return policy if policy in POLICIES else configured_policy()


def register_validation_execution(server, executor_class) -> None:
    """Carry queued metadata through ComfyUI's worker and async node tasks."""
    execute = executor_class.execute_async
    if not getattr(execute, "_mmh3_validation_context", False):
        # The prompt handler owns the queue metadata. Set the context at the
        # executor boundary, before both cache lookup and node evaluation.
        @wraps(execute)
        async def wrapped(self, prompt, prompt_id, extra_data=None, *args, **kwargs):
            with use_prompt_policy(_policy_for_execution(extra_data)):
                return await execute(self, prompt, prompt_id, extra_data or {}, *args, **kwargs)

        wrapped._mmh3_validation_context = True
        executor_class.execute_async = wrapped

    server.add_on_prompt_handler(capture_prompt_policy)


async def get_validation_policy(_request):
    return web.json_response(policy_status())


async def post_validation_policy(request):
    if is_cross_origin_mutation(request):
        return web.json_response({"error": "Cross-origin MMH3 mutation refused"}, status=403)
    try:
        body = await request.json()
        if not isinstance(body, dict):
            raise ValueError("Request body must be a JSON object")
        # null returns to MMH3_VALIDATION_POLICY or the Strict default.
        if "policy" not in body:
            raise ValueError("Request body must include policy")
        set_policy(body["policy"])
    except DATA_ERRORS as exc:
        return web.json_response({"error": str(exc)}, status=400)
    return web.json_response(policy_status())


def register_validation_routes(routes) -> None:
    routes.get("/mmh3_media/validation_policy")(get_validation_policy)
    routes.post("/mmh3_media/validation_policy")(post_validation_policy)
