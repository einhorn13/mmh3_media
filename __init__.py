WEB_DIRECTORY = "./web"


async def comfy_entrypoint():
    # Keep node/API imports lazy so the format core can be tested and used by tooling
    # without importing a full ComfyUI runtime.
    from .mmh3_media.nodes import MMH3Extension
    return MMH3Extension()


__all__ = ["WEB_DIRECTORY"]
