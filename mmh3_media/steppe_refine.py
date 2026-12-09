"""Optional Steppe-H3-Video passes on the video stream of a completed H3 packet."""
from dataclasses import replace

from .engine_features import context_settings, decoder_graph
from .engine_selection import select_asset
from .errors import MMH3ResourceError


_AXES = {
    "steppe_spatial_x2": (True, False),
    "steppe_temporal_x2": (False, True),
    "steppe_spatial_temporal_x2": (True, True),
}


def steppe_settings(method, model, steps, seed):
    if method not in _AXES or model not in {"4step", "base"}:
        raise MMH3ResourceError("Unknown Steppe H3 method or model")
    maximum = 4 if model == "4step" else 100
    if type(steps) is not int or not 0 <= steps <= maximum:
        raise MMH3ResourceError(f"Steppe {model} accepts 1–{maximum} steps, or 0 for the default")
    spatial, temporal = _AXES[method]
    return dict(model_name=f"steppe_h3_video_259M_{model}.safetensors", spatial=spatial,
                temporal=temporal, steps=steps or (4 if model == "4step" else 30),
                seed=seed, guidance=1.0, hff=-1.0)


def _check_backend(registry, model_name):
    from .upscaler_adapter import _input_names
    loader = registry.get("SteppeLoadUpscaler")
    upscale = registry.get("SteppeUpscaleLatent")
    if loader and upscale:
        inputs = loader.INPUT_TYPES().get("required", {})
        options = inputs.get("model_name", ([],))[0]
        if (model_name in options and {"dtype", "compile"} <= inputs.keys()
                and {"upscaler", "latent", "spatial", "temporal", "steps", "seed", "guidance", "hff"}
                <= _input_names(upscale)):
            return
    raise MMH3ResourceError(f"Install ComfyUI-Steppe 1.4.1 or newer with H3 video support for {model_name}")


def expand_steppe_refine(graph, packet, method, model, steps, preserve_audio, mask, tone_match, config):
    import nodes
    from .h3 import split_h3_av_latent, validate_h3_av_latent

    if mask is not None or tone_match:
        raise MMH3ResourceError("Steppe processes the whole video. Disconnect the mask and turn off tile tone matching.")
    if context_settings(config.get("context_windows")):
        raise MMH3ResourceError("Native H3 context windows require the full_frame refine method")
    seed = packet.manifest.get("generation", {}).get("seed", 0)
    settings = steppe_settings(method, model, steps, seed)
    model_name = settings.pop("model_name")
    _check_backend(nodes.NODE_CLASS_MAPPINGS, model_name)

    resource = packet.get_primary("latent")
    if resource is None:
        raise MMH3ResourceError("Steppe requires a primary H3 AV latent")
    joint = packet.ref(resource["id"]).materialize()
    info = validate_h3_av_latent(joint)
    if info.batch != 1:
        raise MMH3ResourceError("Steppe refinement requires a single H3 shot")
    if info.frames is None or (settings["temporal"] and info.frames < 22):
        raise MMH3ResourceError("Steppe needs H3 17n+5 frames, with at least 22 frames for temporal upscaling")
    # Delivery needs the same source audio latent. Keep a single materialization
    # when the packet came from a saved archive.
    if resource["id"] not in packet.payloads:
        packet = replace(packet, payloads={**packet.payloads, resource["id"]: joint})
    video, _ = split_h3_av_latent(joint)
    loader = graph.node("SteppeLoadUpscaler", model_name=model_name, dtype="auto", compile=False)
    enhanced = graph.node("SteppeUpscaleLatent", upscaler=loader.out(0), latent=video, **settings)

    encoder = None
    if config.get("decoder_vae_name", "Same as encoder") == "Same as encoder":
        name = select_asset("vae", config.get("video_vae_name", "Auto"), ("h3", "vae"), ("audio",))
        encoder = graph.node("VAELoader", vae_name=name).out(0)
        config = dict(config, video_vae_name=name)
    decoder = decoder_graph(graph, encoder, config)
    audio = {}
    if not preserve_audio:
        name = select_asset("vae", config.get("audio_vae_name", "Auto"), ("h3", "audio"))
        audio["audio_vae"] = graph.node("VAELoader", vae_name=name).out(0)

    temporal = settings["temporal"]
    scale = 2 if settings["spatial"] else 1
    record = dict(settings, model_name=model_name, source_frames=info.frames,
                  source_resource_id=resource["id"], source_revision=resource["content"]["revision"],
                  raw_frames=2 * info.frames - 5 if temporal else info.frames)
    packet = packet.set_extension_value("mmh3_media", "steppe", record)
    delivery = graph.node("MMH3SteppeDelivery", packet=packet, latent=enhanced.out(0), video_vae=decoder,
                          temporal=temporal, preserve_audio=preserve_audio, **audio)
    summary = (f"Steppe {model} · {settings['steps']} steps · {info.width * scale}×{info.height * scale} "
               f"· {48 if temporal else 24} FPS")
    return (delivery.out(0), delivery.out(1)), summary
