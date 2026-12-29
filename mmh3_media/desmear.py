"""Optional HyRo34 motion repair. The expanded time grid stays inside the graph."""
from dataclasses import replace

from .anyflow2 import require_generation
from .control_contract import get_control_configuration
from .engine_features import context_settings, decoder_graph
from .engine_selection import resolve_engine_assets
from .errors import MMH3ResourceError
from .h3 import split_h3_av_latent, validate_h3_av_latent
from .steppe_delivery import deliver_frames
from .upscaler_adapter import _input_names

CHECKPOINT = "minimax_h3_temporal_upscaler_4x_desmear_v3_bf16.safetensors"
MODE = "auto_adaptive_4x (1x/2x/3x/4x)"
BACKEND = {
    "MiniMaxH3TemporalUpscaler": {"samples", "conditioning", "checkpoint", "motion_mode", "four_x_method", "spatial_scale"},
    "MiniMaxH3CropMotionWindow": {"samples", "conditioning", "handle_blocks"},
    "MiniMaxH3UpscaleSchedule": {"model", "samples", "scheduler", "skip_if_unmasked", "total_steps", "inject"},
    "MiniMaxH3DMADReNoiseSampler": {"s_noise"},
    "MiniMaxH3MergeMotionWindow": {"full_samples", "sampled_crop", "stitch_plan"},
    "MiniMaxH3TemporalVAEDecode": {"samples", "vae", "hold_map", "unload_models_first"},
}


def expand_desmear(graph, packet, preserve_audio, mask, tone_match, config):
    import folder_paths
    import nodes

    require_generation(config, "Refine")
    control = get_control_configuration(packet)
    if mask is not None or tone_match or context_settings(config.get("context_windows")) or (control and control.strength):
        raise MMH3ResourceError("De-smear uses its own motion mask and window. Disable mask, tone match, Control and context windows.")
    for name, required in BACKEND.items():
        if not required <= _input_names(nodes.NODE_CLASS_MAPPINGS.get(name)):
            raise MMH3ResourceError(f"Install HyRo34 Minimax-H3-Temporal-Latent-Upscaler v3 and restart ComfyUI. Missing or incompatible {name}")
    if CHECKPOINT not in folder_paths.get_filename_list("h3_temporal_models"):
        raise MMH3ResourceError(f"Install BobMcoy CC BY-NC 4.0 weights in models/h3_temporal_models/{CHECKPOINT}")
    source = packet.primary("latent")
    if source is None:
        raise MMH3ResourceError("De-smear requires a saved joint H3 latent")
    joint = source.materialize()
    info = validate_h3_av_latent(joint)
    if info.batch != 1 or info.frames is None or info.frames < 22:
        raise MMH3ResourceError("De-smear needs one H3 shot of 17n+5 frames, at least 22 frames")
    if source.resource_id not in packet.payloads:
        packet = replace(packet, payloads={**packet.payloads, source.resource_id: joint})

    family = "ref2va" if packet.manifest.get("generation", {}).get("task") == "ref2va" else "fl2va"
    assets = resolve_engine_assets(config, family)
    node = graph.node
    vae = node("VAELoader", vae_name=assets["video_vae_name"]).out(0)
    audio_vae = node("VAELoader", vae_name=assets["audio_vae_name"]).out(0)
    decoder = decoder_graph(graph, vae, dict(config, **assets))
    model = node("UNETLoader", unet_name=assets["checkpoint"], weight_dtype="default")
    clip = node("CLIPLoader", clip_name=assets["clip_name"], type="minimax", device="default")
    loras = node("MMH3H3RefineLoRAs", packet=packet, model=model.out(0), clip=clip.out(0),
                 unknown_policy="error", missing_policy="error", acceleration_policy="preserve")
    cond = node("MMH3H3AutoCondition", packet=packet, clip=loras.out(1), video_vae=vae, audio_vae=audio_vae,
                prompt_override="", seed_override=-1, reuse_video_reference_window=True,
                width_override=info.width, height_override=info.height, frames_override=info.frames)
    # Only the joint tensor: a stored noise_mask (audio lock) must not steer the motion mask.
    up = node("MiniMaxH3TemporalUpscaler", samples={"samples": joint["samples"]}, conditioning=cond.out(0), checkpoint=CHECKPOINT,
              motion_mode=MODE, spatial_scale=1.0, four_x_method="native_4x")
    crop = node("MiniMaxH3CropMotionWindow", samples=up.out(0), conditioning=up.out(1), handle_blocks=1)
    schedule = node("MiniMaxH3UpscaleSchedule", model=loras.out(0), samples=crop.out(0),
                    scheduler="distilled_2step", total_steps=12, inject=0.42, skip_if_unmasked=True)
    sample = node("SamplerCustomAdvanced", latent_image=crop.out(0), sigmas=schedule.out(0),
                  noise=node("RandomNoise", noise_seed=cond.out(2)).out(0),
                  guider=node("BasicGuider", model=loras.out(0), conditioning=crop.out(1)).out(0),
                  sampler=node("MiniMaxH3DMADReNoiseSampler", s_noise=1.0).out(0))
    merged = node("MiniMaxH3MergeMotionWindow", full_samples=up.out(0), sampled_crop=sample.out(0),
                  stitch_plan=crop.out(2))
    decoded = node("MiniMaxH3TemporalVAEDecode", samples=merged.out(0), vae=decoder, hold_map=up.out(2),
                   unload_models_first=False)
    result = node("MMH3DesmearDelivery", packet=packet, images=decoded.out(0), video_vae=decoder,
                  audio_vae=audio_vae, preserve_audio=preserve_audio, hold_map=up.out(2),
                  stitch_plan=crop.out(2), sigmas=schedule.out(0), checkpoint=assets["checkpoint"],
                  loras_json=loras.out(5))
    return (result.out(0), result.out(1)), f"De-smear v3 · {info.frames} frames · 24 FPS · CC BY-NC 4.0"


def deliver_desmear(packet, images, preserve_audio, decode_audio, make_video, record):
    joint = packet.primary("latent").materialize()
    info = validate_h3_av_latent(joint)
    if images.ndim == 5 and images.shape[0] == 1:
        images = images[0]
    if tuple(images.shape) != (info.frames, info.height, info.width, 3) or len(record["holds"]) != info.frames:
        raise MMH3ResourceError("De-smear decode must restore the original frame count and resolution")
    _, audio = split_h3_av_latent(joint)
    return deliver_frames(packet, info, images, audio, preserve_audio, decode_audio, make_video,
                          fps=24, result_latent=None, process={"desmear": record}, operation="desmear_v3")
