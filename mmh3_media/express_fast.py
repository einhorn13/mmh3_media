"""Host integration for the two H3 Express Fast benchmark recipes."""
from pathlib import PurePosixPath

from .errors import MMH3ResourceError


LYNNREAL_VAE = "minimax_h3_lynnreal_light_vae_int8_convrot.safetensors"
SPEED_SETTINGS = {
    "noise_policy": "coupled_full_grid", "seed_offset": 0, "ratio_mode": "steps",
    "transition_goal_1": 1, "transition_resolution_1": 0.75,
    "transition_goal_2": 0, "transition_resolution_2": 0.0,
    "transition_goal_3": 0, "transition_resolution_3": 0.0,
    "transition_goal_4": 15, "transition_resolution_4": 1.0,
}


def lynnreal_decoder(files):
    matches = [name for name in files if PurePosixPath(name.replace("\\", "/")).name == LYNNREAL_VAE]
    if len(matches) != 1:
        raise MMH3ResourceError(f"H3 Express Fast needs one {LYNNREAL_VAE} in models/vae "
                                f"(found {len(matches)}). You can also select the decoder file explicitly.")
    return matches[0]


def speed_sampler_id(registry):
    from .upscaler_adapter import _input_names
    required = {"noise", "guider", "sampler", "sigmas", "latent_image", *SPEED_SETTINGS}
    for name in ("SPEEDSamplerManual", "MiniMaxH3SPEEDSamplerManual"):
        if name in registry and required <= _input_names(registry[name]):
            return name
    raise MMH3ResourceError("H3 Express Fast needs the manual advanced sampler from ComfyUI-SPEED-Sampler. "
                            "Install or update StanLukuvka/ComfyUI-SPEED-Sampler.")
