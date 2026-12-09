"""Single-shot Ref2VA motion outpainting with a protected guide panel."""
from __future__ import annotations

import math
import torch
from torch.nn import functional as F

from .errors import MMH3ResourceError
from .node_support import CATEGORY, io
from .h3 import make_nested_tensor, nested_parts
from .nodes_editing import require_joint_masks
from .nodes_f01 import _ENGINE_TOOLTIP, _EngineInput, _build_engine, _sample
from .engine_selection import parse_engine_config


class MMH3MotionTransfer(_EngineInput, io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MMH3MotionTransfer", display_name="H3 Motion Transfer", category=CATEGORY + "/Generate",
            inputs=[io.Video.Input("source"), io.Image.Input("character"),
                    io.Int.Input("width", default=512, min=128, max=2048, step=32),
                    io.Int.Input("height", default=512, min=128, max=2048, step=32),
                    io.Int.Input("guide_width", default=512, min=32, max=2048, step=32),
                    io.String.Input("prompt", multiline=True, default="The character in <Picture 1> appears in the right panel and repeats the left actor's movements with the same timing, framing and camera motion."),
                    io.Int.Input("seed", default=42, min=0, max=0xffffffffffffffff),
                    io.String.Input("engine", force_input=True, optional=True, tooltip=_ENGINE_TOOLTIP)],
            outputs=[io.Video.Output("video")], enable_expand=True)

    @classmethod
    def execute(cls, source, character, width, height, guide_width, prompt, seed, engine=None):
        from comfy_execution.graph_utils import GraphBuilder
        from .core import MMH3Media
        from .inpaint_prepare import _temporal_resample_indexes
        from .anyflow2 import require_generation
        config = parse_engine_config(engine)
        require_generation(config, "Motion Transfer")
        require_joint_masks()
        if any(n % 32 for n in (width, height, guide_width)):
            raise MMH3ResourceError("Panel dimensions must be multiples of 32")
        components = source.get_components()
        pixels = components.images
        fps = float(components.frame_rate)
        if not len(pixels) or not math.isfinite(fps) or fps <= 0:
            raise MMH3ResourceError("Motion transfer requires a non-empty clip with a positive frame rate")
        indices = _temporal_resample_indexes(len(pixels), fps)
        frames = 5 + 17 * max(0, math.ceil((len(indices) - 5) / 17))
        if frames > 3600:
            raise MMH3ResourceError("Select a single shot of at most 3600 frames at 24 fps")
        # Fit the entire guide inside its panel. Narrowing it must not stretch the actor.
        h, w = pixels.shape[1:3]
        scale = min(guide_width / w, height / h)
        size = (max(1, round(h * scale)), max(1, round(w * scale)))
        guide = pixels.new_zeros((frames, height, guide_width, 3))
        y, x = (height - size[0]) // 2, (guide_width - size[1]) // 2
        for start in range(0, len(indices), 16):
            batch = pixels.index_select(0, indices[start:start + 16].to(pixels.device))[..., :3]
            resized = F.interpolate(batch.movedim(-1, 1), size=size, mode="bilinear", align_corners=False, antialias=True)
            guide[start:start + len(batch), y:y + size[0], x:x + size[1]] = resized.movedim(1, -1)
        guide[len(indices):] = guide[len(indices)-1:len(indices)].clone()
        graph = GraphBuilder()
        engine = _build_engine(graph, config, "ref2va")
        packet = MMH3Media.create(generation=dict(prompt=prompt, seed=seed, task="ref2va",
            width=width + guide_width, height=height, frames=frames, fps=24))
        ref = graph.node("MMH3AddReference", packet=packet, resource=character, purpose="identity", name="Character", tags="reference")
        condition = graph.node("MMH3H3AutoCondition", packet=ref.out(0), clip=engine.clip, video_vae=engine.video_vae,
            audio_vae=engine.audio_vae, width_override=width + guide_width, height_override=height, frames_override=frames,
            prompt_override="", seed_override=-1)
        encoded = graph.node("VAEEncode", pixels=guide, vae=engine.video_vae)
        canvas = graph.node("MMH3MotionCanvas", guide=encoded.out(0), target=condition.out(1))
        sampled = _sample(graph, engine, condition.out(0), seed, canvas.out(0))
        restored = graph.node("MMH3AVProtectionRestore", protected_source=canvas.out(0), sampled=sampled)
        split = graph.node("MMH3H3AVSeparate", av_latent=restored.out(0))
        decoded = graph.node("VAEDecode", samples=split.out(0), vae=engine.decoder)
        deliver = graph.node("MMH3MotionDelivery", images=decoded.out(0), source=source, guide_width=guide_width)
        return io.NodeOutput(deliver.out(0), expand=graph.finalize())


class MMH3MotionCanvas(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MMH3MotionCanvas", category=CATEGORY, is_dev_only=True,
            inputs=[io.Latent.Input("guide"), io.Latent.Input("target")], outputs=[io.Latent.Output("latent")])

    @classmethod
    def execute(cls, guide, target):
        video, audio = nested_parts(target["samples"])
        left = guide["samples"]
        width = left.shape[-1]
        if left.shape[:-1] != video.shape[:-1] or width >= video.shape[-1]:
            raise MMH3ResourceError("Encoded guide does not fit the Ref2VA canvas")
        video = video.clone()
        video[..., :width] = left.to(video)
        mask = torch.ones_like(video)
        mask[..., :width] = 0
        return io.NodeOutput({**target, "samples": make_nested_tensor([video, audio]),
            "noise_mask": make_nested_tensor([mask, torch.zeros_like(audio)])})


class MMH3MotionDelivery(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id="MMH3MotionDelivery", category=CATEGORY, is_dev_only=True,
            inputs=[io.Image.Input("images"), io.Video.Input("source"), io.Int.Input("guide_width", default=512)],
            outputs=[io.Video.Output("video")])

    @classmethod
    def execute(cls, images, source, guide_width):
        from comfy_api.latest import InputImpl, Types
        original = source.get_components()
        # Map back to the source timebase so H3's tail padding never lengthens the soundtrack.
        count = len(original.images)
        fps = float(original.frame_rate)
        valid = max(1, round(count * 24 / fps))
        if len(images) < valid or images.shape[2] <= guide_width:
            raise MMH3ResourceError("Decoded canvas does not cover the requested shot")
        indices = (torch.arange(count, device=images.device, dtype=torch.float64) * 24 / fps).long().clamp_max(valid - 1)
        right = images[:, :, guide_width:].index_select(0, indices)
        return io.NodeOutput(InputImpl.VideoFromComponents(Types.VideoComponents(
            images=right, audio=original.audio, frame_rate=original.frame_rate)))
