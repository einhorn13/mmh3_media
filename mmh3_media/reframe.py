"""Reframe a finished clip to another aspect ratio by extending, not cropping.

The source frames are fitted (contain) into a new H3 canvas, the margins become
the white "regenerate" mask, and the packet is configured for the existing H3
Fun inpaint path. Timing is untouched: the clip keeps every source frame and
its soundtrack is passed through as the protected track, PCM unchanged.
Works without a ComfyUI server; the caller wraps the frames into a VIDEO.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from .constants import LATENT_SPATIAL_DIVISOR
from .errors import MMH3ResourceError
from .generation_settings import adapt_h3_canvas
from .inpaint_prepare import TARGET_FPS, PreparedInpaintInputs, _temporal_resample_indexes, build_inpaint_packet

CONTRACT = "mmh3_reframe_v1"
ASPECTS = ("9:16", "1:1", "4:5", "3:4", "4:3", "16:9")
FILL = 0.5  # neutral grey under the mask; the Fun patch masks these pixels anyway


@dataclass(frozen=True)
class ReframePlan:
    width: int
    height: int
    x: int
    y: int
    content_width: int
    content_height: int
    keep: tuple[int, int, int, int]  # x0, y0, x1, y1 of the protected area, on the latent grid


def h3_frames_at_least(frames: int) -> int:
    """Shortest H3 clip (17k+5 frames) that holds ``frames``: reframing never drops a source frame."""
    frames = int(frames)
    if frames < 1:
        raise MMH3ResourceError("Reframe needs a source video with at least one frame")
    return 5 + 17 * max(0, math.ceil((frames - 5) / 17))


def plan_reframe(source_width: int, source_height: int, aspect: str, overlap: int = 16) -> ReframePlan:
    """New H3 canvas for ``aspect``, the centred contain placement, and the area left untouched."""
    try:
        aw, ah = (int(part) for part in str(aspect).split(":"))
    except ValueError as error:
        raise MMH3ResourceError(f"Aspect must look like 9:16, got {aspect!r}") from error
    width, height = adapt_h3_canvas(aw, ah)
    scale = min(width / source_width, height / source_height)
    cw, ch = min(width, round(source_width * scale)), min(height, round(source_height * scale))
    grid, overlap = LATENT_SPATIAL_DIVISOR, max(0, int(overlap))
    # A 1280x720 clip on the 1344x768 canvas leaves 6 px margins: nothing to extend, only source to lose.
    if width - cw < 2 * grid and height - ch < 2 * grid:
        raise MMH3ResourceError(f"The clip already fills a {aspect} canvas ({width}x{height}); pick another aspect")
    x, y = (width - cw) // 2, (height - ch) // 2

    def inner(lo, hi, size):
        # Edges on the canvas border stay; edges facing a margin step in by the overlap and snap
        # inward to the latent grid, so every latent cell that touches a margin is regenerated.
        lo = 0 if lo == 0 else math.ceil((lo + overlap) / grid) * grid
        hi = size if hi == size else (hi - overlap) // grid * grid
        return lo, max(lo, hi)

    (x0, x1), (y0, y1) = inner(x, x + cw, width), inner(y, y + ch, height)
    if x1 <= x0 or y1 <= y0:
        raise MMH3ResourceError(f"Nothing of a {source_width}x{source_height} clip would survive a {aspect} reframe "
                                f"with {overlap} px overlap; lower overlap or pick a closer aspect")
    return ReframePlan(width, height, x, y, cw, ch, (x0, y0, x1, y1))


def reframe_frames(frames: torch.Tensor, fps: float, aspect: str, overlap: int = 16):
    """IMAGE ``[T,H,W,C]`` at any fps -> (PreparedInpaintInputs on the 24 FPS 17k+5 grid, plan)."""
    if not isinstance(frames, torch.Tensor) or frames.ndim != 4 or frames.shape[0] < 1 or frames.shape[-1] not in (3, 4):
        raise MMH3ResourceError("Reframe source must be IMAGE frames [T,H,W,3|4]")
    fps = float(fps)
    if not math.isfinite(fps) or fps <= 0:
        raise MMH3ResourceError("Reframe source fps must be positive")
    count, sh, sw = int(frames.shape[0]), int(frames.shape[1]), int(frames.shape[2])
    plan = plan_reframe(sw, sh, aspect, overlap)
    indexes = _temporal_resample_indexes(count, fps) if abs(fps - TARGET_FPS) > 1e-6 else torch.arange(count)
    resampled = int(indexes.shape[0])
    target = h3_frames_at_least(resampled)
    # Hold the last frame on the short tail up to the grid; the soundtrack is not stretched.
    indexes = torch.cat((indexes, indexes[-1:].repeat(target - resampled)))
    canvas = torch.full((target, plan.height, plan.width, 3), FILL, dtype=torch.float32)
    for start in range(0, target, 16):  # bounded chunks: whole clips would allocate a huge transient
        part = frames.index_select(0, indexes[start:start + 16].to(frames.device))[..., :3].movedim(-1, 1).float()
        part = F.interpolate(part, size=(plan.content_height, plan.content_width), mode="bilinear",
                             align_corners=False, antialias=True)
        canvas[start:start + 16, plan.y:plan.y + plan.content_height, plan.x:plan.x + plan.content_width] = \
            part.movedim(1, -1).clamp(0.0, 1.0).cpu()
    # One static frame; the control timeline holds it over the clip (pad_hold_last).
    mask = torch.ones((1, plan.height, plan.width), dtype=torch.float32)
    x0, y0, x1, y1 = plan.keep
    mask[:, y0:y1, x0:x1] = 0.0
    prepared = PreparedInpaintInputs(
        source_video=canvas, mask=mask, width=plan.width, height=plan.height, frames=target, source_fps=fps,
        source_frames=count, source_width=sw, source_height=sh, resampled_frames=resampled,
        duration_seconds=target / TARGET_FPS, padded_frames=target - resampled, trimmed_frames=0, mask_mode="reframe")
    return prepared, plan


def source_media(packet=None, video=None):
    """(frames, fps, audio-or-None, source facts) from a VIDEO, else the packet's primary video."""
    facts = {}
    if video is None:
        if packet is None:
            raise MMH3ResourceError("Reframe needs a packet with a video or a connected video")
        resource = packet.get_primary("video")
        if resource is None:
            raise MMH3ResourceError("Reframe needs a packet with a video; connect one to video instead")
        video = packet.ref(resource["id"]).materialize()
        facts = {"packet_id": packet.manifest.get("id", ""), "video_resource_id": resource["id"]}
    components = video.get_components()
    audio = getattr(components, "audio", None)
    if packet is not None and facts:
        from .audio_preservation import select_source_audio
        audio, report = select_source_audio(packet)  # primary/protected original first, then the video's own sound
        facts["audio"] = report
    return components.images, float(components.frame_rate), audio, facts


def build_reframe_packet(video_payload, prepared: PreparedInpaintInputs, plan: ReframePlan, *, aspect: str, prompt: str,
                         seed: int, overlap: int, audio=None, source: dict | None = None):
    """Inpaint packet for the extended canvas, the untouched source soundtrack, and the reframe provenance."""
    packet, source_id, mask_id, _ = build_inpaint_packet(video_payload, prepared, prompt=prompt, seed=seed,
                                                         temporal_policy="pad_hold_last", name=f"Reframe {aspect}")
    audio_id = ""
    if audio is not None:
        from .audio_preservation import checked_audio
        from .media_metadata import describe_media_payload
        from .resource_model import descriptor_from_media_metadata
        checked_audio(audio)
        packet, audio_id = packet.put_primary(audio, kind="audio", name="Source soundtrack",
            descriptor=descriptor_from_media_metadata("audio", describe_media_payload(audio, "audio")), record_history=False)
    record = {
        "contract": CONTRACT, "aspect": aspect, "fill": FILL, "overlap_px": int(overlap),
        "source": {**(source or {}), "width": prepared.source_width, "height": prepared.source_height,
                   "frames": prepared.source_frames, "fps": prepared.source_fps},
        "canvas": {"width": plan.width, "height": plan.height, "frames": prepared.frames, "fps": TARGET_FPS,
                   "held_tail_frames": prepared.padded_frames},
        "placement": {"x": plan.x, "y": plan.y, "width": plan.content_width, "height": plan.content_height,
                      "scale": plan.content_width / prepared.source_width},
        "keep": dict(zip(("x0", "y0", "x1", "y1"), plan.keep)),
        "resources": {"inpaint_source": source_id, "mask": mask_id, "audio": audio_id},
    }
    return packet.set_extension_value("mmh3_media", "reframe", record), record


__all__ = ["ASPECTS", "CONTRACT", "ReframePlan", "build_reframe_packet", "h3_frames_at_least", "plan_reframe",
           "reframe_frames", "source_media"]
