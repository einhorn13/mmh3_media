"""Crop decoded window-local media for inspection and spatial processing."""
from dataclasses import dataclass

import torch

from .errors import MMH3ResourceError
from .processing_plan import H3Window, h3_window_frame_bounds
from .spatial_tiles import SpatialTile, SpatialTilePlan


@dataclass(frozen=True)
class WindowGuide:
    start_frame: int
    video: torch.Tensor


@dataclass(frozen=True)
class H3WindowControlInputs:
    window: H3Window
    control_video: torch.Tensor | None
    mask: torch.Tensor | None
    source_video: torch.Tensor | None
    guides: tuple[WindowGuide, ...]
    sample_rect: dict

    def to_dict(self):
        return dict(contract='mmh3_window_control_preparation_v1', version=1,
            window=self.window.to_dict(), sample_rect=dict(self.sample_rect),
            has_control_video=self.control_video is not None, has_mask=self.mask is not None,
            has_source_video=self.source_video is not None,
            guides=[dict(local_start_frame=g.start_frame, frames=len(g.video)) for g in self.guides],
            input_clock='full_source_frames', output_clock='window_local_frames',
            spatial_resize=False, sampling_ready=False,
            guide_encoding='decoded fragments; H3 VAE alignment still required')


def prepare_window_control_inputs(window: H3Window, *, total_frames: int, width: int, height: int,
                                  control_video=None, mask=None, source_video=None,
                                  guides=(), spatial_plan: SpatialTilePlan | None = None,
                                  tile: SpatialTile | None = None):
    """Crop all streams on one source clock and return private callback inputs.

    Static masks [H,W]/[1,H,W] are expanded to the requested window. Timeline
    masks must cover the full source, never a different or pre-cropped interval.
    """
    if not isinstance(window, H3Window):
        raise MMH3ResourceError('Expected a planned H3Window')
    if type(total_frames) is not int or total_frames < 5 or (total_frames-5) % 17:
        raise MMH3ResourceError('Control source must use H3 17n+5 frames')
    s, e = window.start_token, window.end_token
    if any(type(v) is not int for v in (s, e, window.start_frame, window.end_frame)) or s < 0 or s % 5 or e-s < 2 or (e-s-2) % 5:
        raise MMH3ResourceError('Window is not on H3 latent chunk boundaries')
    if (window.start_frame, window.end_frame) != h3_window_frame_bounds(s, e-s) or window.end_frame > total_frames:
        raise MMH3ResourceError('Window frame and latent intervals disagree with the source')
    if type(width) is not int or type(height) is not int or width <= 0 or height <= 0:
        raise MMH3ResourceError('Control canvas dimensions must be positive integers')
    if (mask is None) != (source_video is None):
        raise MMH3ResourceError('Window inpaint requires both source_video and mask')
    if (spatial_plan is None) != (tile is None):
        raise MMH3ResourceError('A spatial plan and its tile must be supplied together')
    x, y, right, bottom = 0, 0, width, height
    if spatial_plan is not None:
        if (spatial_plan.target_width, spatial_plan.target_height, spatial_plan.frames) != (width, height, total_frames) or tile not in spatial_plan.tiles:
            raise MMH3ResourceError('Window control tile does not match the source plan')
        rect = tile.sample_rect
        x, y, right, bottom = rect.x, rect.y, rect.right, rect.bottom
    a, b = window.start_frame, window.end_frame

    def video_input(value, label):
        if value is None:
            return None
        if not isinstance(value, torch.Tensor) or value.ndim != 4 or tuple(value.shape[:3]) != (total_frames, height, width) or value.shape[-1] != 3:
            raise MMH3ResourceError(f'{label} must be a full-source [T,H,W,3] tensor')
        return value[a:b, y:bottom, x:right].clone()

    control = video_input(control_video, 'control_video')
    source = video_input(source_video, 'source_video')
    out_mask = None
    if mask is not None:
        if not isinstance(mask, torch.Tensor):
            raise MMH3ResourceError('Window mask must be a tensor')
        normalized = mask.unsqueeze(0) if mask.ndim == 2 else mask
        if normalized.ndim != 3 or tuple(normalized.shape[1:]) != (height, width) or normalized.shape[0] not in (1, total_frames):
            raise MMH3ResourceError('Window mask must be static or cover the full source timeline')
        if not bool(torch.isfinite(normalized).all()) or bool(torch.any((normalized < 0) | (normalized > 1))):
            raise MMH3ResourceError('Window mask values must be finite and within [0,1]')
        normalized = normalized.expand(total_frames, -1, -1) if normalized.shape[0] == 1 else normalized
        out_mask = normalized[a:b, y:bottom, x:right].clone()
    out_guides = []
    for guide in guides:
        if not isinstance(guide, WindowGuide) or type(guide.start_frame) is not int or guide.start_frame < 0:
            raise MMH3ResourceError('Guides must be decoded WindowGuide objects on the source clock')
        value = guide.video
        if not isinstance(value, torch.Tensor) or value.ndim != 4 or tuple(value.shape[1:]) != (height, width, 3) or len(value) < 1 or guide.start_frame + len(value) > total_frames:
            raise MMH3ResourceError('Guide video must fit the source canvas and timeline')
        first, last = max(a, guide.start_frame), min(b, guide.start_frame + len(value))
        if first < last:
            out_guides.append(WindowGuide(first-a,
                value[first-guide.start_frame:last-guide.start_frame, y:bottom, x:right].clone()))
    return H3WindowControlInputs(window, control, out_mask, source, tuple(out_guides),
        dict(x=x, y=y, width=right-x, height=bottom-y))
