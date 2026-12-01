"""Small, temporally constant RGB offsets measured only on finished overlaps."""
import math

import torch

from .errors import MMH3ResourceError


MAX_TONE_OFFSET = 0.05


def match_overlap_tone(candidate, reference, overlap):
    """Return a new RGB tile and its offset; never alter borrowed tensors.

    One offset for the entire clip avoids introducing per-frame exposure flicker.
    Deterministic spatial/time subsampling bounds the median's working set.
    """
    if candidate.shape != reference.shape or candidate.ndim != 4 or candidate.shape[-1] != 3:
        raise MMH3ResourceError('Tone correction requires matching [T,H,W,3] tensors')
    if overlap.shape != candidate.shape[1:3]:
        raise MMH3ResourceError('Tone overlap must match the spatial tile')
    # At most 65536 RGB observations, even for long 4K clips.
    time_step = max(1, math.ceil(candidate.shape[0] / 32))
    times = candidate[::time_step]
    spatial_step = max(1, math.ceil(overlap.numel() * len(times) / 65536))
    indices = overlap.reshape(-1)[::spatial_step].nonzero().flatten() * spatial_step
    if not len(indices):
        return candidate, [0.0, 0.0, 0.0]
    y, x = indices // overlap.shape[1], indices % overlap.shape[1]
    delta = (reference[::time_step, y, x].float() - times[:, y, x].float()).reshape(-1, 3)
    delta = delta[torch.isfinite(delta).all(dim=-1)]
    if len(delta) < 64:
        return candidate, [0.0, 0.0, 0.0]
    offset = delta.median(dim=0).values.clamp(-MAX_TONE_OFFSET, MAX_TONE_OFFSET)
    values = offset.tolist()
    if not bool(torch.any(offset != 0)):
        return candidate, values
    corrected = (candidate + offset.to(candidate.dtype)).clamp(0, 1)
    return corrected, values


def validate_tone_report(report, tile_count):
    if not isinstance(report, dict) or set(report) != {'method', 'max_offset', 'offsets'}:
        raise MMH3ResourceError('Invalid tile tone correction report')
    if report['method'] != 'overlap_rgb_median_constant_over_time' or report['max_offset'] != MAX_TONE_OFFSET:
        raise MMH3ResourceError('Unsupported tile tone correction method')
    offsets = report['offsets']
    if not isinstance(offsets, list) or len(offsets) != tile_count:
        raise MMH3ResourceError('Tone correction report does not cover every tile')
    for entry in offsets:
        if not isinstance(entry, list) or len(entry) != 3 or any(
            type(v) not in (float, int) or not math.isfinite(v) or abs(v) > MAX_TONE_OFFSET + 1e-7 for v in entry
        ):
            raise MMH3ResourceError('Tone correction offset exceeds its bound')
    if offsets[0] != [0.0, 0.0, 0.0]:
        raise MMH3ResourceError('The first tile has no finished overlap to match')
