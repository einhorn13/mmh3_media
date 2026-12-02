"""Model-free planning shared by H3 Refine and the H3 Processing Plan preview.

Native H3 uses ComfyUI's standard_static schedule in latent tokens, not a
sequence of independent sampling jobs. Frame ranges below are half-open.
"""
from dataclasses import dataclass

from .engine_features import context_settings
from .errors import MMH3ResourceError
from .spatial_tiles import plan_spatial_tiles

# Auto tile size: the former fixed default, never larger than the refined canvas.
AUTO_TILE_WIDTH, AUTO_TILE_HEIGHT = 640, 384


@dataclass(frozen=True)
class H3Window:
    index: int
    start_token: int
    end_token: int
    start_frame: int
    end_frame: int

    def to_dict(self):
        return dict(index=self.index, token_range=[self.start_token, self.end_token],
                    frame_range=[self.start_frame, self.end_frame])


def h3_window_frame_bounds(start_token, token_count):
    if start_token < 0 or start_token % 5 or token_count < 2 or (token_count - 2) % 5:
        raise MMH3ResourceError("Window is not on H3 latent chunk boundaries")
    first = start_token // 5 * 17
    return first, first + (token_count - 2) // 5 * 17 + 5


def plan_h3_windows(frames, settings=None):
    if type(frames) is not int or frames < 5 or (frames - 5) % 17:
        raise MMH3ResourceError("Processing plan requires H3 17n+5 frames")
    total = 2 + (frames - 5) // 17 * 5
    if settings is None:
        return (H3Window(0, 0, total, 0, frames),)
    if not isinstance(settings, dict):
        raise MMH3ResourceError('Expected validated native H3 window settings')
    settings = context_settings({**settings, 'context_windows': 'Native H3'})
    # Match MiniMaxH3ContextWindows + create_windows_static_standard in core.
    length = 2 + (settings['context_length'] - 5) // 17 * 5
    overlap = min(2 + (settings['context_overlap'] - 5) // 17 * 5, length - 5)
    if total <= length:
        return (H3Window(0, 0, total, 0, frames),)
    spans = []
    for start in range(0, total, length - overlap):
        start = min(start, total - length)
        end = start + length
        first, last = h3_window_frame_bounds(start, length)
        spans.append(H3Window(len(spans), start, end, first, last))
        if end == total:
            break
    return tuple(spans)


def resolve_tile_size(target_width, target_height, tile_width=0, tile_height=0):
    """0 selects Auto for that side; explicit sizes are kept as entered."""
    return (tile_width or min(AUTO_TILE_WIDTH, target_width),
            tile_height or min(AUTO_TILE_HEIGHT, target_height))


def build_processing_plan(width, height, frames, *, method='full_frame', scale=1.5,
                          tile_width=0, tile_height=0, overlap=64,
                          context_padding=64, traversal='snake', overlap_mode='context_only',
                          blend_mode='hard', context_source='composited',
                          context_windows=None, tone_match=False):
    from .h3 import H3LatentInfo
    from .latent_upscale import plan_latent_upscale_geometry
    if any(type(v) is not int or v <= 0 or v % 32 for v in (width, height)):
        raise MMH3ResourceError('Processing plan canvas must be positive multiples of 32')
    if method not in {'full_frame', 'tiles', 'masked_tiles'}:
        raise MMH3ResourceError('Unknown refinement method')
    settings = context_settings(context_windows)
    windows = plan_h3_windows(frames, settings)
    if settings and method != 'full_frame':
        raise MMH3ResourceError('Native H3 context windows currently require full_frame refine')
    if tone_match and method == 'full_frame':
        raise MMH3ResourceError('Tone correction requires tiles or masked_tiles')
    info = H3LatentInfo((), (), width, height, frames, 24, 32000, 40, 1)
    geometry = plan_latent_upscale_geometry(info, scale=scale)
    w, h = geometry.target_width, geometry.target_height
    auto = [name for name, value in (('tile_width', tile_width), ('tile_height', tile_height)) if not value]
    tile_width, tile_height = resolve_tile_size(w, h, tile_width, tile_height)
    spatial = None
    if method != 'full_frame':
        # Keep a preview bounded before invoking the spatial planner (which also
        # records relationships between overlapping tiles).
        if overlap < 0 or overlap >= min(tile_width, tile_height):
            raise MMH3ResourceError('Tile overlap must be nonnegative and smaller than the tiles')
        import math
        count_x = max(1, math.ceil((w-tile_width)/(tile_width-overlap)) + 1)
        count_y = max(1, math.ceil((h-tile_height)/(tile_height-overlap)) + 1)
        if count_x * count_y > 1024:
            raise MMH3ResourceError('Processing plan supports up to 1024 tiles; increase tile size')
        spatial = plan_spatial_tiles(target_width=w, target_height=h, frames=frames,
            tile_width=tile_width, tile_height=tile_height, overlap=overlap,
            context_padding=context_padding, traversal=traversal, overlap_mode=overlap_mode,
            blend_mode=blend_mode, context_source=context_source)
    area = w * h
    sample_area = sum(t.sample_rect.area for t in spatial.tiles) if spatial else area
    read_frames = sum(win.end_frame - win.start_frame for win in windows)
    total_tokens = 2 + (frames - 5) // 17 * 5
    token_work = sum(win.end_token - win.start_token for win in windows)
    output_work = area * frames
    read_work = sample_area * read_frames
    temporal = []
    for previous, current in zip(windows, windows[1:]):
        temporal.append(dict(frame_range=[current.start_frame, previous.end_frame],
                             frames=previous.end_frame - current.start_frame))
    tiles = spatial.to_dict() if spatial else None
    spatial_overlaps = []
    if spatial:
        for tile in spatial.tiles:
            current = tile.write_rect
            for previous_index in tile.overlaps_previous:
                previous = spatial.tiles[previous_index].write_rect
                spatial_overlaps.append(dict(tiles=[previous_index, tile.index],
                    x_range=[max(previous.x,current.x),min(previous.right,current.right)],
                    y_range=[max(previous.y,current.y),min(previous.bottom,current.bottom)]))
    return dict(version=1, contract='mmh3_processing_plan_v1',
        source=dict(width=width, height=height, frames=frames),
        target=dict(width=w, height=h, frames=frames, fps=24, seconds=frames / 24),
        settings=dict(method=method, scale=scale, tile_width=tile_width, tile_height=tile_height,
                      overlap=overlap, tone_match=bool(tone_match)),
        auto_settings=auto, context_settings=settings,
        windows=[win.to_dict() for win in windows], temporal_overlaps=temporal,
        spatial_plan=tiles, spatial_overlaps=spatial_overlaps,
        counts=dict(windows=len(windows), tiles_per_window=len(spatial.tiles) if spatial else 1,
                    pieces_per_denoise_evaluation=len(windows) * (len(spatial.tiles) if spatial else 1)),
        work=dict(output_frame_pixels=output_work, processed_frame_pixels=read_work,
                  repeated_frame_pixels=read_work-output_work,
                  extra_work_percent=100 * (read_work/output_work-1),
                  latent_work_factor=sample_area/area * token_work/total_tokens,
                  scope='geometry proxy per denoise evaluation; not time or peak VRAM'),
        execution=dict(window_mode='native_per_denoise_evaluation' if settings else 'whole_timeline',
                       window_control_sampling_ready=True))


def processing_plan_for_packet(packet, **settings):
    from .h3 import validate_h3_av_latent
    resource = packet.get_primary('latent')
    if resource is None:
        raise MMH3ResourceError('Refinement requires a primary H3 AV latent')
    info = validate_h3_av_latent(packet.ref(resource['id']).materialize())
    report = build_processing_plan(info.width, info.height, info.frames, **settings)
    report['source_identity'] = dict(packet_id=packet.manifest['id'], resource_id=resource['id'],
                                     revision=resource['content']['revision'])
    return report


def processing_plan_record(report):
    """The plan as provenance: actual settings and counts, without per-tile coordinates."""
    record = {k: v for k, v in report.items() if k not in ('spatial_plan', 'spatial_overlaps')}
    spatial = report['spatial_plan']
    record['tile'] = None if spatial is None else {k: spatial['tile'][k] for k in (
        'actual_overlap_x', 'actual_overlap_y', 'context_padding')}
    return record


def processing_plan_summary(report, detail=True):
    target, counts, work = report['target'], report['counts'], report['work']
    lines = [f"{target['width']}×{target['height']} · {target['frames']} frames · {target['seconds']:.2f} s / 24 FPS",
             f"{counts['windows']} window(s) × {counts['tiles_per_window']} tile(s) · {counts['pieces_per_denoise_evaluation']} pieces per denoise evaluation",
             f"Repeated processing: +{work['extra_work_percent']:.1f}% (geometry proxy; not runtime/VRAM)"]
    if not detail:
        settings = report['settings']
        if report['spatial_plan']:
            tile = report['spatial_plan']['tile']
            source = ' (Auto)' if report.get('auto_settings') else ''
            lines.append(f"Tiles {settings['tile_width']}×{settings['tile_height']} px{source} · overlap X "
                         f"{tile['actual_overlap_x']['min']}–{tile['actual_overlap_x']['max']}, Y "
                         f"{tile['actual_overlap_y']['min']}–{tile['actual_overlap_y']['max']} px · tone match "
                         + ('on' if settings['tone_match'] else 'off'))
        return '\n'.join(lines)
    for item in report['temporal_overlaps'][:64]:
        lines.append(f"Window overlap: [{item['frame_range'][0]}, {item['frame_range'][1]}) · {item['frames']} frames")
    if len(report['temporal_overlaps']) > 64:
        lines.append('Further window intervals are available in plan_json.')
    spatial = report['spatial_plan']
    if spatial:
        tile = spatial['tile']
        lines.append(f"Tile overlap X: {tile['actual_overlap_x']['min']}–{tile['actual_overlap_x']['max']} px; Y: {tile['actual_overlap_y']['min']}–{tile['actual_overlap_y']['max']} px; padding: {tile['context_padding']} px")
        for piece in spatial['tiles'][:64]:
            r = piece['sample_rect']
            lines.append(f"Tile {piece['index'] + 1}: X [{r['x']}, {r['x']+r['width']}), Y [{r['y']}, {r['y']+r['height']}) (sample)")
        if len(spatial['tiles']) > 64:
            lines.append('Further tile coordinates are available in plan_json.')
        for item in report['spatial_overlaps'][:32]:
            x, y = item['x_range'], item['y_range']
            a, b = item['tiles']
            lines.append(f"Tiles {a+1}/{b+1} overlap: X [{x[0]}, {x[1]}), Y [{y[0]}, {y[1]})")
        if len(report['spatial_overlaps']) > 32:
            lines.append('Further overlap intervals are available in plan_json.')
    lines.append('Tone correction: ' + ('On (tile overlaps)' if report['settings']['tone_match'] else 'Off'))
    return '\n'.join(lines)

