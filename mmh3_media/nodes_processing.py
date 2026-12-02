"""Cheap processing preview: reads the source latent, never loads model weights."""
import json

from .node_support import CATEGORY, MMH3, _packet, io
from .engine_selection import parse_engine_config
from .processing_plan import processing_plan_for_packet, processing_plan_summary


class MMH3ProcessingPlan(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id='MMH3ProcessingPlan', display_name='H3 Processing Plan',
            category=CATEGORY + '/Refine',
            description='Preview aligned output, windows, tiles and repeated processing without sampling. Enter the same settings as H3 Refine; '
                        'Refine computes this plan itself and writes it under the node. Run this node alone to inspect tiles before rendering.',
            inputs=[MMH3.Input('packet'),
                io.Combo.Input('method', options=['full_frame', 'tiles', 'masked_tiles'], default='full_frame'),
                io.Float.Input('scale', default=1.5, min=1.0, max=4.0, step=0.05),
                io.Int.Input('tile_width', default=0, min=0, max=4096, step=32, tooltip='0 = Auto, as in H3 Refine.'),
                io.Int.Input('tile_height', default=0, min=0, max=4096, step=32, tooltip='0 = Auto, as in H3 Refine.'),
                io.Int.Input('overlap', default=64, min=0, max=4096, step=32),
                io.Boolean.Input('tone_match', default=False, optional=True,
                    tooltip='Apply a small, bounded RGB offset measured on tile overlaps. Tiles only.'),
                io.String.Input('engine', optional=True, force_input=True,
                    tooltip='Connect the same H3 Engine as H3 Refine to preview native context windows.')],
            outputs=[MMH3.Output('packet'), io.String.Output('plan_json'), io.String.Output('summary')],
            is_output_node=True)

    @classmethod
    def execute(cls, packet, method, scale, tile_width, tile_height, overlap, tone_match=False, engine=None):
        packet = _packet(packet)
        config = parse_engine_config(engine) if engine else {}
        report = processing_plan_for_packet(packet, method=method, scale=scale,
            tile_width=tile_width, tile_height=tile_height, overlap=overlap,
            tone_match=tone_match, context_windows=config.get('context_windows'))
        if report['context_settings']:
            import nodes
            from .engine_features import require_node
            require_node(nodes.NODE_CLASS_MAPPINGS, 'MiniMaxH3ContextWindows',
                         ('model', 'context_length', 'context_overlap', 'fuse_method', 'freenoise'))
        summary = processing_plan_summary(report)
        spatial = report['spatial_plan']
        preview = dict(target=report['target'],
                       tiles=[{key: tile[key] for key in ('index', 'write_rect', 'sample_rect')}
                              for tile in spatial['tiles']] if spatial else [],
                       spatial_overlaps=report['spatial_overlaps'],
                       windows=[window['frame_range'] for window in report['windows']],
                       temporal_overlaps=report['temporal_overlaps'])
        return io.NodeOutput(packet, json.dumps(report, ensure_ascii=False), summary,
                             ui={'text': [summary], 'mmh3_plan': [preview]})
