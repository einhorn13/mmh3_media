"""One refinement interface, expanded through the canonical F07 graphs."""
import json
from pathlib import Path

from .errors import MMH3ResourceError
from .keyframes import validate_refinement_mask
from .long_video_ui import expand_api


def refinement_template(packet, *, method, scale, checkpoint, clip_name, video_vae_name, audio_vae_name,
                        denoise, steps, audio_policy, tile_width=640, tile_height=384, overlap=64, mask=None,
                        tone_match=False):
    if method not in {"full_frame", "tiles", "masked_tiles"}:
        raise MMH3ResourceError("Unknown refinement method")
    if tone_match and method == 'full_frame':
        raise MMH3ResourceError('Tone correction requires tiles or masked_tiles')
    if method == "masked_tiles" and mask is None:
        raise MMH3ResourceError("Masked refinement needs a MASK input")
    if method != "masked_tiles" and mask is not None:
        raise MMH3ResourceError("Select masked_tiles to use the connected mask")
    if method == "masked_tiles":
        validate_refinement_mask(mask)
    name = "full" if method == "full_frame" else "tile"
    template = json.loads((Path(__file__).resolve().parents[1] / f"example_workflows/automation/mmh3_refine_{name}_api.json").read_text(encoding="utf-8"))
    def find(kind):
        found = [(k, n) for k, n in template.items() if n["class_type"] == kind]
        if len(found) != 1:
            raise MMH3ResourceError(f"Refine template requires exactly one {kind}")
        return found[0]
    load_key, _ = find("MMH3Load")
    prepare_key, prepare = find("MMH3H3LatentUpscalePrepare")
    prepare["inputs"].update(geometry_mode="scale", scale=scale)
    _, settings = find("MMH3H3UpscaleSettings")
    settings["inputs"].update(refine_checkpoint=checkpoint, audio_policy=audio_policy)
    _, clip = find("CLIPLoader")
    clip["inputs"]["clip_name"] = clip_name
    for n in template.values():
        if n["class_type"] == "VAELoader":
            n["inputs"]["vae_name"] = audio_vae_name if "audio" in n["inputs"]["vae_name"] else video_vae_name
    _, sampling = find("MMH3H3UpscaleRefineSampling")
    sampling["inputs"].update(denoise_override=denoise, steps_override=steps)
    pack_key, pack = find("MMH3PackH3Result")
    if method != "full_frame":
        tile_key, tile = find("MMH3H3NativeTileRefine")
        tile["inputs"].update(tile_width=tile_width, tile_height=tile_height, overlap=overlap)
        if tone_match:
            tile['inputs']['tone_match'] = True
        if method == "masked_tiles":
            template["MaskRestore"] = {"class_type": "MMH3RefineMaskRestore", "inputs": {
                "source_video": tile["inputs"]["video"], "refined_video": [tile_key, 1],
                "video_vae": tile["inputs"]["video_vae"], "audio_latent": [prepare_key, 2]}}
            # Final delivery uses the exact pixel composite, not another VAE decode.
            for n in template.values():
                if n["class_type"] == "MMH3CreateVideo":
                    n["inputs"]["images"] = ["MaskRestore", 1]
                    n["inputs"]["decode_info_json"] = ""
            pack["inputs"]["latent"] = ["MaskRestore", 0]
            pack["inputs"]["mode"] = "masked_pixel_composite"
    _add_control(template, packet, method, prepare_key, pack)
    return template, load_key, pack_key


def _add_control(template, packet, method, prepare_key, pack):
    """Apply the packet's H3 Control at the refined canvas, as H3 Generate does."""
    from .control_contract import get_control_configuration
    from .control_provider import h3_fun_control_video_required
    config = get_control_configuration(packet)
    if config is None or config.strength == 0.0:
        return
    if method == "masked_tiles":
        raise MMH3ResourceError("masked_tiles composites pixels; use tiles with H3 Control · Inpaint for model-level masked refine")
    from .engine_selection import select_control_checkpoint
    video_vae = next(n["inputs"]["vae"] for n in template.values() if n["class_type"] == "MMH3H3VideoDecode")
    controls = {}
    if h3_fun_control_video_required(config):
        template["ControlVideo"] = {"class_type": "MMH3ControlVideo", "inputs": {"packet": [prepare_key, 0], "usage": "control_video",
                                    "resource_id": config.control_video_resource_id, "target_fps": 24.0}}
        controls["control_video"] = ["ControlVideo", 0]
    if config.control_kind == "inpaint":
        template["ControlSource"] = {"class_type": "MMH3ControlVideo", "inputs": {"packet": [prepare_key, 0], "usage": "inpaint_source",
                                     "resource_id": config.inpaint_source_resource_id, "target_fps": 24.0}}
        controls.update(source_video=["ControlSource", 0], mask=packet.ref(config.mask_resource_id).materialize())
    if method == "tiles":
        _, tile = next((k, n) for k, n in template.items() if n["class_type"] == "MMH3H3NativeTileRefine")
        tile["inputs"].update(packet=[prepare_key, 0], control_vae=video_vae, **controls)
        pack["inputs"]["control_process_info_json"] = [next(k for k, n in template.items() if n is tile), 6]
        return
    stored = packet.manifest.get("extensions", {}).get("minimax_h3", {}).get("control_checkpoint", "Auto")
    shift = next(n for n in template.values() if n["class_type"] == "MiniMaxH3SigmaShift")
    template["FunControl"] = {"class_type": "MMH3H3FunControl", "inputs": {
        "packet": [prepare_key, 0], "model": shift["inputs"]["model"], "vae": video_vae,
        "control_checkpoint": select_control_checkpoint(stored, config.effective_algorithm),
        "width": [prepare_key, 3], "height": [prepare_key, 4], "target_frames": [prepare_key, 5], **controls}}
    shift["inputs"]["model"] = ["FunControl", 0]
    pack["inputs"]["control_process_info_json"] = ["FunControl", 3]


class _Ports:
    def __init__(self, values):
        self.values = values

    def out(self, index):
        return self.values[index]


def expand_refinement(graph, packet, options, mask=None, engine_config=None):
    template, source, result = refinement_template(packet, mask=mask, **options)
    template.pop(source)
    if mask is not None:
        template["MaskRestore"]["inputs"]["mask"] = mask
    external = {source: _Ports([packet])}
    if engine_config:
        from .engine_features import decoder_graph, context_settings
        # Decoder selection affects delivery only; all conditioning retains the encoder VAE.
        for node in template.values():
            if node['class_type'] == 'MMH3H3VideoDecode':
                port = node['inputs']['vae']
                loader = template[port[0]]
                encoder = graph.node('VAELoader', **loader['inputs']).out(port[1])
                decoder = decoder_graph(graph, encoder, engine_config)
                external['DecoderChoice'] = _Ports([decoder])
                node['inputs']['vae'] = ['DecoderChoice', 0]
        settings = context_settings(engine_config.get('context_windows'))
        if settings:
            if options['method'] != 'full_frame':
                raise MMH3ResourceError('Native H3 context windows currently require full_frame refine')
            shifts = [key for key, node in template.items() if node['class_type'] == 'MiniMaxH3SigmaShift']
            # Insert into the API template so links remain expansion-local.
            import nodes as runtime_nodes
            from .engine_features import require_node
            require_node(runtime_nodes.NODE_CLASS_MAPPINGS, 'MiniMaxH3ContextWindows', ('model', 'context_length', 'context_overlap', 'fuse_method', 'freenoise'))
            for key in shifts:
                for node in template.values():
                    if node['inputs'].get('model') == [key, 0]:
                        node['inputs']['model'] = ['H3Context' + key, 0]
                template['H3Context' + key] = dict(class_type='MiniMaxH3ContextWindows', inputs=dict(model=[key, 0], **settings))
    nodes = expand_api(graph, template, external_nodes=external)
    pack = template[result]
    video_ref = pack["inputs"]["video"]
    return nodes[result].out(0), nodes[video_ref[0]].out(video_ref[1])
