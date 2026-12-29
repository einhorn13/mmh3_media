"""Optional core H3 capabilities; no host imports during offline validation."""
from .errors import MMH3ResourceError


def context_settings(value=None):
    value = dict(value) if isinstance(value, dict) else {"context_windows": value or "Off"}
    mode = value.pop("context_windows", "Off")
    if mode == "Off":
        return None
    if mode != "Native H3":
        raise MMH3ResourceError("Unknown H3 context window mode")
    result = dict(context_length=value.get("context_length", 124),
                  context_overlap=value.get("context_overlap", 39),
                  fuse_method="pyramid", freenoise=value.get("freenoise", True))
    length, overlap = result['context_length'], result['context_overlap']
    if any(type(v) is not int or v < 5 or (v - 5) % 17 for v in (length, overlap)) or length < 22 or overlap >= length:
        raise MMH3ResourceError("H3 windows need 17n+5 frames, length >=22, overlap < length")
    return result


def require_node(nodes, name, inputs):
    from .upscaler_adapter import _input_names
    if name not in nodes or not set(inputs) <= _input_names(nodes[name]):
        raise MMH3ResourceError(f"{name} is missing or incompatible; use a compatible ComfyUI v0.44+ host")


def decoder_graph(graph, encoder, config):
    selected = config.get('decoder_vae_name', 'Same as encoder')
    dtype = config.get('vae_compute_dtype', 'default')
    if dtype not in {'default', 'fp16', 'fp32', 'bf16'}:
        raise MMH3ResourceError('Unsupported VAE compute dtype')
    decoder = encoder
    if selected != 'Same as encoder':
        import folder_paths
        files = folder_paths.get_filename_list('vae')
        if selected == 'Sol Auto':
            from .engine_selection import _base, is_sol_vae
            matches = [n for n in files if is_sol_vae(n) and 'h3' in _base(n) and not n.lower().endswith('.gguf')]
            if len(matches) != 1:
                raise MMH3ResourceError('Sol Auto needs exactly one Sol-H3-VAE checkpoint; select explicitly')
            selected = matches[0]
        from .engine_selection import require_standard_asset
        require_standard_asset(selected)
        if selected not in files:
            raise MMH3ResourceError('Decoder checkpoint is not installed: ' + selected)
        decoder = graph.node('VAELoader', vae_name=selected).out(0)
    if dtype != 'default':
        import nodes
        require_node(nodes.NODE_CLASS_MAPPINGS, 'VAEComputeDtype', ('vae', 'dtype'))
        decoder = graph.node('VAEComputeDtype', vae=decoder, dtype=dtype).out(0)
    return graph.node("MMH3H3DecoderInfo", vae=decoder, weights=selected if selected != "Same as encoder" else config.get("video_vae_name", "connected_vae")).out(0)


def apply_context(graph, model, settings):
    if settings is None:
        return model
    import nodes
    require_node(nodes.NODE_CLASS_MAPPINGS, 'MiniMaxH3ContextWindows',
                 ('model', 'context_length', 'context_overlap', 'fuse_method', 'freenoise'))
    return graph.node('MiniMaxH3ContextWindows', model=model, **settings).out(0)


def runtime_identity():
    import platform
    import torch
    try:
        from comfyui_version import __version__
    except ImportError:
        __version__ = 'unavailable'
    return dict(comfyui=__version__, mmh3='0.3.0', python=platform.python_version(),
                torch=torch.__version__, cuda=torch.version.cuda)


def asset_identities(settings):
    """Cheap file identities, explicitly not content hashes of multi-GB weights."""
    import folder_paths
    from pathlib import Path
    folders = dict(checkpoint='diffusion_models', clip_name='text_encoders', video_vae_name='vae', audio_vae_name='vae')
    result = {}
    for key, name in settings.get('resolved_assets', {}).items():
        item = dict(name=name, identity='filename_only')
        path = folder_paths.get_full_path(folders[key], name)
        if path:
            stat = Path(path).stat()
            item.update(bytes=stat.st_size, mtime_ns=stat.st_mtime_ns, identity='filename_size_mtime; not a content hash')
        result[key] = item
    return result
