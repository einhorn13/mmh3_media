"""One encoded delivery file shared by video output and an MMH3 archive."""
from __future__ import annotations

import copy
import os
import re
import uuid
from dataclasses import replace
from pathlib import Path

from .errors import MMH3ResourceError

DECODE_MODES = ['vae', 'draft', 'trt']
TRT_LOADER = 'MiniMaxH3TRTVAELoader'


def trt_decoder_options():
    import folder_paths
    files = set()
    for root in folder_paths.get_folder_paths('vae'):
        base = Path(root)
        files.update(p.relative_to(base).as_posix() for p in base.rglob('*.engine')
                     if p.is_file() and not ('encoder' in p.name.lower() and 'decoder' not in p.name.lower()))
    return ['auto', *sorted(files)]


def resolve_trt_decoder(runtime_nodes, selected):
    loader = runtime_nodes.get(TRT_LOADER)
    if loader is None:
        raise MMH3ResourceError('TRT decode requires ComfyUI-H3VAE_TRT and a compiled H3 decoder engine')
    schema = loader.INPUT_TYPES().get('required', {})
    if not {'decoder', 'encoder'} <= schema.keys() or getattr(loader, 'RETURN_TYPES', ()) != ('VAE',):
        raise MMH3ResourceError('Unsupported MiniMaxH3TRTVAELoader contract')
    options = list(schema['decoder'][0])
    engines = [p for p in options if str(p).lower().endswith('.engine')]
    if selected == 'auto':
        candidates = [p for p in engines if 'decod' in str(p).lower()]
        if len(candidates) != 1:
            raise MMH3ResourceError('Select one compiled H3 TRT decoder engine explicitly; auto needs exactly one decoder')
        selected = candidates[0]
    matches = [p for p in engines if p.replace('\\', '/') == selected.replace('\\', '/')]
    if len(matches) != 1:
        raise MMH3ResourceError(f'TRT decoder engine {selected!r} is not available')
    if 'encoder' in matches[0].lower() and 'decoder' not in matches[0].lower():
        raise MMH3ResourceError('Select a TRT decoder engine, not an encoder engine')
    return loader, matches[0]


def decode_report(vae, mode, engine=None):
    from .engine_selection import is_sol_vae
    model = getattr(vae, 'first_stage_model', None)
    name = type(model).__name__ if model is not None else type(vae).__name__
    # Report the actual supplied decoder even if a custom graph wires it to VAE.
    runner = getattr(model, 'decoder_runner', None)
    if runner is not None:
        mode = 'trt'
        engine = engine or Path(runner.model_path).name
    elif 'taeh' in name.lower():
        mode = 'draft'
    weights = str(getattr(vae, 'mmh3_decoder_weights', ''))
    noncausal = getattr(model, 'noncausal', None)
    if type(noncausal) is not bool:
        # Match SolDecoder and H3SolVAE without treating HighResolutionVAE as Sol.
        class_tokens = re.sub(r'(?<=[a-z])(?=[A-Z])', '_', name)
        noncausal = is_sol_vae(class_tokens) or is_sol_vae(weights)
    return {'version': 1, 'mode': mode, 'quality': 'draft' if mode == 'draft' else 'full',
            'compute_dtype': str(getattr(vae, 'vae_dtype', 'unknown')),
            'noncausal': noncausal,
            'distilled': noncausal or mode == 'draft' or 'lynnreal_light_vae' in Path(weights).name.lower(),
            'backend': 'tensorrt' if mode == 'trt' else 'pytorch', 'decoder_class': name,
            'weights': engine if mode == 'trt' else TAEH3_FILENAME if mode == 'draft' else getattr(vae, 'mmh3_decoder_weights', 'connected_vae')}


def load_video_decoder(vae, mode, selected, runtime_nodes):
    if mode not in DECODE_MODES:
        raise MMH3ResourceError(f'Unknown video decoder {mode!r}')
    engine = None
    if mode == 'draft':
        import folder_paths
        validate_taeh3_file(folder_paths.get_full_path('vae_approx', TAEH3_FILENAME))
        loader = runtime_nodes.get('VAELoader')
        if 'taeh3' not in getattr(loader, 'video_taes', ()):
            raise MMH3ResourceError('Draft decode requires native taeh3 support in ComfyUI')
        vae = loader().load_vae(TAEH3_FILENAME)[0]
    elif mode == 'trt':
        loader, engine = resolve_trt_decoder(runtime_nodes, selected)
        vae = loader().load_vae(decoder=engine, encoder='None')[0]
    return vae, decode_report(vae, mode, engine)


class DecodedVideo:
    """VIDEO adapter carrying explicit decode provenance until it is archived."""
    def __init__(self, video, report):
        self.video = video
        self.mmh3_decode = copy.deepcopy(report)

    def __getattr__(self, name):
        return getattr(self.video, name)


def video_decode_metadata(video):
    report = getattr(video, 'mmh3_decode', None)
    if report is None:
        return None
    if not isinstance(report, dict) or report.get('mode') not in DECODE_MODES or report.get('version') != 1:
        raise MMH3ResourceError('Invalid video decode provenance')
    return copy.deepcopy(report)


class SavedVideo:
    """File-backed VIDEO; refuse to archive a deleted/replaced output file."""

    def __init__(self, path, reader):
        self.path = Path(path).resolve()
        self.reader = reader
        self.stamp = self._stamp()

    def _stamp(self):
        stat = self.path.stat()
        return stat.st_size, stat.st_mtime_ns, stat.st_ino

    def _mmh3_existing_video_path(self):
        try:
            if self._stamp() == self.stamp:
                return self.path
        except OSError:
            pass
        raise MMH3ResourceError("Saved video changed or was removed; run Save Video again before saving MMH3")

    def get_stream_source(self):
        return str(self._mmh3_existing_video_path())

    def get_components(self):
        self._mmh3_existing_video_path()
        return self.reader.get_components()

    def save_to(self, *args, **kwargs):
        self._mmh3_existing_video_path()
        return self.reader.save_to(*args, **kwargs)

    def __getattr__(self, name):
        # Transform methods belong to the reader and return a new VIDEO, without
        # our byte-copy capability. Crops/audio edits must never reuse old bytes.
        return getattr(self.reader, name)


def save_output_video(video, path, *, packet=None, reader_factory, **encode_options):
    """Encode once, then bind exactly the matching packet payloads to its file.

    Other resources (including original latent and lossless PCM) stay untouched.
    Replacing the storage representation does not create a new semantic revision,
    just as archive serialization itself does not change resource revisions.
    """
    matches = [] if packet is None else [
        res['id'] for res in packet.resources()
        if res['kind'] == 'video' and packet.payloads.get(res['id']) is video
    ]
    if packet is not None and not matches:
        raise MMH3ResourceError("Save Video needs the packet containing this exact VIDEO; connect the matching Pack/delivery output")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.{uuid.uuid4().hex}.tmp{path.suffix}")
    try:
        from .video_encoding import save_video
        save_video(video, temporary, **encode_options)
        if not temporary.is_file() or temporary.stat().st_size == 0:
            raise MMH3ResourceError("Video encoder did not produce a non-empty output file")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    saved = SavedVideo(path, reader_factory(str(path)))
    if packet is None:
        return saved, None
    payloads = dict(packet.payloads)
    for rid in matches:
        payloads[rid] = saved
    return saved, replace(packet, manifest=copy.deepcopy(packet.manifest), payloads=payloads, dirty=True)


MASTER_FORMAT = "mov (ProRes 422 HQ)"  # the Save Video format option for the editing master
MASTER_VIDEO_CODEC = "prores_ks"
MASTER_AUDIO_CODEC = "pcm_s24le"
PCM24_SCALE = 1 << 23


def pcm24(waveform):
    """Float PCM ``[C,S]`` -> (int32 ``[S,C]`` interleaved, the 24-bit code in the top bits; clipped samples).

    Code = round(x * 2^23), clamped to the signed 24-bit range: the exact integer the MOV
    stores, with no dither, so a decoded sample >> 8 equals it bit for bit."""
    import torch
    codes = waveform.detach().to(device="cpu", dtype=torch.float64).mul(PCM24_SCALE).round_()
    clipped = int(((codes < -PCM24_SCALE) | (codes > PCM24_SCALE - 1)).sum())
    codes = codes.clamp_(-PCM24_SCALE, PCM24_SCALE - 1).to(torch.int32).mul_(256)
    return codes.T.contiguous().numpy(), clipped


class MasterAudio:
    """PCM s24le writer for one output: ``write(until)`` muxes samples up to ``until`` in 1024-sample frames."""

    def __init__(self, output, waveform, sample_rate):
        self.output, self.waveform, self.rate = output, waveform, int(sample_rate)
        self.channels, self.length = int(waveform.shape[0]), int(waveform.shape[-1])
        if self.channels not in (1, 2):
            raise MMH3ResourceError("The ProRes master writes mono or stereo PCM")
        self.layout = "mono" if self.channels == 1 else "stereo"
        self.stream = output.add_stream(MASTER_AUDIO_CODEC, rate=self.rate, layout=self.layout)
        self.position, self.clipped = 0, 0

    def write(self, until):
        import av
        from fractions import Fraction
        while self.position < min(until, self.length):
            end = min(self.position + 1024, until, self.length)
            data, clipped = pcm24(self.waveform[:, self.position:end])
            self.clipped += clipped
            frame = av.AudioFrame.from_ndarray(data.reshape(1, -1), format="s32", layout=self.layout)
            frame.sample_rate, frame.pts, frame.time_base = self.rate, self.position, Fraction(1, self.rate)
            for packet in self.stream.encode(frame):
                self.output.mux(packet)
            self.position = end

    def close(self):
        self.write(self.length)
        for packet in self.stream.encode(None):
            self.output.mux(packet)


def open_master(path, width, height, frame_rate, metadata=None):
    """``(container, video_stream)``: MOV with ProRes 422 HQ yuv422p10le, BT.709 tv tags."""
    import json
    import av
    from .video_color import PIXEL_FORMAT_10, configure_video_stream
    flags = "use_metadata_tags+faststart" if isinstance(path, (str, os.PathLike)) else "use_metadata_tags"
    output = av.open(path if not isinstance(path, Path) else str(path), mode="w", format="mov", options={"movflags": flags})
    try:
        for key, value in (metadata or {}).items():
            output.metadata[key] = value if isinstance(value, str) else json.dumps(value)
        video = output.add_stream(MASTER_VIDEO_CODEC, rate=frame_rate)
        configure_video_stream(video, width, height, PIXEL_FORMAT_10)
        video.options = {"profile": "hq", "vendor": "apl0"}
        video.codec_context.codec_tag = "apch"
    except BaseException:
        output.close()
        raise
    return output, video


def write_master(path, frames, *, width, height, frame_rate, frame_count=None, audio=None,
                 metadata=None, on_frame=None):
    """ProRes 422 HQ 10-bit + PCM s24le MOV, one frame at a time; returns stats.

    ``frames`` yields float RGB in 0..1, uint8 RGB, or av.VideoFrames (tagged BT.709 yuv422p10le
    ones pass through); ``audio`` is a Comfy AUDIO dict written whole (trim it beforehand).
    Audio is interleaved on the frame clock. ``on_frame(done, total, preview)`` as in the
    streaming encoders."""
    from fractions import Fraction
    from .video_color import PIXEL_FORMAT_10, encoder_frame_10, frame_to_rgb
    import av
    rate = Fraction(frame_rate).limit_denominator(1001000)
    output, video = open_master(path, width, height, rate, metadata)
    count = 0
    with output:
        sound = None
        if audio is not None and audio.get("waveform") is not None and audio["waveform"].shape[-1]:
            sound = MasterAudio(output, audio["waveform"][0], audio["sample_rate"])
        for image in frames:
            frame = encoder_frame_10(image, width, height, av)
            frame.pts, frame.time_base = count, 1 / rate
            for packet in video.encode(frame):
                output.mux(packet)
            count += 1
            if sound is not None:
                sound.write(round(count * sound.rate / rate))  # h3.pcm_boundary on the 24 FPS grid
            if on_frame is not None:
                on_frame(count, frame_count or count, lambda frame=frame: frame_to_rgb(frame))
            del image, frame
        if frame_count is not None and count != frame_count:
            raise MMH3ResourceError(f"Master encoder received {count} frames; expected {frame_count}")
        for packet in video.encode(None):
            output.mux(packet)
        if sound is not None:
            sound.close()
    return {"encoded_frames": count, "audio_samples": 0 if sound is None else sound.position,
            "pcm_clipped_samples": 0 if sound is None else sound.clipped,
            "pixel_format": PIXEL_FORMAT_10, "codec": "prores_hq", "audio_codec": MASTER_AUDIO_CODEC, "color": "bt709_tv"}


TAEH3_FILENAME = "taeh3.safetensors"
TAEH3_URL = "https://github.com/madebyollin/taehv/raw/refs/heads/main/safetensors/taeh3.safetensors"


def validate_taeh3_file(path):
    """Reject the older 2D preview weights and other video model families."""
    if path is None or not Path(path).is_file():
        raise MMH3ResourceError(
            f"Draft TAE needs models/vae_approx/{TAEH3_FILENAME}. Download {TAEH3_URL} or switch Draft TAE off.")
    from safetensors import safe_open
    with safe_open(str(path), framework="pt", device="cpu") as weights:
        keys = weights.keys()
        if ("decoder.1.weight" not in keys or "decoder.22.bias" not in keys
                or weights.get_slice("decoder.1.weight").get_shape()[1:] != [24, 3, 3]
                or weights.get_slice("decoder.22.bias").get_shape() != [12]):
            raise MMH3ResourceError("Draft TAE requires madebyollin temporal taeh3 weights, not the older 2D MiniMax preview model.")
