from __future__ import annotations

from .decoded_upscale import upscale_decoded_video
from .node_support import CATEGORY, MMH3, _packet, io, ui, InputImpl, Types
from .errors import MMH3ResourceError
from .video_output import save_output_video
from .video_output import DECODE_MODES, trt_decoder_options, DecodedVideo
from .audio_finish import LOUDNESS_TARGETS, normalize_loudness

# A literal, so the offline workflow schema can read the widget; equals list(LOUDNESS_TARGETS).
LOUDNESS_OPTIONS = ["off", "web_-14_lufs", "voice_-16_lufs", "ebu_-23_lufs"]
LOUDNESS_TOOLTIP = ("Delivery loudness (ITU-R BS.1770): one static gain toward the target, capped at -1 dBTP. "
                    "Applies only to the delivered video/audio; the PCM kept in the .mmh3 archive stays original. "
                    "Applied once: a video normalized upstream (Video Stitch, an earlier Save) is kept as it is. "
                    "off leaves the audio untouched.")


def delivery_audio(audio, loudness="off"):
    """``(audio, report)`` for delivery. ``off`` returns the same object; the input PCM is never modified."""
    if loudness not in LOUDNESS_TARGETS:
        raise MMH3ResourceError(f"Unknown loudness target {loudness!r}; choose one of {', '.join(LOUDNESS_OPTIONS)}")
    if LOUDNESS_TARGETS[loudness] is None:
        return audio, {"mode": "off"}
    if not isinstance(audio, dict) or audio.get("waveform") is None or not audio["waveform"].shape[-1]:
        return audio, {"mode": "normalize", "target": loudness, "gain_db": 0.0, "reason": "no_audio"}
    waveform, report = normalize_loudness(audio["waveform"], int(audio["sample_rate"]), loudness)
    report["target"] = loudness
    return (audio if waveform is audio["waveform"] else {**audio, "waveform": waveform}), report


def delivery_video(video, loudness="off"):
    """``(video, report)``: a delivery copy of ``video`` whose audio is loudness-normalized.

    The source VIDEO and its PCM are left as they are, so a packet that holds them keeps the original.
    Streaming and in-memory videos get the gain before they encode; any other VIDEO saves as usual and
    then only its audio track is replaced (video packets are copied, never decoded). A video whose
    ``mmh3_delivery_loudness`` records an applied gain is returned unchanged.
    """
    if loudness not in LOUDNESS_TARGETS:
        raise MMH3ResourceError(f"Unknown loudness target {loudness!r}; choose one of {', '.join(LOUDNESS_OPTIONS)}")
    if LOUDNESS_TARGETS[loudness] is None:
        return video, {"mode": "off"}
    applied = getattr(video, "mmh3_delivery_loudness", None)
    if isinstance(applied, dict) and applied.get("mode") == "normalize":
        return video, {"mode": "already_applied", "target": loudness, "applied": applied}
    if "audio" in getattr(video, "__dict__", {}):  # streaming videos read self.audio while they encode
        audio, report = delivery_audio(video.audio, loudness)
        if audio is video.audio:
            return video, report
        import copy
        out = copy.copy(video)
        out.audio = audio
        return out, report
    inner = video.video if isinstance(video, DecodedVideo) else video
    if isinstance(inner, InputImpl.VideoFromComponents):  # frames already in memory: swap the audio only
        from dataclasses import replace
        components = inner.get_components()
        audio, report = delivery_audio(components.audio, loudness)
        if audio is components.audio:
            return video, report
        out = InputImpl.VideoFromComponents(
            replace(components, audio=audio), bit_depth=inner.get_bit_depth(),
            color_space=inner.get_color_space(), chroma_subsampling=inner.get_chroma_subsampling())
        return (DecodedVideo(out, video.mmh3_decode) if inner is not video else out), report
    report = {"mode": "normalize", "target": loudness}
    return AudioTrackDelivery(video, loudness, report), report


class AudioTrackDelivery:
    """Delivery copy of a file-backed VIDEO for one Save Video call: the source saves as it always
    does (stream copy or transcode), then only that file's audio track is re-encoded with the gain.
    Peak memory is the decoded PCM, never the frames."""

    def __init__(self, video, loudness, report):
        self.video, self.loudness, self.report = video, loudness, report

    def save_to(self, path, *args, **kwargs):
        import os
        import uuid
        from pathlib import Path
        target = Path(os.fspath(path))
        source = target.with_name(f".{target.stem}.{uuid.uuid4().hex}.src{target.suffix}")
        try:
            self.video.save_to(str(source), *args, **kwargs)
            self.report.update(replace_audio_track(source, target, self.loudness))
        finally:
            source.unlink(missing_ok=True)

    def __getattr__(self, name):
        return getattr(self.video, name)


def _audio_track(container):
    """The audio stream ComfyUI's VideoFromFile reads: the last one FFmpeg can decode."""
    return next((s for s in reversed(container.streams.audio) if s.codec_context is not None), None)


def replace_audio_track(source, target, loudness):
    """Write ``source`` to ``target`` with its audio track normalized; ``(report)``.

    Every other stream is copied packet by packet. The audio is decoded once, gained and re-encoded
    with the same codec, rate, layout and bit rate. Without audio or gain the file is moved as is."""
    import os
    from fractions import Fraction
    import av
    import numpy as np
    import torch
    with av.open(str(source)) as container:
        track = _audio_track(container)
        if track is None:
            report = {"mode": "normalize", "target": loudness, "gain_db": 0.0, "reason": "no_audio"}
        else:
            context = track.codec_context
            rate, layout = int(context.sample_rate), context.layout.name
            codec, bit_rate = {"opus": "libopus"}.get(context.name, context.name), context.bit_rate
            resampler = av.AudioResampler(format="fltp", layout=layout, rate=rate)
            planes, start = [], None
            for frame in container.decode(track):
                if start is None and frame.pts is not None:
                    start = max(0, int(round(frame.pts * frame.time_base * rate)))
                planes += [f.to_ndarray() for f in resampler.resample(frame)]
            planes += [f.to_ndarray() for f in resampler.resample(None)]
            source_pcm = torch.from_numpy(np.concatenate(planes, axis=1)).unsqueeze(0) if planes else None
            normalized, report = delivery_audio(
                None if source_pcm is None else {"waveform": source_pcm, "sample_rate": rate}, loudness)
    if track is None or normalized is None or normalized["waveform"] is source_pcm:
        os.replace(source, target)
        return report
    data = normalized["waveform"][0].to(torch.float32).contiguous().numpy()
    start = start or 0
    options = {"movflags": "use_metadata_tags+faststart"} if target.suffix.lower() in (".mp4", ".mov") else {}
    with av.open(str(source)) as container, av.open(str(target), mode="w", options=options) as output:
        for key, value in container.metadata.items():
            output.metadata[key] = value
        track, copied, encoder = _audio_track(container), {}, None
        for stream in container.streams:  # keep the stream order
            if stream is track:
                encoder = output.add_stream(codec, rate=rate, layout=layout)
                if bit_rate:
                    encoder.bit_rate = bit_rate
            elif stream.type in ("video", "audio", "subtitle") and stream.codec_context is not None:
                copied[stream] = output.add_stream_from_template(template=stream, opaque=True)
        written = 0

        def write_audio(until):
            nonlocal written
            while written < min(until, data.shape[1]):
                end = min(written + 1024, until, data.shape[1])
                frame = av.AudioFrame.from_ndarray(np.ascontiguousarray(data[:, written:end]), format="fltp", layout=layout)
                frame.sample_rate, frame.pts, frame.time_base = rate, start + written, Fraction(1, rate)
                for packet in encoder.encode(frame):
                    output.mux(packet)
                written = end

        for packet in container.demux(*copied):  # interleave: audio up to each copied packet's time
            if packet.dts is None:
                continue
            write_audio(int(packet.dts * packet.time_base * rate) - start)
            packet.stream = copied[packet.stream]
            output.mux(packet)
        write_audio(data.shape[1])
        for packet in encoder.encode(None):
            output.mux(packet)
    report["method"] = "audio_track_replaced"
    return report


def node_progress(every=24):
    """``on_frame(done, total, preview)`` for streaming videos: a ComfyUI progress bar with an
    RGB preview every ``every`` frames. The bar is created on the first frame, so it belongs
    to whichever node runs the encode (Save Video), not to the node that built the video."""
    bar = None

    def on_frame(done, total, preview):
        nonlocal bar
        from comfy.utils import ProgressBar
        if bar is None or done == 1:
            bar = ProgressBar(total)
        image = None
        if every and (done % every == 0 or done == total):
            from PIL import Image
            from comfy.cli_args import args
            image = ("JPEG", Image.fromarray(preview()), args.preview_size)
        bar.update_absolute(done, total, image)
    return on_frame


class MMH3SaveVideo(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MMH3SaveVideo", display_name="MMH3 Save Video", category=CATEGORY + "/Generate",
            description="Save video once and pass its encoded file to MMH3 Save through the output packet.",
            inputs=[io.Video.Input("video"),
                    io.String.Input("filename_prefix", default="video/MMH3"),
                    io.Combo.Input("format", options=["auto", "mp4", "mkv", "webm"], default="auto"),
                    io.Combo.Input("codec", options=["auto", "h264", "av1"], default="auto"),
                    io.Combo.Input("loudness", options=LOUDNESS_OPTIONS, default="off", advanced=True, optional=True,
                                   tooltip=LOUDNESS_TOOLTIP),
                    MMH3.Input("packet", optional=True)],
            outputs=[io.Video.Output("video"), MMH3.Output("packet")],
            hidden=[io.Hidden.prompt, io.Hidden.extra_pnginfo],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, video, filename_prefix, format, codec, packet=None, loudness="off"):
        saved, out, preview = save_video_result(video, filename_prefix, format, codec, packet, loudness=loudness,
                                                prompt=cls.hidden.prompt, extra_pnginfo=cls.hidden.extra_pnginfo)
        return io.NodeOutput(saved, out, ui=preview)


def save_video_result(video, filename_prefix, format="auto", codec="auto", packet=None, *, loudness="off",
                      prompt=None, extra_pnginfo=None):
    """Encode once into the output folder; return (video, packet, preview UI).

    ``loudness`` normalizes only the audio of the encoded file. The packet's PCM resource is
    untouched and the applied gain is recorded in ``extensions.mmh3_media.delivery_loudness``.
    """
    import os
    import folder_paths
    from comfy.cli_args import args

    if format not in {"auto", "mp4", "mkv", "webm"} or codec not in {"auto", "h264", "av1"}:
        raise MMH3ResourceError("Unsupported video format or codec")
    format = ("webm" if codec == "av1" else "mp4") if format == "auto" else format
    width, height = video.get_dimensions()
    directory, name, counter, subfolder, _ = folder_paths.get_save_image_path(
        filename_prefix, folder_paths.get_output_directory(), width, height)
    filename = f"{name}_{counter:05}_.{format}"
    metadata = {}
    if not args.disable_metadata:
        metadata.update(extra_pnginfo or {})
        if prompt is not None:
            metadata["prompt"] = prompt
    packet = _packet(packet) if packet is not None else None
    encoded, loudness_report = delivery_video(video, loudness)
    if encoded is not video and packet is not None:
        from dataclasses import replace
        # save_output_video binds the file to the payload it encoded: hand it the delivery copy.
        packet = replace(packet, payloads={rid: encoded if payload is video else payload
                                           for rid, payload in packet.payloads.items()})
    saved, out = save_output_video(
        encoded, os.path.join(directory, filename), packet=packet,
        reader_factory=InputImpl.VideoFromFile, format=Types.VideoContainer(format),
        codec=Types.VideoCodec(codec), metadata=metadata or None,
    )
    applied = loudness_report if loudness_report["mode"] == "normalize" else getattr(video, "mmh3_delivery_loudness", None)
    if applied is not None:
        saved.mmh3_delivery_loudness = applied  # the file holds the gain: a later Save must not add another
    if loudness_report["mode"] != "off":
        import logging
        logging.getLogger(__name__).info("Delivery loudness for %s: %s", filename, loudness_report)
        if out is not None:
            out = out.set_extension_value("mmh3_media", "delivery_loudness", loudness_report)
    return saved, out, ui.PreviewVideo([ui.SavedResult(filename, subfolder, io.FolderType.output)])


class MMH3H3VideoDecode(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MMH3H3VideoDecode", display_name="H3 Video Decode", category=CATEGORY + "/Generate",
            description="Final video decode: connected VAE, temporal taeh3 draft, or H3 TensorRT. Encoding and audio are unchanged. Connect decode_info_json to MMH3 Create Video to archive provenance.",
            inputs=[io.Latent.Input("samples"), io.Vae.Input("vae"),
                    io.Combo.Input("decode_mode", options=DECODE_MODES, default="vae", display_name="Video decoder"),
                    io.Combo.Input("trt_decoder", options=trt_decoder_options(), default="auto", advanced=True)],
            outputs=[io.Image.Output("IMAGE"), io.String.Output("decode_info_json")],
        )

    @classmethod
    def execute(cls, samples, vae, decode_mode="vae", trt_decoder="auto"):
        import json
        import nodes
        from .video_output import load_video_decoder
        vae, report = load_video_decoder(vae, decode_mode, trt_decoder, nodes.NODE_CLASS_MAPPINGS)
        images = nodes.NODE_CLASS_MAPPINGS['VAEDecode']().decode(vae, samples)[0]
        # A long stitched latent must decode to its full AV timeline, never a silently truncated engine tile.
        from .h3 import is_nested_tensor, nested_parts, h3_frame_count_from_video_t
        latent = samples['samples']
        latent = nested_parts(latent)[0] if is_nested_tensor(latent) else latent
        expected = 1 if latent.shape[2] == 1 else h3_frame_count_from_video_t(latent.shape[2])
        if expected is not None and len(images) != expected * latent.shape[0]:
            raise MMH3ResourceError(f'{decode_mode} decoder returned {len(images)} frames; expected {expected * latent.shape[0]}')
        report['frames'] = len(images)
        return io.NodeOutput(images, json.dumps(report))


class MMH3CreateVideo(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id='MMH3CreateVideo', display_name='MMH3 Create Video', category=CATEGORY + "/Generate",
            inputs=[io.Image.Input('images'), io.Float.Input('fps', default=24.0, min=1.0, max=120.0),
                    io.Audio.Input('audio', optional=True),
                    io.Combo.Input('bit_depth', options=['auto', 8, 10], default=8, optional=True),
                    io.Combo.Input('color_space', options=['sRGB', 'HDR', 'HDR PQ'], default='sRGB', optional=True),
                    io.String.Input('decode_info_json', default='', optional=True, force_input=True)],
            outputs=[io.Video.Output('VIDEO')])

    @classmethod
    def execute(cls, images, fps=24.0, audio=None, bit_depth=8, color_space='sRGB', decode_info_json=''):
        import json
        from comfy_extras.nodes_video import CreateVideo
        from .video_output import video_decode_metadata
        video = CreateVideo.execute(images, fps, audio, bit_depth, color_space)[0]
        if decode_info_json:
            video = DecodedVideo(video, json.loads(decode_info_json))
            video_decode_metadata(video)
        return io.NodeOutput(video)


class MMH3H3DecodeVideo(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id='MMH3H3DecodeVideo', display_name='H3 Decode to Video', category=CATEGORY + "/Generate",
            description='Final H3 delivery. Auto streams supported TRT/TAEH3/stock H3 VAE videos longer than 72 frames; other decoders use ordinary decode. Audio and the joint AV latent remain unchanged.',
            inputs=[io.Latent.Input('samples'), io.Vae.Input('vae'),
                    io.Combo.Input('decode_mode', options=DECODE_MODES, default='vae'),
                    io.Combo.Input('trt_decoder', options=trt_decoder_options(), default='auto', advanced=True),
                    io.Combo.Input('streaming', options=['off', 'auto', 'stream'], default='auto'),
                    io.Audio.Input('audio', optional=True)],
            outputs=[io.Video.Output('VIDEO'), io.String.Output('decode_info_json')])

    @classmethod
    def execute(cls, samples, vae, decode_mode='vae', trt_decoder='auto', streaming='auto', audio=None):
        import json
        import logging
        import nodes
        from .streaming_decode import video_latent, backend_kind, select_stream, StreamingDecodedVideo
        from .video_output import load_video_decoder
        from .h3 import is_nested_tensor, nested_parts, h3_frame_count_from_video_t
        vae, report = load_video_decoder(vae, decode_mode, trt_decoder, nodes.NODE_CLASS_MAPPINGS)
        latent = samples['samples']
        latent = nested_parts(latent)[0] if is_nested_tensor(latent) else latent
        z = None
        try:
            z, frames = video_latent(samples)
        except MMH3ResourceError:
            frames = h3_frame_count_from_video_t(latent.shape[2]) if getattr(latent, 'ndim', 0) == 5 else None
            logging.getLogger(__name__).warning('Streaming H3 decode is unavailable for this latent; using ordinary decode')
        kind = backend_kind(vae.first_stage_model)
        supported = kind is not None and z is not None
        if streaming == 'stream' and not supported:
            logging.getLogger(__name__).warning('This decoder does not support streaming; using ordinary decode')
        active = select_stream(streaming if supported else 'off', frames or 0, supported)
        report.update(frames=frames, streaming='stream' if active else 'off', streaming_requested=streaming)
        if active:
            report['temporal_method'] = {'draft': 'persistent_memblocks', 'native_sol': 'noncausal_blocks'}.get(kind, '7_token_overlap_blend')
            video = StreamingDecodedVideo(vae, z, frames, kind, audio, report)
            video.on_frame = node_progress()
        else:
            from comfy_extras.nodes_video import CreateVideo
            images = nodes.NODE_CLASS_MAPPINGS['VAEDecode']().decode(vae, samples)[0]
            expected = frames * latent.shape[0] if frames is not None and getattr(latent, 'ndim', 0) == 5 else None
            if expected is not None and len(images) != expected:
                logging.getLogger(__name__).warning('Decoder returned %s frames; expected %s from the H3 grid', len(images), expected)
            video = DecodedVideo(CreateVideo.execute(images, 24.0, audio, 8, 'sRGB')[0], report)
        return io.NodeOutput(video, json.dumps(report))


class MMH3VideoUpscale(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="MMH3VideoUpscale", display_name="MMH3 Video Upscale", category=CATEGORY + "/Refine",
            description="Optional RTX VSR after decoding. Keeps the original video, audio and H3 latent; adds a separate delivery video to the packet.",
            inputs=[MMH3.Input("packet"),
                    io.DynamicCombo.Input("upscale", options=[
                        io.DynamicCombo.Option("Original", []),
                        io.DynamicCombo.Option("RTX VSR", [
                            io.Float.Input("scale", default=1.5, min=1.0, max=4.0, step=0.05),
                            io.Combo.Input("quality", options=["LOW", "MEDIUM", "HIGH", "ULTRA"], default="HIGH", advanced=True),
                        ]),
                    ])],
            outputs=[MMH3.Output("packet"), io.Video.Output("video"),
                     io.String.Output("resource_id"), io.String.Output("summary")],
        )

    @classmethod
    def execute(cls, packet, upscale):
        choice = upscale if isinstance(upscale, dict) else {"upscale": upscale}
        mode = choice.get("upscale", "Original")
        if mode not in {"Original", "RTX VSR"}:
            raise MMH3ResourceError("Choose Original or RTX VSR")
        scale = float(choice.get("scale", 1.5))
        backend = None
        if mode == "RTX VSR" and scale != 1.0:
            import nodes
            backend = nodes.NODE_CLASS_MAPPINGS.get("RTXVideoSuperResolution")
            if backend is None:
                raise MMH3ResourceError("RTX VSR is unavailable; select Original or install NVIDIA RTX nodes")
            schema = backend.define_schema()
            if tuple(i.id for i in schema.inputs) != ("images", "resize_type", "quality"):
                raise MMH3ResourceError("Unsupported RTX VSR node schema")

        def apply(images, factor, quality):
            return backend.execute(images=images, resize_type={"resize_type": "scale by multiplier", "scale": factor},
                                   quality=quality)[0]

        def make_video(images, audio, frame_rate, *, bit_depth):
            return InputImpl.VideoFromComponents(Types.VideoComponents(images=images, audio=audio, frame_rate=frame_rate), bit_depth=bit_depth)

        out, video, rid, summary = upscale_decoded_video(
            _packet(packet), enabled=mode == "RTX VSR", scale=scale,
            quality=str(choice.get("quality", "HIGH")), upscale=apply if backend else None,
            make_video=make_video,
        )
        return io.NodeOutput(out, video, rid, summary, ui=ui.PreviewText(summary))


class MMH3H3DecoderInfo(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(node_id='MMH3H3DecoderInfo', category=CATEGORY + '/Advanced', is_dev_only=True,
            inputs=[io.Vae.Input('vae'), io.String.Input('weights', default='connected_vae')],
            outputs=[io.Vae.Output('vae')])

    @classmethod
    def execute(cls, vae, weights='connected_vae'):
        from copy import copy
        result = copy(vae)
        result.mmh3_decoder_weights = weights
        return io.NodeOutput(result)
