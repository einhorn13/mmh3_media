from __future__ import annotations

from .decoded_upscale import upscale_decoded_video
from .node_support import CATEGORY, MMH3, _packet, io, ui, InputImpl, Types
from .errors import MMH3ResourceError
from .video_output import save_output_video
from .video_output import DECODE_MODES, MASTER_FORMAT, trt_decoder_options, DecodedVideo
from .audio_finish import LOUDNESS_TARGETS, normalize_loudness
from .audio_head import HEAD_MODES, audio_is_protected, delivery_audio_head

# A literal, so the offline workflow schema can read the widget; equals list(LOUDNESS_TARGETS).
LOUDNESS_OPTIONS = ["off", "web_-14_lufs", "voice_-16_lufs", "ebu_-23_lufs"]
LOUDNESS_TOOLTIP = ("Delivery loudness (ITU-R BS.1770): one static gain toward the target, capped at -1 dBTP. "
                    "Applies only to the delivered video/audio; the PCM kept in the .mmh3 archive stays original. "
                    "Applied once: a video normalized upstream (Video Stitch, an earlier Save) is kept as it is. "
                    "off leaves the audio untouched.")
# Literals for the offline workflow schema; equal list(HEAD_MODES) reordered with the default first.
CLEAN_HEAD_OPTIONS = ["detect", "clean", "off"]
CLEAN_HEAD_TOOLTIP = ("Head blip check on the delivered audio (a short mumble or noise, then a pause, in the first "
                      "0.6 s). detect only adds a warning to the report and keeps the PCM bit for bit; clean fades "
                      "the blip out of the delivered copy of a generated track (a soundtrack that is not provably "
                      "generated is never changed); off skips the check. The archived PCM stays original.")
FORMAT_OPTIONS = ["auto", "mp4", "mkv", "webm", MASTER_FORMAT]
FORMAT_TOOLTIP = ("Container; auto picks MP4, or WebM for AV1. mov (ProRes 422 HQ) writes an editing master: "
                  "ProRes 422 HQ 10-bit BT.709 with 24-bit PCM (about 25 MB/s at 720p); codec must be auto.")
CRF_TOOLTIP = ("Quality for h264/AV1: lower is better and larger (h264 0-51, AV1 0-63). -1 keeps the encoder "
               "default (h264 18, AV1 24) and leaves a file video's streams copied. Not used by ProRes.")


def _check_options(loudness, clean_head):
    if loudness not in LOUDNESS_TARGETS:
        raise MMH3ResourceError(f"Unknown loudness target {loudness!r}; choose one of {', '.join(LOUDNESS_OPTIONS)}")
    if clean_head not in HEAD_MODES:
        raise MMH3ResourceError(f"Unknown clean_head mode {clean_head!r}; choose one of {', '.join(CLEAN_HEAD_OPTIONS)}")


def delivery_audio(audio, loudness="off", clean_head="off", packet=None):
    """``(audio, report)`` for delivery: the head check first, then loudness.

    ``off``/``off`` returns the same object; the input PCM is never modified. The head result
    is ``report["delivery_head"]`` (absent when ``clean_head`` is off); only ``clean`` on a
    track that ``packet`` proves generated changes samples (see ``audio_is_protected``)."""
    _check_options(loudness, clean_head)
    head = None
    if clean_head != "off":
        audio, head = delivery_audio_head(audio, clean_head, protected=audio_is_protected(packet))
    if LOUDNESS_TARGETS[loudness] is None:
        report = {"mode": "off"}
    elif not isinstance(audio, dict) or audio.get("waveform") is None or not audio["waveform"].shape[-1]:
        report = {"mode": "normalize", "target": loudness, "gain_db": 0.0, "reason": "no_audio"}
    else:
        waveform, report = normalize_loudness(audio["waveform"], int(audio["sample_rate"]), loudness)
        report["target"] = loudness
        audio = audio if waveform is audio["waveform"] else {**audio, "waveform": waveform}
    if head is not None:
        report["delivery_head"] = head
    return audio, report


def delivery_video(video, loudness="off", clean_head="off", packet=None):
    """``(video, report)``: a delivery copy of ``video`` whose audio is head-checked and loudness-normalized.

    The source VIDEO and its PCM are left as they are, so a packet that holds them keeps the original.
    Streaming and in-memory videos get the change before they encode; any other VIDEO saves as usual and
    then only its audio track is replaced (video packets are copied, never decoded; an unchanged track
    leaves the file as saved). A video whose ``mmh3_delivery_loudness`` records an applied gain gets
    no second gain.
    """
    _check_options(loudness, clean_head)
    if LOUDNESS_TARGETS[loudness] is None and clean_head == "off":
        return video, {"mode": "off"}
    applied = getattr(video, "mmh3_delivery_loudness", None)
    if LOUDNESS_TARGETS[loudness] is not None and isinstance(applied, dict) and applied.get("mode") == "normalize":
        if clean_head == "off":
            return video, {"mode": "already_applied", "target": loudness, "applied": applied}
        out, report = delivery_video(video, "off", clean_head, packet)
        report.update(mode="already_applied", target=loudness, applied=applied)
        return out, report
    if "audio" in getattr(video, "__dict__", {}):  # streaming videos read self.audio while they encode
        audio, report = delivery_audio(video.audio, loudness, clean_head, packet)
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
        audio, report = delivery_audio(components.audio, loudness, clean_head, packet)
        if audio is components.audio:
            return video, report
        out = InputImpl.VideoFromComponents(
            replace(components, audio=audio), bit_depth=inner.get_bit_depth(),
            color_space=inner.get_color_space(), chroma_subsampling=inner.get_chroma_subsampling())
        return (DecodedVideo(out, video.mmh3_decode) if inner is not video else out), report
    report = {"mode": "off"} if LOUDNESS_TARGETS[loudness] is None else {"mode": "normalize", "target": loudness}
    return AudioTrackDelivery(video, loudness, report, clean_head, packet), report


class AudioTrackDelivery:
    """Delivery copy of a file-backed VIDEO for one Save Video call: the source saves as it always
    does (stream copy or transcode), then only that file's audio track is re-encoded with the gain.
    Peak memory is the decoded PCM, never the frames."""

    def __init__(self, video, loudness, report, clean_head="off", packet=None):
        self.video, self.loudness, self.report = video, loudness, report
        self.clean_head, self.packet = clean_head, packet

    def save_to(self, path, *args, **kwargs):
        import os
        import uuid
        from pathlib import Path
        target = Path(os.fspath(path))
        source = target.with_name(f".{target.stem}.{uuid.uuid4().hex}.src{target.suffix}")
        try:
            self.video.save_to(str(source), *args, **kwargs)
            self.report.update(replace_audio_track(source, target, self.loudness, self.clean_head, self.packet))
        finally:
            source.unlink(missing_ok=True)

    def __getattr__(self, name):
        return getattr(self.video, name)


def _audio_track(container):
    """The audio stream ComfyUI's VideoFromFile reads: the last one FFmpeg can decode."""
    return next((s for s in reversed(container.streams.audio) if s.codec_context is not None), None)


def replace_audio_track(source, target, loudness, clean_head="off", packet=None):
    """Write ``source`` to ``target`` with its delivery audio (head check, loudness); ``(report)``.

    Every other stream is copied packet by packet (a ProRes stream keeps its codec tag). The audio is
    decoded once, changed and re-encoded with the same codec, rate, layout and bit rate (PCM stays
    PCM). Without audio or a change the file is moved as is."""
    import os
    from fractions import Fraction
    import av
    import numpy as np
    import torch
    with av.open(str(source)) as container:
        track, normalized = _audio_track(container), None
        if track is None:
            _, report = delivery_audio(None, loudness, clean_head, packet)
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
                None if source_pcm is None else {"waveform": source_pcm, "sample_rate": rate}, loudness, clean_head, packet)
    if track is None or normalized is None or normalized["waveform"] is source_pcm:
        os.replace(source, target)
        return report
    data = normalized["waveform"][0].to(torch.float32).contiguous().numpy()
    start = start or 0
    options = {"movflags": "use_metadata_tags+faststart"} if target.suffix.lower() in (".mp4", ".mov") else {}
    pcm = codec.startswith("pcm_")
    with av.open(str(source)) as container, av.open(str(target), mode="w", options=options) as output:
        for key, value in container.metadata.items():
            output.metadata[key] = value
        track, copied, encoder = _audio_track(container), {}, None
        for stream in container.streams:  # keep the stream order
            if stream is track:
                encoder = output.add_stream(codec, rate=rate, layout=layout)
                if bit_rate and not pcm:
                    encoder.bit_rate = bit_rate
            elif stream.type in ("video", "audio", "subtitle") and stream.codec_context is not None:
                copied[stream] = output.add_stream_from_template(template=stream, opaque=True)
                if stream.codec.canonical_name == "prores":  # keep apch/apcn: editors read the profile from it
                    copied[stream].codec_context.codec_tag = stream.codec_context.codec_tag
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
                    io.Combo.Input("format", options=["auto", "mp4", "mkv", "webm", "mov (ProRes 422 HQ)"], default="auto",
                                   tooltip=FORMAT_TOOLTIP),
                    io.Combo.Input("codec", options=["auto", "h264", "av1"], default="auto"),
                    io.Combo.Input("loudness", options=LOUDNESS_OPTIONS, default="off", advanced=True, optional=True,
                                   tooltip=LOUDNESS_TOOLTIP),
                    io.Combo.Input("clean_head", options=["detect", "clean", "off"], default="detect", advanced=True,
                                   optional=True, tooltip=CLEAN_HEAD_TOOLTIP),
                    io.Int.Input("crf", default=-1, min=-1, max=63, advanced=True, optional=True, tooltip=CRF_TOOLTIP),
                    io.Boolean.Input("subtitles", default=False, advanced=True, optional=True,
                                     tooltip="Write .srt and .vtt beside the video from the packet prompt's quoted lines "
                                             "and time codes ([2s-4s], At 00:03, [00:05.5]). No speech recognition."),
                    MMH3.Input("packet", optional=True)],
            outputs=[io.Video.Output("video"), MMH3.Output("packet")],
            hidden=[io.Hidden.prompt, io.Hidden.extra_pnginfo],
            is_output_node=True,
        )

    @classmethod
    def execute(cls, video, filename_prefix, format, codec, packet=None, loudness="off", clean_head="detect",
                crf=-1, subtitles=False):
        saved, out, preview = save_video_result(video, filename_prefix, format, codec, packet, loudness=loudness,
                                                clean_head=clean_head, crf=crf, subtitles=subtitles,
                                                prompt=cls.hidden.prompt, extra_pnginfo=cls.hidden.extra_pnginfo)
        return io.NodeOutput(saved, out, ui=preview)


def save_video_result(video, filename_prefix, format="auto", codec="auto", packet=None, *, loudness="off",
                      clean_head="off", crf=-1, subtitles=False, prompt=None, extra_pnginfo=None):
    """Encode once into the output folder; return (video, packet, preview UI).

    ``loudness`` and ``clean_head`` change only the audio of the encoded file. The packet's PCM
    resource is untouched; reports go to ``extensions.mmh3_media.delivery_loudness`` /
    ``delivery_head`` (and ``delivery_subtitles``). ``format`` ``mov (ProRes 422 HQ)`` writes the
    10-bit ProRes + 24-bit PCM master; ``crf`` -1 keeps the encoder default.
    """
    import logging
    import os
    import folder_paths
    from comfy.cli_args import args

    if format not in FORMAT_OPTIONS or codec not in {"auto", "h264", "av1"}:
        raise MMH3ResourceError("Unsupported video format or codec")
    master = format == MASTER_FORMAT
    if master and codec != "auto":
        raise MMH3ResourceError("mov (ProRes 422 HQ) sets its own codec; set codec to auto")
    crf = -1 if crf is None else int(crf)
    if crf < -1 or (not master and crf > (63 if codec == "av1" or format == "webm" else 51)):
        raise MMH3ResourceError(f"crf {crf} is out of range: h264 0-51, AV1 0-63, or -1 for the encoder default")
    format = "mov" if master else ("webm" if codec == "av1" else "mp4") if format == "auto" else format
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
    source = video
    if master and not getattr(video, "mmh3_writes_master", False):
        video = MasterVideo(video)
    encoded, loudness_report = delivery_video(video, loudness, clean_head, packet)
    if encoded is not source and packet is not None:
        from dataclasses import replace
        # save_output_video binds the file to the payload it encoded: hand it the delivery copy.
        packet = replace(packet, payloads={rid: encoded if payload is source else payload
                                           for rid, payload in packet.payloads.items()})
    options = {"format": Types.VideoContainer(format), "codec": Types.VideoCodec("prores" if master else codec),
               "metadata": metadata or None}
    if master:
        options["bit_depth"] = 10
    elif crf >= 0:
        options["crf"] = crf
    saved, out = save_output_video(encoded, os.path.join(directory, filename), packet=packet,
                                   reader_factory=InputImpl.VideoFromFile, **options)
    head_report = loudness_report.pop("delivery_head", None)  # file videos fill the report while saving
    master_report = _master_report(encoded, crf) if master else None
    applied = loudness_report if loudness_report["mode"] == "normalize" else getattr(source, "mmh3_delivery_loudness", None)
    if applied is not None:
        saved.mmh3_delivery_loudness = applied  # the file holds the gain: a later Save must not add another
    log = logging.getLogger(__name__)
    if loudness_report["mode"] != "off":
        log.info("Delivery loudness for %s: %s", filename, loudness_report)
        if out is not None:
            out = out.set_extension_value("mmh3_media", "delivery_loudness", loudness_report)
    if master_report is not None:
        log.info("ProRes master %s: %s", filename, master_report)
        if out is not None:
            out = out.set_extension_value("mmh3_media", "delivery_master", master_report)
    if head_report is not None:
        note = _head_note(head_report)
        head_report.pop("warning", None)  # the QC entry's hint is written for the QC report, not for delivery
        if note:
            head_report["note"] = note
            log.info("Audio head of %s: %s", filename, note)
        if out is not None:
            out = out.set_extension_value("mmh3_media", "delivery_head", head_report)
    if subtitles:
        subtitle_report = save_subtitles(os.path.join(directory, filename), packet, source)
        log.info("Subtitles for %s: %s", filename, subtitle_report)
        if out is not None:
            out = out.set_extension_value("mmh3_media", "delivery_subtitles", subtitle_report)
    return saved, out, ui.PreviewVideo([ui.SavedResult(filename, subfolder, io.FolderType.output)])


def _master_report(encoded, crf):
    """The ProRes master's stats for the packet report (clipped PCM samples, an ignored crf)."""
    stats = getattr(encoded, "last_save_stats", None)
    if not isinstance(stats, dict):  # a master whose audio was replaced afterwards
        stats = getattr(getattr(encoded, "video", None), "last_save_stats", None)
    report = {"format": MASTER_FORMAT}
    if isinstance(stats, dict):
        report.update({key: stats[key] for key in ("codec", "pixel_format", "audio_codec", "encoded_frames",
                                                   "audio_samples", "pcm_clipped_samples") if key in stats})
    if crf >= 0:
        report["crf"] = "ignored: ProRes HQ has a fixed quality"
    return report


def _head_note(report):
    """One neutral line for the log and the report; the detector also fires on early pauses and pickups."""
    detection = report.get("detection") or {}
    if report.get("applied"):
        return f"faded out the first {report.get('cleaned_s', 0):.2f} s of the delivered copy"
    if detection.get("detected"):
        return (f"possible short sound then a pause at the start ({detection.get('burst_s', 0):.2f} s, then "
                f"{detection.get('pause_s', 0):.2f} s); listen to the first second")
    return ""


def save_subtitles(path, packet, video):
    """``.srt``/``.vtt`` beside ``path`` from the packet's generation prompt; a report.

    A Generate / Continue video is the whole generated window (a continuation keeps its repeated
    context) and the prompt's codes are on that window's clock, so cues are placed from frame 0.
    A stitched video uses the cues its assembly recorded on the assembled clock, as long as the
    video still has the assembled length (the stitched packet's own prompt is one segment's)."""
    from .subtitles import CONTRACT, assembly_record, packet_prompt, write_assembly_subtitles, write_prompt_subtitles
    try:
        frames = int(video.get_frame_count())
    except Exception:  # a VIDEO that cannot count frames: cues are not clipped to its end
        frames = None
    record, problem = assembly_record(packet, frames) if packet is not None else (None, "")
    if record is not None:
        return write_assembly_subtitles(path, record)
    if problem:
        return {"contract": CONTRACT, "source": "assembly", "cues": 0, "files": [], "warnings": [problem]}
    prompt = packet_prompt(packet) if packet is not None else None
    if not isinstance(prompt, str) or not prompt.strip():
        return {"contract": CONTRACT, "source": "prompt", "cues": 0, "files": [],
                "warnings": ["no prompt in the packet: connect the packet from Generate / Continue"]}
    return write_prompt_subtitles(path, prompt, frames=frames)


class MasterVideo:
    """Save Video's ProRes 422 HQ master for any VIDEO: frames stream one at a time through
    ``video_color`` (10-bit BT.709 4:2:2), audio is 24-bit PCM.

    In-memory IMAGE frames keep their float precision; a stitched or file source is decoded frame
    by frame (8-bit BT.709 yuv420p widens code for code). Audio: the VIDEO's own PCM when it carries
    one (``audio`` attribute or components), else the file's audio track decoded once."""

    def __init__(self, video):
        self.video = video
        inner = video.video if isinstance(video, DecodedVideo) else video
        self._components = inner if isinstance(inner, InputImpl.VideoFromComponents) else None
        if self._components is not None:
            self.audio = self._components.get_components().audio
        elif "audio" in getattr(video, "__dict__", {}):
            self.audio = video.audio

    def __getattr__(self, name):
        if name.startswith("__") or name in ("video", "_components"):  # copy.copy probes before __dict__ is set
            raise AttributeError(name)
        return getattr(self.video, name)

    def _frames(self):
        """``(frames, frame_rate, frame_count or None)`` without a full IMAGE batch where possible."""
        from fractions import Fraction
        video = self.video
        if self._components is not None:
            components = self._components.get_components()
            return iter(components.images), Fraction(components.frame_rate), len(components.images)
        # Video Stitch's streaming VIDEO: decode its segments directly, never through an h264 re-encode.
        stitched = getattr(video, "iter_frames", None)
        if callable(stitched):
            return stitched(), Fraction(video.get_frame_rate()), int(video.get_frame_count())
        try:
            video.get_stream_source  # noqa: B018 - a VIDEO without a stream holds its frames in memory
        except AttributeError:
            components = video.get_components()
            return iter(components.images), Fraction(components.frame_rate), len(components.images)
        return _file_frames(video), Fraction(video.get_frame_rate()), None

    def get_stream_source(self):
        raise MMH3ResourceError("A ProRes master is written by Save Video only")

    def save_to(self, path, *args, metadata=None, on_frame=None, **kwargs):
        import math
        from .video_output import write_master
        width, height = self.video.get_dimensions()
        frames, rate, count = self._frames()
        audio = self.__dict__["audio"] if "audio" in self.__dict__ else _file_audio(self.video)
        if audio is not None and audio.get("waveform") is not None:
            frame_total = count if count is not None else self.video.get_frame_count()
            # Comfy's own rule (VideoFromComponents.save_to): audio never runs past the last frame.
            limit = math.ceil(int(audio["sample_rate"]) * frame_total / rate)
            audio = {**audio, "waveform": audio["waveform"][..., :limit]}
        progress = on_frame if on_frame is not None else getattr(self.video, "on_frame", None)
        self.last_save_stats = write_master(path, frames, width=width, height=height, frame_rate=rate,
                                            frame_count=count, audio=audio, metadata=metadata, on_frame=progress)


def _open_source(video):
    import io as _io
    import av
    source = video.get_stream_source()
    if isinstance(source, _io.BytesIO):
        source.seek(0)
    return av.open(source)


def _file_frames(video):
    """Decoded frames of a file / stream VIDEO, one at a time (the video's own trim is not applied)."""
    if getattr(video, "get_active_trim_window", lambda: (0, 0))() != (0, 0) \
            or getattr(video, "get_active_crop_rect", lambda: None)() is not None:
        raise MMH3ResourceError("Trimmed or cropped file videos cannot be written as a ProRes master yet; "
                                "save as mp4, or decode to IMAGE and use Create Video")
    with _open_source(video) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        yield from container.decode(stream)


def _file_audio(video):
    """The last decodable audio track of a file / stream VIDEO as float PCM, or None."""
    import numpy as np
    import av
    import torch
    with _open_source(video) as container:
        track = _audio_track(container)
        if track is None:
            return None
        context = track.codec_context
        rate = int(context.sample_rate)
        resampler = av.AudioResampler(format="fltp", layout=context.layout.name, rate=rate)
        planes = [f.to_ndarray() for frame in container.decode(track) for f in resampler.resample(frame)]
        planes += [f.to_ndarray() for f in resampler.resample(None)]
    if not planes:
        return None
    return {"waveform": torch.from_numpy(np.concatenate(planes, axis=1)).unsqueeze(0), "sample_rate": rate}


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
            description='Final H3 delivery. Auto streams TRT/TAEH3 videos longer than 72 frames; the stock H3 VAE streams only when stream is selected. Audio and the joint AV latent remain unchanged.',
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
        active = select_stream(streaming if supported else 'off', frames or 0, supported, kind)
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
            node_id="MMH3VideoUpscale", is_deprecated=True, display_name="MMH3 Video Upscale", category=CATEGORY + "/Refine",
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
