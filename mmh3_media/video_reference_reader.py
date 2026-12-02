"""Read a 24-FPS reference window without decoding an entire file into RAM."""
import math
from pathlib import Path

import torch

from .errors import MMH3ResourceError
from .h3 import pcm_boundary
from .serializers import video_source_path


def _eof(start, end):
    return MMH3ResourceError(
        f"Video reference ends before requested window [{start}, {end}) at 24 FPS "
        f"({start / 24:.3f}–{end / 24:.3f} s). Shorten this generation or choose a longer source.")


def video_file_source(video):
    path, _ = video_source_path(video)
    if path is not None:
        return path, 0.0, 0.0
    # Byte-copy serialization correctly excludes an already trimmed VIDEO.
    # Reading can still use its original file, respecting the active trim.
    try:
        from comfy_api.latest import InputImpl
        if type(video) is InputImpl.VideoFromFile:
            source = video.get_stream_source()
            if isinstance(source, (str, Path)) and Path(source).is_file():
                start, duration = video.get_active_trim_window()
                return Path(source), float(start), float(duration)
    except (ImportError, AttributeError):
        pass
    return None, 0.0, 0.0


def _file_frames(path, start, end, trim_start=0.0, trim_duration=0.0):
    import av

    try:
        with av.open(str(path)) as container:
            if not container.streams.video:
                raise MMH3ResourceError("Reference file has no video stream")
            stream = container.streams.video[0]
            fps = float(stream.average_rate or getattr(stream, "guessed_rate", None) or 0)
            if not math.isfinite(fps) or fps <= 0:
                raise MMH3ResourceError("Video reference has no valid frame rate")
            origin = float((stream.start_time or 0) * stream.time_base) + trim_start
            if trim_duration > 0 and end / 24 > trim_duration + 1e-6:
                raise _eof(start, end)
            if stream.duration is not None and trim_start + end / 24 > float(stream.duration * stream.time_base) + 1e-6:
                raise _eof(start, end)
            if start or trim_start:
                container.seek(int((origin + start / 24) / float(stream.time_base)), stream=stream, backward=True)
            decoded = iter(container.decode(stream))
            following = next(decoded, None)
            current = None
            pixels = None
            output = []
            for index in range(start, end):
                timestamp = origin + index / 24
                while following is not None:
                    if following.pts is None:
                        raise MMH3ResourceError("Video reference requires presentation timestamps for timeline slicing")
                    if float(following.pts * following.time_base) > timestamp + 1e-7:
                        break
                    current, following = following, next(decoded, None)
                    pixels = None
                if current is None:
                    raise MMH3ResourceError("Video seek did not return the frame preceding the reference window")
                last_end = (origin - trim_start + float(stream.duration * stream.time_base)
                            if stream.duration is not None else float(current.pts * current.time_base)
                            + (float(current.duration * current.time_base) if getattr(current, "duration", 0) else 1 / fps))
                if following is None and timestamp >= last_end - 1e-7:
                    raise _eof(start, end)
                if pixels is None:
                    pixels = torch.from_numpy(current.to_ndarray(format="rgb24")).float().div_(255)
                output.append(pixels)
            if following is None and origin + end / 24 > last_end + 1e-6:
                raise _eof(start, end)
            return torch.stack(output), fps, int(stream.frames or 0)
    except MMH3ResourceError:
        raise
    except Exception as exc:  # PyAV/container errors have no common base class.
        raise MMH3ResourceError(f"Could not read video reference window: {exc}") from exc


def slice_reference_audio(audio, start, end):
    """Use absolute PCM boundaries; paired short tracks end in silence."""
    if audio is None:
        return None
    from .audio_preservation import checked_audio
    wave, rate = checked_audio(audio)
    left, right = pcm_boundary(start, rate), pcm_boundary(end, rate)
    result = wave[..., left:min(right, wave.shape[-1])]
    if result.shape[-1] < right - left:
        result = torch.nn.functional.pad(result, (0, right - left - result.shape[-1]))
    return {"waveform": result, "sample_rate": rate}


def read_video_reference_window(video, start, end, *, include_audio=False):
    path, trim_start, trim_duration = video_file_source(video)
    if path is not None:
        frames, fps, count = _file_frames(path, start, end, trim_start, trim_duration)
        audio = None
        if include_audio:
            # The native VIDEO trim is immutable and bounds both decoders.
            if not hasattr(video, "as_trimmed"):
                raise MMH3ResourceError("Embedded reference audio slicing requires VIDEO.as_trimmed()")
            audio = video.as_trimmed(start / 24, (end - start) / 24, strict_duration=True).get_components().audio
        return frames, audio, fps, count
    # Tensor-backed VIDEOs already own their frames. Unknown providers retain
    # their standard get_components contract; never serialize them to slice.
    components = video.get_components()
    images = getattr(components, "images", None)
    try:
        fps = float(components.frame_rate)
    except (AttributeError, ValueError, TypeError, ZeroDivisionError) as exc:
        raise MMH3ResourceError("Video reference has an invalid frame rate") from exc
    if not isinstance(images, torch.Tensor) or images.ndim != 4 or images.shape[0] < 1:
        raise MMH3ResourceError("Reference video must contain IMAGE frames [T,H,W,C]")
    if not math.isfinite(fps) or fps <= 0:
        raise MMH3ResourceError("Video reference has an invalid frame rate")
    if end * fps / 24 > images.shape[0] + 1e-6:
        raise _eof(start, end)
    indexes = torch.floor(torch.arange(start, end, dtype=torch.float64, device=images.device) * fps / 24).long()
    frames = images.index_select(0, indexes)
    audio = slice_reference_audio(getattr(components, "audio", None), start, end) if include_audio else None
    return frames, audio, fps, int(images.shape[0])


def read_video_soundtrack(video):
    """Preserve a file's full soundtrack without materializing its RGB frames."""
    path, trim_start, trim_duration = video_file_source(video)
    if path is None:
        return getattr(video.get_components(), "audio", None)
    import av
    from .pcm_storage import allocate_pcm, copy_pcm

    chunks, cursor = [], 0
    try:
        with av.open(str(path)) as container:
            if not container.streams.audio:
                return None
            origin = 0.0
            if container.streams.video:
                stream = container.streams.video[0]
                origin = float((stream.start_time or 0) * stream.time_base)
            resampler = av.AudioResampler(format="fltp", layout="stereo", rate=32000)
            def collect(frame):
                nonlocal cursor
                for part in resampler.resample(frame):
                    wave = torch.from_numpy(part.to_ndarray().copy())[None]
                    start = round((float(part.pts * part.time_base) - origin) * 32000) if part.pts is not None else cursor
                    if start < 0:
                        wave, start = wave[..., -start:], 0
                    if wave.shape[-1]:
                        chunks.append((start, wave))
                        cursor = max(cursor, start + wave.shape[-1])
            for frame in container.decode(container.streams.audio[0]):
                collect(frame)
            collect(None)
        if not cursor:
            raise MMH3ResourceError("Video soundtrack contains no decoded samples")
        output = allocate_pcm(2, cursor)
        output.zero_()
        for start, wave in chunks:
            copy_pcm(output, start, wave)
        left = round(trim_start * 32000)
        right = left + round(trim_duration * 32000) if trim_duration > 0 else cursor
        return {"waveform": output[..., left:right], "sample_rate": 32000}
    except MMH3ResourceError:
        raise
    except Exception as exc:  # PyAV/container errors have no common base class.
        raise MMH3ResourceError(f"Could not read video reference soundtrack: {exc}") from exc
