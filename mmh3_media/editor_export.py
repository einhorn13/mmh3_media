"""Editor hand-off: segment clips, WAV and an EDL/OTIO timeline from an assembly map.

Each accepted segment file is delivered whole (repeated continuation context included)
and trimmed by its source in-point (and, after a Continue from cut, its out-point), so the
timeline holds exactly the assembled frames and an editor can still release the head or tail back. Both tracks are on the 24 FPS frame
clock (V1 and A1 cut on the same frames, as editors expect); the exact PCM ranges of the
assembly map (``stitch.pcm_boundary``) are kept in clip metadata and ``editor.json``.
Media paths are relative to the package folder, so it can be moved as a whole. No
opentimelineio package: OTIO is written as its JSON schema, the EDL as CMX3600 text.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import struct
from fractions import Fraction
from pathlib import Path
from typing import Any, Mapping, Sequence

from .constants import AUDIO_SAMPLE_RATE, FPS
from .errors import MMH3ResourceError

CONTRACT = "mmh3_editor_package_v1"
RECORD_START_FRAME = 3600 * FPS  # 01:00:00:00, the usual programme start
EDL_MAX_EVENTS = 999  # CMX3600 event numbers have three digits
_PCM_BLOCK = 1 << 20
NOTES = (
    "Media paths are relative to this folder; move the folder as a whole.",
    "V1 and A1 are hard cuts on whole 24 FPS frames; each clip's source in-point skips the repeated "
    "continuation context, so the timeline holds exactly the frames of final.mp4.",
    "Seam crossfades and loudness processing of the delivered mix are not rebuilt as transitions; "
    "master.wav is that delivered mix, A1 holds each segment's own PCM.",
    "Clips may carry their own embedded audio; use A1 or master.wav and mute the clips' sound.",
    "Source timecodes assume every clip and WAV starts at 00:00:00:00.",
)
CUT_NOTE = ("A clip whose source out-point ends before its last frame was continued from an earlier point "
            "(Continue from); its tail is another future of the take and is not in final.mp4.")


def timecode(frame: int, fps: int = FPS) -> str:
    """Non-drop-frame ``HH:MM:SS:FF`` by integer arithmetic (no drift)."""
    if type(frame) is not int or frame < 0:
        raise MMH3ResourceError("Timecode frame must be a nonnegative integer")
    seconds, frames = divmod(frame, fps)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}:{frames:02d}"


def _waveform(audio: Any):
    value = audio.get("waveform") if isinstance(audio, Mapping) else audio
    if value is None or value.ndim not in (2, 3) or (value.ndim == 3 and int(value.shape[0]) != 1):
        raise MMH3ResourceError("WAV export needs [channels,samples] or [1,channels,samples] audio")
    return value[0] if value.ndim == 3 else value


def write_wav(path: str | Path, audio: Any, sample_rate: int = AUDIO_SAMPLE_RATE) -> int:
    """Write IEEE float32 WAV (bit-exact for float32 PCM); return the sample count."""
    waveform = _waveform(audio).detach().to("cpu")
    channels, samples = int(waveform.shape[0]), int(waveform.shape[1])
    data = channels * samples * 4
    if data > 0xFFFFFFFF - 50:
        raise MMH3ResourceError("Audio is too long for a RIFF WAV file (4 GiB)")
    header = (b"RIFF" + struct.pack("<I", 4 + 26 + 12 + 8 + data) + b"WAVE"
              + b"fmt " + struct.pack("<IHHIIHHH", 18, 3, channels, int(sample_rate),
                                      int(sample_rate) * channels * 4, channels * 4, 32, 0)
              + b"fact" + struct.pack("<II", 4, samples) + b"data" + struct.pack("<I", data))
    with Path(path).open("wb") as handle:
        handle.write(header)
        for start in range(0, samples, _PCM_BLOCK):
            block = waveform[:, start:start + _PCM_BLOCK].float().transpose(0, 1).contiguous()
            handle.write(block.numpy().astype("<f4", copy=False).tobytes())
    return samples


def _rt(value: int | float, rate: int) -> dict[str, Any]:
    return {"OTIO_SCHEMA": "RationalTime.1", "rate": float(rate), "value": float(value)}


def _range(start: int | float, duration: int | float, rate: int) -> dict[str, Any]:
    return {"OTIO_SCHEMA": "TimeRange.1", "start_time": _rt(start, rate), "duration": _rt(duration, rate)}


def _clip(name: str, url: str, available: tuple[Any, Any], used: tuple[int, int],
          metadata: Mapping[str, Any]) -> dict[str, Any]:
    reference = {"OTIO_SCHEMA": "ExternalReference.1", "name": name, "target_url": url,
                 "available_range": _range(available[0], available[1], FPS),
                 "available_image_bounds": None, "metadata": {}}
    return {"OTIO_SCHEMA": "Clip.2", "name": name, "source_range": _range(used[0], used[1], FPS),
            "effects": [], "markers": [], "enabled": True, "color": None, "metadata": {"mmh3": dict(metadata)},
            "media_references": {"DEFAULT_MEDIA": reference}, "active_media_reference_key": "DEFAULT_MEDIA"}


def _composition(schema: str, name: str, children: list, **extra) -> dict[str, Any]:
    return {"OTIO_SCHEMA": schema, "name": name, **extra, "children": children, "source_range": None,
            "effects": [], "markers": [], "enabled": True, "color": None, "metadata": {}}


def otio_timeline(clips: Sequence[Mapping[str, Any]], *, title: str, metadata: Mapping[str, Any] | None = None) -> dict:
    """OTIO ``Timeline.1``: V1 picture and A1 segment WAVs, both on the 24 FPS frame clock."""
    video, audio = [], []
    for clip in clips:
        info = {"segment_id": clip["segment_id"], "revision": clip["revision"], "reel": clip["reel"],
                "archive_sha256": clip["sha256"], "record_in_frame": clip["record_in"]}
        used = (clip["source_in"], clip["source_out"] - clip["source_in"])
        video.append(_clip(clip["name"], clip["video_file"], (0, clip["source_frames"]), used,
                           {**info, "video_sha256": clip["video_sha256"]}))
        if clip.get("audio_file"):
            # Whole frames of a 32 kHz file: the WAV may end mid-frame, so its length is fractional.
            length = float(Fraction(clip["audio_samples"] * FPS, clip["sample_rate"]))
            audio.append(_clip(clip["audio_name"], clip["audio_file"], (0, length), used,
                               {**info, "sample_rate": clip["sample_rate"], "pcm_in": clip["audio_in"],
                                "pcm_out": clip["audio_out"], "record_in_sample": clip["audio_record_in"]}))
    tracks = [_composition("Track.1", "V1", video, kind="Video")]
    if audio:
        tracks.append(_composition("Track.1", "A1", audio, kind="Audio"))
    return {"OTIO_SCHEMA": "Timeline.1", "name": title, "global_start_time": _rt(RECORD_START_FRAME, FPS),
            "tracks": _composition("Stack.1", "tracks", tracks),
            "metadata": {"mmh3": {"contract": CONTRACT, **dict(metadata or {})}}}


def _edl_event(number: int, reel: str, channel: str, source_in: int, source_out: int, record_in: int,
               clip_name: str) -> list[str]:
    record_in += RECORD_START_FRAME
    return [f"{number:03d}  {reel:<8} {channel:<5} C        {timecode(source_in)} {timecode(source_out)} "
            f"{timecode(record_in)} {timecode(record_in + source_out - source_in)}",
            f"* FROM CLIP NAME: {clip_name}"]


def edl_text(clips: Sequence[Mapping[str, Any]], *, title: str, audio_file: str | None = None) -> str:
    """CMX3600 list, 24 FPS non-drop: a ``V`` event per clip and an ``A``/``AA`` event per WAV."""
    lines = [f"TITLE: {''.join(ch for ch in title if ch.isprintable())[:70]}", "FCM: NON-DROP FRAME", ""]
    number = 0
    for clip in clips:
        tracks = [(clip["reel"], "V", clip["video_file"])]
        if clip.get("audio_file"):
            tracks.append((clip["reel"] + "A", "AA" if clip["audio_channels"] >= 2 else "A", clip["audio_file"]))
        for reel, channel, name in tracks:
            number += 1
            if number > EDL_MAX_EVENTS or len(reel) > 8:
                raise MMH3ResourceError("Timeline is too long for a CMX3600 EDL; use timeline.otio")
            lines += _edl_event(number, reel, channel, clip["source_in"], clip["source_out"], clip["record_in"],
                                name.rsplit("/", 1)[-1])
            lines.append(f"* MMH3 SEGMENT: {clip['segment_id']} REVISION {clip['revision']}")
            lines.append("")
    if audio_file:
        lines.append(f"* MASTER AUDIO: {audio_file} STARTS AT {timecode(RECORD_START_FRAME)}")
    return "\r\n".join(lines) + "\r\n"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _export_video(packet, root: Path, stem: str) -> tuple[str, str]:
    """Link or byte-copy the archived video file; re-encode only when it is not a file."""
    from .archive import get_resource_payload
    from .serializers import video_source_path
    descriptor = packet.get_primary("video")
    if descriptor is None:
        raise MMH3ResourceError("Editor export: segment has no primary video")
    video = get_resource_payload(packet, descriptor)
    source, suffix = video_source_path(video)
    if source is not None:
        suffix = suffix if re.fullmatch(r"\.[a-z0-9]{1,8}", suffix or "") else ".mp4"
        name = f"clips/{stem}{suffix}"
        try:
            # The extracted archive member is immutable (replaced, never rewritten), so a hard
            # link on the same volume hands the editor the same bytes without another copy.
            os.link(source, root / name)
            return name, "hardlink"
        except OSError:
            shutil.copyfile(source, root / name)
            return name, "byte_copy"
    name = f"clips/{stem}.mp4"
    video.save_to(str(root / name), format="mp4", codec="h264")
    return name, "reencoded"


def write_editor_package(directory: str | Path, segments: Sequence[Mapping[str, Any]], *,
                         output_frames: int, output_audio_samples: int, master_audio: Any = None,
                         audio_mix: Mapping[str, Any] | None = None, title: str = "MMH3 project") -> dict[str, Any]:
    """Write ``clips/``, ``audio/``, ``master.wav``, ``timeline.otio``, ``timeline.edl`` and ``editor.json``.

    ``segments`` are assembly-preview items plus ``packet_path``. ``directory`` must be new
    or empty; publish it by renaming the whole folder.
    """
    from .archive import get_resource_payload, load_archive
    root = Path(directory)
    (root / "clips").mkdir(parents=True, exist_ok=True)
    (root / "audio").mkdir(exist_ok=True)
    clips, cursor, audio_cursor = [], 0, 0
    for number, item in enumerate(segments, 1):
        if int(item["output_start_frame"]) != cursor:
            raise MMH3ResourceError("Editor export: segment record times are not contiguous")
        source_in, source_out = int(item["video_trim_start_frame"]), int(item["video_trim_end_frame"])
        if not 0 <= source_in < source_out:
            raise MMH3ResourceError("Editor export: segment owns no frames")
        packet = load_archive(Path(str(item["packet_path"])), verify="manifest")
        stem = f"S{number:03d}_r{int(item['revision'])}"
        video_file, mode = _export_video(packet, root, stem)
        clip = {"name": stem, "reel": f"S{number:03d}", "segment_id": item["segment_id"],
                "revision": item["revision"], "sha256": item.get("sha256"), "video_file": video_file,
                # The clip file is whole: a Continue from cut ends the used range before its last frame.
                "video_mode": mode, "video_sha256": _sha256(root / video_file),
                "source_frames": max(source_out, int(item.get("source_frames") or source_out)),
                "source_in": source_in, "source_out": source_out, "record_in": cursor}
        descriptor = packet.get_primary("audio")
        if descriptor is not None:
            audio = get_resource_payload(packet, descriptor)
            audio_file = f"audio/{stem}.wav"
            rate = int(audio.get("sample_rate") or AUDIO_SAMPLE_RATE)
            clip.update(audio_file=audio_file, audio_name=f"{stem}_audio", sample_rate=rate,
                        audio_channels=int(_waveform(audio).shape[0]),
                        audio_samples=write_wav(root / audio_file, audio, rate),
                        audio_in=int(item["audio_trim_start"]), audio_out=int(item["audio_trim_end"]),
                        audio_record_in=audio_cursor)
            audio_cursor += clip["audio_out"] - clip["audio_in"]
        cursor += source_out - source_in
        clips.append(clip)
    if cursor != output_frames:
        raise MMH3ResourceError("Editor export: segment durations differ from the assembled frame count")
    if clips and all("audio_file" in c for c in clips) and audio_cursor != output_audio_samples:
        raise MMH3ResourceError("Editor export: segment PCM ranges differ from the assembled sample count")
    master = None
    if master_audio is not None:
        if write_wav(root / "master.wav", master_audio) != output_audio_samples:
            raise MMH3ResourceError("Editor export: master PCM length differs from the assembly")
        master = "master.wav"
    try:
        edl = edl_text(clips, title=title, audio_file=master)
    except MMH3ResourceError:
        edl = None
    seams = (audio_mix or {}).get("seam_smoothing") or {}
    receipt = {"contract": CONTRACT, "fps": FPS, "output_frames": output_frames,
               "output_audio_samples": output_audio_samples, "master_audio": master,
               "record_start": timecode(RECORD_START_FRAME), "timeline": "timeline.otio",
               "edl": "timeline.edl" if edl is not None else None,
               "transitions": "cut", "mix_seam_crossfade_ms": seams.get("crossfade_ms"),
               "mix_seams_smoothed": sum(1 for s in seams.get("seams", ()) if s.get("mode") != "skipped"),
               "notes": list(NOTES) + ([CUT_NOTE] if any(c["source_out"] < c["source_frames"] for c in clips) else [])
                        + ([] if edl is not None else ["No EDL: more than 999 CMX3600 events."]),
               "clips": [{k: c.get(k) for k in ("name", "reel", "segment_id", "revision", "video_file", "video_mode",
                                                "video_sha256", "source_in", "source_out", "record_in",
                                                "audio_file", "audio_in", "audio_out", "audio_record_in")}
                         for c in clips]}
    timeline = otio_timeline(clips, title=title, metadata={"reels": {c["reel"]: c["name"] for c in clips},
                                                          "master_audio": master})
    (root / "timeline.otio").write_text(json.dumps(timeline, ensure_ascii=False, indent=2), encoding="utf-8")
    if edl is not None:
        (root / "timeline.edl").write_bytes(edl.encode("ascii", "replace"))
    (root / "editor.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding="utf-8")
    return receipt


__all__ = ["CONTRACT", "RECORD_START_FRAME", "edl_text", "otio_timeline", "timecode", "write_editor_package", "write_wav"]
