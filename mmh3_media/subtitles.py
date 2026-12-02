"""SRT/WebVTT sidecars from quoted prompt lines placed by prompt time codes (no ASR).

Times come from the same time-code grammar ``prompt_timing`` rewrites: ``[Xs-Ys]``,
``At MM:SS.mmm`` opening a sentence or ``[Shot N]`` block, and ``[MM:SS.mmm]``. A cue
holds the quoted lines between one code and the next. The parsed prompt is the one
that reached the model, so its codes are already on the generated window's clock
(continuations included); ``offset_frames`` moves that clock onto the delivered video.
An assembly (Video/Latent Stitch) records its cues on the assembled clock with
``stitch_subtitles``; Save Video writes those instead of re-reading one segment's prompt.
Quotes outside any time code are not guessed and only counted. H3 is not bound to
speak inside the window, so a cue can lead or lag the speech by about half a second.
"""
from __future__ import annotations

import re
from fractions import Fraction
from pathlib import Path
from typing import Any

from .constants import FPS
from .prompt_timing import _CODE, _QUOTED, _parse

CONTRACT = "mmh3_prompt_subtitles_v1"
SECONDS_PER_WORD = Fraction(36, 100)
MIN_CUE_SECONDS = Fraction(1)
MAX_CUE_SECONDS = Fraction(7)  # an estimated cue (no end code) never outstays a usual subtitle
# Speech marks: prompt_timing's set (which decides what is a time code) plus German „…“.
_SPEECH = re.compile(_QUOTED.pattern + r"|„[^“”\n]*[“”]")


def _codes(prompt: str, length: Fraction | None) -> list[tuple[re.Match, Fraction, Fraction | None]]:
    quoted = [m.span() for m in _QUOTED.finditer(prompt)]
    found = []
    for match in _CODE.finditer(prompt):
        if any(a < match.end() and match.start() < b for a, b in quoted):
            continue
        if match["at"] and prompt[:match.start()].rstrip(" \t")[-1:] not in ("", "\n", ".", "!", "?", "]"):
            continue  # prose "at 00:03", as in prompt_timing
        start = _parse(match["at"] or match["start"] or match["clock"])
        if length is not None and start >= length:
            continue  # a time of day, not a cue in this window
        found.append((match, start, _parse(match["end"]) if match["end"] else None))
    return found


def _text(quote: str) -> str:
    return " ".join(quote[1:-1].split())


def prompt_cues(prompt: str | None, *, frames: int | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Cues on the generated window's clock (seconds as ``Fraction``) and a report."""
    prompt = str(prompt or "")
    length = Fraction(frames, FPS) if frames else None
    codes = _codes(prompt, length)
    quotes = [(m.start(), _text(m[0])) for m in _SPEECH.finditer(prompt) if _text(m[0])]
    cues, placed = [], set()
    for number, (match, start, end) in enumerate(codes):
        stop = codes[number + 1][0].start() if number + 1 < len(codes) else len(prompt)
        lines = [text for position, text in quotes if match.end() <= position < stop]
        placed.update(position for position, _ in quotes if match.end() <= position < stop)
        if not lines:
            continue
        if end is None:
            words = sum(len(line.split()) for line in lines)
            end = start + min(MAX_CUE_SECONDS, max(MIN_CUE_SECONDS, SECONDS_PER_WORD * words))
            following = [s for _, s, _ in codes[number + 1:] if s > start]
            if following:
                end = min(end, min(following))
        if length is not None:
            end = min(end, length)
        if end > start:
            cues.append({"start": start, "end": end, "text": "\n".join(lines), "code": match[0]})
    untimed = sum(1 for position, _ in quotes if position not in placed)
    warnings = [f"{untimed} quoted line(s) have no time code and were left out"] if untimed else []
    cues.sort(key=lambda cue: (cue["start"], cue["end"]))
    return cues, {"contract": CONTRACT, "source": "prompt", "cues": len(cues),
                  "untimed_quotes": untimed, "warnings": warnings}


def place_cues(cues, *, offset_frames: int = 0, window_start_frame: int = 0,
               window_end_frame: int | None = None) -> list[dict[str, Any]]:
    """Move window cues to output time, keeping only the owned window ``[start, end)`` frames."""
    low = Fraction(window_start_frame, FPS)
    high = None if window_end_frame is None else Fraction(window_end_frame, FPS)
    shift = Fraction(offset_frames - window_start_frame, FPS)
    placed = []
    for cue in cues:
        start, end = max(cue["start"], low), cue["end"] if high is None else min(cue["end"], high)
        if end > start:
            placed.append({**cue, "start": start + shift, "end": end + shift})
    return placed


def _clock(seconds: Fraction, separator: str) -> str:
    milliseconds = max(0, round(seconds * 1000))
    seconds_total, millis = divmod(milliseconds, 1000)
    minutes, secs = divmod(seconds_total, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{separator}{millis:03d}"


def _vtt_escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def srt_text(cues) -> str:
    # "-->" inside text would read as a timing line to SRT parsers.
    blocks = [f"{n}\n{_clock(c['start'], ',')} --> {_clock(c['end'], ',')}\n{c['text'].replace('-->', '->')}\n"
              for n, c in enumerate(cues, 1)]
    return "\n".join(blocks)


def vtt_text(cues) -> str:
    blocks = ["WEBVTT\n\nNOTE Timed from prompt time codes, not from speech recognition.\n"]
    blocks += [f"{_clock(c['start'], '.')} --> {_clock(c['end'], '.')}\n{_vtt_escape(c['text'])}\n" for c in cues]
    return "\n".join(blocks)


def write_subtitles(video_path: str | Path, cues) -> list[Path]:
    """Write ``<video>.srt`` and ``<video>.vtt`` beside the video; nothing when there are no cues."""
    if not cues:
        return []
    base = Path(video_path)
    written = []
    for suffix, render in ((".srt", srt_text), (".vtt", vtt_text)):
        path = base.with_suffix(suffix)
        path.write_text(render(cues), encoding="utf-8", newline="\n")
        written.append(path)
    return written


def write_prompt_subtitles(video_path: str | Path, prompt: str | None, *, frames: int | None = None,
                           offset_frames: int = 0, window_start_frame: int = 0) -> dict[str, Any]:
    """One-call sidecar for a saved clip whose frame 0 is window frame ``window_start_frame``."""
    cues, report = prompt_cues(prompt, frames=frames)
    cues = place_cues(cues, offset_frames=offset_frames, window_start_frame=window_start_frame, window_end_frame=frames)
    report["cues"] = len(cues)
    report["files"] = [path.name for path in write_subtitles(video_path, cues)]
    return report


def packet_prompt(packet) -> str | None:
    """The prompt that reached the model: its time codes are on that packet's window clock."""
    return (getattr(packet, "manifest", {}).get("generation") or {}).get("prompt")


def stitch_subtitles(prompts, frame_counts, windows, *, overlap_frames: int = 0) -> dict[str, Any]:
    """Cues of an assembled video on its own clock, as a JSON record for the assembly report.

    ``windows`` are the per-segment source ranges the assembly plays (``start_frame``/``end_frame``
    as ``context_ownership.context_stitch_windows`` returns them: repeated context, a Continue from
    cut and Prepend/Loop/Bridge copies already removed). Segment ``i`` starts on the output clock
    where segment ``i-1`` ended minus ``overlap_frames``. A crossfade's frames belong to the side
    that is not a copy: the outgoing segment, unless its window runs on into its re-render of the
    next clip's head (Prepend/Bridge). A cue wholly outside the owned range is dropped, one
    crossing its edge is clipped there.
    """
    overlap = int(overlap_frames)
    cues, warnings, untimed, position, handed = [], [], 0, 0, False
    for index, (prompt, frames, window) in enumerate(zip(prompts, frame_counts, windows)):
        right = (window.get("context_frames") or (0, 0))[1]
        hands = bool(overlap and window.get("applied") and right and window["end_frame"] > int(frames) - right)
        start = int(window["start_frame"]) + (overlap if index and not handed else 0)
        end = int(window["end_frame"]) - (overlap if hands else 0)
        window_cues, report = prompt_cues(prompt, frames=int(frames))
        cues += place_cues(window_cues, offset_frames=position, window_start_frame=start, window_end_frame=end)
        untimed += report["untimed_quotes"]
        warnings += [f"Segment {index + 1}: {text}" for text in report["warnings"]]
        position, handed = position + max(0, end - start), hands
    rows = [{"start_ms": round(c["start"] * 1000), "end_ms": round(c["end"] * 1000), "text": c["text"]}
            for c in sorted(cues, key=lambda c: (c["start"], c["end"]))]
    return {"contract": CONTRACT, "source": "assembly", "output_frames": position, "untimed_quotes": untimed,
            "warnings": warnings,
            "cues": [row for row in rows if row["end_ms"] > row["start_ms"]]}


def assembly_record(packet, frames: int | None) -> tuple[dict[str, Any] | None, str]:
    """This packet's stitch cue record and, when it no longer fits the video, why not.

    The record belongs to the frames the assembly produced: it applies while the packet's last
    process is that stitch (or a re-decode or refine of its latent, which keep its
    clock) and its latent/video are still the ones that process recorded. A Continue or Edit of the
    stitched packet inherits the extension, but its frames are its own: its prompt applies.
    """
    from .context_ownership import ASSEMBLY_OPERATIONS, current_timeline_claim
    extensions = (getattr(packet, "manifest", {}).get("extensions") or {}).get("mmh3_media") or {}
    record = (extensions.get("assembly") or {}).get("subtitles")
    claim = current_timeline_claim(packet) or {}
    if not (isinstance(record, dict) and record.get("contract") == CONTRACT
            and claim.get("operation") in ASSEMBLY_OPERATIONS):
        return None, ""  # no assembly, or the packet was regenerated since: its own prompt applies
    if frames not in (None, record.get("output_frames")):
        return None, (f"the video has {frames} frames, the assembly {record.get('output_frames')}: "
                      "its cues no longer fit and no subtitles were written")
    return record, ""


def write_assembly_subtitles(video_path: str | Path, record: dict[str, Any]) -> dict[str, Any]:
    """Sidecars from a ``stitch_subtitles`` record; the report counts cues instead of listing them."""
    cues = [{"start": Fraction(c["start_ms"], 1000), "end": Fraction(c["end_ms"], 1000), "text": c["text"]}
            for c in record.get("cues") or ()]
    report = {key: value for key, value in record.items() if key != "cues"}
    report["cues"] = len(cues)
    report["files"] = [path.name for path in write_subtitles(video_path, cues)]
    return report


__all__ = ["CONTRACT", "assembly_record", "packet_prompt", "place_cues", "prompt_cues", "srt_text", "stitch_subtitles", "vtt_text",
           "write_assembly_subtitles", "write_prompt_subtitles", "write_subtitles"]
