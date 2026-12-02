"""Shot list text -> Studio scenes: one prompt per paragraph (or per line), optional duration.

Format, chosen automatically:

- text with blank lines: every paragraph is one scene (its lines stay together);
- text without blank lines: every non-empty line is one scene.

A scene may start or end with a duration in square brackets: ``[6s]``, ``[6.5 sec]``,
``[4,5]``. Scenes without one share the master audio left after the timed ones.
Works without a ComfyUI server.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from fractions import Fraction

from .errors import MMH3ResourceError

MIN_SCENE_SECONDS = 1.0
MAX_SCENE_SECONDS = 15.0  # the Project Manager limit; one H3 window owns at most 362 frames
_FPS = Fraction(24, 1)
_UNIT = r"(?:s|sec|secs|seconds?)?"
_HEAD = re.compile(r"^\s*\[([^\]]*)\]\s*")
_TAIL = re.compile(r"\s*\[([^\]]*)\]\s*$")
_NUMBER = re.compile(r"^([0-9]+(?:[.,][0-9]*)?|[.,][0-9]+)\s*" + _UNIT + r"$", re.IGNORECASE)


@dataclass(frozen=True)
class Shot:
    line: int
    prompt: str
    seconds: float | None = None


def _duration(raw: str, line: int) -> float:
    match = _NUMBER.match(raw.strip())
    if not match:
        raise MMH3ResourceError(f"Shot list line {line}: [{raw}] is not a duration; write it like [6s] or [6.5 sec]")
    seconds = float(match.group(1).replace(",", "."))
    if not math.isfinite(seconds) or not MIN_SCENE_SECONDS <= seconds <= MAX_SCENE_SECONDS:
        raise MMH3ResourceError(f"Shot list line {line}: a scene lasts {MIN_SCENE_SECONDS:g} to {MAX_SCENE_SECONDS:g} seconds, got [{raw}]")
    return seconds


def _shot(text: str, line: int) -> Shot:
    seconds = None
    for pattern in (_HEAD, _TAIL):
        match = pattern.search(text)
        # Only a bracket that starts like a number is a duration; [close-up] stays prompt text.
        if match and re.match(r"\s*[0-9.,+-]", match.group(1)):
            if seconds is not None:
                raise MMH3ResourceError(f"Shot list line {line}: give one duration per scene")
            seconds = _duration(match.group(1), line)
            text = text[:match.start()] + text[match.end():]
    prompt = text.strip()
    if not prompt:
        raise MMH3ResourceError(f"Shot list line {line}: the scene has no prompt")
    return Shot(line, prompt, seconds)


def parse_shot_list(text: str) -> list[Shot]:
    """Scenes in order; a mistake is reported with the line number where its scene starts."""
    if not isinstance(text, str) or not text.strip():
        raise MMH3ResourceError("Shot list is empty: write one scene prompt per paragraph or per line")
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    paragraphs = _has_inner_blank(lines)
    shots, block, start = [], [], 0
    for number, line in enumerate(lines, 1):
        if not paragraphs:
            if line.strip():
                shots.append(_shot(line, number))
            continue
        if line.strip():
            if not block:
                start = number
            block.append(line.rstrip())
        elif block:
            shots.append(_shot("\n".join(block), start))
            block = []
    if block:
        shots.append(_shot("\n".join(block), start))
    return shots


def _has_inner_blank(lines: list) -> bool:
    filled = [i for i, line in enumerate(lines) if line.strip()]
    return any(not lines[i].strip() for i in range(filled[0], filled[-1] + 1))


def allocate_frames(shots: list[Shot], total_frames: int) -> list[int]:
    """Owned frames per scene on the 24 FPS grid, covering the master audio from frame 0.

    Timed scenes keep their duration; untimed ones split the rest evenly. A list
    shorter than the audio leaves the rest to Studio's default scene length; the
    scene that crosses the end is cut there.
    """
    from .automation import _frames  # the planner's own seconds -> 24 FPS rounding
    timed = [_frames(s.seconds, _FPS, minimum=1) if s.seconds is not None else None for s in shots]
    untimed = [i for i, value in enumerate(timed) if value is None]
    if untimed:
        rest = int(total_frames) - sum(v for v in timed if v is not None)
        if rest < len(untimed):
            shot = shots[untimed[0]]
            raise MMH3ResourceError(f"Shot list line {shot.line}: the timed scenes already fill the master audio "
                                    f"({total_frames / 24:.2f} s); give this scene a duration or remove one")
        share, extra = divmod(rest, len(untimed))
        if share < MIN_SCENE_SECONDS * 24:
            shot = shots[untimed[0]]
            raise MMH3ResourceError(f"Shot list line {shot.line}: scenes without a duration would last {share / 24:.2f} s; "
                                    f"give fewer scenes or shorter durations to the timed ones")
        for order, index in enumerate(untimed):
            timed[index] = share + (1 if order < extra else 0)
    frames, start = [], 0
    for shot, value in zip(shots, timed):
        if start >= total_frames:
            raise MMH3ResourceError(f"Shot list line {shot.line}: this scene starts after the master audio ends "
                                    f"({total_frames / 24:.2f} s); shorten the scenes before it or remove it")
        value = min(value, int(total_frames) - start)
        if value / 24 > MAX_SCENE_SECONDS:
            raise MMH3ResourceError(f"Shot list line {shot.line}: this scene would last {value / 24:.2f} s, more than "
                                    f"{MAX_SCENE_SECONDS:g} s; add scenes or give durations")
        frames.append(value)
        start += value
    return frames


def coverage_note(shots: list[Shot], frames: list[int], total_frames: int) -> str:
    """What the user should know: the master audio sets the length, not the list."""
    from .automation import _frames
    covered = sum(frames)
    text = f"Shot list: {len(shots)} scenes cover {covered / 24:.2f} s of the {total_frames / 24:.2f} s master audio"
    if covered < total_frames:
        text += f"; the last {(total_frames - covered) / 24:.2f} s use default-length scenes with the project prompt"
    last = shots[-1]
    if last.seconds is not None and frames[-1] < _frames(last.seconds, _FPS, minimum=1):
        text += f"; line {last.line}: [{last.seconds:g}s] ends with the audio at {frames[-1] / 24:.2f} s"
    return text + "."
