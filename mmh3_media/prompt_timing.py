"""Prompt time codes counted from the new part of a continuation.

An H3 continuation window starts with repeated context, so ``At 00:00.500`` written
for the new part has to reach the model as ``At 00:02.125``. Only explicit time codes
are rewritten: ``At MM:SS.mmm`` opening a sentence or a ``[Shot N]`` block,
``[Xs-Ys]`` and ``[MM:SS.mmm]``. A code wholly beyond the window, such as a time of
day, stays as written with a warning. Quoted dialogue is never touched, and the prompt the
user wrote is returned unchanged when it holds no time codes.
"""
from __future__ import annotations

import re
from fractions import Fraction
from typing import Any

from .constants import FPS
from .errors import MMH3ResourceError

CONTRACT = "mmh3_prompt_timing_v1"
PROMPT_TIMING_MODES = ("new_part", "whole_window")

_QUOTED = re.compile(r'"[^"\n]*"|“[^”\n]*”|«[^»\n]*»')
_NUMBER = r"\d+(?:\.\d{1,3})?"
_CODE = re.compile(
    r"\b[Aa]t\s+(?P<at>\d{1,2}:[0-5]\d(?:\.\d{1,3})?)(?!\d|[:.]\d)"
    rf"|\[\s*(?P<start>{_NUMBER})\s*s?\s*[-–—]\s*(?P<end>{_NUMBER})\s*s\s*\]"
    r"|\[\s*(?P<clock>\d{1,2}:[0-5]\d(?:\.\d{1,3})?)\s*\]")


def _decimals(text: str) -> int:
    return len(text.partition(".")[2])


def _parse(text: str) -> Fraction:
    minutes, _, seconds = text.rpartition(":")
    return Fraction(int(minutes or 0) * 60) + Fraction(seconds)


def _format(value: Fraction, like: str) -> str:
    """Same notation as the source code, with enough decimals to stay exact to 1 ms."""
    milliseconds = round(value * 1000)
    digits = max(_decimals(like), len(f"{milliseconds % 1000:03d}".rstrip("0")))
    whole, fraction = divmod(milliseconds, 1000)
    tail = f".{fraction:03d}"[:digits + 1] if digits else ""
    if ":" not in like:
        return f"{whole}{tail}"
    return f"{whole // 60:02d}:{whole % 60:02d}{tail}"


def retime_prompt(prompt: str, *, context_frames: int, frames: int | None = None,
                  mode: str = "new_part") -> tuple[str, dict[str, Any]]:
    """Return the prompt for the whole generated window and a report of every time code."""
    if mode not in PROMPT_TIMING_MODES:
        raise MMH3ResourceError(f"Prompt timing must be one of {PROMPT_TIMING_MODES}")
    if type(context_frames) is not int or context_frames < 0:
        raise MMH3ResourceError("Prompt timing needs a nonnegative context frame count")
    context = Fraction(context_frames, FPS)
    shift = context if mode == "new_part" else Fraction(0)
    length = None if frames is None else Fraction(frames, FPS)
    quoted = [match.span() for match in _QUOTED.finditer(prompt)]
    pieces, codes, warnings, cursor = [], [], [], 0
    for match in _CODE.finditer(prompt):
        if any(a < match.end() and match.start() < b for a, b in quoted):
            continue
        if match["at"] and prompt[:match.start()].rstrip(" \t")[-1:] not in ("", "\n", ".", "!", "?", "]"):
            continue  # "at 00:03" in the middle of a sentence is prose, not a cue
        if length is not None and min(_parse(v) for v in match.groupdict().values() if v) >= length:
            # "At 10:30, the bells ring." is a time of day, not a cue: nothing of it lands in this window.
            warnings.append(f"{match[0]} is beyond the {float(length):.3f} s window and was left as written")
            continue
        for name in ("at", "start", "end", "clock"):
            if match[name] is None:
                continue
            written = _parse(match[name])
            placed = written + shift
            pieces += [prompt[cursor:match.start(name)], _format(placed, match[name])]
            cursor = match.end(name)
            codes.append({"text": match[0], "seconds": float(written), "window_seconds": float(placed)})
            if placed < context:
                warnings.append(f"{match[0]} falls inside the {float(context):.3f} s of repeated context; "
                                f"the new part starts at {_format(context, '00:00.000')} of the window")
            elif length is not None and (placed > length or (placed == length and name != "end")):
                warnings.append(f"{match[0]} is past the end of the {float(length - shift):.3f} s "
                                f"{'new part' if shift else 'window'}")
    report = {"contract": CONTRACT, "mode": mode, "context_seconds": float(context),
              "shift_seconds": float(shift), "time_codes": codes, "warnings": warnings}
    if not shift or not codes:
        return prompt, report
    return "".join(pieces) + prompt[cursor:], report


def prompt_timing_summary(report: dict[str, Any]) -> str:
    parts = []
    if report["shift_seconds"] and report["time_codes"]:
        parts.append(f"{len(report['time_codes'])} prompt time codes moved +{report['shift_seconds']:.3f}s")
    return " · ".join(parts + [f"Warning: {text}" for text in report["warnings"]])


__all__ = ["CONTRACT", "PROMPT_TIMING_MODES", "prompt_timing_summary", "retime_prompt"]
