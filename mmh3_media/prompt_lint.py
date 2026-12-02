"""Warnings for an H3 prompt against the model authors' prompt format.

Only rules stated by the authors' guides are checked (``BASE`` for T2VA/I2VA/FL2VA/L2VA,
``REF`` for full-reference Ref2VA). Every issue is a warning with a character span and a
hint; the prompt is never changed and generation is never blocked. Free prose is accepted:
the structure rules apply only once a prompt uses the H3 notation (fields, ``[Shot N]``,
``<d>`` or an alignment line). ``web/mmh3_prompt.js`` ports these rules for live hints;
``tests/test_prompt_lint.py`` keeps both in step.
"""
from __future__ import annotations

import re
from typing import Any

from .generation_contract import H3_GENERATION_MODES
from .prompt_timing import _parse as _clock_seconds

CONTRACT = "mmh3_prompt_lint_v1"
BASE = "https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md"
REF = "https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/docs/VIDEO_PROMPT_WRITING_GUIDE_ref_en.md"

BASE_FIELDS = ("integrated_multimodal_description", "overall_soundscape", "non_diegetic_music")
REF_FIELDS = ("subject_definitions", "summary", "retention_analysis", "detailed_description",
              "overall_soundscape", "non_diegetic_music")
AUDIO_FIELDS = ("overall_soundscape", "non_diegetic_music")
KEYFRAME_MODES = ("i2va", "fl2va", "l2va")

# Exact alignment lines; {time} is S.SS and {shot} the final shot index. Source: BASE §2.1.
HEADER_TEMPLATES = {
    "i2va": "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.",
    "fl2va": ("How the reference pictures align with the target video — Picture 1 (from Shot 1) aligns with the "
              "0.00-second mark of the target video; Picture 2 (from Shot {shot}) aligns with the {time}-second "
              "mark of the target video."),
    "l2va": ("How the reference pictures align with the target video — <Picture 1> (from [Shot {shot}]) aligns "
             "with the {time}-second mark of the target video."),
}
_HEADER_START = re.compile(r"For the target video,|How the reference pictures align with the target video")
_HEADER_PATTERNS = {mode: re.compile("^" + re.escape(text).replace(re.escape("{shot}"), r"(?P<shot>[^\s)\]]+)")
                                     .replace(re.escape("{time}"), r"(?P<time>\S+?)") + r"\s*$")
                    for mode, text in HEADER_TEMPLATES.items()}
# A line starts after "\n" in both ports (re.M and JS /m disagree on \r and U+2028); digits are ASCII.
_LINE = r"(?<![^\n])"
_FIELD = re.compile(_LINE + r"[ \t]*(" + "|".join(dict.fromkeys(BASE_FIELDS + REF_FIELDS)) + r")[ \t]*:")
# A shot block opens at a line start or after a field colon, sentence end or closing tag,
# so "(appears in [Shot 1])" and "(from [Shot 1])" are references, not shots.
_SHOT = re.compile(r"(?:" + _LINE + r"|(?<=[:.!?>]))[ \t]*\[Shot ([0-9]+)\]")
_SHOT_TIME = re.compile(r"\s*At\s+(\S+?)(?=[,\s]|$)")
_CUT_TIME = re.compile(r"[0-9]{2}:[0-5][0-9]\.[0-9]{3}")
_DIALOGUE = re.compile(r"<d>([^<]*(?:<(?!/?d>)[^<]*)*)</d>")  # stops at the next <d>: linear on unclosed tags
_SPEAKER = re.compile(r"\(S[0-9]+(?:\s*,\s*S[0-9]+)*\)|<Audio [0-9]+>")
_SENTENCE_END = re.compile(r"[.!?](?=\s)|</d>|\n")
_TERMINAL = re.compile(r"[.?!。？！][\"'”’)」』]*$")
_REPEATED = re.compile(r"\.{2,}|…|[?!？！]{2,}")
_QUOTED_SPEECH = re.compile(
    r"\b(?:asks|asked|shouts|shouted|whispers|whispered|replies|replied|exclaims|exclaimed|sings|sang|yells|yelled|"
    r"mutters|muttered|answers|answered|(?<=\) )says|(?<=\) )said)\b[^\"“<\n.]{0,30}?[\"“]", re.I)


def _issue(code: str, start: int, end: int, message: str, hint: str, source: str) -> dict[str, Any]:
    return {"code": code, "severity": "warning", "start": start, "end": end,
            "message": message, "hint": hint, "source": source}


def _fields(prompt: str) -> list[tuple[str, int, int, int]]:
    """(name, start, value_start, value_end) of every field opening a line."""
    found = [(m[1], m.start(1), m.end()) for m in _FIELD.finditer(prompt)]
    return [(name, start, value, found[i + 1][1] if i + 1 < len(found) else len(prompt))
            for i, (name, start, value) in enumerate(found)]


def _header_issues(prompt: str, mode: str | None, duration: float | None, last_shot: int | None) -> list[dict]:
    issues = []
    body = prompt.lstrip()
    offset = len(prompt) - len(body)
    first_line = body.split("\n", 1)[0]
    header = _HEADER_START.match(first_line)
    if not header:
        # Source: BASE §2.1 — the alignment line must be the first line of the prompt.
        later = _HEADER_START.search(prompt, offset + len(first_line))
        if later:
            issues.append(_issue("header_position", later.start(), later.end(), "Alignment line is not the first line",
                                 "Move the alignment line to the very top, followed by one blank line.", BASE + "#21"))
        # Source: BASE §2.1 — I2VA, FL2VA and L2VA always use their alignment line; T2VA has none.
        if mode in KEYFRAME_MODES and not later:
            issues.append(_issue("header_missing", 0, 0, f"{mode.upper()} prompt has no alignment line",
                                 "Insert the H3 structure for this mode, or write: " + HEADER_TEMPLATES[mode], BASE + "#21"))
        return issues
    end = offset + len(first_line)
    kind = next((m for m, pattern in _HEADER_PATTERNS.items() if pattern.match(first_line)), None)
    if kind is None:
        guess = "i2va" if first_line.startswith("For") else ("fl2va" if "Picture 2" in first_line else "l2va")
        issues.append(_issue("header_text", offset, end, "Alignment line differs from the official template",
                             "Use the exact wording: " + HEADER_TEMPLATES[guess], BASE + "#21"))
    else:
        if mode == "t2va" or (mode in KEYFRAME_MODES and mode != kind):
            # Source: BASE §2.1 — each mode has its own alignment line; T2VA starts with the fields.
            issues.append(_issue("header_mode", offset, end, f"{kind.upper()} alignment line in a {mode.upper()} prompt",
                                 "Use the alignment line of the connected frames, or none for T2VA.", BASE + "#21"))
        values = _HEADER_PATTERNS[kind].match(first_line).groupdict()
        time, shot = values.get("time"), values.get("shot")
        if time is not None:
            # Source: BASE §2.1 — S.SS is the effective video duration with exactly two decimals.
            if time == "S.SS":
                issues.append(_issue("header_time", offset, end, "Alignment time S.SS is not filled in",
                                     "Replace S.SS with the clip duration in seconds, e.g. 5.00.", BASE + "#21"))
            elif not re.fullmatch(r"[0-9]+\.[0-9]{2}", time):
                issues.append(_issue("header_time", offset, end, f"Alignment time {time!r} is not seconds with two decimals",
                                     "Write the clip duration in seconds with exactly two decimals, e.g. 5.00.", BASE + "#21"))
            elif duration is not None and time != f"{duration:.2f}":
                issues.append(_issue("header_duration", offset, end, f"Alignment time {time} s differs from the "
                                     f"{duration:.2f} s clip", f"Write {duration:.2f} as the last-frame time.", BASE + "#21"))
        # Source: BASE §2.1 — N is the index of the actual final shot.
        if shot is not None and (not re.fullmatch(r"[0-9]+", shot) or (last_shot is not None and int(shot) != last_shot)):
            want = str(last_shot or 1)
            issues.append(_issue("header_shot", offset, end, f"Alignment line names Shot {shot}, the last shot is {want}",
                                 f"Name the final shot: Shot {want}.", BASE + "#21"))
    # Source: BASE §2.1 — the alignment line is followed by one blank line before the fields.
    rest = body[len(first_line):]
    if not re.match(r"\r?\n[ \t]*\r?\n(?![ \t]*\r?\n)\S", rest):
        issues.append(_issue("header_blank_line", offset, end, "Alignment line is not followed by exactly one blank line",
                             "Leave one empty line between the alignment line and the fields.", BASE + "#21"))
    return issues


def _field_issues(prompt: str, fields: list, mode: str | None, notation: bool) -> list[dict]:
    names = [name for name, *_ in fields]
    if not names:
        if notation:
            # Source: BASE §2.2 — the prompt body is the three core fields.
            return [_issue("fields_missing", 0, 0, "H3 notation without the core fields",
                           "Insert the H3 structure: integrated_multimodal_description, overall_soundscape, "
                           "non_diegetic_music.", BASE + "#22")]
        return []
    ref = "detailed_description" in names or "subject_definitions" in names or mode == "ref2va"
    expected = REF_FIELDS if ref else BASE_FIELDS
    issues = []
    if mode is not None and mode != "ref2va" and ref:
        # Source: REF §5.2 — detailed_description belongs to full-reference mode, base modes use integrated_multimodal_description.
        issues.append(_issue("field_mode", 0, 0, f"Full-reference sections in a {mode.upper()} prompt",
                             "Use integrated_multimodal_description for text and keyframe modes.", REF + "#52"))
    elif mode == "ref2va" and "integrated_multimodal_description" in names:
        issues.append(_issue("field_mode", 0, 0, "integrated_multimodal_description in a Ref2VA prompt",
                             "Full-reference mode uses the six sections ending with detailed_description.", REF + "#52"))
    # Sources: BASE §2.2 (three core fields), REF §1 (six sections in this order).
    for name in expected:
        if name not in names:
            issues.append(_issue("field_missing", len(prompt), len(prompt), f"Missing field {name}:",
                                 f"Add {name}: — write N/A only when it is truly empty.", (REF + "#1") if ref else (BASE + "#22")))
    order = [expected.index(name) for name in names if name in expected]
    for index, (name, start, *_rest) in enumerate(field for field in fields if field[0] in expected):
        if index and order[index] < order[index - 1]:
            issues.append(_issue("field_order", start, start + len(name), f"Field {name} is out of order",
                                 "Order: " + ", ".join(expected) + ".", (REF + "#1") if ref else (BASE + "#22")))
    for name, start, value_start, value_end in fields:
        if not prompt[value_start:value_end].strip():
            # Sources: BASE §4.6–4.7 — each field holds sentences, or N/A when there is no such sound.
            issues.append(_issue("field_empty", start, value_start, f"Field {name} is empty",
                                 "Describe it, or write N/A (soundscape only for a fully silent clip).", BASE + "#46"))
    return issues


def _shot_issues(prompt: str, shots: list, duration: float | None) -> list[dict]:
    issues, previous = [], None
    for index, match in enumerate(shots):
        number = int(match[1])
        if number != index + 1:
            # Source: BASE §4.2 — later shots use sequential shot numbers.
            issues.append(_issue("shot_number", match.start(1) - 6, match.end(), f"[Shot {number}] is shot {index + 1}",
                                 f"Number shots in order: [Shot {index + 1}].", BASE + "#42"))
        time = _SHOT_TIME.match(prompt, match.end())
        if index == 0:
            if time:
                # Source: BASE §4.2 — do not add a timestamp to the first shot.
                issues.append(_issue("shot1_time", match.end(), time.end(), "[Shot 1] has a cut time",
                                     "Shot 1 starts at 0: remove its time code.", BASE + "#42"))
            continue
        if not time:
            # Source: BASE §4.2 — each later shot begins with its cut time (REF §5.1: At MM:SS.mmm).
            issues.append(_issue("shot_time_missing", match.start(1) - 6, match.end(), f"[Shot {number}] has no cut time",
                                 "Start the shot with its cut time: At 00:03.500, the camera cuts to …", BASE + "#42"))
            continue
        text = time[1].rstrip(",")
        start, end = time.start(1), time.start(1) + len(text)
        if not _CUT_TIME.fullmatch(text):
            # Source: REF §5.1 — later shots use [Shot N] At MM:SS.mmm.
            issues.append(_issue("shot_time_format", start, end, f"Cut time {text!r} is not MM:SS.mmm",
                                 "Write cut times as At 00:03.500.", REF + "#51"))
            continue
        seconds = float(_clock_seconds(text))
        # Source: BASE §4.2 — cut times strictly increase and fall within the video duration.
        if seconds <= (previous if previous is not None else 0.0):
            issues.append(_issue("shot_time_order", start, end, f"Cut time {text} does not increase",
                                 "Each cut time must be later than the previous one.", BASE + "#42"))
        elif duration is not None and seconds >= duration:
            issues.append(_issue("shot_time_range", start, end, f"Cut time {text} is past the {duration:.2f} s clip",
                                 "Keep cut times inside the clip duration.", BASE + "#42"))
        previous = seconds
    return issues


def _speech_start(prompt: str, position: int, floor: int) -> int:
    start = floor
    for match in _SENTENCE_END.finditer(prompt, floor, position):
        start = match.end()
    return start


def _dialogue_issues(prompt: str, fields: list, shots: list) -> list[dict]:
    issues = []
    audio = [(start, end) for name, start, _, end in fields if name in AUDIO_FIELDS]
    floors = sorted([value for _, _, value, _ in fields] + [m.end() for m in shots])
    for match in _DIALOGUE.finditer(prompt):
        start, end = match.span()
        text = match[1]
        if any(a <= start < b for a, b in audio):
            # Sources: BASE §4.6, REF §6 — dialogue and lyrics stay in the description, not in the sound fields.
            issues.append(_issue("d_in_audio_field", start, end, "Dialogue inside an audio field",
                                 "Move the line into the shot where it is heard.", BASE + "#46"))
        language = re.match(r"\s*\[[^\]\n]+\]", text)
        if not language:
            # Source: BASE §4.4 — inside <d> put the language tag and the spoken words: <d>[English] …</d>.
            issues.append(_issue("d_language", start, end, "Dialogue has no language tag",
                                 "Start the line with its language: <d>[English] …</d>.", BASE + "#44"))
        spoken = text[language.end() if language else 0:].strip()
        floor = max([f for f in floors if f <= start], default=0)
        sentence = prompt[_speech_start(prompt, start, floor):start]
        if spoken and not re.search(r"<(?:cutoff|scenetrans)>\s*$", spoken):
            # A cue quoted from reused <Audio N> keeps its own wording (REF §5.4 lyric example has no mark).
            if not _TERMINAL.search(spoken) and "<Audio" not in sentence:
                # Source: REF §5.4 — end statements, questions and exclamations with . ? or ! before </d>.
                issues.append(_issue("d_terminal", start, end, "Dialogue does not end with . ? or !",
                                     "Close the line with one terminal mark before </d>, or <cutoff> if the clip cuts it.",
                                     REF + "#54"))
            repeated = _REPEATED.search(spoken)
            if repeated:
                # Source: REF §5.4 — remove repeated or decorative punctuation inside <d>.
                at = match.start(1) + text.index(spoken) + repeated.start()
                issues.append(_issue("d_repeated_punct", at, at + len(repeated[0]), f"Repeated punctuation {repeated[0]!r} in dialogue",
                                     "Keep one plain mark (, . ? !); ellipses and ?! runs are dropped.", REF + "#54"))
        if not _SPEAKER.search(sentence):
            # Sources: BASE §4.4, REF §5.4 — every vocal event names its speaker ID (S1), or <Audio N> for a reused cue.
            issues.append(_issue("d_speaker", start, end, "Dialogue has no speaker ID before it",
                                 "Name the speaker in the same sentence: … (S1) says: <d>[English] …</d>", BASE + "#44"))
        if "voiceover" in sentence.lower():
            after = prompt[end:end + 200]
            close = re.search(r"[.!?](?=\s|$)|<d>|\n", after)
            if "lip" not in after[:close.start() if close else len(after)].lower():
                # Source: BASE §4.4 — after every voiceover <d> state that the on-screen lips stay closed.
                issues.append(_issue("d_voiceover_lips", start, end, "Voiceover line without closed lips",
                                     "Add after </d>: … while his lips remain completely closed.", BASE + "#44"))
    tokens = list(re.finditer(r"</?d>", prompt))  # one pass: an open tag must be followed by a close tag
    for match, following in zip(tokens, tokens[1:] + [None]):
        if match[0] == "<d>" and (following is None or following[0] != "</d>"):
            issues.append(_issue("d_unclosed", match.start(), match.end(), "<d> is never closed",
                                 "Close the line with </d>.", BASE + "#44"))
    for match in _QUOTED_SPEECH.finditer(prompt):
        # Sources: BASE §4.4–4.5 — spoken lines go in <d>; double quotes are for visible on-screen text.
        issues.append(_issue("quoted_speech", match.start(), match.end(), "Spoken line in quotation marks",
                             "Write speech as <d>[Language] …</d>; quotes mean on-screen text.", BASE + "#45"))
    return issues


def _line_column(prompt: str, position: int) -> tuple[int, int]:
    before = prompt[:position]
    return before.count("\n") + 1, position - (before.rfind("\n") + 1) + 1


def lint_prompt(prompt: str, *, mode: str | None = None, duration_seconds: float | None = None) -> list[dict[str, Any]]:
    """Warnings for ``prompt``; ``mode`` and ``duration_seconds`` enable the checks that need them."""
    if mode is not None and mode not in H3_GENERATION_MODES:
        raise ValueError(f"Prompt lint mode must be one of {H3_GENERATION_MODES}")
    prompt = str(prompt or "")
    if not prompt.strip():
        return []
    fields = _fields(prompt)
    shots = list(_SHOT.finditer(prompt))
    notation = bool(shots) or "<d>" in prompt or bool(_HEADER_START.search(prompt))
    issues = (_header_issues(prompt, mode, duration_seconds, len(shots) or None)
              + _field_issues(prompt, fields, mode, notation)
              + _shot_issues(prompt, shots, duration_seconds)
              + _dialogue_issues(prompt, fields, shots))
    issues.sort(key=lambda issue: (issue["start"], issue["code"]))
    if not (notation or fields):
        del issues[1:]  # free prose gets at most one hint
    for issue in issues:
        issue["line"], issue["column"] = _line_column(prompt, issue["start"])
    return issues


def lint_summary(issues: list[dict[str, Any]], limit: int = 2) -> str:
    """One line for a node summary: the first issues and how many more there are."""
    if not issues:
        return ""
    shown = "; ".join(f"{issue['message']} (line {issue['line']})" for issue in issues[:limit])
    more = len(issues) - limit
    return f"H3 prompt format: {shown}" + (f"; +{more} more" if more > 0 else "")


__all__ = ["BASE", "BASE_FIELDS", "CONTRACT", "HEADER_TEMPLATES", "KEYFRAME_MODES", "REF", "REF_FIELDS",
           "lint_prompt", "lint_summary"]
