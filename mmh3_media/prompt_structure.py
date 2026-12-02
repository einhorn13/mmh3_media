"""The H3 prompt skeleton of a generation mode, inserted only on an explicit user action.

``insert_structure`` puts the alignment line of the mode on top and adds the missing
fields; the user's text becomes the description and stays word for word. ``S.SS`` is the
clip duration in seconds with two decimals; without a known duration the literal ``S.SS``
is left for the user to fill, and ``prompt_lint`` keeps warning until it is.
``web/mmh3_prompt.js`` ports this for the editor menu; ``tests/test_prompt_lint.py``
checks that both give the same text.
"""
from __future__ import annotations

from .generation_contract import H3_GENERATION_MODES
from .prompt_lint import (BASE_FIELDS, HEADER_TEMPLATES, REF_FIELDS, _HEADER_START, _SHOT,
                          _fields)

CONTRACT = "mmh3_prompt_structure_v1"
TIME_PLACEHOLDER = "S.SS"


def alignment_header(mode: str, *, duration_seconds: float | None = None, last_shot: int = 1) -> str:
    """The first line of a keyframe prompt; empty for T2VA and Ref2VA."""
    if mode not in H3_GENERATION_MODES:
        raise ValueError(f"Prompt mode must be one of {H3_GENERATION_MODES}")
    template = HEADER_TEMPLATES.get(mode)
    if template is None:
        return ""
    # Source: BASE §2.1 — S.SS is the effective video duration formatted to exactly two decimals.
    time = TIME_PLACEHOLDER if duration_seconds is None else f"{float(duration_seconds):.2f}"
    return template.format(time=time, shot=max(1, int(last_shot)))


def insert_structure(prompt: str, mode: str, *, duration_seconds: float | None = None) -> str:
    """Prompt with the mode's alignment line and every missing field; existing text is kept."""
    if mode not in H3_GENERATION_MODES:
        raise ValueError(f"Prompt mode must be one of {H3_GENERATION_MODES}")
    text = str(prompt or "").strip()
    first, _, rest = text.partition("\n")
    if _HEADER_START.match(first):  # replaced by the line of the chosen mode
        text = rest.strip()
    ref = mode == "ref2va"
    expected = REF_FIELDS if ref else BASE_FIELDS
    fields = [field for field in _fields(text) if field[0] in expected]
    preamble = text[:fields[0][1]].strip() if fields else ""
    # A kept field runs to the next kept one: text under another mode's field is not dropped.
    ends = [field[1] for field in fields[1:]] + [len(text)]
    segments = [(name, text[start:end].strip()) for (name, start, *_), end in zip(fields, ends)]
    if not fields:
        main = "detailed_description" if ref else "integrated_multimodal_description"
        # Source: BASE §2.2 — the description opens with [Shot 1]; REF §7 puts each section's text on its own line.
        body = text if ref or text.startswith("[Shot 1]") else f"[Shot 1] {text}".strip()
        segments = [(main, f"{main}:" + (("\n" if ref else " ") + body if body else ""))]
    present = {name for name, _ in segments}
    for name in expected:
        if name not in present:
            rank = expected.index(name)
            at = next((i for i, (other, _) in enumerate(segments) if expected.index(other) > rank), len(segments))
            segments.insert(at, (name, f"{name}:"))
    # Source: BASE §2.2 — fields in this order, separated by a blank line.
    text = "\n\n".join(([preamble] if preamble else []) + [segment for _, segment in segments])
    shots = len(_SHOT.findall(text))
    header = alignment_header(mode, duration_seconds=duration_seconds, last_shot=shots or 1)
    # Source: BASE §2.1 — the alignment line comes first, then one blank line, then the fields.
    return f"{header}\n\n{text}" if header else text


__all__ = ["CONTRACT", "TIME_PLACEHOLDER", "alignment_header", "insert_structure"]
