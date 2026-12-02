"""Model-free audio cues for F18 chunk boundaries: speech pauses and musical beats.

Analysis runs on CPU with torch/numpy only. Every cue is snapped to the H3 joint
grid: a 24 FPS frame that also lands on an exact 40 Hz audio-latent tick, so a cut
at a cue splits video frames, latent ticks and PCM samples at the same instant.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from .constants import AUDIO_LATENT_FPS, FPS
from .errors import MMH3ResourceError

AUDIO_CUES_CONTRACT = "mmh3_audio_cues_v1"
# Smallest frame step whose boundaries are exact on both the 24 FPS and the 40 Hz grid.
H3_CUE_GRID_FRAMES = FPS // math.gcd(FPS, AUDIO_LATENT_FPS)
CUE_KINDS = ("pause", "beat")
# Per-bin log-magnitude rise that counts as onset energy (about +10% level in loud bins).
ONSET_MIN_RISE = 0.1
# Onset peaks (99th percentile) below this mean rise per bin are ripple, not beats:
# steady tones measure <0.003, a -40 dBFS click track 0.07, drums >1.
ONSET_MIN_STRENGTH = 0.02
# Hops per analysis block: bounds STFT/RMS temporaries (about 26 s of audio).
ANALYSIS_BLOCK_HOPS = 1024


@dataclass(frozen=True)
class AudioCueAnalysis:
    cues: tuple[dict[str, Any], ...]
    fps: float
    grid_frames: int
    sample_rate: int
    samples: int
    tempo_bpm: float | None
    beat_confidence: float
    pause_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract": AUDIO_CUES_CONTRACT,
            "fps": self.fps,
            "grid_frames": self.grid_frames,
            "sample_rate": self.sample_rate,
            "samples": self.samples,
            "tempo_bpm": self.tempo_bpm,
            "beat_confidence": self.beat_confidence,
            "pause_count": self.pause_count,
            "cues": [dict(cue) for cue in self.cues],
        }


def _mono(waveform: Any) -> np.ndarray:
    tensor = waveform if isinstance(waveform, torch.Tensor) else torch.as_tensor(np.asarray(waveform))
    tensor = tensor.detach().to("cpu", torch.float32)
    if tensor.ndim == 0 or tensor.shape[-1] < 1:
        raise MMH3ResourceError("Audio cue analysis requires non-empty PCM")
    rows = tensor.reshape(-1, tensor.shape[-1])
    mono = rows[0].clone()
    for row in rows[1:]:  # in-place channel sum: no [channels, samples] temporary
        mono += row
    mono /= rows.shape[0]
    if not bool(torch.isfinite(mono).all()):
        raise MMH3ResourceError("Audio cue analysis requires finite PCM")
    return mono.numpy()


def _hop(sample_rate: int) -> int:
    # One analysis hop per H3 audio-latent tick (800 samples at 32 kHz).
    return max(1, int(round(sample_rate / AUDIO_LATENT_FPS)))


def _rms_db(mono: np.ndarray, hop: int) -> np.ndarray:
    count = -(-mono.shape[0] // hop)
    power = np.zeros(count, dtype=np.float64)
    rows = ANALYSIS_BLOCK_HOPS
    for start in range(0, count, rows):  # bounded float64 temporaries on hour-long tracks
        block = np.zeros(min(rows, count - start) * hop, dtype=np.float64)
        source = mono[start * hop: start * hop + block.shape[0]]
        block[: source.shape[0]] = source
        power[start: start + rows] = np.mean(block.reshape(-1, hop) ** 2, axis=1)
    return 20.0 * np.log10(np.sqrt(power) + 1e-9)


def _onset_envelope(mono: np.ndarray, hop: int, count: int) -> np.ndarray:
    n_fft = 1 << max(8, int(math.ceil(math.log2(hop * 2))))
    if mono.shape[0] <= n_fft:
        return np.zeros(count)  # too short for a spectrum, let alone a tempo
    # Frame k is centred on sample k*hop (torch.stft center=True). The spectrum is
    # built in blocks of frames so peak RAM stays bounded on hour-long tracks.
    padded = np.pad(mono, n_fft // 2, mode="reflect")
    frames = 1 + mono.shape[0] // hop
    window = torch.hann_window(n_fft)
    flux = np.zeros(max(frames, count), dtype=np.float64)
    previous = None
    bins = n_fft // 2 + 1
    for start in range(0, frames, ANALYSIS_BLOCK_HOPS):
        stop = min(frames, start + ANALYSIS_BLOCK_HOPS)
        segment = torch.from_numpy(padded[start * hop: (stop - 1) * hop + n_fft])
        spec = torch.stft(segment, n_fft=n_fft, hop_length=hop, window=window, center=False, return_complex=True)
        magnitude = torch.log1p(10.0 * spec.abs())  # [bins, stop - start]
        joined = magnitude if previous is None else torch.cat([previous, magnitude], dim=1)
        rise = joined[:, 1:] - joined[:, :-1]
        # Ignore sub-10% level wobble: a steady tone or pad would otherwise yield a
        # periodic numeric ripple that the tempo stage mistakes for beats.
        block_flux = torch.where(rise > ONSET_MIN_RISE, rise, 0.0).sum(dim=0).numpy()
        flux[stop - block_flux.shape[0]: stop] = block_flux
        previous = magnitude[:, -1:]
    flux = flux[:count]
    # Remove the slowly varying loudness trend so only transients remain.
    width = 9
    kernel = np.ones(width) / width
    trend = np.convolve(np.pad(flux, (width // 2, width // 2), mode="edge"), kernel, mode="valid")
    envelope = np.maximum(flux - trend, 0.0)
    scale = float(np.percentile(envelope, 99)) if envelope.any() else 0.0
    if scale < ONSET_MIN_STRENGTH * bins:
        return np.zeros(count)  # no real transients (silence, a steady tone, a smooth pad)
    return np.clip(envelope / scale, 0.0, 1.0)


def _tempo(envelope: np.ndarray, rate: float) -> tuple[float | None, float]:
    """Return (period in hops, periodicity confidence) for 60..200 BPM."""
    centred = envelope - envelope.mean()
    energy = float(np.dot(centred, centred))
    min_lag = max(2, int(math.floor(rate * 60.0 / 200.0)))
    max_lag = int(math.ceil(rate * 60.0 / 60.0))
    if energy <= 0 or centred.shape[0] < max_lag * 4:
        return None, 0.0
    size = 1 << int(math.ceil(math.log2(centred.shape[0] * 2)))
    spectrum = np.fft.rfft(centred, size)
    autocorr = np.fft.irfft(spectrum * np.conj(spectrum), size)[: max_lag + 2] / energy
    lags = np.arange(min_lag, max_lag + 1)
    bpm = 60.0 * rate / lags
    prior = np.exp(-0.5 * (np.log2(bpm / 120.0) / 1.0) ** 2)
    weighted = autocorr[lags] * prior
    best = int(lags[int(np.argmax(weighted))])
    confidence = float(max(0.0, autocorr[best]))
    left, middle, right = autocorr[best - 1], autocorr[best], autocorr[best + 1]
    curvature = left - 2 * middle + right
    offset = 0.5 * (left - right) / curvature if curvature < 0 else 0.0
    return best + float(np.clip(offset, -0.5, 0.5)), confidence


def _track_beats(envelope: np.ndarray, period: float, tightness: float = 100.0) -> list[int]:
    """Dynamic-programming beat tracker (Ellis 2007) on the onset envelope."""
    count = envelope.shape[0]
    low, high = max(1, int(round(period / 2))), int(round(period * 2))
    score = envelope.astype(np.float64).copy()
    backlink = np.full(count, -1, dtype=np.int64)
    offsets = np.arange(low, high + 1)
    penalty = -tightness * np.log(offsets / period) ** 2
    for index in range(low, count):
        previous = index - offsets
        valid = previous >= 0
        candidates = score[previous[valid]] + penalty[valid]
        best = int(np.argmax(candidates))
        if candidates[best] > 0:
            score[index] += candidates[best]
            backlink[index] = previous[valid][best]
    tail = score[max(0, count - int(round(period))):]
    cursor = max(0, count - int(round(period))) + int(np.argmax(tail))
    beats = []
    while cursor >= 0:
        beats.append(cursor)
        cursor = int(backlink[cursor])
    return beats[::-1]


def _pauses(level_db: np.ndarray, min_hops: int) -> tuple[list[tuple[int, int]], float]:
    floor = float(np.percentile(level_db, 5))
    peak = float(np.percentile(level_db, 95))
    if peak - floor < 12.0:
        return [], 0.0
    threshold = floor + 0.35 * (peak - floor)
    quiet = np.concatenate([[False], level_db < threshold, [False]])
    edges = np.flatnonzero(np.diff(quiet.astype(np.int8)))
    runs = [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2]) if b - a >= min_hops]
    return runs, peak - floor


def _snap(frame_float: float, grid: int) -> int:
    return int(math.floor(frame_float / grid + 0.5)) * grid


def analyze_audio_cues(
    waveform: Any,
    sample_rate: int,
    *,
    fps: float = FPS,
    grid_frames: int | None = None,
    min_pause_seconds: float = 0.12,
    min_beat_confidence: float = 0.2,
) -> AudioCueAnalysis:
    """Find cut cues in PCM ``[..., samples]``: speech pauses and musical beats.

    Pauses are quiet runs of at least ``min_pause_seconds``; their cue is the grid
    frame inside the run closest to its centre. Beats come from spectral-flux
    onsets, an autocorrelation tempo and a dynamic-programming tracker; they are
    emitted only when the track is periodic enough. Scores are in ``0..1``.
    """
    rate = int(sample_rate)
    frame_rate = float(fps)
    if rate < 1 or not math.isfinite(frame_rate) or frame_rate <= 0:
        raise MMH3ResourceError("Audio cue analysis requires positive sample rate and FPS")
    grid = int(grid_frames) if grid_frames is not None else (H3_CUE_GRID_FRAMES if frame_rate == FPS else 1)
    if grid < 1:
        raise MMH3ResourceError("Audio cue grid must be at least one frame")
    mono = _mono(waveform)
    hop = _hop(rate)
    hop_rate = rate / hop
    level_db = _rms_db(mono, hop)
    count = level_db.shape[0]
    total_frames = int(math.ceil(mono.shape[0] * frame_rate / rate - 1e-9))
    frames_per_hop = hop * frame_rate / rate
    best: dict[int, dict[str, Any]] = {}

    def offer(frame: int, kind: str, score: float, seconds: float) -> None:
        if not 0 < frame < total_frames:
            return
        cue = {"frame": int(frame), "kind": kind, "score": round(float(score), 4), "time_seconds": round(seconds, 4)}
        current = best.get(frame)
        if current is None or (cue["score"], kind == "pause") > (current["score"], current["kind"] == "pause"):
            best[frame] = cue

    runs, depth = _pauses(level_db, max(1, int(math.ceil(float(min_pause_seconds) * hop_rate - 1e-9))))
    pause_count = 0
    for start, end in runs:
        # The quiet run spans samples [start*hop, end*hop); keep half a hop clear of each edge.
        lo = (start + 0.5) * frames_per_hop
        hi = (end - 0.5) * frames_per_hop
        first = int(math.ceil(lo / grid)) * grid
        if first > hi:
            continue
        centre = (lo + hi) / 2
        frame = min(range(first, int(math.floor(hi)) + 1, grid), key=lambda value: (abs(value - centre), value))
        length = (end - start) / hop_rate
        score = min(1.0, 0.5 + length) * min(1.0, depth / 30.0)
        offer(frame, "pause", max(0.05, score), frame / frame_rate)
        pause_count += 1

    tempo_bpm = None
    confidence = 0.0
    envelope = _onset_envelope(mono, hop, count)
    period, confidence = _tempo(envelope, hop_rate)
    if period is not None and confidence >= float(min_beat_confidence):
        tempo_bpm = round(60.0 * hop_rate / period, 3)
        for beat in _track_beats(envelope, period):
            strength = float(envelope[max(0, beat - 1): beat + 2].max())
            if strength <= 0.05:
                continue
            seconds = beat / hop_rate
            offer(_snap(beat * frames_per_hop, grid), "beat", min(1.0, confidence) * strength * 0.9, seconds)
    cues = tuple(best[key] for key in sorted(best))
    return AudioCueAnalysis(cues, frame_rate, grid, rate, int(mono.shape[0]), tempo_bpm, round(confidence, 4), pause_count)


def normalize_cues(cues: Sequence[Mapping[str, Any]] | Sequence[int]) -> tuple[tuple[int, float], ...]:
    """Return sorted unique ``(frame, score)`` pairs; bare ints score 1.0."""
    merged: dict[int, float] = {}
    for item in cues:
        if isinstance(item, Mapping):
            frame, score = int(item["frame"]), float(item.get("score", 1.0))
        else:
            frame, score = int(item), 1.0
        if not math.isfinite(score) or score < 0:
            raise MMH3ResourceError("Audio cue scores must be finite and non-negative")
        merged[frame] = max(score, merged.get(frame, 0.0))
    return tuple(sorted(merged.items()))


def choose_cue_boundary(
    cues: Sequence[tuple[int, float]], *, nominal: int, lowest: int, highest: int, search: int
) -> int | None:
    """Pick the best cue in ``[lowest, highest]``; nearer the nominal cut wins at equal score."""
    if search < 1 or highest < lowest:
        return None
    best_key = None
    best_frame = None
    for frame, score in cues:
        if frame < lowest or frame > highest:
            continue
        distance = abs(frame - nominal)
        if distance > search:
            continue
        key = (score * (1.0 - 0.5 * distance / search), -distance, frame)
        if best_key is None or key > best_key:
            best_key, best_frame = key, frame
    return best_frame


__all__ = [
    "AUDIO_CUES_CONTRACT",
    "AudioCueAnalysis",
    "CUE_KINDS",
    "H3_CUE_GRID_FRAMES",
    "analyze_audio_cues",
    "choose_cue_boundary",
    "normalize_cues",
]
