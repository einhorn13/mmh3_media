"""Delivery-side PCM finishing: seam crossfades, loudness and a read-only QC report.

Pure functions over float PCM tensors shaped ``[..., channels, samples]`` (batch 1).
Nothing here changes a sample count or moves a boundary.  Seam crossfades only
rewrite the last few milliseconds *before* a boundary using the incoming
segment's own pre-roll; loudness gains are applied only when the caller asks for
them; the QC report never touches the signal.  Every change returns a report so
it can be recorded in provenance.

Seam choice: a short crossfade into the incoming pre-roll rather than snapping to
a zero crossing.  Zero-crossing snapping would move the cut (breaking the 24 FPS /
40 Hz ownership), differs per channel in stereo and still leaves a slope jump.
The crossfade keeps the boundary exact and removes both the step and the slope
jump.  Its curve is equal-power because the two sides are separately decoded and
usually only loosely correlated; when the overlap is strongly correlated (same
audio decoded twice) the curve falls back to linear, which avoids the +3 dB bump.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import torch

from .errors import MMH3ResourceError

SEAM_CROSSFADE_MS = 12.0
MIN_SEAM_SAMPLES = 16
LINEAR_CURVE_CORRELATION = 0.5
LOUDNESS_TARGETS: dict[str, float | None] = {
    "off": None,
    "web_-14_lufs": -14.0,
    "voice_-16_lufs": -16.0,
    "ebu_-23_lufs": -23.0,
}
TRUE_PEAK_CEILING_DB = -1.0
HF_PULSE_HINT = (
    "disable EasyCache / turbo LoRA for the audio pass and update ComfyUI "
    "(H3 audio hiss regression, ComfyUI PR 15390)"
)

_ABSOLUTE_GATE = -70.0
_RELATIVE_GATE = -10.0
_FILTER_BLOCK = 1 << 18
_FILTER_MARGIN = 4096


# --------------------------------------------------------------------------- seams

def seam_samples(sample_rate: int, ms: float = SEAM_CROSSFADE_MS) -> int:
    return max(0, int(round(float(sample_rate) * float(ms) / 1000.0)))


def seam_crossfade_ms(value: Any = None) -> float:
    """Validated cut-seam crossfade length in ms: ``None`` -> 12 ms default, 0 disables."""
    raw = SEAM_CROSSFADE_MS if value is None else value
    try:
        ms = float(raw)
    except (TypeError, ValueError):
        ms = math.nan
    if not 0.0 <= ms <= 100.0:
        raise MMH3ResourceError(f"seam_crossfade_ms must be between 0 and 100; got {raw!r}")
    return ms


def protected_audio(packet: Any, descriptor: Mapping[str, Any] | None) -> bool:
    """True when ``descriptor`` is the packet's preserved (protected) audio track; seams must not touch it."""
    saved = packet.manifest.get("extensions", {}).get("minimax_h3", {}).get("audio_preservation") or {}
    return bool(saved.get("enabled")) and descriptor is not None and descriptor.get("id") == saved.get("output_resource_id")


def _ramps(n: int, like: torch.Tensor, *, equal_power: bool) -> tuple[torch.Tensor, torch.Tensor]:
    t = (torch.arange(n, dtype=torch.float64) + 0.5) / n
    if equal_power:
        fade_in, fade_out = torch.sin(t * (math.pi / 2)), torch.cos(t * (math.pi / 2))
    else:
        fade_in, fade_out = t, 1.0 - t
    return fade_out.to(like.dtype), fade_in.to(like.dtype)


def _correlation(a: torch.Tensor, b: torch.Tensor) -> float:
    x, y = a.double().reshape(-1), b.double().reshape(-1)
    denominator = math.sqrt(float((x * x).sum()) * float((y * y).sum()))
    return float((x * y).sum()) / denominator if denominator > 0.0 else 0.0


def seam_crossfade_delta(outgoing_tail: torch.Tensor, incoming_preroll: torch.Tensor) -> tuple[torch.Tensor, dict[str, Any]]:
    """Return ``delta`` so that ``tail + delta`` is the crossfade tail -> pre-roll.

    Expressed as a delta so a mixed buffer (protected master + generated) can be
    corrected without reading or rewriting the protected component.
    """
    if outgoing_tail.shape != incoming_preroll.shape:
        raise ValueError(f"Seam shapes differ: {tuple(outgoing_tail.shape)} vs {tuple(incoming_preroll.shape)}")
    n = int(outgoing_tail.shape[-1])
    correlation = _correlation(outgoing_tail, incoming_preroll)
    equal_power = correlation < LINEAR_CURVE_CORRELATION
    fade_out, fade_in = _ramps(n, outgoing_tail, equal_power=equal_power)
    delta = outgoing_tail * (fade_out - 1.0) + incoming_preroll * fade_in
    return delta, {"samples": n, "curve": "equal_power" if equal_power else "linear", "correlation": round(correlation, 4)}


def smooth_pcm_seam(
    out: torch.Tensor,
    boundary: int,
    incoming_preroll: torch.Tensor,
    *,
    max_samples: int,
    floor: int = 0,
    outgoing_tail: torch.Tensor | None = None,
    gain: float = 1.0,
) -> dict[str, Any]:
    """Crossfade ``out[..., boundary-n:boundary]`` into the incoming pre-roll, in place.

    ``incoming_preroll`` holds the incoming segment's samples that precede its
    owned start (its context).  Samples at and after ``boundary`` are untouched,
    so length and ownership stay exact.  ``outgoing_tail`` is the outgoing
    component when ``out`` is a mix (defaults to ``out`` itself); ``gain`` is the
    mix gain of that component.  ``floor`` stops the fade at the previous seam.
    """
    boundary = int(boundary)
    report: dict[str, Any] = {"boundary": boundary}
    n = min(int(max_samples), int(incoming_preroll.shape[-1]), boundary - int(floor))
    if outgoing_tail is not None:
        n = min(n, int(outgoing_tail.shape[-1]))
    if n < MIN_SEAM_SAMPLES:
        report.update({"mode": "skipped", "reason": "no_preroll" if incoming_preroll.shape[-1] < MIN_SEAM_SAMPLES else "short"})
        return report
    region = out[..., boundary - n:boundary]
    tail = region if outgoing_tail is None else outgoing_tail[..., -n:]
    pre = incoming_preroll[..., -n:].to(device=region.device, dtype=region.dtype)
    delta, info = seam_crossfade_delta(tail.to(device=region.device, dtype=region.dtype), pre)
    region.add_(delta if gain == 1.0 else delta * float(gain))
    report.update({"mode": "crossfade", "start": boundary - n, **info})
    return report


def max_step_near(waveform: torch.Tensor, boundary: int, radius: int = 64) -> float:
    """Peak |x[i+1]-x[i]| within ``radius`` samples of ``boundary`` (click size)."""
    start, end = max(0, int(boundary) - radius), min(int(waveform.shape[-1]), int(boundary) + radius)
    window = waveform[..., start:end].double()
    return float(window.diff(dim=-1).abs().max()) if window.shape[-1] > 1 else 0.0


# ------------------------------------------------------------------- BS.1770 core

def _k_weighting_coefficients(sample_rate: int) -> list[tuple[tuple[float, float, float], tuple[float, float, float]]]:
    rate = float(sample_rate)
    # Stage 1: high shelf (+4 dB above ~1.7 kHz), bilinear with prewarp.
    gain_db, q, fc = 3.999843853973347, 0.7071752369554196, 1681.974450955533
    k = math.tan(math.pi * fc / rate)
    vh = 10.0 ** (gain_db / 20.0)
    vb = vh ** 0.4996667741545416
    a0 = 1.0 + k / q + k * k
    shelf = (
        ((vh + vb * k / q + k * k) / a0, 2.0 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0),
        (1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0),
    )
    # Stage 2: RLB high-pass at ~38 Hz.
    q, fc = 0.5003270373238773, 38.13547087602444
    k = math.tan(math.pi * fc / rate)
    a0 = 1.0 + k / q + k * k
    highpass = ((1.0, -2.0, 1.0), (1.0, 2.0 * (k * k - 1.0) / a0, (1.0 - k / q + k * k) / a0))
    return [shelf, highpass]


def _k_response(n_fft: int, sample_rate: int) -> torch.Tensor:
    w = torch.linspace(0.0, math.pi, n_fft // 2 + 1, dtype=torch.float64)
    z1 = torch.polar(torch.ones_like(w), -w)
    z2 = z1 * z1
    response = torch.ones_like(z1)
    for (b0, b1, b2), (_, a1, a2) in _k_weighting_coefficients(sample_rate):
        response = response * (b0 + b1 * z1 + b2 * z2) / (1.0 + a1 * z1 + a2 * z2)
    return response


def _flat(waveform: torch.Tensor) -> torch.Tensor:
    """``[channels, samples]`` view in the input dtype; float64 copies are made per block, never in full."""
    if waveform.ndim < 1 or waveform.shape[-1] < 1:
        raise ValueError("Audio waveform is empty")
    return waveform.detach().reshape(-1, int(waveform.shape[-1]))


def _rows(waveform: torch.Tensor) -> torch.Tensor:
    return _flat(waveform).to(device="cpu", dtype=torch.float64)


def _f64(rows: torch.Tensor) -> torch.Tensor:
    return rows.to(device="cpu", dtype=torch.float64)


def _k_weighted_energy_at(flat: torch.Tensor, sample_rate: int, points: torch.Tensor) -> torch.Tensor:
    """Cumulative K-weighted power per channel at sample positions ``points``, shape [channels, len(points)].

    The IIR pair is applied as its exact frequency response in overlapping FFT
    blocks; the 128 ms margin far exceeds the filter's decay at 32-48 kHz. The
    running sum is kept only at the requested positions (no full-length buffer).
    """
    total = int(flat.shape[-1])
    n_fft = _FILTER_BLOCK
    hop = n_fft - 2 * _FILTER_MARGIN
    response = _k_response(n_fft, sample_rate)
    out = torch.zeros((flat.shape[0], points.numel()), dtype=torch.float64)
    running = torch.zeros(flat.shape[0], dtype=torch.float64)
    for start in range(0, total, hop):
        end = min(total, start + hop)
        lead = min(_FILTER_MARGIN, start)
        chunk = _f64(flat[:, start - lead:end])
        filtered = torch.fft.irfft(torch.fft.rfft(chunk, n=n_fft) * response, n=n_fft)[:, lead:lead + end - start]
        squares = torch.cumsum(filtered * filtered, dim=-1) + running.unsqueeze(-1)
        hit = (points > start) & (points <= end)
        if bool(hit.any()):
            out[:, hit] = squares[:, points[hit] - start - 1]
        running = squares[:, -1]
    return out


def _block_powers(flat: torch.Tensor, sample_rate: int) -> torch.Tensor:
    """Mean K-weighted power (summed over channels, G=1) of 400 ms / 75 % overlap blocks."""
    length = int(flat.shape[-1])
    block = int(round(0.4 * sample_rate))
    hop = int(round(0.1 * sample_rate))
    if length <= block:
        starts = torch.tensor([0])
        width = max(1, length)
    else:
        starts = torch.arange(0, length - block + 1, hop)
        width = block
    ends = torch.clamp(starts + width, max=length)
    energy = _k_weighted_energy_at(flat, sample_rate, torch.cat([ends, starts]))
    count = int(starts.numel())
    return ((energy[:, :count] - energy[:, count:]) / width).sum(dim=0)


def _gated_loudness(powers: torch.Tensor) -> float | None:
    def lufs(value: torch.Tensor) -> torch.Tensor:
        return -0.691 + 10.0 * torch.log10(value.clamp_min(1e-30))

    kept = powers[lufs(powers) > _ABSOLUTE_GATE]
    if kept.numel() == 0:
        return None
    relative = float(lufs(kept.mean())) + _RELATIVE_GATE
    kept = kept[lufs(kept) > relative]
    return float(lufs(kept.mean())) if kept.numel() else None


def integrated_loudness(waveform: torch.Tensor, sample_rate: int) -> float | None:
    """ITU-R BS.1770-4 / EBU R128 integrated loudness in LUFS (None when gated silent)."""
    return _gated_loudness(_block_powers(_flat(waveform), sample_rate))


def true_peak_db(waveform: torch.Tensor, *, oversample: int = 4, block: int = 1 << 16, margin: int = 256) -> float:
    """True peak in dBTP by band-limited x4 FFT interpolation (BS.1770 annex 2 style)."""
    rows = _flat(waveform)
    total = int(rows.shape[-1])
    peak = float(rows.abs().max())
    for start in range(0, total, block):
        lead, end = min(margin, start), min(total, start + block)
        chunk = _f64(rows[:, start - lead:min(total, end + margin)])
        n = int(chunk.shape[-1])
        if n < 4:
            continue
        spectrum = torch.fft.rfft(chunk)
        up = torch.fft.irfft(spectrum, n=n * oversample) * oversample
        keep = up[:, lead * oversample:(lead + end - start) * oversample]
        peak = max(peak, float(keep.abs().max()))
    return 20.0 * math.log10(peak) if peak > 0.0 else -math.inf


# --------------------------------------------------------------- explicit gains

def _db(value: float) -> float:
    return 10.0 ** (value / 20.0)


def normalize_loudness(
    waveform: torch.Tensor,
    sample_rate: int,
    target: str | float | None,
    *,
    true_peak_ceiling_db: float = TRUE_PEAK_CEILING_DB,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Apply one static gain toward an explicit LUFS target; ``off``/None returns the input.

    The gain is capped so the true peak stays under the ceiling (no limiter, no
    compression); the report says when the target was not reached.
    """
    target_lufs = LOUDNESS_TARGETS[target] if isinstance(target, str) else target
    if target_lufs is None:
        return waveform, {"mode": "off"}
    measured = integrated_loudness(waveform, sample_rate)
    peak = true_peak_db(waveform)
    report: dict[str, Any] = {
        "mode": "normalize", "target_lufs": float(target_lufs), "measured_lufs": measured,
        "true_peak_db": peak if math.isfinite(peak) else None, "true_peak_ceiling_db": float(true_peak_ceiling_db),
    }
    if measured is None:
        report.update({"gain_db": 0.0, "reason": "silent"})
        return waveform, report
    gain_db = float(target_lufs) - measured
    if math.isfinite(peak) and peak + gain_db > true_peak_ceiling_db:
        gain_db = true_peak_ceiling_db - peak
        report["peak_capped"] = True
    report.update({"gain_db": round(gain_db, 4), "output_lufs": round(measured + gain_db, 4)})
    return waveform * _db(gain_db), report


# -------------------------------------------------------------------- QC report

def _spectral_metrics(mono: torch.Tensor, sample_rate: int) -> dict[str, Any]:
    hop = max(1, sample_rate // 50)  # 20 ms envelope frames
    n_fft = 1024
    if mono.shape[-1] < n_fft or sample_rate <= 20000:
        return {"hf_ratio_db": None, "hf_pulse_strength": None, "hf_pulse_period_s": None}
    spec = torch.stft(mono, n_fft, hop, window=torch.hann_window(n_fft), return_complex=True, center=False)
    power = spec.real.square() + spec.imag.square()
    freqs = torch.fft.rfftfreq(n_fft, 1.0 / sample_rate)
    hf = power[freqs >= 10000.0].sum(dim=0).double()
    mid = power[(freqs >= 1000.0) & (freqs <= 8000.0)].sum(dim=0).double()
    ratio = 10.0 * math.log10(max(float(hf.sum()), 1e-30) / max(float(mid.sum()), 1e-30))
    strength = period = None
    min_lag, max_lag = 5, 100  # 0.1 .. 2.0 s
    if hf.shape[-1] > 2 * max_lag:
        env = hf - hf.mean()
        n = int(env.shape[-1])
        spectrum = torch.fft.rfft(env, n=2 * n)
        auto = torch.fft.irfft(spectrum.real.square() + spectrum.imag.square(), n=2 * n)[:n]
        if float(auto[0]) > 0.0:
            # Unbiased autocorrelation so long lags are not penalised.
            auto = auto / auto[0] * n / (n - torch.arange(n, dtype=auto.dtype))
            window = auto[min_lag:max_lag + 1]
            top = float(window.max())
            # Fundamental period: the shortest lag within 25 % of the best peak
            # (multiples of the period correlate as strongly; a fractional period
            # splits its own peak over two lags).
            best = int(torch.nonzero(window >= 0.75 * top)[0]) if top > 0.0 else 0
            while best + 1 < window.shape[-1] and window[best + 1] > window[best]:
                best += 1
            strength = round(float(window[best]), 4)
            period = round((best + min_lag) * hop / sample_rate, 4)
    return {"hf_ratio_db": round(ratio, 2), "hf_pulse_strength": strength, "hf_pulse_period_s": period}


def audio_qc_report(waveform: torch.Tensor, sample_rate: int) -> dict[str, Any]:
    """Measure a take without changing it: loudness, peaks, clipping, DC, silence, HF hiss/pulses."""
    rows = _flat(waveform)
    channels, total = int(rows.shape[0]), int(rows.shape[-1])
    sample_peak = float(rows.abs().max())
    dc = max(abs(float(_f64(row).mean())) for row in rows)
    frame = max(1, sample_rate // 10)
    usable = (total // frame) * frame
    step = frame * max(1, _FILTER_BLOCK // frame)  # whole 100 ms frames per float64 block
    clipped = silent = 0
    mono = torch.empty(total, dtype=torch.float32)
    for start in range(0, total, step):
        chunk = _f64(rows[:, start:start + step])
        clipped += int((chunk.abs() >= 0.999).sum())
        mono[start:start + chunk.shape[-1]] = chunk.mean(dim=0)
        whole = min(start + step, usable) - start
        if whole > 0:
            rms = chunk[:, :whole].reshape(channels, -1, frame).square().mean(dim=-1).mean(dim=0).sqrt()
            silent += int((rms < 10.0 ** (-60.0 / 20.0)).sum())
    clipping = clipped / (channels * total)
    silence = silent / (usable // frame) if usable else None
    lufs = integrated_loudness(rows, sample_rate)
    peak = true_peak_db(rows)
    report: dict[str, Any] = {
        "contract": "mmh3_audio_qc_v1",
        "sample_rate": int(sample_rate), "channels": channels, "samples": total,
        "integrated_lufs": None if lufs is None else round(lufs, 2),
        "true_peak_db": round(peak, 2) if math.isfinite(peak) else None,
        "sample_peak_db": round(20.0 * math.log10(sample_peak), 2) if sample_peak > 0 else None,
        "clipping_ratio": clipping,
        "dc_offset": round(dc, 6),
        "silence_ratio": silence,
        **_spectral_metrics(mono, sample_rate),
    }
    warnings: list[dict[str, Any]] = []
    if clipping > 1e-4:
        warnings.append({"code": "clipping", "value": clipping, "message": f"{clipping:.2%} of samples at full scale"})
    if peak > TRUE_PEAK_CEILING_DB:
        warnings.append({"code": "true_peak", "value": report["true_peak_db"],
                         "message": f"true peak {peak:.1f} dBTP above {TRUE_PEAK_CEILING_DB} dBTP"})
    if dc > 0.01:
        warnings.append({"code": "dc_offset", "value": report["dc_offset"], "message": f"DC offset {dc:.3f}"})
    ratio = report["hf_ratio_db"]
    if ratio is not None and ratio > -20.0:
        warnings.append({"code": "hf_noise", "value": ratio,
                         "message": f"high-frequency energy {ratio:.1f} dB vs 1-8 kHz; if not rain/wind/cymbals: {HF_PULSE_HINT}"})
    strength = report["hf_pulse_strength"]
    if strength is not None and strength > 0.5 and ratio is not None and ratio > -45.0:
        warnings.append({"code": "hf_pulse", "value": strength,
                         "message": f"periodic HF bursts every {report['hf_pulse_period_s']} s; {HF_PULSE_HINT}"})
    if silence is not None and silence > 0.9:
        warnings.append({"code": "silence", "value": silence, "message": "take is almost silent"})
    report["warnings"] = warnings
    return report


__all__ = [
    "LOUDNESS_TARGETS",
    "SEAM_CROSSFADE_MS",
    "audio_qc_report",
    "integrated_loudness",
    "protected_audio",
    "seam_crossfade_ms",
    "max_step_near",
    "normalize_loudness",
    "seam_crossfade_delta",
    "seam_samples",
    "smooth_pcm_seam",
    "true_peak_db",
]
