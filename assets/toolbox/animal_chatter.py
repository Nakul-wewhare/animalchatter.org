"""Animal Chatter • experimental Python functions from Nakul Wewhare's Bioacoustics Toolbox.

This standalone selection includes the band-energy detector, fixed-dBFS
spectrograms and plots, seventeen amplitude-weighted metrics, feature scaling
and a portable Plotly map. The example script shows all four steps.

Based on Bioacoustics Toolbox 0.1.0.dev0. Source modules are noted in the
section headings below. The map uses the colour, marker and time-expansion
conventions of the local explorer in an offline Plotly figure. It does not
require the full toolbox, a running server or a trained model.
"""

from __future__ import annotations

import hashlib
import html
import io
import math
import numbers
import re
import wave
from dataclasses import asdict, dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy import signal
from scipy.signal import get_window

__version__ = "0.1.0.dev0"



# Bioacoustics Toolbox • segmentation.band_energy

_MAD_TO_SIGMA = 1.4826
_PSD_EPS = 1e-24
_THRESHOLD_MODES = ("global", "local")
_FINE_THRESHOLD_MODES = ("absolute", "local_z")


@dataclass(frozen=True)
class BandEnergyParams:
    """Settings of the band-energy detector.

    Status: experimental

    Durations and gaps are in seconds and are converted to samples with the
    recording's sample rate. Defaults are the legacy values, except the band,
    which must be supplied in Hz for the recording under study.

    Attributes
    ----------
    low_hz, high_hz
        Band whose mean PSD forms the trace. A narrower band ignores
        out-of-band noise (echolocation, cage noise) but misses call energy
        outside it; a wider band catches more call types but also more noise.
        The global reference must have been measured with the same band.
    nperseg
        STFT window length in samples. Longer windows smooth the trace and
        lower its frame-to-frame noise but blur onsets and merge close notes.
        At 250 kHz, 128 samples is 0.51 ms.
    noverlap
        Overlap between windows. The hop is ``nperseg - noverlap`` (32 samples,
        0.128 ms, by default) and sets the time grid of all boundaries. More
        overlap gives a finer grid and more frames to process.
    high_threshold_z
        A run must reach this z at least once to become an event. Raising it
        removes faint calls and noise; lowering it finds fainter calls and more
        false positives.
    low_threshold_z
        A run extends while z stays at or above this value, so it sets how far
        the boundaries reach into the call's onset and decay. Lowering it gives
        longer events and merges more neighbours; raising it trims events.
    min_duration_s
        Hysteresis events shorter than this are discarded before merging.
    min_gap_s
        Hysteresis events separated by at most this gap are merged. Larger
        values join notes into calls. Also the final merge gap when
        ``fine_split`` is False.
    pad_s
        Padding added to both ends of every hysteresis event. Positive values
        make events longer and may merge neighbours.
    chunk_s
        Length of the processing chunks. With ``threshold_mode="local"`` it is
        also the window of the per-chunk background, so the detections depend
        on it. Events crossing a chunk boundary are cut there and rejoined only
        by the final merge (see Known issues of :func:`segment_band_energy`).
    threshold_mode
        ``"global"`` (legacy default) scores the trace against a fixed
        :class:`BandEnergyReference` passed to :func:`segment_band_energy`; the
        same dB level gives the same z in every file. ``"local"`` uses the
        chunk's own median/MAD, which adapts to gain changes but lowers
        sensitivity in busy chunks.
    fine_split
        Split long events into notes using the trace inside each event. Off,
        events stay at hysteresis (call) scale.
    fine_split_threshold_z
        Absolute z threshold for the split when ``fine_threshold_mode`` is
        ``"absolute"``. None uses ``high_threshold_z``.
    fine_threshold_mode
        ``"local_z"`` (legacy default) re-standardises the smoothed trace
        within each parent and splits where it falls below
        ``fine_local_threshold_z``. ``"absolute"`` thresholds the smoothed
        global z instead.
    fine_local_threshold_z
        Parent-local z threshold. Raising it keeps only the loudest cores, so
        notes become shorter and splits more frequent; lowering it keeps notes
        joined.
    fine_min_parent_duration_s
        Only events at least this long are considered for splitting.
    fine_min_duration_s
        Notes shorter than this are discarded within a split; if fewer than two
        notes remain, the parent is kept unsplit.
    fine_min_gap_s
        Notes separated by at most this gap are re-joined, within a parent and
        in the final merge across chunks when ``fine_split`` is True.
    fine_pad_s
        Padding added to each note before clipping it to its parent.
    fine_smooth_s
        Moving-average width of the trace used for the split (rounded to whole
        frames). More smoothing suppresses splits at small dips.
    drop_isolated_short_events
        Drop events shorter than ``short_event_duration_s`` unless a longer
        event lies within ``short_event_neighbor_gap_s``. Removes clicks and
        echolocation-like pulses but also genuine isolated short calls.
    short_event_duration_s
        Events shorter than this are "short" for the isolation rule.
    short_event_neighbor_gap_s
        A short event is kept if a long event lies within this gap.
    """

    low_hz: float
    high_hz: float
    nperseg: int = 128
    noverlap: int = 96
    high_threshold_z: float = 6.5
    low_threshold_z: float = 3.5
    min_duration_s: float = 0.003
    min_gap_s: float = 0.004
    pad_s: float = 0.0
    chunk_s: float = 30.0
    threshold_mode: str = "global"
    fine_split: bool = True
    fine_split_threshold_z: float | None = None
    fine_threshold_mode: str = "local_z"
    fine_local_threshold_z: float = 0.5
    fine_min_parent_duration_s: float = 0.008
    fine_min_duration_s: float = 0.002
    fine_min_gap_s: float = 0.0008
    fine_pad_s: float = 0.0
    fine_smooth_s: float = 0.0006
    drop_isolated_short_events: bool = True
    short_event_duration_s: float = 0.008
    short_event_neighbor_gap_s: float = 0.032

    def __post_init__(self) -> None:
        _validate_stft_band(self.low_hz, self.high_hz, self.nperseg, self.noverlap)
        if self.threshold_mode not in _THRESHOLD_MODES:
            raise ValueError(f"threshold_mode must be one of {_THRESHOLD_MODES}, got {self.threshold_mode!r}")
        if self.fine_threshold_mode not in _FINE_THRESHOLD_MODES:
            raise ValueError(f"fine_threshold_mode must be one of {_FINE_THRESHOLD_MODES}, got {self.fine_threshold_mode!r}")
        if not self.chunk_s > 0:
            raise ValueError("chunk_s must be positive")
        _validate_non_negative(self, _DURATION_FIELDS)


_DURATION_FIELDS = (
    "min_duration_s",
    "min_gap_s",
    "pad_s",
    "fine_min_parent_duration_s",
    "fine_min_duration_s",
    "fine_min_gap_s",
    "fine_pad_s",
    "fine_smooth_s",
    "short_event_duration_s",
    "short_event_neighbor_gap_s",
)


@dataclass(frozen=True)
class BandEnergyReference:
    """A fixed background for global band-energy z-scores: ``z = (dB - median_db) / scale_db``.

    Status: experimental

    The band and STFT settings it was measured with are recorded and checked
    against the detector parameters on use, because a reference measured in
    another band or with another window length is on a different dB scale.

    Attributes
    ----------
    low_hz, high_hz, nperseg, noverlap
        Trace definition the reference was measured with.
    median_db
        Median of the pooled band-energy trace (dB of PSD density). Raising it
        makes every z lower, so fewer and shorter detections.
    scale_db
        Robust spread, ``1.4826 * mad_db`` (standard deviation as fallback). A
        larger scale compresses z, so fewer detections.
    mad_db
        Median absolute deviation, kept for provenance (None if unknown).
    n_frames
        Number of trace values pooled.
    sample_rate_hz
        Sample rate of the audio it was measured on, or None if unknown. PSD
        density depends on the sample rate, so a recorded value is checked.
    source
        Free-text origin, e.g. ``"sampled_all_data_processing_manifest"``.
    details
        Sampling provenance (chunk length, seed, frames seen, ...).
    """

    low_hz: float
    high_hz: float
    nperseg: int
    noverlap: int
    median_db: float
    scale_db: float
    mad_db: float | None = None
    n_frames: int = 0
    sample_rate_hz: int | None = None
    source: str = ""
    details: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not math.isfinite(float(self.median_db)):
            raise ValueError(f"Invalid reference median_db: {self.median_db}")
        if not math.isfinite(float(self.scale_db)) or float(self.scale_db) <= 1e-12:
            raise ValueError(f"Invalid reference scale for z-score: {self.scale_db}")

    def check_compatible(self, *, low_hz: float, high_hz: float, nperseg: int, noverlap: int, sample_rate_hz: int) -> None:
        """Raise ``ValueError`` if this reference was measured with another trace definition.

        Status: experimental
        """

        mismatches = []
        if (float(self.low_hz), float(self.high_hz)) != (float(low_hz), float(high_hz)):
            mismatches.append(f"band {self.low_hz}-{self.high_hz} Hz != {low_hz}-{high_hz} Hz")
        if (int(self.nperseg), int(self.noverlap)) != (int(nperseg), int(noverlap)):
            mismatches.append(f"nperseg/noverlap {self.nperseg}/{self.noverlap} != {nperseg}/{noverlap}")
        if self.sample_rate_hz is not None and int(self.sample_rate_hz) != int(sample_rate_hz):
            mismatches.append(f"sample rate {self.sample_rate_hz} Hz != {sample_rate_hz} Hz")
        if mismatches:
            raise ValueError("Band-energy reference does not match the detector settings: " + "; ".join(mismatches))


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------


def _validate_stft_band(low_hz: float, high_hz: float, nperseg: int, noverlap: int) -> None:
    if not 0 <= float(low_hz) < float(high_hz):
        raise ValueError("Require 0 <= low_hz < high_hz.")
    if int(nperseg) < 2 or not 0 <= int(noverlap) < int(nperseg):
        raise ValueError("Require nperseg >= 2 and 0 <= noverlap < nperseg.")


def _validate_non_negative(params: Any, names: Sequence[str]) -> None:
    for name in names:
        value = getattr(params, name)
        if isinstance(value, bool) or not isinstance(value, numbers.Real) or not math.isfinite(float(value)) or float(value) < 0:
            raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")


def _check_sample_rate(sample_rate_hz: Any) -> int:
    rate = int(sample_rate_hz)
    if rate != sample_rate_hz or rate <= 0:
        raise ValueError(f"sample_rate_hz must be a positive integer, got {sample_rate_hz!r}")
    return rate


def _check_band_against_rate(low_hz: float, high_hz: float, nperseg: int, sample_rate_hz: int) -> None:
    if float(high_hz) > sample_rate_hz / 2:
        raise ValueError(f"high_hz={high_hz} exceeds Nyquist ({sample_rate_hz / 2} Hz).")
    freqs = np.fft.rfftfreq(int(nperseg), d=1.0 / sample_rate_hz)
    if not np.any((freqs >= low_hz) & (freqs <= high_hz)):
        raise ValueError(f"The band {low_hz}-{high_hz} Hz contains no FFT bins for nperseg={nperseg} at {sample_rate_hz} Hz.")


def _audio_window(samples: Any, start: int, end: int) -> np.ndarray:
    audio = np.asarray(samples[start:end], dtype=np.float32)
    if audio.ndim != 1:
        raise ValueError("samples must be 1-D mono audio")
    return audio


def _chunk_bounds(n_samples: int, chunk_samples: int) -> list[tuple[int, int]]:
    """Legacy chunking: consecutive windows of ``chunk_samples``, the last one shorter."""

    bounds = []
    start = 0
    while start < n_samples:
        end = min(n_samples, start + chunk_samples)
        bounds.append((start, end))
        start = end
    return bounds


def _chunk_samples(chunk_s: float, sample_rate_hz: int) -> int:
    samples = int(round(float(chunk_s) * sample_rate_hz))
    if samples < 1:
        raise ValueError(f"chunk_s={chunk_s} is shorter than one sample")
    return samples


def _frame_centers(n_frames: int, nperseg: int, noverlap: int) -> np.ndarray:
    """Frame centres in samples from the window start, as ``scipy.signal.spectrogram`` defines them."""

    return nperseg / 2 + np.arange(n_frames, dtype=np.float64) * (nperseg - noverlap)


def _robust_zscore(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    median = np.nanmedian(values)
    mad = np.nanmedian(np.abs(values - median))
    scale = _MAD_TO_SIGMA * mad
    if not np.isfinite(scale) or scale <= 1e-12:
        scale = np.nanstd(values)
    if not np.isfinite(scale) or scale <= 1e-12:
        return np.zeros_like(values, dtype=float)
    return (values - median) / scale


def _robust_zscore_with_reference(values: np.ndarray, median: float, scale: float) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if not np.isfinite(scale) or scale <= 1e-12:
        raise ValueError(f"Invalid reference scale for z-score: {scale}")
    return (values - float(median)) / float(scale)


def _event(start: float, end: float, low_hz: float, high_hz: float, score: float, split_child: bool = False) -> dict:
    return {"start": float(start), "end": float(end), "low_hz": float(low_hz), "high_hz": float(high_hz), "score": float(score), "split_child": bool(split_child)}


def _merge_event_records(events: list[dict], min_gap: float) -> list[dict]:
    """Legacy ``merge_event_records`` in sample units."""

    if not events:
        return []
    events = sorted(events, key=lambda item: (item["start"], item["end"]))
    merged = [dict(events[0])]
    for event in events[1:]:
        last = merged[-1]
        if event["start"] - last["end"] <= min_gap:
            last["end"] = max(last["end"], event["end"])
            last["low_hz"] = min(last.get("low_hz", np.inf), event.get("low_hz", np.inf))
            last["high_hz"] = max(last.get("high_hz", 0), event.get("high_hz", 0))
            last["score"] = max(last.get("score", 0), event.get("score", 0))
            last["split_child"] = bool(last.get("split_child", False) or event.get("split_child", False))
        else:
            merged.append(dict(event))
    return merged


def _trace_to_events(
    positions: np.ndarray,
    scores: np.ndarray,
    *,
    high_threshold: float,
    low_threshold: float,
    min_duration: float,
    min_gap: float,
    pad: float,
    low_hz: float,
    high_hz: float,
) -> list[dict]:
    """Legacy ``trace_to_events`` (hysteresis), vectorised, in sample units.

    ``positions`` are frame centres in samples relative to the audio start;
    events start no earlier than sample 0.
    """

    positions = np.asarray(positions, dtype=np.float64)
    scores = np.asarray(scores)
    if len(positions) == 0:
        return []
    hop = float(np.nanmedian(np.diff(positions))) if len(positions) > 1 else float(min_duration)
    above_low = scores >= low_threshold
    above_high = scores >= high_threshold
    change = np.diff(np.concatenate(([False], above_low, [False])).astype(np.int8))
    run_starts = np.flatnonzero(change == 1)
    run_ends = np.flatnonzero(change == -1)
    if run_starts.size == 0:
        return []
    high_count = np.concatenate(([0], np.cumsum(above_high, dtype=np.int64)))
    has_high = (high_count[run_ends] - high_count[run_starts]) > 0
    best = np.maximum.reduceat(np.where(above_low, scores.astype(np.float64), -np.inf), run_starts)
    begins = np.maximum(0.0, positions[run_starts] - hop / 2 - pad)
    ends = positions[run_ends - 1] + hop / 2 + pad
    keep = has_high & ((ends - begins) >= min_duration)
    events = [_event(b, e, low_hz, high_hz, s) for b, e, s in zip(begins[keep], ends[keep], best[keep])]
    return _merge_event_records(events, min_gap)


def _smooth_score_trace(values: np.ndarray, window_frames: int) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return values
    fill_value = float(np.nanmedian(values)) if np.any(np.isfinite(values)) else 0.0
    values = np.where(np.isfinite(values), values, fill_value)
    window_frames = int(max(1, window_frames))
    if window_frames <= 1 or len(values) < 3:
        return values
    if window_frames % 2 == 0:
        window_frames += 1
    window_frames = min(window_frames, len(values) if len(values) % 2 == 1 else len(values) - 1)
    if window_frames <= 1:
        return values
    pad = window_frames // 2
    kernel = np.ones(window_frames, dtype=float) / window_frames
    padded = np.pad(values, (pad, pad), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _split_events_by_score_trace(
    events: list[dict],
    positions: np.ndarray,
    scores: np.ndarray,
    *,
    split_threshold: float,
    min_parent_duration: float,
    min_note_duration: float,
    min_note_gap: float,
    pad: float,
    smooth: float,
    threshold_mode: str,
    local_threshold_z: float,
) -> list[dict]:
    """Legacy ``split_events_by_score_trace`` in sample units (``smooth`` in samples)."""

    if not events or len(positions) < 2:
        return events
    if threshold_mode not in _FINE_THRESHOLD_MODES:
        raise ValueError(f"Unknown fine split threshold_mode: {threshold_mode}")
    positions = np.asarray(positions, dtype=float)
    scores = np.asarray(scores, dtype=float)
    if len(positions) != len(scores):
        raise ValueError("positions and scores must have the same length")
    hop = float(np.nanmedian(np.diff(positions)))
    smooth_frames = max(1, int(round(float(smooth) / max(hop, 1e-12))))
    smooth_scores = _smooth_score_trace(scores, smooth_frames)

    split_events: list[dict] = []
    for event in events:
        parent_begin = float(event["start"])
        parent_end = float(event["end"])
        if parent_end - parent_begin < float(min_parent_duration):
            split_events.append(event)
            continue
        lo = int(np.searchsorted(positions, parent_begin, side="left"))
        hi = int(np.searchsorted(positions, parent_end, side="right"))
        if hi - lo < 3:
            split_events.append(event)
            continue
        parent_scores = smooth_scores[lo:hi]
        if threshold_mode == "local_z":
            split_scores = _robust_zscore(parent_scores)
            child_threshold = float(local_threshold_z)
        else:
            split_scores = parent_scores
            child_threshold = float(split_threshold)
        children = _trace_to_events(
            positions[lo:hi],
            split_scores,
            high_threshold=child_threshold,
            low_threshold=child_threshold,
            min_duration=float(min_note_duration),
            min_gap=float(min_note_gap),
            pad=float(pad),
            low_hz=float(event["low_hz"]),
            high_hz=float(event["high_hz"]),
        )
        refined = []
        for child in children:
            child = dict(child)
            child["start"] = max(parent_begin, float(child["start"]))
            child["end"] = min(parent_end, float(child["end"]))
            if child["end"] - child["start"] < float(min_note_duration):
                continue
            c_lo = int(np.searchsorted(positions, child["start"], side="left"))
            c_hi = int(np.searchsorted(positions, child["end"], side="right"))
            segment = scores[c_lo:c_hi]
            if segment.size and np.any(np.isfinite(segment)):
                child["score"] = float(np.nanmax(segment))
            child["split_child"] = True
            refined.append(child)
        if len(refined) >= 2:
            split_events.extend(refined)
        else:
            split_events.append(event)
    return sorted(split_events, key=lambda item: (item["start"], item["end"]))


def _interval_gap(first_start: float, first_end: float, second_start: np.ndarray | float, second_end: np.ndarray | float) -> np.ndarray:
    """Legacy ``interval_gap_s``: 0 for overlapping or touching intervals."""

    return np.maximum(0.0, np.maximum(np.asarray(second_start, dtype=float) - first_end, first_start - np.asarray(second_end, dtype=float)))


def _drop_isolated_short_events(events: list[dict], short_duration: float, neighbor_gap: float) -> list[dict]:
    """Legacy ``drop_isolated_short_events`` in sample units."""

    if not events:
        return []
    events = sorted((dict(e) for e in events), key=lambda item: (item["start"], item["end"]))
    durations = np.array([e["end"] - e["start"] for e in events], dtype=float)
    is_long = durations >= float(short_duration)
    if not is_long.any():
        return []
    long_starts = np.array([e["start"] for e, flag in zip(events, is_long) if flag], dtype=float)
    long_ends = np.array([e["end"] for e, flag in zip(events, is_long) if flag], dtype=float)
    kept = []
    for event, flag in zip(events, is_long):
        if flag or np.any(_interval_gap(event["start"], event["end"], long_starts, long_ends) <= float(neighbor_gap)):
            kept.append(event)
    return kept


def _round_samples(values: np.ndarray) -> np.ndarray:
    return np.floor(np.asarray(values, dtype=np.float64) + 0.5).astype(np.int64)


_EVENT_COLUMNS = {
    "start_sample": "int64",
    "end_sample": "int64",
    "low_hz": "float64",
    "high_hz": "float64",
    "score": "float64",
    "diag_split_child": "bool",
}


def _events_to_table(events: list[dict], n_samples: int, *, clip: bool) -> pd.DataFrame:
    if not events:
        return pd.DataFrame({name: pd.Series(dtype=dtype) for name, dtype in _EVENT_COLUMNS.items()})
    starts = np.array([e["start"] for e in events], dtype=float)
    ends = np.array([e["end"] for e in events], dtype=float)
    if clip:
        starts = np.clip(starts, 0, n_samples)
        ends = np.clip(ends, 0, n_samples)
    table = pd.DataFrame(
        {
            "start_sample": _round_samples(starts),
            "end_sample": _round_samples(ends),
            "low_hz": np.array([e["low_hz"] for e in events], dtype=float),
            "high_hz": np.array([e["high_hz"] for e in events], dtype=float),
            "score": np.array([e["score"] for e in events], dtype=float),
            "diag_split_child": np.array([e.get("split_child", False) for e in events], dtype=bool),
        }
    )
    table = table.loc[table["end_sample"] > table["start_sample"]]
    return table.sort_values(["start_sample", "end_sample"], kind="stable").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------


def band_energy_db_trace(
    samples: np.ndarray, sample_rate_hz: int, *, low_hz: float, high_hz: float, nperseg: int = 128, noverlap: int = 96
) -> tuple[np.ndarray, np.ndarray]:
    """Mean PSD in a frequency band, per STFT frame, in dB.

    Status: experimental

    Returns ``(frame_centers_samples, band_db)``. Frame centres are in samples
    from the start of ``samples`` (``nperseg / 2 + k * hop``, SciPy's
    convention). ``band_db = 10 log10(mean PSD in band + 1e-24)``, computed in
    float32 from float32 audio exactly as the legacy run did. Audio shorter
    than ``nperseg`` gives empty arrays.

    Raises if the band is above Nyquist or contains no FFT bin (the legacy
    function silently returned an empty trace).
    """

    rate = _check_sample_rate(sample_rate_hz)
    _validate_stft_band(low_hz, high_hz, nperseg, noverlap)
    _check_band_against_rate(low_hz, high_hz, nperseg, rate)
    audio = np.asarray(samples, dtype=np.float32)
    if audio.ndim != 1:
        raise ValueError("samples must be 1-D mono audio")
    if len(audio) < int(nperseg):
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float32)
    freqs, _, power = signal.spectrogram(
        audio, fs=rate, window="hann", nperseg=int(nperseg), noverlap=int(noverlap), mode="psd", scaling="density"
    )
    band_mask = (freqs >= low_hz) & (freqs <= high_hz)
    band_power = np.nanmean(power[band_mask, :], axis=0)
    band_db = 10 * np.log10(band_power + _PSD_EPS)
    return _frame_centers(band_db.shape[0], int(nperseg), int(noverlap)), band_db


def band_energy_reference_from_values(
    values: np.ndarray,
    *,
    low_hz: float,
    high_hz: float,
    nperseg: int,
    noverlap: int,
    sample_rate_hz: int | None,
    source: str = "",
    details: Mapping[str, Any] | None = None,
) -> BandEnergyReference:
    """Robust median and scale of pooled band-energy trace values.

    Status: experimental

    ``scale = 1.4826 * MAD``, or the standard deviation if the MAD is zero.
    Statistics are computed in the dtype of ``values`` (float64 in notebook
    01, float32 in notebook 03), as the legacy code did.
    """

    pooled = np.asarray(values)
    if pooled.size == 0:
        raise ValueError("No band-energy values were collected for the reference.")
    median = float(np.nanmedian(pooled))
    mad = float(np.nanmedian(np.abs(pooled - median)))
    scale = float(_MAD_TO_SIGMA * mad)
    if not np.isfinite(scale) or scale <= 1e-12:
        scale = float(np.nanstd(pooled))
    if not np.isfinite(scale) or scale <= 1e-12:
        raise ValueError("Could not estimate a valid band-energy scale (constant or empty input).")
    return BandEnergyReference(
        low_hz=float(low_hz),
        high_hz=float(high_hz),
        nperseg=int(nperseg),
        noverlap=int(noverlap),
        median_db=median,
        scale_db=scale,
        mad_db=mad,
        n_frames=int(pooled.size),
        sample_rate_hz=None if sample_rate_hz is None else int(sample_rate_hz),
        source=source,
        details=dict(details or {}),
    )


def estimate_band_energy_reference(
    recordings: Iterable[np.ndarray], sample_rate_hz: int, params: BandEnergyParams, *, source: str = "pooled_all_frames"
) -> BandEnergyReference:
    """Pool every band-energy frame of the given audio into one global reference.

    Status: experimental

    ``recordings`` yields one 1-D float audio array per recording window and
    channel. Each is cut into
    ``params.chunk_s`` chunks as the detector does, and all frames are pooled.

    Known issues
    ------------
    - Calls are part of the pooled frames, so busy recordings raise the median
      and scale. The legacy option to pool only reviewed no-call windows is up
      to the caller (pass only those windows).
    - The legacy random-subsampling branch (``sample_seconds_per_file_channel``
      not None) is not ported.
    """

    rate = _check_sample_rate(sample_rate_hz)
    chunk = _chunk_samples(params.chunk_s, rate)
    traces = []
    n_windows = 0
    for samples in recordings:
        n_windows += 1
        for start, end in _chunk_bounds(len(samples), chunk):
            audio = _audio_window(samples, start, end)
            if len(audio) < params.nperseg:
                continue
            _, band_db = band_energy_db_trace(audio, rate, low_hz=params.low_hz, high_hz=params.high_hz, nperseg=params.nperseg, noverlap=params.noverlap)
            if len(band_db):
                traces.append(band_db.astype(float))
    if not traces:
        raise ValueError("No band-energy traces were collected for the global reference.")
    return band_energy_reference_from_values(
        np.concatenate(traces),
        low_hz=params.low_hz,
        high_hz=params.high_hz,
        nperseg=params.nperseg,
        noverlap=params.noverlap,
        sample_rate_hz=rate,
        source=source,
        details={"chunk_s": float(params.chunk_s), "n_windows": n_windows, "sampling": "all_frames"},
    )


def segment_band_energy(
    samples: np.ndarray, sample_rate_hz: int, params: BandEnergyParams, reference: BandEnergyReference | None = None
) -> pd.DataFrame:
    """Detect calls or notes as runs of high energy in one frequency band.

    Status: experimental

    Parameters
    ----------
    samples
        One channel, 1-D, full-scale floats. Any sliceable 1-D array works
        (e.g. a memory map); it is read one ``params.chunk_s`` chunk at a time.
    sample_rate_hz
        Native sample rate.
    params
        See :class:`BandEnergyParams`.
    reference
        Required when ``params.threshold_mode == "global"``; checked against
        the band, ``nperseg``, ``noverlap`` and sample rate. Must be None in
        ``"local"`` mode.

    Returns
    -------
    pandas.DataFrame
        Interval table: ``start_sample``, ``end_sample`` (int64, half-open,
        relative to ``samples[0]``), ``low_hz``/``high_hz`` (the band),
        ``score`` (peak z of the event: global or chunk-local, per
        ``threshold_mode``) and ``diag_split_child`` (True if the row is a note
        produced by the fine split).

    Known issues
    ------------
    - Chunk boundaries: an event crossing a boundary is cut there (frames
      cannot span chunks) and rejoined only if the inter-chunk gap is at most
      the final merge gap. With ``nperseg=128, noverlap=96`` that gap is
      96-127 samples, below 0.8 ms at 250 kHz, so boundary events rejoin; below
      about 159 kHz they would stay split. Fine splitting and the local
      background are computed per chunk.
    - In the fine split, ``"local_z"`` re-standardises the trace inside each
      parent by its own MAD. On a note of nearly constant level that MAD is
      tiny, so small fluctuations can produce splits. Real calls with
      amplitude modulation behave better than synthetic flat tones.
    - Isolated short events (< 8 ms by default) are dropped, which also removes
      genuine isolated short calls.
    - The isolation rule runs after the fine split. A multi-note call whose
      notes are all shorter than ``short_event_duration_s`` after splitting,
      with no long event within ``short_event_neighbor_gap_s``, is dropped
      entirely, although the unsplit call was long. The local-z split keeps
      only the loudest core of each note, so this happens for calls of short,
      peaked notes (e.g. two 10 ms notes 3 ms apart give two ~3 ms cores). In
      the union detector the blob component usually supplies the long seed.
    - Legacy clipping of padded events at sample 0 referred to the file start;
      here it refers to ``samples[0]``. Identical when ``pad_s == 0`` (the
      legacy setting).
    - Duration and gap thresholds are compared in samples; ties exactly at a
      threshold can resolve differently from the legacy float-seconds code.
    """

    rate = _check_sample_rate(sample_rate_hz)
    _check_band_against_rate(params.low_hz, params.high_hz, params.nperseg, rate)
    if params.threshold_mode == "global":
        if reference is None:
            raise ValueError(
                "threshold_mode='global' requires a BandEnergyReference; estimate one with "
                "estimate_band_energy_reference."
            )
        reference.check_compatible(low_hz=params.low_hz, high_hz=params.high_hz, nperseg=params.nperseg, noverlap=params.noverlap, sample_rate_hz=rate)
    elif reference is not None:
        raise ValueError("A reference was given but threshold_mode='local' ignores it; pass reference=None or use 'global'.")

    n_samples = len(samples)
    seconds = float(rate)
    split_threshold = params.high_threshold_z if params.fine_split_threshold_z is None else params.fine_split_threshold_z
    events: list[dict] = []
    for chunk_start, chunk_end in _chunk_bounds(n_samples, _chunk_samples(params.chunk_s, rate)):
        audio = _audio_window(samples, chunk_start, chunk_end)
        if len(audio) < params.nperseg:
            continue
        centers, band_db = band_energy_db_trace(audio, rate, low_hz=params.low_hz, high_hz=params.high_hz, nperseg=params.nperseg, noverlap=params.noverlap)
        if not len(band_db):
            continue
        if params.threshold_mode == "global":
            score = _robust_zscore_with_reference(band_db, median=float(reference.median_db), scale=float(reference.scale_db))  # type: ignore[union-attr]
        else:
            score = _robust_zscore(band_db)
        positions = centers + chunk_start
        chunk_events = _trace_to_events(
            positions,
            score,
            high_threshold=float(params.high_threshold_z),
            low_threshold=float(params.low_threshold_z),
            min_duration=params.min_duration_s * seconds,
            min_gap=params.min_gap_s * seconds,
            pad=params.pad_s * seconds,
            low_hz=params.low_hz,
            high_hz=params.high_hz,
        )
        if params.fine_split and chunk_events:
            chunk_events = _split_events_by_score_trace(
                chunk_events,
                positions,
                score,
                split_threshold=float(split_threshold),
                min_parent_duration=params.fine_min_parent_duration_s * seconds,
                min_note_duration=params.fine_min_duration_s * seconds,
                min_note_gap=params.fine_min_gap_s * seconds,
                pad=params.fine_pad_s * seconds,
                smooth=params.fine_smooth_s * seconds,
                threshold_mode=params.fine_threshold_mode,
                local_threshold_z=float(params.fine_local_threshold_z),
            )
        events.extend(chunk_events)

    final_gap = params.fine_min_gap_s if params.fine_split else params.min_gap_s
    events = _merge_event_records(events, final_gap * seconds)
    if params.drop_isolated_short_events:
        events = _drop_isolated_short_events(events, params.short_event_duration_s * seconds, params.short_event_neighbor_gap_s * seconds)
    return _events_to_table(events, n_samples, clip=True)


# Bioacoustics Toolbox • spectrogram.analysis

@dataclass(frozen=True)
class SpectrogramParams:
    """Time-frequency definition for an analysis spectrogram.

    Status: experimental

    Attributes
    ----------
    low_hz, high_hz
        Analysis band; required, there is no species-agnostic default. Bins
        outside it are dropped. A narrower band removes out-of-band noise but
        also any harmonics or call energy outside it. A band above Nyquist is
        rejected.
    n_fft
        FFT length. Larger values give finer frequency-bin spacing. When
        ``win_length < n_fft`` the extra length is zero padding: it
        interpolates but adds no real frequency resolution.
    win_length
        Hann window length in samples; defaults to ``n_fft``. Longer windows
        separate close frequencies better but smear fast onsets and short
        notes in time. At 250 kHz, 256 samples is about 1 ms.
    hop_length
        Samples between frames. Smaller hops give a finer time grid for
        boundaries and DTW but more frames, more correlated frames and more
        computation.
    db_floor, db_ceiling
        dBFS clipping range. A lower floor reveals faint structure and more
        background noise. It also changes cosine distances between frames,
        because the floor value dominates silent bins.
    center
        Pad ``n_fft // 2`` samples on both sides so frame *t* is centred at
        sample ``t * hop_length``. Padding adds artificial edge energy when
        ``pad_mode`` is not ``"constant"``.
    pad_mode
        NumPy pad mode used when ``center`` is True. ``"constant"`` pads with
        zeros (silence).
    """

    low_hz: float
    high_hz: float
    n_fft: int = 256
    hop_length: int = 64
    win_length: int | None = None
    db_floor: float = -80.0
    db_ceiling: float = 0.0
    center: bool = True
    pad_mode: str = "constant"

    def __post_init__(self) -> None:
        if not 0 <= self.low_hz < self.high_hz:
            raise ValueError("Require 0 <= low_hz < high_hz.")
        win = self.n_fft if self.win_length is None else self.win_length
        if self.n_fft < 2 or not 1 <= win <= self.n_fft or self.hop_length < 1:
            raise ValueError("Invalid n_fft / win_length / hop_length.")
        if self.db_floor >= self.db_ceiling:
            raise ValueError("db_floor must be below db_ceiling.")

    @property
    def effective_win_length(self) -> int:
        return self.n_fft if self.win_length is None else int(self.win_length)


@dataclass(frozen=True)
class Spectrogram:
    """A frequency-by-time array with its axes and the definition that produced it.

    Status: experimental

    ``values`` has shape ``(n_freqs, n_frames)``. ``kind`` is ``"dbfs"`` for
    analysis spectrograms and ``"peak_relative_db"`` for display-only ones.
    """

    values: np.ndarray
    freqs_hz: np.ndarray
    times_s: np.ndarray
    sample_rate_hz: int
    kind: str
    params: dict

    @property
    def shape(self) -> tuple[int, int]:
        return tuple(self.values.shape)  # type: ignore[return-value]


def _check_audio(samples: np.ndarray) -> np.ndarray:
    audio = np.asarray(samples, dtype=np.float32)
    if audio.ndim != 1 or len(audio) == 0 or not np.isfinite(audio).all():
        raise ValueError("Spectrogram input must be finite, non-empty mono audio (1-D).")
    return audio


def stft_magnitude(samples: np.ndarray, sample_rate_hz: int, params: SpectrogramParams) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(|STFT|, freqs_hz, times_s)`` for the full band (no band selection).

    Status: experimental

    Equivalent to ``np.abs(librosa.stft(y, n_fft, hop_length, win_length,
    window="hann", center, pad_mode))``. ``times_s`` is ``frame * hop /
    sample_rate``, the frame centre when ``center`` is True and the frame start
    otherwise (legacy convention).
    """

    audio = _check_audio(samples)
    n_fft = int(params.n_fft)
    win_length = params.effective_win_length
    if params.center:
        audio = np.pad(audio, (n_fft // 2, n_fft // 2), mode=params.pad_mode)
    if len(audio) < n_fft:
        raise ValueError(f"Audio ({len(audio)} samples) is shorter than n_fft={n_fft}; use center=True or a smaller n_fft.")
    window = get_window("hann", win_length, fftbins=True).astype(np.float32)
    if win_length < n_fft:
        left = (n_fft - win_length) // 2
        window = np.pad(window, (left, n_fft - win_length - left))
    frames = np.lib.stride_tricks.sliding_window_view(audio, n_fft)[:: params.hop_length]
    magnitude = np.abs(np.fft.rfft(frames * window, axis=1)).T.astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate_hz).astype(np.float32)
    times = (np.arange(magnitude.shape[1]) * params.hop_length / sample_rate_hz).astype(np.float32)
    return magnitude, freqs, times


def _band_mask(freqs: np.ndarray, sample_rate_hz: int, params: SpectrogramParams) -> np.ndarray:
    if params.high_hz > sample_rate_hz / 2:
        raise ValueError(f"high_hz={params.high_hz} exceeds Nyquist ({sample_rate_hz / 2} Hz).")
    keep = (freqs >= params.low_hz) & (freqs <= params.high_hz)
    if not keep.any():
        raise ValueError("The requested band contains no FFT bins.")
    return keep


def fixed_dbfs_spectrogram(samples: np.ndarray, sample_rate_hz: int, params: SpectrogramParams) -> Spectrogram:
    """Absolute-dBFS analysis spectrogram restricted to ``[low_hz, high_hz]``.

    Status: experimental

    Amplitude is scaled so a full-scale sine reads about 0 dBFS
    (``2 |X| / sum(window)``), then clipped to ``[db_floor, db_ceiling]``.
    Input samples must be floats in full-scale units (``[-1, 1)``), as
    returned by ``soundfile.read(..., dtype="float32")``. There is no
    per-call normalization.
    """

    magnitude, freqs, times = stft_magnitude(samples, sample_rate_hz, params)
    window_sum = float(get_window("hann", params.effective_win_length, fftbins=True).sum())
    amplitude = 2.0 * magnitude / window_sum
    floor_amplitude = 10.0 ** (params.db_floor / 20.0)
    dbfs = 20.0 * np.log10(np.maximum(amplitude, floor_amplitude))
    dbfs = np.clip(dbfs, params.db_floor, params.db_ceiling).astype(np.float32)
    keep = _band_mask(freqs, sample_rate_hz, params)
    return Spectrogram(
        values=np.ascontiguousarray(dbfs[keep]),
        freqs_hz=freqs[keep],
        times_s=times,
        sample_rate_hz=int(sample_rate_hz),
        kind="dbfs",
        params=asdict(params),
    )


def peak_relative_db_spectrogram(
    samples: np.ndarray, sample_rate_hz: int, params: SpectrogramParams, *, top_db: float = 80.0
) -> Spectrogram:
    """Display-only spectrogram in dB relative to its own maximum.

    Status: experimental

    Quiet and loud calls look alike, which helps inspect shape but erases
    absolute level. Do not use it for measurements or distances.

    Parameters
    ----------
    top_db
        Dynamic range shown below the peak. Smaller values hide faint
        components; larger values show more background.
    """

    magnitude, freqs, times = stft_magnitude(samples, sample_rate_hz, params)
    ref = float(magnitude.max()) if magnitude.size else 1.0
    db = 20.0 * np.log10(np.maximum(magnitude, 1e-10) / max(ref, 1e-10))
    db = np.maximum(db, -float(top_db)).astype(np.float32)
    keep = _band_mask(freqs, sample_rate_hz, params)
    return Spectrogram(db[keep], freqs[keep], times, int(sample_rate_hz), "peak_relative_db", {**asdict(params), "top_db": top_db})


# Bioacoustics Toolbox • spectrogram.plotting

#: Overlay styles applied in order to the interval sets passed to
#: :func:`plot_waveform_spectrogram`. Colours avoid the magma colour map's
#: hues; line style is a second cue so sets are not distinguished by colour alone.
DEFAULT_INTERVAL_STYLES: tuple[dict[str, Any], ...] = (
    {"color": "#1baf7a", "linestyle": "-", "linewidth": 1.6},
    {"color": "#3987e5", "linestyle": "--", "linewidth": 1.6},
    {"color": "#eda100", "linestyle": ":", "linewidth": 1.6},
    {"color": "#e8e8e8", "linestyle": "-.", "linewidth": 1.4},
)


def _figure_class() -> Any:
    from matplotlib.figure import Figure

    return Figure


def _interval_sets(intervals: Any) -> list[tuple[str, pd.DataFrame]]:
    if intervals is None:
        return []
    if isinstance(intervals, pd.DataFrame):
        return [("intervals", intervals)]
    if isinstance(intervals, Mapping):
        sets = [(str(label), table) for label, table in intervals.items()]
    else:
        raise TypeError("intervals must be a DataFrame or a mapping {label: DataFrame}.")
    for label, table in sets:
        if not isinstance(table, pd.DataFrame):
            raise TypeError(f"Interval set {label!r} is not a DataFrame.")
    return sets


def _waveform_for_display(samples: np.ndarray, max_points: int) -> tuple[np.ndarray, np.ndarray, bool]:
    """Return (sample positions, values, is_envelope); long signals become a min/max envelope."""

    n = len(samples)
    if n <= max_points:
        return np.arange(n, dtype=np.float64), samples, False
    block = int(math.ceil(n / max(1, max_points // 2)))
    n_blocks = n // block
    trimmed = samples[: n_blocks * block].reshape(n_blocks, block)
    positions = (np.arange(n_blocks) * block + block / 2.0).astype(np.float64)
    return positions, np.stack([trimmed.min(axis=1), trimmed.max(axis=1)]), True


def plot_waveform_spectrogram(
    samples: np.ndarray,
    sample_rate_hz: int,
    spec_params: SpectrogramParams,
    intervals: pd.DataFrame | Mapping[str, pd.DataFrame] | None = None,
    ax: Any = None,
    *,
    start_sample: int = 0,
    db_range: tuple[float, float] | None = None,
    percentile_clim: tuple[float, float] | None = None,
    cmap: str = "magma",
    interval_styles: Sequence[Mapping[str, Any]] | None = None,
    title: str | None = None,
    figsize: tuple[float, float] = (11.0, 5.0),
    max_waveform_points: int = 20_000,
    colorbar: bool = True,
) -> Any:
    """Plot a waveform above its fixed-dBFS spectrogram, with optional interval overlays.

    Status: experimental

    Parameters
    ----------
    samples
        1-D float full-scale audio of the window to show.
    sample_rate_hz
        Native rate of ``samples``.
    spec_params
        Analysis spectrogram definition; its band sets the frequency axis.
    intervals
        One interval table, or a mapping ``{label: table}`` to draw several
        sets (e.g. ``{"ground truth": truth, "predicted": pred}``) in
        different styles. Tables need integer ``start_sample`` /
        ``end_sample`` in the same file coordinates as ``start_sample``
        below. Rows with finite ``low_hz`` / ``high_hz`` are drawn as boxes on
        the spectrogram; others as full-height outlines. Only intervals
        overlapping the window are drawn, clipped to it.
    ax
        ``None`` creates a figure with waveform and spectrogram axes; a pair
        ``(waveform_ax, spectrogram_ax)`` draws into existing axes; a single
        Axes draws the spectrogram only.
    start_sample
        File sample index of ``samples[0]``. The time axis shows file time,
        ``(start_sample + i) / sample_rate_hz`` seconds.
    db_range
        Colour limits ``(vmin, vmax)`` in dBFS. Default: the spectrogram's
        ``db_floor`` / ``db_ceiling``, so the same colour means the same level
        in every plot. Narrowing it increases contrast for faint calls.
    percentile_clim
        Alternative to ``db_range``: colour limits from percentiles of this
        window. High contrast, but
        colours are no longer comparable between windows.
    cmap
        Matplotlib colour map name.
    interval_styles
        Line styles for the interval sets, in order; default
        :data:`DEFAULT_INTERVAL_STYLES`.
    max_waveform_points
        Longer windows are drawn as a min/max envelope of about this many
        points (display only), keeping long recordings responsive.
    colorbar
        Add a dBFS colour bar to the spectrogram axes.

    Returns
    -------
    matplotlib.figure.Figure
    """

    Figure = _figure_class()
    from matplotlib.patches import Rectangle

    audio = np.asarray(samples, dtype=np.float32)
    spec = fixed_dbfs_spectrogram(audio, sample_rate_hz, spec_params)
    sr = float(sample_rate_hz)
    offset_s = int(start_sample) / sr
    window_start = int(start_sample)
    window_end = int(start_sample) + len(audio)
    if db_range is not None and percentile_clim is not None:
        raise ValueError("Pass db_range or percentile_clim, not both.")
    if percentile_clim is not None:
        vmin, vmax = (float(v) for v in np.percentile(spec.values, percentile_clim))
    else:
        vmin, vmax = db_range if db_range is not None else (spec_params.db_floor, spec_params.db_ceiling)

    if ax is None:
        fig = Figure(figsize=figsize, layout="constrained")
        wave_ax, spec_ax = fig.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [1, 3]})
    elif isinstance(ax, (tuple, list)):
        if len(ax) != 2:
            raise ValueError("ax must be one Axes or a pair (waveform_ax, spectrogram_ax).")
        wave_ax, spec_ax = ax
        fig = spec_ax.figure
    else:
        wave_ax, spec_ax = None, ax
        fig = spec_ax.figure

    if wave_ax is not None:
        positions, values, envelope = _waveform_for_display(audio, max_waveform_points)
        t = (window_start + positions) / sr
        if envelope:
            wave_ax.fill_between(t, values[0], values[1], color=wave_ax.yaxis.label.get_color(), linewidth=0)
        else:
            wave_ax.plot(t, values, color=wave_ax.yaxis.label.get_color(), linewidth=0.6)
        wave_ax.set_ylabel("Amplitude (FS)")
        wave_ax.set_xlim(offset_s, window_end / sr)

    mesh = spec_ax.pcolormesh(
        spec.times_s + offset_s,
        spec.freqs_hz / 1_000.0,
        spec.values,
        shading="nearest",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        rasterized=True,
    )
    spec_ax.set_xlim(offset_s, window_end / sr)
    spec_ax.set_ylim(spec_params.low_hz / 1_000.0, spec_params.high_hz / 1_000.0)
    spec_ax.set_xlabel("Time in file (s)")
    spec_ax.ticklabel_format(axis="x", useOffset=False, style="plain")  # show file times, not "+1.6e2" offsets
    spec_ax.set_ylabel("Frequency (kHz)")
    if colorbar:
        fig.colorbar(mesh, ax=spec_ax, label="dBFS", pad=0.01)

    styles = list(interval_styles) if interval_styles is not None else list(DEFAULT_INTERVAL_STYLES)
    drawn_any = False
    for set_index, (label, table) in enumerate(_interval_sets(intervals)):
        style = dict(styles[set_index % len(styles)])
        if table.empty:
            continue
        for column in ("start_sample", "end_sample"):
            if column not in table:
                raise KeyError(f"Interval set {label!r} has no {column!r} column.")
        starts = table["start_sample"].to_numpy(np.int64)
        ends = table["end_sample"].to_numpy(np.int64)
        lows = table["low_hz"].to_numpy(np.float64) if "low_hz" in table else np.full(len(table), np.nan)
        highs = table["high_hz"].to_numpy(np.float64) if "high_hz" in table else np.full(len(table), np.nan)
        first = True
        for s, e, lo, hi in zip(starts, ends, lows, highs):
            if e <= window_start or s >= window_end:
                continue
            x0, x1 = max(s, window_start) / sr, min(e, window_end) / sr
            has_band = np.isfinite(lo) and np.isfinite(hi)
            y0 = (lo if has_band else spec_params.low_hz) / 1_000.0
            y1 = (hi if has_band else spec_params.high_hz) / 1_000.0
            spec_ax.add_patch(
                Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, label=label if first else None, **style)
            )
            if wave_ax is not None:
                wave_ax.axvspan(x0, x1, color=style.get("color"), alpha=0.18, linewidth=0)
            first = False
            drawn_any = True
    if drawn_any:
        spec_ax.legend(loc="upper right", fontsize=8, framealpha=0.85)
    if title:
        (wave_ax or spec_ax).set_title(title)
    return fig


def plot_unit_gallery(
    units: Sequence[tuple[str, np.ndarray, int]],
    spec_params: SpectrogramParams,
    n_cols: int = 5,
    shared_db_range: bool = True,
    *,
    db_range: tuple[float, float] | None = None,
    shared_time_axis: bool = True,
    cmap: str = "magma",
    panel_size: tuple[float, float] = (3.05, 2.55),
    suptitle: str | None = None,
) -> Any:
    """Show several units' fixed-dBFS spectrograms side by side (e.g. ~10 calls).

    Status: experimental

    Parameters
    ----------
    units
        Sequence of ``(label, samples, sample_rate_hz)``; one panel each, in
        order. Rates may differ, but ``spec_params.high_hz`` must not exceed
        any unit's Nyquist.
    spec_params
        Analysis spectrogram definition used for every panel.
    n_cols
        Panels per row.
    shared_db_range
        True (default): one colour scale for all panels (``db_floor`` to the
        loudest value in any panel, or ``db_range``) and one colour bar, so
        brighter means louder across calls. False: each panel runs from
        ``db_floor`` to its own maximum, which makes quiet and loud calls look
        alike (shape comparison only).
    db_range
        Explicit ``(vmin, vmax)`` in dBFS for every panel; overrides both
        modes above.
    shared_time_axis
        Give every panel the same time span (the longest unit), so durations
        can be compared by eye. False zooms each panel to its own unit.
    panel_size
        Width and height of one panel in inches.

    Returns
    -------
    matplotlib.figure.Figure
    """

    Figure = _figure_class()
    if len(units) == 0:
        raise ValueError("units must contain at least one (label, samples, sample_rate_hz) entry.")
    if n_cols < 1:
        raise ValueError("n_cols must be positive.")

    panels = []
    for label, samples, rate in units:
        audio = np.asarray(samples, dtype=np.float32)
        spec = fixed_dbfs_spectrogram(audio, int(rate), spec_params)
        panels.append((str(label), spec, len(audio) / float(rate)))

    if db_range is not None:
        limits = [tuple(db_range)] * len(panels)
    elif shared_db_range:
        top = max(float(spec.values.max()) for _, spec, _ in panels)
        top = top if top > spec_params.db_floor else spec_params.db_ceiling
        limits = [(spec_params.db_floor, top)] * len(panels)
    else:
        limits = [
            (spec_params.db_floor, float(s.values.max()) if s.values.max() > spec_params.db_floor else spec_params.db_ceiling)
            for _, s, _ in panels
        ]
    longest_ms = max(duration for _, _, duration in panels) * 1_000.0

    columns = min(int(n_cols), len(panels))
    rows = int(math.ceil(len(panels) / columns))
    fig = Figure(figsize=(panel_size[0] * columns, panel_size[1] * rows), layout="constrained")
    axes = np.atleast_1d(fig.subplots(rows, columns, squeeze=False)).ravel()
    mesh = None
    for axis, (label, spec, duration), (vmin, vmax) in zip(axes, panels, limits):
        mesh = axis.pcolormesh(
            spec.times_s * 1_000.0,
            spec.freqs_hz / 1_000.0,
            spec.values,
            shading="nearest",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            rasterized=True,
        )
        axis.set_xlim(0.0, longest_ms if shared_time_axis else duration * 1_000.0)
        axis.set_ylim(spec_params.low_hz / 1_000.0, spec_params.high_hz / 1_000.0)
        axis.set_title(label, fontsize=8)
        axis.set_xlabel("Time (ms)", fontsize=8)
        axis.set_ylabel("Frequency (kHz)", fontsize=8)
        axis.tick_params(labelsize=7)
        if not (shared_db_range or db_range is not None):
            fig.colorbar(mesh, ax=axis, pad=0.01).ax.tick_params(labelsize=6)
    for axis in axes[len(panels) :]:
        axis.set_visible(False)
    if (shared_db_range or db_range is not None) and mesh is not None:
        fig.colorbar(mesh, ax=list(axes[: len(panels)]), label="dBFS", shrink=0.9)
    if suptitle:
        fig.suptitle(suptitle, fontsize=11)
    return fig


# Bioacoustics Toolbox • core.ids

def ordered_ids_fingerprint(ids: Iterable[str]) -> str:
    """SHA-256 of the IDs in order, one per line.

    Status: stable

    Store this beside any array whose rows correspond to units (features,
    latents, embeddings, distance matrices). On load, recompute it from the
    unit table you intend to join and refuse to continue if it differs. That
    catches reordered or filtered tables that would otherwise silently
    misalign rows.
    """

    digest = hashlib.sha256()
    count = 0
    for value in ids:
        digest.update(str(value).encode("utf-8"))
        digest.update(b"\n")
        count += 1
    digest.update(f"n={count}".encode("ascii"))
    return digest.hexdigest()


# Bioacoustics Toolbox • features.acoustic_params

TRADITIONAL_ALGORITHM = "budgie_17_native_duration_fixed_dbfs_v1"

#: Feature-vector order; part of the distance contract.
TRADITIONAL_FEATURE_NAMES: tuple[str, ...] = (
    "duration",
    "meanfreq",
    "sd",
    "freq.median",
    "freq.IQR",
    "time.IQR",
    "skew",
    "kurt",
    "sp.ent",
    "time.ent",
    "entropy",
    "meandom",
    "mindom",
    "maxdom",
    "dfrange",
    "modindx",
    "meanpeakf",
)

TRADITIONAL_FEATURE_UNITS: Mapping[str, str] = {
    "duration": "s",
    "meanfreq": "kHz",
    "sd": "kHz",
    "freq.median": "kHz",
    "freq.IQR": "kHz",
    "time.IQR": "s",
    "skew": "dimensionless",
    "kurt": "dimensionless",
    "sp.ent": "dimensionless",
    "time.ent": "dimensionless",
    "entropy": "dimensionless",
    "meandom": "kHz",
    "mindom": "kHz",
    "maxdom": "kHz",
    "dfrange": "kHz",
    "modindx": "dimensionless",
    "meanpeakf": "kHz",
}

TRADITIONAL_FEATURE_DEFINITIONS: Mapping[str, str] = {
    "duration": "Native waveform duration, n_samples / sample_rate, seconds.",
    "meanfreq": "Amplitude-weighted mean frequency of the time-mean spectrum, kHz.",
    "sd": "Amplitude-weighted population SD of frequency, kHz.",
    "freq.median": "Frequency at cumulative spectral amplitude 0.50 (lower bin, no interpolation), kHz.",
    "freq.IQR": "Frequency Q75 minus Q25 of the spectral amplitude distribution, kHz.",
    "time.IQR": "Frame time at cumulative frame amplitude 0.75 minus 0.25, seconds.",
    "skew": "Third standardized moment of the amplitude-weighted spectrum.",
    "kurt": "Fourth standardized moment (not excess) of the amplitude-weighted spectrum.",
    "sp.ent": "Shannon entropy of the mean amplitude spectrum, normalised by log(n_bins).",
    "time.ent": "Shannon entropy of the frame-amplitude envelope, normalised by log(n_frames).",
    "entropy": "Spectrographic entropy: sp.ent multiplied by time.ent.",
    "meandom": "Mean dominant (argmax) frequency across active frames, kHz.",
    "mindom": "Minimum dominant frequency across active frames, kHz.",
    "maxdom": "Maximum dominant frequency across active frames, kHz.",
    "dfrange": "maxdom minus mindom, kHz.",
    "modindx": (
        "Sum of absolute adjacent dominant-frequency changes divided by dfrange; "
        "1 when the range is zero or only one active frame exists."
    ),
    "meanpeakf": "Peak of the time-mean amplitude spectrum after fixed-Hz moving-average smoothing, kHz.",
}


@dataclass(frozen=True)
class TraditionalFeatureParams:
    """Settings specific to the traditional measures (the spectrogram is defined separately).

    Status: experimental

    Attributes
    ----------
    dominant_amplitude_threshold
        A frame is "active" for the dominant-frequency measures (meandom,
        mindom, maxdom, dfrange, modindx) when its summed amplitude is at least
        this fraction of the loudest frame's. Raising it keeps only the call's
        loud core (fewer noise frames, but faint call tails are ignored);
        lowering it lets near-silent frames, whose argmax is noise, widen
        dfrange and inflate modindx.
    mean_spectrum_smoothing_hz
        Moving-average width applied to the mean spectrum before taking
        meanpeakf. Wider smoothing finds the centre of a broad energy peak
        instead of a narrow spike. It is converted to an odd number of bins
        and has **no effect** when it rounds to one bin (bin spacing above
        about 66.7 Hz for the 100 Hz default; see Known issues of
        :func:`traditional_features_from_spectrogram`). 0 disables smoothing.
    """

    dominant_amplitude_threshold: float = 0.15
    mean_spectrum_smoothing_hz: float = 100.0

    def __post_init__(self) -> None:
        if not 0.0 <= self.dominant_amplitude_threshold < 1.0:
            raise ValueError("dominant_amplitude_threshold must be in [0, 1).")
        if self.mean_spectrum_smoothing_hz < 0.0:
            raise ValueError("mean_spectrum_smoothing_hz cannot be negative.")


def _normalized_weights(values: np.ndarray) -> np.ndarray:
    weights = np.maximum(np.asarray(values, dtype=np.float64), 0.0)
    total = float(weights.sum(dtype=np.float64))
    if not np.isfinite(total) or total <= 0.0:
        # Silent or floor-clipped input: an explicitly uninformative distribution, not NaN.
        return np.full(len(weights), 1.0 / len(weights), dtype=np.float64)
    return weights / total


def _weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    values = np.asarray(values, dtype=np.float64)
    probabilities = _normalized_weights(weights)
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(probabilities[order])
    index = min(int(np.searchsorted(cumulative, float(q), side="left")), len(values) - 1)
    return float(values[order][index])


def _normalized_entropy(weights: np.ndarray) -> float:
    probabilities = _normalized_weights(weights)
    if len(probabilities) == 1:
        return 0.0
    positive = probabilities > 0.0
    entropy = -float(np.sum(probabilities[positive] * np.log(probabilities[positive])))
    return entropy / float(np.log(len(probabilities)))


def _smooth_vector(values: np.ndarray, frequencies_hz: np.ndarray, width_hz: float) -> tuple[np.ndarray, int]:
    values = np.asarray(values, dtype=np.float64)
    if len(values) < 2 or width_hz <= 0.0:
        return values.copy(), 1
    resolution = float(np.median(np.diff(np.asarray(frequencies_hz, dtype=np.float64))))
    window = max(1, int(round(width_hz / max(resolution, np.finfo(float).eps))))
    if window <= 1:
        return values.copy(), 1
    if window % 2 == 0:
        window += 1
    kernel = np.full(window, 1.0 / window, dtype=np.float64)
    return np.convolve(values, kernel, mode="same"), window


def traditional_features_from_spectrogram(
    spectrogram: Spectrogram,
    n_samples: int,
    params: TraditionalFeatureParams = TraditionalFeatureParams(),
) -> tuple[np.ndarray, dict[str, Any]]:
    """The 17 traditional measures of one native-duration call.

    Status: experimental

    The fixed-dBFS values are converted back to linear amplitude and the
    amplitude of the dB floor is subtracted, so the numerical floor is not
    counted as acoustic energy (if nothing remains, the unsubtracted
    amplitude is used). All spectral measures use the time-mean amplitude
    spectrum over the spectrogram's band; the band is whatever the
    spectrogram was computed with (record it with the features).

    Parameters
    ----------
    spectrogram
        A ``kind="dbfs"`` analysis spectrogram of exactly one unit, from
        ``fixed_dbfs_spectrogram``.
        Display spectrograms (peak-relative dB) are rejected.
    n_samples
        Length of the unit's waveform in samples; ``duration`` is
        ``n_samples / spectrogram.sample_rate_hz`` (not the frame span).
    params
        See :class:`TraditionalFeatureParams`.

    Returns
    -------
    vector, diagnostics
        float32 vector in :data:`TRADITIONAL_FEATURE_NAMES` order, units in
        :data:`TRADITIONAL_FEATURE_UNITS`; diagnostics with frame/bin counts,
        actual band edges, active frames and the smoothing window used.

    Known issues
    ------------
    - meanpeakf smoothing is a no-op whenever
      ``round(mean_spectrum_smoothing_hz / bin_spacing) <= 1``: for the 100 Hz
      default that is any bin spacing above about 66.7 Hz, e.g. every bat
      spectrogram (250 kHz / 256 = 977 Hz). meanpeakf is then the raw argmax
      bin. An even bin count is widened to the next odd one, so the effective
      width can exceed the request, and ``np.convolve(mode="same")`` pads with
      zeros, which lowers peaks in the first and last bins.
    - Quantiles (freq.median, freq.IQR, time.IQR) take the first bin/frame
      whose cumulative weight reaches q, without interpolation, so they are
      quantised to the bin spacing and frame hop.
    - Weights are amplitude, not power; warbleR conventions differ by version.
    - A silent call gets uniform weights: sp.ent = time.ent = 1 and the
      frequency measures describe the band, not a call.
    """

    if not isinstance(spectrogram, Spectrogram):
        raise TypeError("spectrogram must be a Spectrogram.")
    if spectrogram.kind != "dbfs":
        raise ValueError(f"Traditional features need a fixed-dBFS analysis spectrogram, got kind={spectrogram.kind!r}.")
    values = np.asarray(spectrogram.values, dtype=np.float64)
    frequencies = np.asarray(spectrogram.freqs_hz, dtype=np.float64)
    times = np.asarray(spectrogram.times_s, dtype=np.float64)
    if values.ndim != 2 or values.shape != (len(frequencies), len(times)) or min(values.shape) < 1:
        raise ValueError("Spectrogram, frequency and time dimensions disagree or are empty.")
    if not (np.isfinite(values).all() and np.isfinite(frequencies).all() and np.isfinite(times).all()):
        raise ValueError("Spectrogram contains non-finite values.")
    if int(n_samples) < 1:
        raise ValueError("n_samples must be positive.")
    native_duration_s = int(n_samples) / float(spectrogram.sample_rate_hz)
    db_floor = float(spectrogram.params["db_floor"])

    linear_amplitude = np.power(10.0, values / 20.0)
    floor_amplitude = 10.0 ** (db_floor / 20.0)
    acoustic_amplitude = np.maximum(linear_amplitude - floor_amplitude, 0.0)
    if float(acoustic_amplitude.sum()) <= 0.0:
        acoustic_amplitude = linear_amplitude

    mean_spectrum = acoustic_amplitude.mean(axis=1, dtype=np.float64)
    spectral_probabilities = _normalized_weights(mean_spectrum)
    mean_frequency_hz = float(np.dot(frequencies, spectral_probabilities))
    centered = frequencies - mean_frequency_hz
    variance_hz2 = float(np.dot(centered * centered, spectral_probabilities))
    sd_hz = float(np.sqrt(max(variance_hz2, 0.0)))
    if sd_hz > np.finfo(float).eps:
        skew = float(np.dot(centered**3, spectral_probabilities) / sd_hz**3)
        kurt = float(np.dot(centered**4, spectral_probabilities) / sd_hz**4)
    else:
        skew, kurt = 0.0, 0.0
    freq_q25 = _weighted_quantile(frequencies, mean_spectrum, 0.25)
    freq_median = _weighted_quantile(frequencies, mean_spectrum, 0.50)
    freq_q75 = _weighted_quantile(frequencies, mean_spectrum, 0.75)

    time_envelope = acoustic_amplitude.sum(axis=0, dtype=np.float64)
    time_q25 = _weighted_quantile(times, time_envelope, 0.25)
    time_q75 = _weighted_quantile(times, time_envelope, 0.75)
    spectral_entropy = _normalized_entropy(mean_spectrum)
    temporal_entropy = _normalized_entropy(time_envelope)

    active_threshold = params.dominant_amplitude_threshold * float(np.max(time_envelope, initial=0.0))
    active = time_envelope >= active_threshold
    if not np.any(active):
        active = np.ones(len(times), dtype=bool)
    dominant_hz = frequencies[np.argmax(acoustic_amplitude[:, active], axis=0)]
    mean_dom_hz = float(np.mean(dominant_hz))
    min_dom_hz = float(np.min(dominant_hz))
    max_dom_hz = float(np.max(dominant_hz))
    dom_range_hz = max_dom_hz - min_dom_hz
    if len(dominant_hz) > 1 and dom_range_hz > 0.0:
        modulation_index = float(np.abs(np.diff(dominant_hz)).sum() / dom_range_hz)
    else:
        modulation_index = 1.0

    smoothed, smoothing_bins = _smooth_vector(mean_spectrum, frequencies, params.mean_spectrum_smoothing_hz)
    mean_peak_hz = float(frequencies[int(np.argmax(smoothed))])

    vector = np.asarray(
        [
            native_duration_s,
            mean_frequency_hz / 1_000.0,
            sd_hz / 1_000.0,
            freq_median / 1_000.0,
            (freq_q75 - freq_q25) / 1_000.0,
            max(0.0, time_q75 - time_q25),
            skew,
            kurt,
            spectral_entropy,
            temporal_entropy,
            spectral_entropy * temporal_entropy,
            mean_dom_hz / 1_000.0,
            min_dom_hz / 1_000.0,
            max_dom_hz / 1_000.0,
            dom_range_hz / 1_000.0,
            modulation_index,
            mean_peak_hz / 1_000.0,
        ],
        dtype=np.float32,
    )
    if not np.isfinite(vector).all():
        raise RuntimeError("Traditional feature calculation returned non-finite values.")
    return vector, {
        "native_duration_s": float(native_duration_s),
        "frequency_bins": int(len(frequencies)),
        "stft_frames": int(len(times)),
        "frequency_min_hz_actual": float(frequencies.min()),
        "frequency_max_hz_actual": float(frequencies.max()),
        "active_dominant_frames": int(np.count_nonzero(active)),
        "meanpeakf_smoothing_bins": int(smoothing_bins),
    }


def traditional_features_table(
    units: Iterable[tuple[str, np.ndarray]],
    sample_rate_hz: int,
    spec_params: SpectrogramParams,
    params: TraditionalFeatureParams = TraditionalFeatureParams(),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Traditional measures for many units, as a DataFrame indexed by ``unit_id``.

    Status: experimental

    Parameters
    ----------
    units
        Iterable of ``(unit_id, samples)`` at ``sample_rate_hz``.
    spec_params
        Analysis spectrogram definition; its band is the measurement band.

    Returns
    -------
    features, diagnostics
        float32 features with :data:`TRADITIONAL_FEATURE_NAMES` columns
        (``attrs`` holds the method, parameters, units and ID fingerprint) and
        a diagnostics table on the same index. A failing unit raises with its
        ID.
    """

    ids: list[str] = []
    rows: list[np.ndarray] = []
    diagnostics: list[dict[str, Any]] = []
    for unit_id, samples in units:
        unit_id = str(unit_id)
        audio = np.asarray(samples, dtype=np.float32)
        try:
            spec = fixed_dbfs_spectrogram(audio, sample_rate_hz, spec_params)
            vector, info = traditional_features_from_spectrogram(spec, len(audio), params)
        except Exception as error:
            raise ValueError(f"Traditional features failed for unit {unit_id!r}: {error}") from error
        ids.append(unit_id)
        rows.append(vector)
        diagnostics.append({"unit_id": unit_id, **info})
    if len(set(ids)) != len(ids):
        raise ValueError("unit_id values must be unique.")
    index = pd.Index(ids, name="unit_id")
    matrix = np.vstack(rows) if rows else np.empty((0, len(TRADITIONAL_FEATURE_NAMES)), np.float32)
    features = pd.DataFrame(matrix.astype(np.float32), index=index, columns=list(TRADITIONAL_FEATURE_NAMES))
    features.attrs.update(
        {
            "feature_method": TRADITIONAL_ALGORITHM,
            "params": {"sample_rate_hz": int(sample_rate_hz), "spectrogram": asdict(spec_params), "traditional": asdict(params)},
            "units": dict(TRADITIONAL_FEATURE_UNITS),
            "ids_fingerprint": ordered_ids_fingerprint(ids),
        }
    )
    diag = pd.DataFrame(diagnostics).set_index("unit_id") if diagnostics else pd.DataFrame(index=index)
    return features, diag


# Bioacoustics Toolbox • features.mfcc

@dataclass(frozen=True, eq=False)
class FeatureScaler:
    """Column means and scales fitted on an explicit set of units.

    Status: experimental

    ``scale`` is the population SD (``ddof=0``) with zero-variance columns set
    to 1 (listed in ``constant_columns``), so constant columns become 0 rather
    than NaN. Save it with :meth:`to_dict` and re-apply with :meth:`transform`
    so new units land in the same standardized space.
    """

    columns: tuple[str, ...]
    mean: np.ndarray
    scale: np.ndarray
    variance: np.ndarray
    fit_ids: tuple[str, ...]
    constant_columns: tuple[str, ...] = field(default=())

    @property
    def fit_ids_fingerprint(self) -> str:
        return ordered_ids_fingerprint(self.fit_ids)

    def transform(self, features: pd.DataFrame) -> pd.DataFrame:
        """Standardize ``features`` (must contain :attr:`columns`) with the fitted moments."""

        missing = [c for c in self.columns if c not in features.columns]
        if missing:
            raise KeyError(f"Features are missing scaler columns: {missing[:5]}")
        raw = features.loc[:, list(self.columns)].to_numpy(dtype=np.float64)
        if not np.isfinite(raw).all():
            bad = features.index[~np.isfinite(raw).all(axis=1)]
            raise ValueError(f"Features contain non-finite values for {len(bad)} units, e.g. {list(bad[:3])}.")
        values = ((raw - self.mean) / self.scale).astype(np.float32)
        return pd.DataFrame(values, index=features.index.copy(), columns=list(self.columns))

    def to_dict(self) -> dict[str, Any]:
        """Plain-Python representation (lists), suitable for JSON/YAML."""

        return {
            "columns": list(self.columns),
            "mean": self.mean.tolist(),
            "scale": self.scale.tolist(),
            "variance": self.variance.tolist(),
            "constant_columns": list(self.constant_columns),
            "fit_ids": list(self.fit_ids),
            "fit_ids_fingerprint": self.fit_ids_fingerprint,
        }

    @classmethod
    def from_dict(cls, values: Mapping[str, Any]) -> "FeatureScaler":
        scaler = cls(
            columns=tuple(values["columns"]),
            mean=np.asarray(values["mean"], dtype=np.float64),
            scale=np.asarray(values["scale"], dtype=np.float64),
            variance=np.asarray(values["variance"], dtype=np.float64),
            fit_ids=tuple(str(v) for v in values["fit_ids"]),
            constant_columns=tuple(values.get("constant_columns", ())),
        )
        recorded = values.get("fit_ids_fingerprint")
        if recorded is not None and recorded != scaler.fit_ids_fingerprint:
            raise ValueError("Scaler fit_ids do not match the recorded fingerprint.")
        return scaler


def _fit_rows(features: pd.DataFrame, fit_population: Any) -> np.ndarray:
    if isinstance(fit_population, str):
        if fit_population != "all":
            raise ValueError("fit_population string must be 'all'; otherwise pass IDs or a boolean mask.")
        return np.ones(len(features), dtype=bool)
    if isinstance(fit_population, pd.Series) and fit_population.dtype == bool:
        aligned = fit_population.reindex(features.index)
        if aligned.isna().any():
            raise ValueError("Boolean fit mask does not cover every feature row.")
        return aligned.to_numpy(dtype=bool)
    values = np.asarray(fit_population)
    if values.dtype == bool:
        if values.shape != (len(features),):
            raise ValueError("Boolean fit mask must have one value per feature row.")
        return values
    ids = [str(v) for v in values.tolist()]
    if len(set(ids)) != len(ids):
        raise ValueError("fit_population IDs must be unique.")
    index = pd.Index(features.index.astype(str))
    missing = [i for i in ids if i not in index]
    if missing:
        raise KeyError(f"{len(missing)} fit IDs are not in the feature table, e.g. {missing[:3]}.")
    return index.isin(ids)


def standardize_features(
    features: pd.DataFrame,
    *,
    fit_population: str | Sequence[str] | np.ndarray | pd.Series,
    columns: Sequence[str] | None = None,
) -> tuple[pd.DataFrame, FeatureScaler]:
    """Z-score feature columns using moments of an explicit fit population.

    Status: experimental

    Parameters
    ----------
    features
        Units x features, indexed by unique ``unit_id``. Every value must be
        finite: NaN raises instead of being filled with 0 (filling would put
        failed units at the centre of the space).
    fit_population
        Which units define the mean and SD: a sequence of unit IDs, a boolean
        mask (array aligned to rows, or a Series aligned by index), or the
        literal ``"all"``. Fitting on a balanced reference set stops abundant
        individuals or call types from defining the scale; fitting on all
        units makes the scale follow whatever the dataset over-represents.
    columns
        Columns to standardize (default: all). Other columns are not returned.

    Returns
    -------
    standardized, scaler
        float32 DataFrame with the same index, and the fitted
        :class:`FeatureScaler` (population SD, zero-variance columns scaled
        by 1).
    """

    if not isinstance(features, pd.DataFrame):
        raise TypeError("features must be a DataFrame indexed by unit_id.")
    if not features.index.is_unique:
        raise ValueError("features index (unit_id) must be unique.")
    cols = list(features.columns if columns is None else columns)
    raw = features.loc[:, cols].to_numpy(dtype=np.float64)
    if raw.ndim != 2 or not np.isfinite(raw).all():
        raise ValueError("Features must be a finite 2-D table (NaN/inf found).")
    mask = _fit_rows(features, fit_population)
    if int(mask.sum()) < 2:
        raise ValueError("The fit population must contain at least two units.")
    reference = raw[mask]
    mean = reference.mean(axis=0)
    variance = reference.var(axis=0, ddof=0)
    scale = np.sqrt(variance)
    constant = scale == 0.0
    scale[constant] = 1.0
    scaler = FeatureScaler(
        columns=tuple(str(c) for c in cols),
        mean=mean,
        scale=scale,
        variance=variance,
        fit_ids=tuple(str(i) for i in features.index[mask]),
        constant_columns=tuple(str(c) for c, k in zip(cols, constant) if k),
    )
    return scaler.transform(features), scaler


# Bioacoustics Toolbox • interactive.acoustic_space (playback and colour mapping)

def time_expanded_wav(samples: np.ndarray, sample_rate_hz: int, *, factor: int = 10) -> bytes:
    """16-bit WAV bytes that play ``samples`` ``factor`` times slower (all frequencies divided by ``factor``).

    Status: experimental

    The samples are written unchanged with a sample rate of
    ``sample_rate_hz / factor`` (classic bat-detector time expansion): a
    250 kHz recording at factor 10 plays at 25 kHz, so a 40 kHz note sounds
    at 4 kHz and lasts 10 times longer. Values are clipped to full scale; no
    normalization (quiet notes stay quiet; turn the volume up).
    """

    factor = int(factor)
    if factor < 1:
        raise ValueError("factor must be >= 1.")
    rate = int(round(int(sample_rate_hz) / factor))
    if rate < 1:
        raise ValueError("sample_rate_hz / factor is below 1 Hz.")
    pcm = np.clip(np.asarray(samples, dtype=np.float64), -1.0, 32767 / 32768) * 32768.0
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(np.rint(pcm).astype("<i2").tobytes())
    return buffer.getvalue()


_MISSING = "(missing)"


def color_spec(values: pd.Series, *, max_categories: int = 30, continuous_range: str = "minmax", range_mask: np.ndarray | None = None) -> dict[str, Any]:
    """Describe how to colour points by ``values``.

    Status: experimental

    Float columns, and integer columns with more than ``max_categories``
    distinct values, are continuous: ``{"kind": "continuous", "values",
    "vmin", "vmax", "range_rule"}`` (missing values become NaN and are drawn
    grey). ``continuous_range`` sets the colour limits: ``"minmax"`` (the
    data range) or ``"mean_2sd"`` (mean ± 2 standard deviations, clipped to
    the data range; values beyond are drawn in the end colours), which keeps
    a few extreme values from squeezing everything else into one colour.
    ``range_mask`` limits the units the limits are computed from (e.g. those
    a filter shows); colours still exist for all units.
    Everything else (text, booleans, integers with few values) is
    categorical: ``{"kind":
    "categorical", "categories", "codes"}``, with missing values as the
    category ``"(missing)"`` and categories in sorted order. A categorical
    column with more than ``max_categories`` values is refused (a legend that
    long is unreadable); colour by a coarser column instead.
    """

    series = pd.Series(values).reset_index(drop=True)
    numeric = pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
    distinct = series.nunique(dropna=True)
    if numeric and (pd.api.types.is_float_dtype(series) or distinct > max_categories):
        array = series.to_numpy(dtype=np.float64, na_value=np.nan)
        basis = array if range_mask is None else array[np.asarray(range_mask, dtype=bool)]
        finite = basis[np.isfinite(basis)]
        vmin, vmax = (float(finite.min()), float(finite.max())) if len(finite) else (0.0, 1.0)
        rule = "minmax"
        if continuous_range == "mean_2sd" and len(finite) > 1:
            m, sd = float(finite.mean()), float(finite.std())
            if sd > 0:
                vmin, vmax, rule = max(vmin, m - 2 * sd), min(vmax, m + 2 * sd), "mean_2sd"
        elif continuous_range not in ("minmax", "mean_2sd"):
            raise ValueError("continuous_range must be 'minmax' or 'mean_2sd'.")
        return {"kind": "continuous", "values": array, "vmin": vmin, "vmax": vmax, "range_rule": rule}
    if distinct > max_categories:
        raise ValueError(f"Column has {distinct} categories (> {max_categories}); colour by a coarser column.")
    codes, uniques = pd.factorize(series, use_na_sentinel=True)  # vectorised: labels are made once per distinct value, not per unit
    if pd.api.types.is_integer_dtype(series):  # nullable integers: "3", not "3.0"
        names = [str(int(v)) for v in uniques]
    else:
        names = [str(v) for v in uniques]
    present = sorted(set(names) - {_MISSING}, key=_natural_key)
    has_missing = bool((codes < 0).any()) or _MISSING in names
    categories = present + ([_MISSING] if has_missing else [])
    lookup = {c: k for k, c in enumerate(categories)}
    remap = np.array([lookup[name] for name in names] + [lookup.get(_MISSING, -1)], dtype=np.int64)  # last entry: missing (code -1)
    return {"kind": "categorical", "categories": categories, "codes": remap[codes]}


def _natural_key(text: str) -> tuple:
    return tuple(int(part) if part.isdigit() else part for part in re.split(r"(\d+)", text))


def fit_acoustic_pca(standardized: pd.DataFrame) -> tuple[pd.DataFrame, Any]:
    """Fit two principal components to an explicitly standardized feature table.

    Adapted from the toolbox's reduction.linear.fit_pca, with the same full
    SVD and no whitening. Returns a DataFrame indexed by unit ID and a fitted
    scikit-learn model. Use model.transform on new rows after applying the
    original FeatureScaler. A new fit defines a different coordinate system.
    """
    from sklearn.decomposition import PCA

    if not standardized.index.is_unique or not standardized.columns.is_unique:
        raise ValueError("Use unique unit IDs and feature names.")
    matrix = standardized.to_numpy(dtype=float)
    if matrix.shape[0] < 3 or matrix.shape[1] < 2 or not np.isfinite(matrix).all():
        raise ValueError("PCA requires at least three events and two finite feature columns.")
    if np.linalg.matrix_rank(matrix - matrix.mean(axis=0)) < 2:
        raise ValueError("The supplied features vary in fewer than two dimensions.")
    model = PCA(n_components=2, svd_solver="full")
    coordinates = pd.DataFrame(
        model.fit_transform(standardized), index=standardized.index, columns=["PC1", "PC2"]
    )
    return coordinates, model


def plot_acoustic_space(
    coordinates: pd.DataFrame,
    metadata: pd.DataFrame,
    *,
    color_by: str,
    hover_columns: Sequence[str] = (),
    title: str = "Acoustic space",
) -> Any:
    """Return a Plotly map of any two coordinates per event, joined by ID.

    Adapted from the Bioacoustics Toolbox AcousticSpaceExplorer. Hover shows
    the selected measurements. Drag to select events or switch to zoom.
    Use figure.show() or figure.write_html("map.html", include_plotlyjs=True).
    The HTML contains the plotted data. Check IDs and metadata before sharing.
    Projected distances alone do not establish biologically distinct types.
    """
    import plotly.graph_objects as go

    if coordinates.shape[1] != 2 or coordinates.empty or not coordinates.columns.is_unique:
        raise ValueError("Provide two coordinate columns with distinct names.")
    for frame in (coordinates, metadata):
        if not frame.index.is_unique or frame.index.hasnans:
            raise ValueError("Provide a unique, nonmissing unit ID for each row.")
    if len(metadata) != len(coordinates) or not coordinates.index.isin(metadata.index).all():
        raise ValueError("Coordinate and metadata tables must contain the same unit IDs.")
    if not metadata.columns.is_unique:
        raise ValueError("Metadata columns must have unique names.")
    table = metadata.loc[coordinates.index]
    xy = coordinates.to_numpy(dtype=float)
    if not np.isfinite(xy).all() or table[color_by].isna().any():
        raise ValueError("Check for missing coordinates or colour values.")
    colors = color_spec(table[color_by])
    labels = [html.escape(str(uid)) for uid in table.index]
    for column in dict.fromkeys([color_by, *hover_columns]):
        name = html.escape(str(column))
        for i, value in enumerate(table[column]):
            val = f"{value:.5g}" if isinstance(value, (float, np.floating)) else str(value)
            labels[i] += f"<br>{name}: {html.escape(val)}"
    figure = go.Figure()

    def add_trace(indices, marker, name):
        figure.add_trace(go.Scattergl(
            x=xy[indices, 0], y=xy[indices, 1], text=[labels[i] for i in indices],
            name=html.escape(str(name)), mode="markers", hovertemplate="%{text}<extra></extra>",
            marker=dict(size=9, opacity=0.85, **marker),
            unselected=dict(marker=dict(opacity=0.12)), selected=dict(marker=dict(opacity=1.0)),
        ))

    if colors["kind"] == "continuous":
        if not np.isfinite(colors["values"]).all():
            raise ValueError("Continuous colour values must be finite.")
        add_trace(np.arange(len(table)), dict(
            color=colors["values"], colorscale="Viridis", showscale=True,
            colorbar=dict(title=html.escape(str(color_by)), thickness=12),
        ), color_by)
    else:
        for code, name in enumerate(colors["categories"]):
            add_trace(np.flatnonzero(colors["codes"] == code), {}, name)
    return figure.update_layout(
        title=html.escape(title), template="plotly_dark", dragmode="lasso", hovermode="closest",
        xaxis_title=html.escape(str(coordinates.columns[0])),
        yaxis_title=html.escape(str(coordinates.columns[1])),
        yaxis=dict(scaleanchor="x", scaleratio=1),
    )
