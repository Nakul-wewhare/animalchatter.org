"""Additional detectors and distances adapted from my Bioacoustics Toolbox.
The segmentation, cepstral and progress-band algorithms are from the original
modules. Imports and validation are pared down here for use on short clips.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import ndimage, signal

from animal_chatter import (
    _FINE_THRESHOLD_MODES,
    _audio_window,
    _check_band_against_rate,
    _check_sample_rate,
    _chunk_bounds,
    _chunk_samples,
    _drop_isolated_short_events,
    _event,
    _events_to_table,
    _frame_centers,
    _merge_event_records,
    _split_events_by_score_trace,
    _validate_non_negative,
    _validate_stft_band,
)

import math
from typing import Any, Iterable, Mapping, Callable, Sequence
from dataclasses import asdict
from scipy.fft import dct
from scipy.signal import spectrogram as scipy_spectrogram
from animal_chatter import ordered_ids_fingerprint

_MAGNITUDE_EPS = 1e-12
_FOUR_CONNECTED = ndimage.generate_binary_structure(2, 1)
_EIGHT_CONNECTED = np.ones((3, 3), dtype=bool)


@dataclass(frozen=True)
class BlobParams:
    """Settings of the spectrogram-blob detector.

    Status: experimental


    Defaults are the legacy values, except the band, which is required
    (legacy ``freq_range_hz``; Panama 2026 used 40-80 kHz, see the preset
    ``legacy/panama_2026_blob``). Durations are in seconds.

    Attributes
    ----------
    low_hz, high_hz
        Frequency rows searched for blobs. Blobs are cut at these edges, so a
        call extending outside reports only its in-band part.
    nperseg, noverlap
        Magnitude-spectrogram window and overlap (hop = difference). Longer
        windows give finer frequency rows and smoother blobs but blur onsets.
    threshold_z
        A pixel is "on" when its per-frequency z is at least this. Lowering it
        grows blobs and finds fainter calls but joins neighbours and admits
        noise; raising it fragments faint calls.
    min_pixels
        Components with fewer pixels (4-connected) are erased before the
        8-connected labelling. Larger values suppress speckle noise and also
        thin or short calls.
    min_duration_s
        Blobs shorter in time than this are discarded.
    min_gap_s
        Final merge gap, used only when ``fine_split`` is False (legacy).
    pad_s
        Padding added to both ends of each blob's time extent.
    chunk_s
        Chunk length, and the window of the per-frequency background. See the
        known issue on chunk-length dependence in :func:`segment_blob`.
    fine_split, fine_split_threshold_z, fine_threshold_mode, fine_local_threshold_z,
    fine_min_parent_duration_s, fine_min_duration_s, fine_min_gap_s, fine_pad_s, fine_smooth_s
        Same meaning as in
        :class:`~bioacoustics_toolbox.segmentation.band_energy.BandEnergyParams`,
        applied to the per-frame maximum z across frequency rows.
        ``fine_split_threshold_z=None`` falls back to ``threshold_z``.
    drop_isolated_short_events, short_event_duration_s, short_event_neighbor_gap_s
        Same isolation rule as the band-energy detector.
    """

    low_hz: float
    high_hz: float
    nperseg: int = 128
    noverlap: int = 96
    threshold_z: float = 5.2
    min_pixels: int = 10
    min_duration_s: float = 0.003
    min_gap_s: float = 0.004
    pad_s: float = 0.0
    chunk_s: float = 12.0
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
        if self.fine_threshold_mode not in _FINE_THRESHOLD_MODES:
            raise ValueError(f"fine_threshold_mode must be one of {_FINE_THRESHOLD_MODES}, got {self.fine_threshold_mode!r}")
        if not self.chunk_s > 0:
            raise ValueError("chunk_s must be positive")
        if int(self.min_pixels) != self.min_pixels or self.min_pixels < 0:
            raise ValueError("min_pixels must be a non-negative integer")
        _validate_non_negative(
            self,
            (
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
            ),
        )


def _magnitude_db_spectrogram(audio: np.ndarray, sample_rate_hz: int, nperseg: int, noverlap: int) -> tuple[np.ndarray, np.ndarray]:
    """Legacy ``make_spectrogram_db``: SciPy magnitude spectrum in dB (float32 in, float32 out)."""

    freqs, _, spec = signal.spectrogram(
        audio, fs=sample_rate_hz, window="hann", nperseg=nperseg, noverlap=noverlap, mode="magnitude", scaling="spectrum"
    )
    return freqs, 20 * np.log10(spec + _MAGNITUDE_EPS)


def _remove_small_objects(mask: np.ndarray, min_size: int) -> np.ndarray:
    """Same result as ``skimage.morphology.remove_small_objects(mask, min_size)`` for a boolean mask (4-connectivity)."""

    if min_size <= 0 or not mask.any():
        return mask.copy()
    labels, _ = ndimage.label(mask, structure=_FOUR_CONNECTED)
    sizes = np.bincount(labels.ravel())
    too_small = sizes < int(min_size)
    out = mask.copy()
    out[too_small[labels]] = False
    return out


def _per_frequency_zscore(sub_db: np.ndarray) -> np.ndarray:
    """Legacy per-frequency robust z (median/MAD over frames, std fallback, then 1)."""

    freq_median = np.nanmedian(sub_db, axis=1, keepdims=True)
    freq_mad = np.nanmedian(np.abs(sub_db - freq_median), axis=1, keepdims=True)
    freq_scale = np.where(freq_mad > 1e-9, 1.4826 * freq_mad, np.nanstd(sub_db, axis=1, keepdims=True))
    freq_scale = np.where(freq_scale > 1e-9, freq_scale, 1.0)
    return (sub_db - freq_median) / freq_scale


def segment_blob(samples: np.ndarray, sample_rate_hz: int, params: BlobParams) -> pd.DataFrame:
    """Detect calls as connected bright regions of a per-frequency-standardised spectrogram.

    Status: experimental


    Parameters
    ----------
    samples
        One channel, 1-D, full-scale floats; any sliceable 1-D array. Read one
        ``params.chunk_s`` chunk at a time.
    sample_rate_hz
        Native sample rate.
    params
        See :class:`BlobParams`.

    Returns
    -------
    pandas.DataFrame
        Interval table: ``start_sample``, ``end_sample`` (int64, half-open,
        relative to ``samples[0]``), ``low_hz``/``high_hz`` (centre frequencies
        of the lowest and highest spectrogram rows of the blob; after merging,
        the extremes over merged blobs), ``score`` (maximum per-frequency z in
        the blob, or for a fine-split note the maximum per-frame z inside it)
        and ``diag_split_child``.

    Known issues
    ------------
    - The background (median and MAD per frequency row) is computed over each
      chunk, so detections depend on ``chunk_s`` and on what else is in the
      chunk: a chunk full of calls has a higher median and MAD and yields fewer
      and shorter blobs. The final chunk of a window is shorter and has a noisier
      background. Different chunk lengths give different results on the same
      audio.
    - Blobs crossing a chunk boundary are cut there and rejoined only by the
      final merge (gap 96-127 samples for the default STFT, below the 0.8 ms
      merge gap at 250 kHz).
    - ``low_hz``/``high_hz`` are row centres, not row edges, and are clipped
      to the search band.
    - The fine split and the isolated-short-event rule have the same known
      issues as in
      :func:`~bioacoustics_toolbox.segmentation.band_energy.segment_band_energy`.
    """

    rate = _check_sample_rate(sample_rate_hz)
    _check_band_against_rate(params.low_hz, params.high_hz, params.nperseg, rate)
    n_samples = len(samples)
    seconds = float(rate)
    hop = params.nperseg - params.noverlap
    split_threshold = params.threshold_z if params.fine_split_threshold_z is None else params.fine_split_threshold_z
    events: list[dict] = []
    for chunk_start, chunk_end in _chunk_bounds(n_samples, _chunk_samples(params.chunk_s, rate)):
        audio = _audio_window(samples, chunk_start, chunk_end)
        if len(audio) < params.nperseg:
            continue
        freqs, spec_db = _magnitude_db_spectrogram(audio, rate, params.nperseg, params.noverlap)
        n_frames = spec_db.shape[1]
        freq_mask = (freqs >= params.low_hz) & (freqs <= params.high_hz)
        if not np.any(freq_mask) or n_frames <= 1:
            continue
        positions = _frame_centers(n_frames, params.nperseg, params.noverlap) + chunk_start
        sub_freqs = freqs[freq_mask]
        z = _per_frequency_zscore(spec_db[freq_mask, :])
        mask = _remove_small_objects(z >= float(params.threshold_z), int(params.min_pixels))
        labeled, n_labels = ndimage.label(mask, structure=_EIGHT_CONNECTED)
        chunk_events = []
        if n_labels:
            boxes = ndimage.find_objects(labeled)
            maxima = ndimage.maximum(z, labels=labeled, index=np.arange(1, n_labels + 1))
            for box, max_z in zip(boxes, np.atleast_1d(maxima)):
                f0, f1 = box[0].start, box[0].stop
                t0, t1 = box[1].start, box[1].stop
                begin = max(0.0, float(positions[t0] - hop / 2 - params.pad_s * seconds))
                end = min(float(n_samples), float(positions[max(t0, t1 - 1)] + hop / 2 + params.pad_s * seconds))
                if end - begin < params.min_duration_s * seconds:
                    continue
                low = float(sub_freqs[f0])
                high = float(sub_freqs[min(f1 - 1, len(sub_freqs) - 1)])
                chunk_events.append(_event(begin, end, low, high, float(max_z)))
        if params.fine_split and chunk_events:
            chunk_events = _split_events_by_score_trace(
                chunk_events,
                positions,
                np.nanmax(z, axis=0),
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
    return _events_to_table(events, n_samples, clip=False)

PANAMA_CEPSTRAL_ALGORITHM = "panama2026_uncentred_psd_rownorm_filterbank_ln_dct2_ortho_c0-c19_seg10"
def _feature_table(
    units: Iterable[tuple[str, np.ndarray]],
    compute: Any,
    names: list[str],
    method: str,
    settings: Mapping[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ids: list[str] = []
    rows: list[np.ndarray] = []
    diagnostics: list[dict[str, Any]] = []
    for unit_id, samples in units:
        unit_id = str(unit_id)
        try:
            vector, info = compute(samples)
        except Exception as error:
            raise ValueError(f"{method} failed for unit {unit_id!r}: {error}") from error
        ids.append(unit_id)
        rows.append(vector)
        diagnostics.append({"unit_id": unit_id, "n_samples": int(len(samples)), **info})
    if len(set(ids)) != len(ids):
        raise ValueError("unit_id values must be unique.")
    index = pd.Index(ids, name="unit_id")
    matrix = np.vstack(rows).astype(np.float32) if rows else np.empty((0, len(names)), np.float32)
    features = pd.DataFrame(matrix, index=index, columns=names)
    features.attrs.update({"feature_method": method, "params": dict(settings), "ids_fingerprint": ordered_ids_fingerprint(ids)})
    diag = pd.DataFrame(diagnostics).set_index("unit_id") if diagnostics else pd.DataFrame(index=index)
    return features, diag

@dataclass(frozen=True)
class PanamaCepstralParams:
    """Settings of the Panama 2026 MFCC/LFCC call summary.

    Status: experimental


    Attributes
    ----------
    low_hz, high_hz
        Filterbank band; required (legacy 20-100 kHz). Narrower bands spend
        all filters on fewer kHz (finer resolution) but ignore energy outside.
    filterbank
        ``"mel"`` (HTK mel, unnormalised triangles) or ``"linear"`` (equally
        spaced triangles; the Panama "LFCC"). Both are row-normalised to sum
        to one, so each filter reports a weighted mean power.
    n_coefficients
        DCT coefficients kept **starting at C0**. C0 tracks overall log level,
        so these vectors are gain- and loudness-sensitive. More coefficients
        add finer spectral ripple.
    n_segments
        Equal frame-count segments averaged per call. More segments keep more
        temporal trajectory; calls with fewer frames than segments get their
        last frame repeated.
    n_filters
        Triangular filters in the band. More filters resolve finer spectral
        detail but, with ``filterbank="mel"`` at coarse FFT resolution, low
        filters can contain no FFT bin (see Known issues of
        :func:`cepstral_vector_panama`).
    n_fft, hop_length, window
        STFT segment length, step and window (``scipy.signal.spectrogram``,
        no centring). Longer ``n_fft`` gives finer frequency bins and coarser
        time; smaller ``hop_length`` gives more, more correlated frames.
    eps
        Floor applied before the natural log and to filter row sums. Smaller
        values make silent filters more negative and so more influential.
    clamp_high_to_nyquist
        Legacy behaviour: use ``min(high_hz, sample_rate/2 - 1)``. If False, a
        band above Nyquist raises.
    peak_normalize
        Divide the waveform by its absolute peak first (legacy option, off by
        default). Removes level differences and changes C0.
    """

    low_hz: float
    high_hz: float
    filterbank: str = "mel"
    n_coefficients: int = 20
    n_segments: int = 10
    n_filters: int = 64
    n_fft: int = 256
    hop_length: int = 64
    window: str = "hann"
    eps: float = 1e-12
    clamp_high_to_nyquist: bool = True
    peak_normalize: bool = False

    def __post_init__(self) -> None:
        if not 0 <= self.low_hz < self.high_hz:
            raise ValueError("Require 0 <= low_hz < high_hz.")
        if self.filterbank not in {"mel", "linear"}:
            raise ValueError("filterbank must be 'mel' or 'linear'.")
        if not 1 <= self.n_coefficients <= self.n_filters:
            raise ValueError("Require 1 <= n_coefficients <= n_filters.")
        if self.n_segments < 1 or self.n_fft < 2 or not 1 <= self.hop_length <= self.n_fft:
            raise ValueError("Invalid n_segments / n_fft / hop_length.")
        if self.eps <= 0:
            raise ValueError("eps must be positive.")

    @property
    def feature_count(self) -> int:
        return self.n_coefficients * self.n_segments


def _panama_linear_filterbank(sr: int, n_fft: int, n_filters: int, fmin: float, fmax: float, eps: float) -> np.ndarray:
    freqs = np.linspace(0.0, sr / 2.0, 1 + n_fft // 2)
    edges = np.linspace(float(fmin), float(fmax), int(n_filters) + 2)
    fb = np.zeros((int(n_filters), len(freqs)), dtype=np.float32)
    for k in range(int(n_filters)):
        left, center, right = edges[k], edges[k + 1], edges[k + 2]
        left_mask = (freqs >= left) & (freqs <= center)
        right_mask = (freqs >= center) & (freqs <= right)
        if center > left:
            fb[k, left_mask] = (freqs[left_mask] - left) / (center - left)
        if right > center:
            fb[k, right_mask] = (right - freqs[right_mask]) / (right - center)
    return _row_normalise(fb, eps)


def _panama_mel_filterbank(sr: int, n_fft: int, n_filters: int, fmin: float, fmax: float, eps: float) -> np.ndarray:
    import warnings

    import librosa
    with warnings.catch_warnings():
        # librosa warns about empty filters; they are counted and reported instead.
        warnings.simplefilter("ignore", UserWarning)
        fb = librosa.filters.mel(
            sr=int(sr), n_fft=int(n_fft), n_mels=int(n_filters), fmin=float(fmin), fmax=float(fmax), htk=True, norm=None
        ).astype(np.float32)
    return _row_normalise(fb, eps)


def _row_normalise(fb: np.ndarray, eps: float) -> np.ndarray:
    row_sums = fb.sum(axis=1, keepdims=True)
    return np.divide(fb, np.maximum(row_sums, eps), out=np.zeros_like(fb), where=row_sums > 0)


def _compress_time_equal_regions(mat: np.ndarray, n_segments: int) -> np.ndarray:
    mat = np.asarray(mat, dtype=np.float32)
    n_coeff, n_frames = mat.shape
    if n_frames < n_segments:
        pad = np.repeat(mat[:, -1:], int(n_segments) - n_frames, axis=1)
        mat = np.concatenate([mat, pad], axis=1)
        n_frames = mat.shape[1]
    boundaries = np.linspace(0, n_frames, int(n_segments) + 1, dtype=int)
    out = np.zeros((n_coeff, int(n_segments)), dtype=np.float32)
    for seg_idx in range(int(n_segments)):
        a, b = int(boundaries[seg_idx]), int(boundaries[seg_idx + 1])
        if b > a:
            out[:, seg_idx] = mat[:, a:b].mean(axis=1)
        elif seg_idx > 0:
            out[:, seg_idx] = out[:, seg_idx - 1]
    return out


def cepstral_vector_panama(
    samples: np.ndarray, sample_rate_hz: int, params: PanamaCepstralParams
) -> tuple[np.ndarray, dict[str, Any]]:
    """Panama 2026 MFCC or LFCC summary of one call (default 10 segments x C0..C19 = 200 values).

    Status: experimental


    Steps: zero-pad to ``n_fft`` if shorter -> ``scipy.signal.spectrogram``
    (no centring, ``scaling="spectrum"``, one-sided power) over the full
    band -> row-normalised triangular filterbank between ``low_hz`` and the
    (clamped) ``high_hz`` -> natural log with ``eps`` floor -> orthonormal
    DCT-II -> first ``n_coefficients`` (including C0) -> mean over
    ``n_segments`` equal frame-count segments.

    This is **not** the same spectrogram as the toolbox analysis spectrogram:
    it is not centred (frame times start at ``n_fft/2``), it is power, not
    clipped dBFS, and it has no floor/ceiling.

    Parameters
    ----------
    samples
        1-D float audio of exactly one unit at ``sample_rate_hz``.
    params
        See :class:`PanamaCepstralParams`.

    Returns
    -------
    vector, diagnostics
        float32 vector ordered ``[seg0 c0..c19, seg1 c0..c19, ...]`` (names
        from :func:`panama_cepstral_feature_names`); diagnostics with
        ``frames``, ``empty_filters``, ``effective_high_hz``,
        ``zero_padded_samples`` and ``repeated_frames``.

    Raises
    ------
    ValueError
        Empty or non-finite input, an empty band, or a non-finite result.
        The legacy notebook returned an all-zero vector for empty audio or an
        empty band and later replaced NaN by 0 after scaling; both silently
        placed failed calls at the centre of the acoustic space.

    Known issues
    ------------
    - With ``filterbank="mel"`` and coarse FFT bins, narrow low mel filters
      can contain no FFT bin. They become all-zero rows whose log energy is
      the constant ``ln(eps)`` for every call. With 64 filters over
      20-100 kHz at ``n_fft=256`` this happens at 300 kHz (1 filter) and
      500 kHz (7 filters), not at 192-256 kHz. Kept for compatibility; the
      count is in ``diagnostics["empty_filters"]``. The vocal merge
      :func:`mfcc_vector` raises in the same situation.
    - Calls shorter than ``n_fft`` are zero-padded on the right, and calls with
      fewer frames than segments repeat their last frame; both create values
      that were not measured.
    - ``clamp_high_to_nyquist`` silently changed the band for files whose
      Nyquist was below ``high_hz``; the effective edge is now reported.
    """

    y = np.asarray(samples, dtype=np.float32)
    if y.ndim != 1 or y.size == 0 or not np.isfinite(y).all():
        raise ValueError("Panama cepstral input must be finite, non-empty mono audio (1-D).")
    if params.peak_normalize:
        peak = float(np.max(np.abs(y)))
        if peak > 0:
            y = y / (peak + 1e-9)
    padded = 0
    if y.size < params.n_fft:
        padded = params.n_fft - y.size
        y = np.pad(y, (0, padded), mode="constant")
    _, _, power = scipy_spectrogram(
        y,
        fs=int(sample_rate_hz),
        window=params.window,
        nperseg=params.n_fft,
        noverlap=params.n_fft - params.hop_length,
        nfft=params.n_fft,
        detrend=False,
        scaling="spectrum",
        mode="psd",
    )
    power = power.astype(np.float32)
    nyquist = float(sample_rate_hz) / 2.0
    fmin = float(params.low_hz)
    if params.clamp_high_to_nyquist:
        fmax = min(float(params.high_hz), nyquist - 1.0)
    elif params.high_hz > nyquist:
        raise ValueError(f"high_hz={params.high_hz} exceeds Nyquist ({nyquist} Hz).")
    else:
        fmax = float(params.high_hz)
    if fmax <= fmin:
        raise ValueError(f"Effective band {fmin}-{fmax} Hz is empty at {sample_rate_hz} Hz.")
    builder = _panama_mel_filterbank if params.filterbank == "mel" else _panama_linear_filterbank
    fb = builder(int(sample_rate_hz), params.n_fft, params.n_filters, fmin, fmax, params.eps)
    energies = fb @ power
    log_energy = np.log(np.maximum(energies, params.eps))
    coeffs = dct(log_energy, type=2, axis=0, norm="ortho")[: params.n_coefficients, :].astype(np.float32)
    small = _compress_time_equal_regions(coeffs, params.n_segments)
    vector = small.T.reshape(-1).astype(np.float32)
    if not np.isfinite(vector).all():
        raise ValueError("Panama cepstral vector contains non-finite values.")
    return vector, {
        "frames": int(power.shape[1]),
        "empty_filters": int(np.count_nonzero(fb.sum(axis=1) == 0)),
        "effective_high_hz": float(fmax),
        "zero_padded_samples": int(padded),
        "repeated_frames": int(max(0, params.n_segments - power.shape[1])),
    }


def panama_cepstral_feature_names(params: PanamaCepstralParams) -> list[str]:
    """Column names matching :func:`cepstral_vector_panama`, e.g. ``panama_lfcc_t00_c00``.

    Status: experimental

    """

    prefix = "panama_mfcc" if params.filterbank == "mel" else "panama_lfcc"
    return [f"{prefix}_t{t:02d}_c{c:02d}" for t in range(params.n_segments) for c in range(params.n_coefficients)]


def panama_cepstral_features_table(
    units: Iterable[tuple[str, np.ndarray]], sample_rate_hz: int, params: PanamaCepstralParams
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Panama MFCC/LFCC vectors for many units, indexed by ``unit_id``.

    Status: experimental


    Same contract as :func:`mfcc_features_table`. Unlike the legacy notebook,
    a failing unit raises with its ID instead of becoming a NaN row.
    """

    settings = {"sample_rate_hz": int(sample_rate_hz), "panama_cepstral": asdict(params)}
    return _feature_table(
        units,
        lambda samples: cepstral_vector_panama(samples, sample_rate_hz, params),
        panama_cepstral_feature_names(params),
        f"{PANAMA_CEPSTRAL_ALGORITHM}_{params.filterbank}",
        settings,
    )

def _progress_band_kernel(sequence_a, sequence_b, band_prop):  # pragma: no cover - exercised jitted and un-jitted
    """Path-normalized min-sum DTW on unit frames with a normalized-progress band.

    Copied from Budgie `_exact_dtw_unit_cosine_normalized_band`; identical to
    Marmoset and vocal merge `_dtw_unit_cosine_band`.
    """

    n_a = sequence_a.shape[0]
    n_b = sequence_b.shape[0]
    if n_a == 0 or n_b == 0:
        return np.nan
    n_features = sequence_a.shape[1]

    previous_cost = np.full(n_b, np.inf, dtype=np.float64)
    current_cost = np.full(n_b, np.inf, dtype=np.float64)
    previous_steps = np.zeros(n_b, dtype=np.int32)
    current_steps = np.zeros(n_b, dtype=np.int32)

    for i in range(n_a):
        for reset_j in range(n_b):
            current_cost[reset_j] = np.inf
            current_steps[reset_j] = 0

        relative_i = 0.0 if n_a == 1 else i / (n_a - 1.0)
        lower_relative = max(0.0, relative_i - band_prop)
        upper_relative = min(1.0, relative_i + band_prop)
        if n_b == 1:
            j_low = 0
            j_high = 0
        else:
            j_low = int(math.ceil(lower_relative * (n_b - 1) - 1e-12))
            j_high = int(math.floor(upper_relative * (n_b - 1) + 1e-12))

        for j in range(j_low, j_high + 1):
            dot_product = 0.0
            for feature in range(n_features):
                dot_product += float(sequence_a[i, feature] * sequence_b[j, feature])
            dot_product = min(1.0, max(-1.0, dot_product))
            local_cost = 1.0 - dot_product

            if i == 0 and j == 0:
                current_cost[j] = local_cost
                current_steps[j] = 1
                continue

            best_cost = np.inf
            best_steps = 0
            if i > 0 and j > 0 and previous_cost[j - 1] < best_cost:
                best_cost = previous_cost[j - 1]
                best_steps = previous_steps[j - 1]
            if i > 0 and previous_cost[j] < best_cost:
                best_cost = previous_cost[j]
                best_steps = previous_steps[j]
            if j > 0 and current_cost[j - 1] < best_cost:
                best_cost = current_cost[j - 1]
                best_steps = current_steps[j - 1]

            if np.isfinite(best_cost):
                current_cost[j] = best_cost + local_cost
                current_steps[j] = best_steps + 1

        temporary_cost = previous_cost
        previous_cost = current_cost
        current_cost = temporary_cost
        temporary_steps = previous_steps
        previous_steps = current_steps
        current_steps = temporary_steps

    if not np.isfinite(previous_cost[n_b - 1]) or previous_steps[n_b - 1] <= 0:
        return np.nan
    return previous_cost[n_b - 1] / previous_steps[n_b - 1]

def _check_sequence(sequence: Any, *, name: str) -> np.ndarray:
    values = np.asarray(sequence, dtype=np.float32)
    if values.ndim != 2:
        raise ValueError(f"{name} must be a time-by-feature matrix (n_frames, n_features); got shape {values.shape}.")
    if values.shape[0] < 1 or values.shape[1] < 1:
        raise ValueError(f"{name} must have at least one frame and one feature; got shape {values.shape}.")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} contains non-finite values.")
    return values


def _unit_frames(values: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    return np.ascontiguousarray(values / np.maximum(norms, 1e-12), dtype=np.float32)

def dtw_distance(a, b, band_prop=1.0):
    """Mean cosine cost along a minimum-total-cost path, between time-by-bin arrays.

    Use 1.0 for unconstrained DTW. For 0.2 the time coordinates in the two
    sequences, each scaled to [0,1], must differ by at most 0.2. A single
    frame has no defined progress; use at least two. No path returns NaN.
    """
    if not 0 <= band_prop <= 1:
        raise ValueError("band_prop must be between 0 and 1.")
    a = _check_sequence(a, name="a")
    b = _check_sequence(b, name="b")
    if min(len(a), len(b)) < 2 or a.shape[1] != b.shape[1]:
        raise ValueError("Provide at least two frames per note with the same frequency bins.")
    return float(_progress_band_kernel(_unit_frames(a), _unit_frames(b), band_prop))
