"""Match recorded SoundCam maps to Avisoft samples and FLIR exposures (NumPy).

Run `python bat_talk_sync.py` for a synthetic check. For an aligned recording:

    import json
    from pathlib import Path
    import numpy as np
    from bat_talk_sync import align_ticks

    fit = json.loads(Path("buzzer_fit.json").read_text())
    with np.load("frame_clock.npz") as clock, np.load("source_peaks.npz") as maps:
        # Split at missing map packets; do not synthesize timestamps in the gaps.
        runs = np.split(maps["tick"], np.flatnonzero(maps["gap_before"]))
        for ticks in runs:
            samples, frames = align_ticks(ticks, clock["avisoft_sample"], fit)

Use one recording, its verified DIN table and its fitted buzzer parameters.
This does not fit cues, validate raw signals, calibrate position or identify
callers. A nearest exposure is not a measure of synchronization accuracy.
"""

from collections.abc import Mapping
from numbers import Real

import numpy as np


def _axis(values, name, minimum=1):
    a = np.asarray(values)
    if (a.ndim != 1 or a.size < minimum or a.dtype.kind not in "iu"
            or np.any(a < 0) or np.any(a > np.iinfo(np.int64).max)):
        raise ValueError(f"{name}: supply at least {minimum} nonnegative integer(s)")
    a = a.astype(np.int64, copy=False)
    if np.any(np.diff(a) <= 0):
        raise ValueError(f"{name} must be strictly increasing")
    return a


def _number(fit, key):
    value = fit.get(key)
    if not isinstance(value, Real) or isinstance(value, bool) or not np.isfinite(value):
        raise ValueError(f"Missing or invalid cue parameter: {key}")
    return float(value)


def nearest_frame(samples, din_samples, avisoft_rate_hz, *, frame_hz=60):
    """Find nearest zero-based FLIR indices, choosing the earlier exposure on ties.

    samples: 1-D fractional positions in the original WAV. din_samples: complete
    measured exposure sample indices in saved frame order, starting at frame 0.
    Nominal frame rate is used only to reject intervals over 1.5 frame periods.
    """
    din = _axis(din_samples, "din_samples", minimum=2)
    q = np.asarray(samples)
    if (q.ndim != 1 or not q.size or q.dtype.kind not in "iuf"
            or not np.isfinite(q).all() or np.any(q < din[0]) or np.any(q > din[-1])):
        raise ValueError("Sample positions must be finite and within DIN coverage")
    for rate in (avisoft_rate_hz, frame_hz):
        if not isinstance(rate, Real) or isinstance(rate, bool) or not np.isfinite(rate) or rate <= 0:
            raise ValueError("Expected positive, finite sample and frame rates")
    right = np.searchsorted(din, q)
    left = np.maximum(right - 1, 0)
    in_gap = (din[right] - din[left] > 1.5 * avisoft_rate_hz / frame_hz) & (q < din[right])
    if np.any(in_gap):
        raise ValueError("A requested sample lies in a gap between FLIR exposures")
    return np.where(q - din[left] <= din[right] - q, left, right)


def align_ticks(ticks, din_samples, fit, *, map_hz=100, frame_hz=60):
    """Return (fractional Avisoft samples, nearest FLIR frame indices) for one run.

    ticks must be consecutive measured map timestamps, not nominal map indices.
    fit is the decoded buzzer_fit.json produced by the Ohio clip toolkit, not
    the raw cue-offsets file. The intercept includes the WAV-to-first-frame
    offset. Do not add it a second time. Split runs at gaps >1.5 map periods.
    """
    if not isinstance(fit, Mapping):
        raise ValueError("fit must be a dictionary of fitted cue parameters")
    ticks = _axis(ticks, "ticks")
    din = _axis(din_samples, "din_samples", minimum=2)
    zero = _axis([fit.get("soundcam_tick_origin")], "soundcam_tick_origin")[0]
    first = _axis([fit.get("avisoft_sample_of_first_flir_frame")], "first DIN sample")[0]
    if din[0] != first:
        raise ValueError("First DIN sample disagrees with the fitted recording")
    tick_rate = _number(fit, "soundcam_tick_rate_hz")
    rate = _number(fit, "avisoft_rate_hz")
    offset = _number(fit, "soundcam_seconds_to_avisoft_seconds_intercept")
    scale = _number(fit, "soundcam_seconds_to_avisoft_seconds_scale")
    if tick_rate <= 0 or rate <= 0 or not 0.99 < scale < 1.01:
        raise ValueError("Invalid clock rates or implausible fitted clock scale")
    if not isinstance(map_hz, Real) or isinstance(map_hz, bool) or not np.isfinite(map_hz) or map_hz <= 0:
        raise ValueError("map_hz must be positive and finite")
    if ticks[0] < zero or np.any(np.diff(ticks) > 1.5 * tick_rate / map_hz):
        raise ValueError("Map ticks precede the audio origin or span missing packets")
    samples = (offset + scale * ((ticks - zero) / tick_rate)) * rate
    return samples, nearest_frame(samples, din, rate, frame_hz=frame_hz)


if __name__ == "__main__":
    # Synthetic 100 Hz maps and 60 Hz exposures, 12 kHz WAV and 1 kHz tick clock.
    example = {
        "soundcam_tick_origin": 5000, "soundcam_tick_rate_hz": 1000,
        "avisoft_rate_hz": 12000, "avisoft_sample_of_first_flir_frame": 1200,
        "soundcam_seconds_to_avisoft_seconds_intercept": 0.1,
        "soundcam_seconds_to_avisoft_seconds_scale": 1.0001,
    }
    exposures = [1200, 1400, 1600]
    positions, indices = align_ticks([5000, 5010, 5020, 5030], exposures, example)
    np.testing.assert_allclose(positions, [1200, 1320.012, 1440.024, 1560.036], rtol=0, atol=1e-9)
    np.testing.assert_array_equal(indices, [0, 1, 1, 2])
    np.testing.assert_array_equal(nearest_frame([1300], exposures, 12000), [0])
    with np.testing.assert_raises(ValueError):
        align_ticks([5000, 5020], exposures, example)
    with np.testing.assert_raises(ValueError):
        nearest_frame([1400], [1200, 1600], 12000)
    with np.testing.assert_raises(ValueError):
        nearest_frame([1601], exposures, 12000)
    print("Synthetic check passed. Avisoft samples:", positions, "FLIR frames:", indices)
