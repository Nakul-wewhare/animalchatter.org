"""Replay measured cue, map and exposure timing from a food-sharing recording."""
from pathlib import Path
import numpy as np
from bat_talk_sync import align_ticks

folder = Path(__file__).resolve().parent
wav_hz, tick_hz = 250_000, 195_312.5
frames, din = np.loadtxt(folder / 'exposures.csv', delimiter=',', skiprows=1, dtype=np.int64).T
np.testing.assert_array_equal(frames, np.arange(len(din)))
_, _, flir_s, sc_s = np.loadtxt(folder / 'cues.csv', delimiter=',', skiprows=1).T

# The cue times use the first saved FLIR exposure, not the start of the WAV.
scale, intercept = np.polyfit(sc_s, flir_s + din[0] / wav_hz, 1)
fit = dict(soundcam_tick_origin=0,  # origin already subtracted in maps.csv
           soundcam_tick_rate_hz=tick_hz, avisoft_rate_hz=wav_hz,
           avisoft_sample_of_first_flir_frame=int(din[0]),
           soundcam_seconds_to_avisoft_seconds_intercept=intercept,
           soundcam_seconds_to_avisoft_seconds_scale=scale)
maps = np.loadtxt(folder / 'maps.csv', delimiter=',', skiprows=1,
                  dtype=[('tick', 'i8'), ('reference', 'f8')])
breaks = np.flatnonzero(np.diff(maps['tick']) > 1.5 * tick_hz / 100) + 1
for run in np.split(maps, breaks):
    samples, indices = align_ticks(run['tick'], din, fit)
    np.testing.assert_allclose(samples, run['reference'], atol=0.0001, rtol=0)
    print(f"First map in run: sample {samples[0]:.2f}, FLIR frame {indices[0]}")
print(f"{len(maps)} measured timestamps reproduced; relative drift {(scale - 1)*1e6:.2f} ppm.")
