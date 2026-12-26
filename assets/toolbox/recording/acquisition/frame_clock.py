"""Convert a clean single WAV and FLIR frame log into the offline toolkit CSV.

Adapted from Bat Talk's extract_avisoft_din.py and validate_session60.py.
Strict subset: no dropped frames, trailing pulses, split files or partials.
"""

import argparse
import csv
from pathlib import Path
import wave

import numpy as np


RATE = 250000
FPS = 60


def read_pulses(path, count):
    rises, falls = [], []
    with wave.open(str(path), "rb") as wav:
        channels, width, rate, total, compression, _ = wav.getparams()
        if (width, rate, compression) != (2, RATE, "NONE") or channels not in (4, 5):
            raise ValueError("Expected original 4/5-channel 250 kHz PCM16 WAV")
        previous, offset = 0, 0
        while offset < total:
            n = min(65536, total - offset)
            block = wav.readframes(n)
            if len(block) != n * channels * width:
                raise ValueError("Truncated WAV")
            # Column 0 carries the DIN in the least significant bit.
            bits = (np.frombuffer(block, "<i2")[::channels] & 1).astype(np.int8)
            if not offset and bits[0] != 0:
                raise ValueError("Missing low DIN before first exposure")
            delta = np.diff(bits, prepend=np.int8(previous))
            rises.extend((offset + np.flatnonzero(delta > 0)).tolist())
            falls.extend((offset + np.flatnonzero(delta < 0)).tolist())
            if len(rises) > count:
                raise ValueError("Extra pulses: check channel, frame log and guard frames")
            previous, offset = bits[-1], offset + n
    if len(rises) != count or len(falls) != count or previous:
        raise ValueError("Expected a complete exposure pulse for each saved frame")
    if rises[0] < RATE / FPS:
        raise ValueError("Insufficient low DIN baseline")
    return np.array(rises), np.array(falls)


def build_clock(wav, frames, output, exposure_us):
    with frames.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) < 2:
        raise ValueError("Need at least two saved FLIR frames")
    saved, ids, stamps = np.array([
        [int(row[name]) for name in ("saved_index", "frame_id", "camera_timestamp_ns")]
        for row in rows], dtype=np.int64).T
    if not np.array_equal(saved, np.arange(len(rows))) or np.any(np.diff(ids) != 1):
        raise ValueError("FLIR indices must start at zero; camera IDs must be consecutive")
    if np.any(np.diff(stamps) <= 0):
        raise ValueError("Camera timestamps must increase")
    if not 0 < exposure_us < 1e6 / FPS:
        raise ValueError("Supply the applied exposure in microseconds")
    start, end = read_pulses(wav, len(rows))
    target = exposure_us / 1e6
    if np.any(abs((end - start) / RATE - target) > max(4 / RATE, target * 0.01)):
        raise ValueError("Unexpected exposure width")
    if np.any(abs(np.diff(start) / RATE - 1 / FPS) >= 0.001):
        raise ValueError("DIN interval not consistent with 60 fps")
    camera_s = (stamps - stamps[0]) / 1e9
    seconds = (start - start[0]) / RATE
    slope, intercept = np.polyfit(camera_s, seconds, 1)
    residual_us = max(abs(slope * camera_s + intercept - seconds)) * 1e6
    if residual_us > 500 or abs(slope - 1) > 0.01:
        raise ValueError("Check camera time units, discontinuities and DIN correspondence")
    # Never overwrite the original recording, frame list or an earlier result.
    with output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("saved_index", "frame_id", "camera_timestamp_ns", "audio_sample",
                         "time_seconds", "avisoft_time_seconds", "sample_in_file"))
        writer.writerows(zip(saved, ids, stamps, start, seconds, start / RATE, start))
    print(f"{len(rows)} exposures; maximum relative fit residual {residual_us:.1f} µs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("frames", type=Path)
    parser.add_argument("--exposure-us", type=float, required=True)
    parser.add_argument("--output", type=Path, default=Path("frame_to_audio.csv"))
    args = parser.parse_args()
    build_clock(args.wav, args.frames, args.output, args.exposure_us)
