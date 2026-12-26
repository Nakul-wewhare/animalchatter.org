"""Align one Bat Talk clip from its original Avisoft, FLIR and SoundCam files."""

import argparse
from contextlib import nullcontext
import csv
import json
from pathlib import Path
import tempfile

import h5py
import numpy as np
from scipy import ndimage, signal
import soundfile as sf


FPS = 60
PLAYBACK_RATE = 0.25
CHANNEL = 3
MIN_CUE_BASELINE_S = 1.0


def load_inputs(config_path):
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    sources = [key for key in ("soundcam_h5", "soundcam_archive") if config.get(key)]
    if len(sources) != 1:
        raise ValueError("Set either soundcam_h5 or soundcam_archive, not both")
    required = ("flir_video", "avisoft_wav", "frame_to_audio", sources[0], "cue_offsets")
    optional = ("soundcam_optical_video", "soundcam_optical_frames")
    paths = {}
    for key in required + optional:
        value = config.get(key)
        if not value and key in optional:
            continue
        if not value:
            raise ValueError(f"Set {key} in {config_path}")
        path = (config_path.parent / value).resolve()
        if not (path.is_dir() if key == "soundcam_archive" else path.is_file()):
            raise FileNotFoundError(f"{key}: {path}")
        paths[key] = path
    if any(key in paths for key in optional) and not all(key in paths for key in optional):
        raise ValueError("Set both soundcam_optical_video and soundcam_optical_frames")
    start, end = (float(config[key]) for key in ("start_flir_s", "end_flir_s"))
    if not np.isfinite([start, end]).all() or not 0 <= start < end:
        raise ValueError("FLIR bounds must be finite and satisfy 0 <= start < end")
    return config, paths, start, end


def load_din(path, rate):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    saved = np.array([int(row["saved_index"]) for row in rows], dtype=np.int64)
    samples = np.array([int(row["audio_sample"]) for row in rows], dtype=np.int64)
    if len(samples) < 2 or samples[0] < 0 or not np.all(np.diff(samples) > 0):
        raise ValueError("DIN requires at least two increasing original WAV sample indices")
    if not np.array_equal(saved, np.arange(len(saved))):
        raise ValueError("DIN saved_index must match the contiguous video decoder index starting at zero")
    files = {row.get("audio_file", "") for row in rows}
    if len(files) != 1 or any(int(row.get("sample_in_file", row["audio_sample"])) != sample
                              for row, sample in zip(rows, samples)):
        raise ValueError("This importer requires a single original WAV on the DIN sample axis")
    times = (samples - samples[0]) / rate
    if "time_seconds" in rows[0]:
        logged_time = np.array([float(row["time_seconds"]) for row in rows])
        if not np.allclose(times, logged_time, rtol=0, atol=0.51 / rate):
            raise ValueError("DIN time_seconds disagrees with the native WAV sample axis")
    if "frame_id" in rows[0]:
        ids = np.array([int(row["frame_id"]) for row in rows], dtype=np.int64)
        if not np.all(np.diff(ids) == 1):
            raise ValueError("DIN table contains a frame_id discontinuity")
    return saved, samples, times


def verify_din(wav, samples, start, end):
    """Read PCM16 channel 1 before any scaling and check all rises near the excerpt."""
    padding = round(wav.samplerate * 0.020)
    first = max(0, start - padding)
    stop = min(len(wav), end + padding)
    # Read one preceding sample so a rise at the first checked sample is visible.
    wav.seek(max(0, first - 1))
    cursor = wav.tell()
    previous = None
    rises = []
    while cursor < stop:
        bit = wav.read(min(1_000_000, stop - cursor), dtype="int16", always_2d=True)[:, 0] & 1
        if not len(bit):
            raise ValueError("Unexpected EOF while checking the Avisoft DIN bit")
        if previous == 0 and bit[0] == 1 and cursor >= first:
            rises.append(cursor)
        local = np.flatnonzero((bit[:-1] == 0) & (bit[1:] == 1)) + cursor + 1
        rises.extend(local[local >= max(first, 1)].tolist())
        previous = int(bit[-1])
        cursor += len(bit)
    expected = samples[(samples >= max(first, 1)) & (samples < stop)]
    if not np.array_equal(rises, expected):
        raise ValueError(f"Actual PCM16 DIN rises differ from the table ({len(rises)} vs {len(expected)})")
    return {"sample_range_half_open": [max(first, 1), stop], "matched_rises": len(rises)}


def rms_envelope(values, rate):
    filt = signal.butter(4, (2500, 10000), btype="bandpass", fs=rate, output="sos")
    filtered = signal.sosfiltfilt(filt, values.astype(np.float64))
    rms2 = ndimage.uniform_filter1d(filtered ** 2, size=round(rate * 0.001), mode="nearest")
    return np.sqrt(np.maximum(rms2, 0.0))


def cue_edge(times, envelope, seed, fraction, rising=True):
    relative = times - seed
    before = ((-0.035 if rising else -0.040) <= relative) & (relative <= -0.015)
    after = (0.015 <= relative) & (relative <= (0.040 if rising else 0.035))
    on, off = (after, before) if rising else (before, after)
    if not on.any() or not off.any():
        raise ValueError(f"Cue window ends near {seed:.6f} s")
    on_level, off_level = np.median(envelope[on]), np.median(envelope[off])
    if not on_level > 1.5 * off_level:
        raise ValueError(f"Weak {'rising' if rising else 'falling'} cue edge near {seed:.6f} s")
    threshold = off_level + fraction * (on_level - off_level)
    above = envelope >= threshold
    changes = ~above[:-1] & above[1:] if rising else above[:-1] & ~above[1:]
    indices = np.flatnonzero(changes & (abs(relative[:-1]) <= 0.025))
    if not len(indices):
        raise ValueError(f"No cue crossing within 25 ms of {seed:.6f} s")
    idx = indices[np.argmin(abs(relative[indices]))]
    ratio = (threshold - envelope[idx]) / (envelope[idx + 1] - envelope[idx])
    return float(times[idx] + ratio * (times[idx + 1] - times[idx]))


def read_buzzer(wav, din_zero, h5, audio_ticks, sc_rate, pairs):
    av_rate = wav.samplerate
    sc_zero = int(audio_ticks[0])
    block_size = h5["audio/samples"].shape[1]
    observed, windows = [], []
    for group in sorted({pair["group"] for pair in pairs}):
        seeds = [pair for pair in pairs if pair["group"] == group]
        if len(seeds) != 3:
            raise ValueError(f"Expected three original hardware pulses in cue group {group}")
        av_seeds = [float(pair["reference_seconds"]) for pair in seeds]
        sc_seeds = [float(pair["soundcam_seconds"]) for pair in seeds]
        if not all(np.allclose(np.diff(values), 0.120, rtol=0, atol=0.025)
                   for values in (av_seeds, sc_seeds)):
            raise ValueError(f"Cue group {group} does not resemble the 60 ms pulse / gap pattern")
        av_first = max(0, round(din_zero + (min(av_seeds) - 0.25) * av_rate))
        av_stop = min(len(wav), round(din_zero + (max(av_seeds) + 0.35) * av_rate))
        wav.seek(av_first)
        av_raw = wav.read(av_stop - av_first, dtype="int16", always_2d=True)[:, CHANNEL - 1]
        av_times = (np.arange(len(av_raw)) + av_first - din_zero) / av_rate
        lo, hi = sc_zero + np.array([min(sc_seeds) - 0.25, max(sc_seeds) + 0.35]) * sc_rate
        first = max(0, int(np.searchsorted(audio_ticks, lo)) - 1)
        stop = min(len(audio_ticks), int(np.searchsorted(audio_ticks, hi)) + 1)
        ticks = audio_ticks[first:stop]
        if len(ticks) < 2 or not np.all(np.diff(ticks) == block_size):
            raise ValueError(f"SoundCam audio gap in cue group {group}")
        sc_times = (((ticks - sc_zero)[:, None] + np.arange(block_size)) / sc_rate).ravel()
        sc_raw = h5["audio/samples"][first:stop].ravel()
        av_env, sc_env = rms_envelope(av_raw, av_rate), rms_envelope(sc_raw, sc_rate)
        windows.append((group, av_times, av_env, sc_times, sc_env))
        for pulse, (av_seed, sc_seed) in enumerate(zip(av_seeds, sc_seeds), 1):
            sensitivity = {}
            for fraction in (0.2, 0.3, 0.4, 0.5):
                sensitivity[str(fraction)] = (
                    cue_edge(av_times, av_env, av_seed, fraction),
                    cue_edge(sc_times, sc_env, sc_seed, fraction),
                )
            av_rise, sc_rise = sensitivity["0.3"]
            falls = []
            for times, env, seed in ((av_times, av_env, av_seed), (sc_times, sc_env, sc_seed)):
                try:
                    falls.append(cue_edge(times, env, seed + 0.060, 0.3, rising=False))
                except ValueError:
                    falls.append(None)
            observed.append({
                "group": group, "pulse": pulse, "avisoft_rise_flir_s": av_rise,
                "soundcam_rise_s": sc_rise, "avisoft_fall_flir_s": falls[0],
                "soundcam_fall_s": falls[1], "rise_threshold_sensitivity": sensitivity,
            })
    sc = np.array([row["soundcam_rise_s"] for row in observed])
    av = np.array([row["avisoft_rise_flir_s"] for row in observed])
    if len(sc) != 6 or float(np.ptp(sc)) < MIN_CUE_BASELINE_S:
        raise ValueError("A drift fit requires separate opening and closing three-pulse groups")
    center_sc, center_av = sc.mean(), av.mean()
    scale = float(np.dot(sc - center_sc, av - center_av) / np.dot(sc - center_sc, sc - center_sc))
    if not 0.99 < scale < 1.01:
        raise ValueError(f"Implausible relative clock scale {scale:g}. Check cue seeds and source files")
    intercept = float(center_av - scale * center_sc)
    for row in observed:
        row["rise_residual_ms"] = (intercept + scale * row["soundcam_rise_s"]
                                   - row["avisoft_rise_flir_s"]) * 1000
        a, s = row["avisoft_fall_flir_s"], row["soundcam_fall_s"]
        row["heldout_fall_residual_ms"] = None if a is None or s is None else (intercept + scale * s - a) * 1000
    falling = [abs(row["heldout_fall_residual_ms"]) for row in observed
               if row["heldout_fall_residual_ms"] is not None]
    fit = {
        "soundcam_tick_origin": sc_zero, "soundcam_tick_rate_hz": sc_rate,
        "avisoft_rate_hz": av_rate, "avisoft_sample_of_first_flir_frame": din_zero,
        "soundcam_seconds_to_flir_seconds_intercept": intercept,
        "soundcam_seconds_to_avisoft_seconds_intercept": intercept + din_zero / av_rate,
        "soundcam_seconds_to_avisoft_seconds_scale": scale,
        "clock_scale_minus_one_ppm": (scale - 1) * 1e6,
        "method": "native ch3/SoundCam audio, 2.5–10 kHz, 1 ms RMS, six 30% rising edges",
        "max_abs_rise_residual_ms": max(abs(row["rise_residual_ms"]) for row in observed),
        "max_abs_heldout_fall_residual_ms": max(falling, default=None),
        "observed_edges": observed,
        "formula": "Avisoft WAV seconds = intercept + scale × ((tick - tick_origin) / tick_rate)",
        "accuracy_limit": "Residuals do not measure propagation, sensor, beamformer or exposure latency.",
    }
    return fit, windows


def nearest_index(axis, query):
    right = np.clip(np.searchsorted(axis, query), 0, len(axis) - 1)
    left = np.maximum(right - 1, 0)
    return np.where(abs(axis[left] - query) <= abs(axis[right] - query), left, right)


def map_peaks(h5, fit, first, stop, path):
    rate = fit["avisoft_rate_hz"]
    zero, sc_rate = fit["soundcam_tick_origin"], fit["soundcam_tick_rate_hz"]
    a = fit["soundcam_seconds_to_avisoft_seconds_intercept"]
    b = fit["soundcam_seconds_to_avisoft_seconds_scale"]
    ticks = h5["maps/ticks"][:].astype(np.int64)
    values = h5["maps/values"]
    if len(ticks) < 2 or values.shape != (len(ticks), 50, 80) or not np.all(np.diff(ticks) > 0):
        raise ValueError("Expected chronological SoundCam 50 × 80 map packets and matching ticks")
    times = (a + b * ((ticks - zero) / sc_rate)) * rate
    if times[0] > first or times[-1] < stop:
        raise ValueError("Mapped SoundCam packets do not cover the requested Avisoft interval")
    lo = max(0, int(np.searchsorted(times, first)) - 1)
    hi = min(len(ticks), int(np.searchsorted(times, stop)) + 1)
    x, y, peak, median = [], [], [], []
    for offset in range(lo, hi, 512):
        batch = values[offset:min(offset + 512, hi)].reshape(-1, 4000)
        maxima = np.argmax(batch, axis=1)
        x.extend(maxima % 80)
        y.extend(maxima // 80)
        peak.extend(batch[np.arange(len(batch)), maxima])
        median.extend(np.median(batch, axis=1))
    local_ticks = ticks[lo:hi]
    # A previous-fit gap is preserved and never replaced with nominal map timestamps.
    gap_before = np.r_[False, np.diff(local_ticks) > 1.5 * sc_rate / 100]
    np.savez_compressed(path, avisoft_sample_float=times[lo:hi], peak_x=x, peak_y=y,
                        tick=local_ticks, map_index=np.arange(lo, hi), peak_value=peak,
                        median_value=median, gap_before=gap_before)
    return {"map_packets_with_boundary_neighbors": hi - lo,
            "source_gaps_over_15_ms": int(np.count_nonzero(gap_before))}


def write_excerpt(wav, start, stop, out):
    wav.seek(start)
    with sf.SoundFile(out, mode="w", samplerate=wav.samplerate, channels=1, subtype="PCM_16") as dst:
        remaining = stop - start
        while remaining:
            block = wav.read(min(1_000_000, remaining), dtype="int16", always_2d=True)
            if not len(block):
                raise ValueError("Unexpected EOF while copying native Avisoft samples")
            dst.write(block[:, CHANNEL - 1])
            remaining -= len(block)


def write_plot(path, fit, windows):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    a = fit["soundcam_seconds_to_flir_seconds_intercept"]
    b = fit["soundcam_seconds_to_avisoft_seconds_scale"]
    fig, axes = plt.subplots(len(windows), 1, figsize=(10, 3 * len(windows)))
    for ax, (group, av_t, av, sc_t, sc) in zip(np.atleast_1d(axes), windows):
        ax.plot(av_t[::60], av[::60] / np.percentile(av, 95), label="Avisoft ch 3")
        ax.plot((a + b * sc_t)[::48], sc[::48] / np.percentile(sc, 95), label="SoundCam")
        edges = [row for row in fit["observed_edges"] if row["group"] == group]
        for edge in edges:
            ax.axvline(edge["avisoft_rise_flir_s"], ls=":", color="0.5")
        ax.set_xlim(edges[0]["avisoft_rise_flir_s"] - 0.07, edges[-1]["avisoft_rise_flir_s"] + 0.12)
        ax.set(title=f"Cue group {group}", xlabel="FLIR seconds from first DIN exposure",
               ylabel="Normalized RMS (display)")
        ax.ticklabel_format(axis="x", useOffset=False)
        ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def extract_optical_pairs(config, paths, fit, flir_times, out):
    if "soundcam_optical_video" not in paths:
        return
    import cv2

    with paths["soundcam_optical_frames"].open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("SoundCam optical frame index is empty")
    optical = cv2.VideoCapture(str(paths["soundcam_optical_video"]))
    flir = cv2.VideoCapture(str(paths["flir_video"]))
    try:
        count = min(len(rows), int(optical.get(cv2.CAP_PROP_FRAME_COUNT)))
        if not flir.isOpened() or count < 1:
            raise ValueError("OpenCV could not open both retained optical and FLIR videos")
        ticks = np.array([int(row["source_timestamp_ticks"]) for row in rows[:count]], dtype=np.int64)
        a = fit["soundcam_seconds_to_flir_seconds_intercept"]
        b = fit["soundcam_seconds_to_avisoft_seconds_scale"]
        opt_times = a + b * (ticks - fit["soundcam_tick_origin"]) / fit["soundcam_tick_rate_hz"]
        if not np.all(np.diff(opt_times) > 0):
            raise ValueError("Optical frame tick index is not strictly increasing")
        lo, hi = max(opt_times[0], flir_times[0]), min(opt_times[-1], flir_times[-1])
        if hi <= lo:
            raise ValueError("Retained SoundCam optical pixels and FLIR exposures do not overlap")
        targets = config.get("calibration_flir_times_s", np.linspace(lo, hi, 5)[1:-1])
        targets = np.asarray(targets, dtype=float)
        if targets.ndim != 1 or len(targets) == 0 or not np.all((lo <= targets) & (targets <= hi)):
            raise ValueError(f"Calibration times must lie in the retained optical overlap [{lo:g}, {hi:g}]")
        opt_indices = nearest_index(opt_times, targets)
        flir_indices = nearest_index(flir_times, opt_times[opt_indices])
        if len(set(opt_indices)) != len(targets) or len(set(flir_indices)) != len(targets):
            raise ValueError("Calibration selections must resolve to distinct saved exposures")
        pairs_dir = out / "calibration_pairs"
        pairs_dir.mkdir()
        index = []
        for number, (oi, fi) in enumerate(zip(opt_indices, flir_indices), 1):
            binding = {
                "soundcam_index": int(oi), "flir_saved_index": int(fi),
                "soundcam_tick": int(ticks[oi]), "soundcam_flir_s": float(opt_times[oi]),
                "flir_seconds": float(flir_times[fi]),
            }
            for name, cap, idx in (("soundcam", optical, oi), ("flir", flir, fi)):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
                ok, frame = cap.read()
                if not ok or round(cap.get(cv2.CAP_PROP_POS_FRAMES)) != idx + 1:
                    raise ValueError(f"Could not read exact {name} frame {idx}")
                name_out = f"pair{number:02d}_{name}.png"
                if not cv2.imwrite(str(pairs_dir / name_out), frame):
                    raise OSError(f"Could not save {name_out}")
                binding[name] = name_out
            index.append(binding)
        (pairs_dir / "frame_bindings.json").write_text(json.dumps(index, indent=2) + "\n")
    finally:
        optical.release()
        flir.release()


def open_soundcam(paths):
    if "soundcam_archive" not in paths:
        return h5py.File(paths["soundcam_h5"], "r")
    from bat_adapters import NativeSoundCam
    return nullcontext(NativeSoundCam(paths["soundcam_archive"]))


def align(config_path, directory):
    config, paths, start_s, end_s = load_inputs(config_path)
    cue = json.loads(paths["cue_offsets"].read_text(encoding="utf-8-sig"))["audio"]
    if not cue.get("available") or len(cue.get("pairs", [])) != 6:
        raise ValueError("cue_offsets must provide six matched seeds across the opening and closing groups")
    with sf.SoundFile(paths["avisoft_wav"]) as wav, open_soundcam(paths) as h5:
        rate = wav.samplerate
        if wav.subtype != "PCM_16" or wav.channels < CHANNEL:
            raise ValueError("Use the original signed 16-bit PCM Avisoft WAV with at least 3 channels")
        saved, samples, times = load_din(paths["frame_to_audio"], rate)
        first, stop = samples[0] + np.rint(np.array([start_s, end_s]) * rate).astype(np.int64)
        first, stop = int(first), int(stop)
        tolerance = np.median(np.diff(samples))
        if first < samples[0] or stop > min(len(wav), samples[-1] + tolerance):
            raise ValueError("Requested source interval extends beyond the validated FLIR/WAV coverage")
        din = verify_din(wav, samples, first, stop)
        audio_ticks = h5["audio/ticks"][:].astype(np.int64)
        sc_rate = float(h5.attrs["sample_rate_hz"])
        if not len(audio_ticks) or np.any(np.diff(audio_ticks) <= 0) or not np.isfinite(sc_rate) or sc_rate <= 20000:
            raise ValueError("SoundCam requires an increasing audio tick index and a valid native tick rate")
        fit, windows = read_buzzer(wav, int(samples[0]), h5, audio_ticks, sc_rate, cue["pairs"])
        fit["saved_detection_scatter_bound_ms"] = cue.get("uncertainty_bound_ms")
        fit["soundcam_audio_block_gaps"] = int(np.count_nonzero(
            np.diff(audio_ticks) != h5["audio/samples"].shape[1]))
        map_qa = map_peaks(h5, fit, first, stop, directory / "source_peaks.npz")
        write_excerpt(wav, first, stop, directory / "excerpt_ch3.wav")
    frame_count = round((stop - first) / rate / PLAYBACK_RATE * FPS)
    if frame_count < 1:
        raise ValueError("Excerpt must contain at least one output frame")
    queries = first + np.arange(frame_count) / FPS * PLAYBACK_RATE * rate
    picked = nearest_index(samples, queries)
    np.savez_compressed(directory / "frame_clock.npz", saved_index=saved, avisoft_sample=samples,
                        flir_seconds=times)
    np.savez_compressed(directory / "frame_plan.npz", native_saved_index=saved[picked],
                        source_avisoft_sample_float=queries, source_exposure_sample=samples[picked])
    record = {
        "source_start_sample": first, "source_end_sample": stop, "source_rate_hz": rate,
        "source_end_sample_exclusive": stop, "source_channel_one_based": CHANNEL,
        "clip_source_duration_s": (stop - first) / rate, "output_frame_count": frame_count,
        "output_fps": FPS, "playback_rate": PLAYBACK_RATE, "frame_tie_break": "earlier",
        "max_frame_lookup_error_ms": float(np.max(abs(samples[picked] - queries)) / rate * 1000),
        "native_saved_index_bounds_inclusive": [int(saved[picked[0]]), int(saved[picked[-1]])],
        "native_exposure_count": int(len(np.unique(picked))), "din": din, "soundcam_maps": map_qa,
    }
    (directory / "buzzer_fit.json").write_text(json.dumps(fit, indent=2, allow_nan=False) + "\n")
    write_plot(directory / "buzzer_alignment.png", fit, windows)
    extract_optical_pairs(config, paths, fit, times, directory)
    (directory / "extraction.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".align-", dir=args.out) as stage:
        staged = Path(stage)
        result = align(args.config.resolve(), staged)
        for path in staged.iterdir():
            if path.is_dir():
                dest = args.out / path.name
                dest.mkdir(exist_ok=True)
                for child in path.iterdir():
                    child.replace(dest / child.name)
            else:
                path.replace(args.out / path.name)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
