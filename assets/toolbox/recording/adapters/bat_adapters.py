"""Read-only input adapters for the Dec 2 Bat Talk recording formats.

No SDK imports, device configuration, acquisition commands or file writes.
"""

import hashlib
import json
from pathlib import Path

import numpy as np


class FlirFrames:
    """Read frames from an already acquiring PySpin Mono8 camera.

    submit(index, frame_id, camera_timestamp_ns, pixels) is supplied by the
    caller. It must accept the frame and metadata together or raise. Pixels
    are an independent 2-D uint8 copy, valid after releasing the SDK buffer.
    """

    def __init__(self, camera, submit, *, fps, exposure_us):
        self.camera, self.submit = camera, submit
        self.fps, self.exposure_us = fps, exposure_us  # actual camera readback
        self.index = 0
        self.previous = None

    def save_next(self):
        image = self.camera.GetNextImage(3000)
        try:
            if image.IsIncomplete():
                raise ValueError("Incomplete FLIR image")
            frame_id, tick = int(image.GetFrameID()), int(image.GetTimeStamp())
            if self.previous and (frame_id != self.previous[0] + 1 or tick <= self.previous[1]):
                raise ValueError("Nonconsecutive FLIR frame or timestamp")
            data = image.GetNDArray()
            if data.dtype != np.uint8 or data.shape != (2048, 2448):
                raise ValueError("Expected the 2448 by 2048 Mono8 profile")
            pixels = data.copy(order="C")
        finally:
            image.Release()
        self.submit(self.index, frame_id, tick, pixels)
        self.previous = (frame_id, tick)
        self.index += 1
        return self.previous


FORMAT = "bat-talk-soundcam-api-archive-v1"


def _digest(path):
    result = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


class _Packets:
    """Indexed read-only slices of uncompressed payloads, including across files."""

    def __init__(self, parts, dtype, shape):
        self.parts, self.dtype = parts, np.dtype(dtype)
        self.shape = (parts[-1][1], *shape)
        self.stride = int(np.prod(shape)) * self.dtype.itemsize

    def __getitem__(self, key):
        if not isinstance(key, slice) or key.step not in (None, 1):
            raise TypeError("Use a contiguous packet slice")
        first, stop, _ = key.indices(self.shape[0])
        out = np.empty((max(0, stop - first), *self.shape[1:]), dtype=self.dtype)
        for start, end, path in self.parts:
            a, b = max(first, start), min(stop, end)
            if b > a:
                with path.open("rb") as f:
                    f.seek((a - start) * self.stride)
                    view = memoryview(out[a-first:b-first]).cast("B")
                    if f.readinto(view) != len(view):
                        raise ValueError("Truncated SoundCam payload")
        return out


def _load(root, config, segments, kind, dtype, shape):
    ticks, parts = [], []
    stride = int(np.prod(shape)) * np.dtype(dtype).itemsize
    profile = None
    for segment in segments:
        if kind not in segment["streams"]:
            continue
        bucket = segment["bucket"]
        folder = root / f"segment-{bucket:020d}"
        binary, index = folder / (kind + ".bin"), folder / (kind + ".jsonl")
        if folder.is_symlink() or binary.is_symlink() or index.is_symlink():
            raise ValueError("Use an unmodified local archive without symlinks")
        expected = segment["streams"][kind]
        if _digest(binary) != expected["payload_sha256"] or _digest(index) != expected["index_sha256"]:
            raise ValueError(f"Checksum mismatch in {kind}")
        start = len(ticks)
        with index.open("rb") as lines:
            for i, line in enumerate(lines):
                row = json.loads(line)
                meta, tick = row["metadata"], row["ticks"]
                if (row["length"] != stride or row["offset"] != i * stride
                        or type(tick) is not int or not 0 <= tick < 2**63
                        or tick // config["split_ticks"] != bucket or (ticks and tick <= ticks[-1])):
                    raise ValueError(f"Invalid {kind} packet index or tick order")
                if kind == "audio":
                    if meta["samples"] != 2048 or meta["filtered"] or not np.isclose(
                            meta["dt"] * config["sample_rate"], 1, atol=0, rtol=1e-6):
                        raise ValueError("Expected unfiltered native 2048-sample audio blocks")
                else:
                    current = (meta["frequency_min_hz"], meta["frequency_max_hz"], meta["distance_mm"])
                    if (meta["height"], meta["width"]) != shape or profile not in (None, current):
                        raise ValueError("Unexpected map size or changing profile")
                    profile = current
                ticks.append(tick)
        size = len(ticks) - start
        if (not size or size != expected["count"] or size * stride != binary.stat().st_size
                or size * stride != expected["bytes"] or ticks[start] != expected["first_ticks"]
                or ticks[-1] != expected["last_ticks"]):
            raise ValueError(f"Wrong {kind} packet count or extent")
        parts.append((start, len(ticks), binary))
    if not parts:
        raise ValueError(f"Missing {kind} stream")
    return np.asarray(ticks, dtype=np.int64), _Packets(parts, dtype, shape)


class NativeSoundCam(dict):
    """Read only numerical streams of a completed Bat Talk v1 archive."""

    def __init__(self, folder):
        root = Path(folder)
        for name in ("archive.json", "complete.json"):
            if (root / name).is_symlink():
                raise ValueError("Archive manifests must be local regular files")
        raw = (root / "archive.json").read_bytes()
        config = json.loads(raw)
        complete = json.loads((root / "complete.json").read_bytes())
        if (config["format"] != FORMAT or complete["format"] != FORMAT
                or complete["complete"] is not True or (root / "incomplete.json").exists()
                or hashlib.sha256(raw).hexdigest() != complete["config_sha256"]
                or config["sample_rate"] != 195312.5 or config["split_ticks"] <= 0):
            raise ValueError("Expected a complete Bat Talk v1 ultrasonic recording")
        segments = complete["segments"]
        buckets = [part["bucket"] for part in segments]
        if buckets != sorted(set(buckets)) or any(type(b) is not int or b < 0 for b in buckets):
            raise ValueError("Invalid archive segment order")
        self.attrs = {"sample_rate_hz": config["sample_rate"]}
        self["audio/ticks"], self["audio/samples"] = _load(
            root, config, segments, "audio", "<i4", (2048,))
        self["maps/ticks"], self["maps/values"] = _load(
            root, config, segments, "map", "<u4", (50, 80))
