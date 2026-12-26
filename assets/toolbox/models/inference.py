"""Animal Chatter: short, mono 250 kHz clips. No network or pickle loading.

Place the required .onnx file(s) next to this module. See README.md for
input conventions, model provenance and limitations.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path


import numpy as np
import pandas as pd
from scipy.ndimage import zoom
from scipy.signal import get_window

_RATE = 250_000
_WINDOW = get_window("hann", 256).astype(np.float32)
_BAND = np.fft.rfftfreq(256, d=1 / _RATE)


@lru_cache(maxsize=3)
def _session(name):
    import onnxruntime as ort

    path = Path(__file__).with_name(name + ".onnx")
    if not path.is_file():
        raise FileNotFoundError(f"Download {path.name} from the toolbox and place it in {path.parent}.")
    settings = ort.SessionOptions()
    settings.intra_op_num_threads = 2
    return ort.InferenceSession(str(path), settings, providers=["CPUExecutionProvider"])


def _check(audio, sample_rate):
    x = np.asarray(audio)
    if sample_rate != _RATE:
        raise ValueError("These examples require 250,000 Hz audio. Do not change the file's rate label.")
    if x.ndim != 1 or not len(x) or x.dtype.kind != "f":
        raise ValueError("Expected nonempty mono floating point audio in full-scale units.")
    if not np.isfinite(x).all() or np.abs(x).max() > 1:
        raise ValueError("Expected finite audio in [-1, 1]. Do not normalize each note.")
    return x.astype(np.float32, copy=False)


def _db(x, hop, floor):
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, 128), 256)[::hop]
    magnitude = np.abs(np.fft.rfft(frames * _WINDOW, axis=1)).T.astype(np.float32)
    return 20 * np.log10(np.maximum(magnitude / 64, floor))


def _note_image(note):
    # Centre a single note on the 50 ms training canvas, without neighbouring audio.
    extra = len(note) - 12_500
    if extra > 0:
        note = note[extra // 2:extra // 2 + 12_500]
    elif extra < 0:
        note = np.pad(note, (-extra // 2, -extra - (-extra // 2)))
    db = _db(note, 64, 1e-4)[(_BAND >= 2_000) & (_BAND <= 120_000)]
    scaled = (np.clip(db, -80, -40) + 80) / 40
    resized = zoom(scaled, (128 / db.shape[0], 128 / db.shape[1]),
                   order=1, mode="nearest", prefilter=False)
    return np.rint(resized * 255).astype(np.uint8)


def encode_notes(audio, sample_rate, events):
    """Return Chatter posterior means, shape (n, 32), in the supplied event order.

    Pass a table with start_sample (inclusive) and end_sample (exclusive).
    Select notes >=5 ms before calling to match the repertoire analysis.
    """
    x = _check(audio, sample_rate)
    bounds = pd.DataFrame(events)[["start_sample", "end_sample"]].to_numpy(dtype=float)
    if not len(bounds):
        return np.empty((0, 32), np.float32)
    starts, ends = bounds.T
    if (not np.isfinite(bounds).all() or (bounds != np.floor(bounds)).any()
            or (starts < 0).any() or (ends > len(x)).any() or (ends <= starts).any()):
        raise ValueError("Expected integer sample boundaries: 0 <= start < end <= len(audio).")
    session = _session("chatter-encoder")
    batches = []
    for first in range(0, len(bounds), 32):
        images = [_note_image(x[int(a):int(b)]) for a, b in bounds[first:first + 32]]
        inputs = np.stack(images)[:, None].astype(np.float32) / 255
        batches.append(session.run(None, {"images": inputs})[0])
    return np.concatenate(batches)


def decode_latents(latents):
    """Return reconstructed images, shape (n, 128, 128), low frequency first; not audio."""
    z = np.asarray(latents, dtype=np.float32)
    if z.ndim != 2 or z.shape[1] != 32 or not np.isfinite(z).all():
        raise ValueError("Expected a finite n by 32 matrix of Chatter latents.")
    if not len(z):
        return np.empty((0, 128, 128), np.float32)
    session = _session("chatter-decoder")
    parts = [session.run(None, {"latents": z[i:i + 32]})[0] for i in range(0, len(z), 32)]
    return np.concatenate(parts)[:, 0]
