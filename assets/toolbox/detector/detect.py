# SPDX-License-Identifier: AGPL-3.0-only
# Animal Chatter, Nakul Wewhare, 2026-12-26.
# YOLO26n by Ultralytics, AGPL-3.0. See LICENSE.txt and README.md.
"""CPU inference on mono 250 kHz clips. No network or training package required."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import get_window

_RATE = 250_000
_WINDOW = get_window("hann", 256).astype(np.float32)


@lru_cache(maxsize=1)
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


def _clip_floor(x):
    # Long recordings: 80 evenly spaced quarter-second blocks.
    if len(x) <= 20 * _RATE:
        db = _db(x, 32, 1e-12)
    else:
        size = _RATE // 4
        offsets = np.linspace(0, len(x) - size, 80).astype(int)
        db = np.concatenate([_db(x[a:a + size], 32, 1e-12) for a in offsets], axis=1)
    return np.percentile(db, 20, axis=1, keepdims=True).astype(float)


def _tile_image(x, floor):
    from PIL import Image

    above = (_db(x, 32, 1e-12) - floor).astype(np.float32)
    grey = np.rint(np.clip(above[::-1] / 40, 0, 1) * 255).astype(np.uint8)
    return np.asarray(Image.fromarray(grey).resize((1024, 256), Image.Resampling.BILINEAR))


def _boxes(raw):
    # The single-class head uses xywh, not end-to-end xyxy.
    if raw.ndim != 2 or raw.shape[0] != 5:
        raise ValueError("Expected one class and a raw xywh + confidence detection head.")
    proposals = raw.T[raw[4] > 0.05]
    centre, size = proposals[:, :2], proposals[:, 2:4]
    boxes = np.column_stack((centre - size / 2, centre + size / 2))
    area = size.prod(axis=1)
    order = np.argsort(-proposals[:, 4], kind="stable")
    for _ in range(300):
        if not len(order):
            break
        i, rest = order[0], order[1:]
        yield boxes[i].astype(float), float(proposals[i, 4])
        overlap = np.minimum(boxes[i, 2:], boxes[rest, 2:]) - np.maximum(boxes[i, :2], boxes[rest, :2])
        common = np.maximum(overlap, 0).prod(axis=1)
        order = rest[common <= 0.7 * (area[i] + area[rest] - common)]


def detect_notes(audio, sample_rate):
    """Return candidate note intervals, not calls or identities. End samples are exclusive."""
    x = _check(audio, sample_rate)
    session = _session("yolo26n")
    floor = _clip_floor(x)
    width, hop = 31_250, 15_625
    last = max(0, len(x) - width)
    starts = list(range(0, last, hop)) + [last]
    tiles = [(a, min(a + width, len(x))) for a in starts]
    cores = [0] + [(a + b) // 2 for (_, b), (a, _) in zip(tiles, tiles[1:])] + [len(x)]
    rows = []
    for i, (a, b) in enumerate(tiles):
        grey = _tile_image(x[a:b], floor)
        rgb = np.repeat(grey[None, None], 3, axis=1).astype(np.float32) / 255
        raw = session.run(None, {"image": rgb})[0][0]
        for box, score in _boxes(raw):
            s, e = a + np.clip(np.rint(box[[0, 2]] / 1024 * (b - a)).astype(int), 0, b - a)
            if e <= s or not cores[i] <= (s + e) / 2 < cores[i + 1]:
                continue
            low, high = np.clip(125_000 - box[[3, 1]] / 256 * 125_000, 0, 125_000)
            rows.append((s, e, low, high, score, a))
    columns = ["start_sample", "end_sample", "low_hz", "high_hz", "score", "diag_tile_start_sample"]
    raw = pd.DataFrame(rows, columns=columns).astype(dict(zip(columns, [int, int, float, float, float, int])))

    def merge(cutoff):
        return unite_cut_boxes(raw[raw.score >= cutoff], tiles, edge_samples=250,
                               max_freq_gap_hz=5_000, duplicate_iou=0.6)

    strong, weak = merge(0.25), merge(0.05)
    weak = weak[(weak.end_sample - weak.start_sample) < 1_250]
    for row in strong.itertuples():
        covered = ((weak.start_sample < row.end_sample) & (weak.end_sample > row.start_sample)
                   & (weak.low_hz < row.high_hz) & (weak.high_hz > row.low_hz))
        weak = weak[~covered]
    all_notes = pd.concat([strong.assign(origin="high"), weak.assign(origin="short_low")])
    notes = all_notes[all_notes.end_sample - all_notes.start_sample >= 250]
    return notes.sort_values(["start_sample", "end_sample"], kind="stable").reset_index(drop=True)


def _pairs_in_reach(starts: np.ndarray, ends: np.ndarray, reach: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Index pairs ``(i, j)``, ``i < j`` in start order, where box ``j`` starts less than ``reach`` samples after box ``i`` ends (0: they overlap)."""

    n = len(starts)
    upto = np.searchsorted(starts, ends + int(reach), side="left")
    counts = np.maximum(upto - np.arange(n) - 1, 0)
    first = np.repeat(np.arange(n), counts)
    second = first + 1 + np.arange(int(counts.sum())) - np.repeat(np.cumsum(counts) - counts, counts)
    return first.astype(np.int64), second.astype(np.int64)


def _unite_groups(ordered: pd.DataFrame, groups: np.ndarray, members: np.ndarray, count_column: str) -> pd.DataFrame:
    """One row per group: earliest start, latest end, ``score`` maximum, ``low_hz`` minimum, ``high_hz`` maximum, ``members`` summed, other columns from the earliest member."""

    work = ordered.copy()
    work["_group"], work[count_column] = groups, members
    rule = {"start_sample": "min", "end_sample": "max", "score": "max", "low_hz": "min", "high_hz": "max", count_column: "sum", "diag_open_cut": "max"}
    out = work.groupby("_group", sort=False).agg({c: rule.get(c, "first") for c in work.columns if c != "_group"})
    out = out.sort_values(["start_sample", "end_sample"], kind="stable").reset_index(drop=True)
    for column in ("start_sample", "end_sample", count_column):
        out[column] = out[column].astype("int64")
    return out


def unite_cut_boxes(intervals: pd.DataFrame, tiles: Any, *, edge_samples: int, max_freq_gap_hz: float = 0.0, duplicate_iou: float | None = None,
                    tile_column: str = "diag_tile_start_sample", count_column: str = "diag_n_united") -> pd.DataFrame:
    """Unite only the pieces of a note that a tile edge cut; two boxes of the same tile stay two notes.

    Status: experimental
    Adapted from the Bioacoustics Toolbox, December 2026.

    For detectors that can report overlapping notes (two bats calling over each
    other). A simple overlap rule joins every pair of boxes that share time
    and frequency, which also joins two real notes that overlap. Here:

    1. Two boxes found in the same tile are never united. The one exception is
       ``duplicate_iou``: same-tile boxes whose overlap in area (time x
       frequency, intersection over union) is at least this value are taken as
       one note reported twice. ``None`` switches that off.
    2. Boxes of different tiles are united only across a cut. A box is *cut at
       its end* when it ends within ``edge_samples`` of its tile's end, and
       *cut at its start* when it starts within ``edge_samples`` of its tile's
       start. A box of an earlier tile and a box of a later tile are linked
       when the earlier one is cut at its end and the later one spans that
       tile end (within ``edge_samples``), or the later one is cut at its
       start and the earlier one spans that tile start; and their frequency
       ranges overlap or lie less than ``max_freq_gap_hz`` apart (a steep sweep
       cut in two has two ranges that only touch).
    3. Links are taken best first (largest overlap of the two frequency ranges
       relative to their joint range). A box takes at most one partner from
       each other tile, and a link is refused when it would put two boxes of
       one tile into the same note. So of two overlapping notes that both
       cross a tile edge, each is joined to its own continuation.

    The united box runs from the earliest start to the latest end; ``score`` is
    the maximum, ``low_hz`` the minimum, ``high_hz`` the maximum, other columns
    come from the earliest member; ``count_column`` is the number of boxes.
    ``diag_open_cut`` is True when a member was cut by a tile edge and nothing
    was joined on that side: a note cut by the edge of the analysed stretch,
    by a tile that was not run, or a piece the rule left alone (count these
    after a run; many of them inside a stretch means notes are left in pieces).

    Parameters
    ----------
    intervals
        Boxes with ``start_sample``, ``end_sample``, ``low_hz``, ``high_hz``
        and ``tile_column`` (the start sample of the tile each came from).
    tiles
        ``[(start, end), ...]`` of the tiles, in the same samples.
    edge_samples
        How close to a tile edge a box must end or start to count as cut.
        Larger: more boxes count as cut and more are joined.
    max_freq_gap_hz
        Largest gap between two frequency ranges that may still be joined.
    duplicate_iou
        See 1. Lower values unite more same-tile boxes.
    """

    need = {"start_sample", "end_sample", "low_hz", "high_hz", tile_column}
    if not need <= set(intervals.columns):
        raise KeyError(f"unite_cut_boxes needs the columns {sorted(need)}")
    ordered = intervals.drop(columns=[count_column, "diag_open_cut"], errors="ignore").sort_values(["start_sample", "end_sample"], kind="stable").reset_index(drop=True)
    if ordered.empty:
        ordered[count_column], ordered["diag_open_cut"] = pd.Series(dtype="int64"), pd.Series(dtype="bool")
        return ordered
    tile_end_of = {int(a): int(b) for a, b in tiles}
    if not set(ordered[tile_column].astype(np.int64)) <= set(tile_end_of):
        raise ValueError("Some boxes name a tile start that is not in tiles.")

    def parts(table: pd.DataFrame):
        tile_start = table[tile_column].to_numpy(np.int64)
        return (table["start_sample"].to_numpy(np.int64), table["end_sample"].to_numpy(np.int64), table["low_hz"].to_numpy(np.float64),
                table["high_hz"].to_numpy(np.float64), tile_start, np.array([tile_end_of[int(a)] for a in tile_start], dtype=np.int64))

    def root(parent: np.ndarray, i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return int(i)

    def roots(parent: np.ndarray) -> np.ndarray:
        return np.array([root(parent, i) for i in range(len(parent))], dtype=np.int64)

    members = np.ones(len(ordered), dtype=np.int64)
    if duplicate_iou is not None:                                    # 1. one note reported twice by the same tile
        s, e, lo, hi, ts, _ = parts(ordered)
        i, j = _pairs_in_reach(s, e)
        inter = np.clip(np.minimum(e[i], e[j]) - np.maximum(s[i], s[j]), 0, None) * np.clip(np.minimum(hi[i], hi[j]) - np.maximum(lo[i], lo[j]), 0.0, None)
        area = (e - s) * (hi - lo)
        union = area[i] + area[j] - inter
        same = (ts[i] == ts[j]) & (union > 0) & (inter >= float(duplicate_iou) * np.where(union > 0, union, 1.0))
        parent = np.arange(len(ordered))
        for a, b in zip(i[same], j[same]):
            ra, rb = root(parent, int(a)), root(parent, int(b))
            parent[max(ra, rb)] = min(ra, rb)
        ordered = _unite_groups(ordered, roots(parent), members, count_column)
        members = ordered[count_column].to_numpy(np.int64)
        ordered = ordered.drop(columns=[count_column])

    s, e, lo, hi, ts, te = parts(ordered)                            # 2. and 3. pieces cut by a tile edge
    edge = int(edge_samples)
    cut_start, cut_end = np.abs(s - ts) <= edge, np.abs(e - te) <= edge
    i, j = _pairs_in_reach(s, e, 2 * edge + 1)

    def linked(x: np.ndarray, y: np.ndarray) -> np.ndarray:           # x from the earlier tile, y from the later one
        at_end = cut_end[x] & (s[y] <= te[x] + edge) & (e[y] >= te[x] - edge)
        at_start = cut_start[y] & (s[x] <= ts[y] + edge) & (e[x] >= ts[y] - edge)
        return (ts[x] < ts[y]) & (at_end | at_start)

    shared = np.minimum(hi[i], hi[j]) - np.maximum(lo[i], lo[j])
    joint = np.maximum(hi[i], hi[j]) - np.minimum(lo[i], lo[j])
    ok = (linked(i, j) | linked(j, i)) & (shared > -float(max_freq_gap_hz) if max_freq_gap_hz > 0 else shared > 0)
    i, j, quality = i[ok], j[ok], (shared[ok] / np.where(joint[ok] > 0, joint[ok], 1.0))
    parent = np.arange(len(ordered))
    tiles_of = {k: {int(ts[k])} for k in range(len(ordered))}
    taken: set[tuple[int, int]] = set()
    joined_before, joined_after = np.zeros(len(ordered), dtype=bool), np.zeros(len(ordered), dtype=bool)
    for k in np.argsort(-quality, kind="stable"):
        a, b = int(i[k]), int(j[k])
        if (a, int(ts[b])) in taken or (b, int(ts[a])) in taken:
            continue
        ra, rb = root(parent, a), root(parent, b)
        if ra != rb:
            if tiles_of[ra] & tiles_of[rb]:
                continue
            keep, gone = min(ra, rb), max(ra, rb)
            parent[gone] = keep
            tiles_of[keep] |= tiles_of.pop(gone)
        taken.add((a, int(ts[b])))
        taken.add((b, int(ts[a])))
        early, late = (a, b) if ts[a] < ts[b] else (b, a)
        joined_after[early], joined_before[late] = True, True
    ordered["diag_open_cut"] = (cut_start & ~joined_before) | (cut_end & ~joined_after)
    out = _unite_groups(ordered, roots(parent), members, count_column)
    out["diag_open_cut"] = out["diag_open_cut"].astype(bool)
    return out




if __name__ == "__main__":
    import argparse
    import soundfile as sf

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav")
    parser.add_argument("out", help="New CSV file")
    args = parser.parse_args()
    samples, rate = sf.read(args.wav, dtype="float32")
    predictions = detect_notes(samples, rate)
    predictions.to_csv(args.out, index=False, mode="x")
    print(f"{len(predictions)} candidate notes written to {args.out}")
