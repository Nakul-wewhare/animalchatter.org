# SPDX-License-Identifier: AGPL-3.0-only
# Animal Chatter, Nakul Wewhare, 2026-12-26.
# YOLO26n by Ultralytics, AGPL-3.0. See LICENSE.txt and README.md.
"""Build note tiles from annotated mono 250 kHz WAV files; training is opt-in."""
from pathlib import Path
import argparse
import shutil

import numpy as np
import pandas as pd
import soundfile as sf
import yaml
from PIL import Image

if __package__:
    from .detect import _check, _clip_floor, _db, _tile_image
else:
    from detect import _check, _clip_floor, _db, _tile_image


def read_audio(path):
    audio, rate = sf.read(path, dtype="float32")
    return _check(audio, rate)


def annotations(path, length):
    notes = pd.read_csv(path, keep_default_na=False)
    if "type" not in notes:
        notes["type"] = "u"
    notes["type"] = notes["type"].str.strip().str.lower().replace("", "u")
    if not notes["type"].isin(["e", "f", "l", "u", "x", "o"]).all():
        raise ValueError(f"{path}: expected type e, f, l, u, x, o or blank.")
    bounds = notes[["start_sample", "end_sample", "low_hz", "high_hz"]].to_numpy(dtype=float)
    s, e, lo, hi = bounds.T
    if not (np.isfinite(bounds).all() and np.all((s >= 0) & (s < e) & (e <= length))
            and np.all((s == np.floor(s)) & (e == np.floor(e)))
            and np.all((lo >= 0) & (lo < hi) & (hi <= 125000))):
        raise ValueError(f"{path}: check sample bounds and frequencies.")
    notes[["start_sample", "end_sample", "low_hz", "high_hz"]] = bounds
    return notes


def tiles(audio, notes, floor):
    """Non-overlapping 125 ms tiles, with a final right-aligned tile if needed."""
    size = 31250
    last = max(0, len(audio) - size)
    for start in list(range(0, last, size)) + [last]:
        end = min(start + size, len(audio))
        width = end - start
        centres = start + (np.arange(1024) + 0.5) / 1024 * width
        keep = np.ones(1024, dtype=bool)
        overlap = notes[(notes.start_sample < end) & (notes.end_sample > start)]
        for row in overlap[overlap.type == "x"].itertuples():
            keep &= ~((centres >= row.start_sample) & (centres < row.end_sample))
        if keep.mean() < 0.5:
            continue
        labels = []
        for row in overlap[~overlap.type.isin(["o", "x"])].itertuples():
            left, right = max(start, row.start_sample), min(end, row.end_sample)
            visible = keep & (centres >= left) & (centres < right)
            if right - left < 250 or not visible.any():
                keep &= ~((centres >= left) & (centres < right))
                continue
            cx = ((left + right) / 2 - start) / width
            cy = 1 - (row.low_hz + row.high_hz) / 250000
            w = max((right - left) / width, 0.006)
            h = max((row.high_hz - row.low_hz) / 125000, 0.03)
            labels.append(f"0 {cx:.8f} {cy:.8f} {w:.8f} {h:.8f}")
        image = _tile_image(audio[start:end], floor).copy()
        image[:, ~keep] = 0
        yield Image.fromarray(image), labels, overlap.type.isin(["f", "l"]).any()


def prepare(manifest, output):
    table = pd.read_csv(manifest, keep_default_na=False)
    if not table.split.isin(["train", "val"]).all() or "train" not in set(table.split):
        raise ValueError("Mark each file train or val. At least one must be train.")
    parent = manifest.resolve().parent
    paths = [(parent / path).resolve() for path in table.wav]
    if len(set(paths)) != len(paths):
        raise ValueError("Each WAV should be listed only once.")
    root = output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    for kind in ("labels", "images"):
        for split in ("train", "val"):
            (root / kind / split).mkdir(parents=True)

    # If a separate validation set is not supplied, monitor up to six training
    # excerpts. Those metrics are not an estimate of generalization.
    use_monitor = "val" not in set(table.split)
    monitor = []
    rng = np.random.default_rng(13)
    label_counts = {"train": 0, "val": 0}
    for i, row in enumerate(table.itertuples()):
        audio = read_audio(paths[i])
        notes = annotations(parent / row.labels, len(audio))
        quiet = getattr(row, "quiet", "")
        floor = (np.median(_db(read_audio(parent / quiet), 32, 1e-12), axis=1, keepdims=True)
                 if quiet else _clip_floor(audio))
        original_files = []
        positive = False
        for j, (image, labels, social) in enumerate(tiles(audio, notes, floor)):
            positive |= bool(labels)
            for k in range(5 if social and row.split == "train" else 1):
                prefix = rng.integers(0, 2 ** 32)
                stem = f"{prefix:08x}_{i}_{j}_{k}"
                png = root / "images" / row.split / (stem + ".png")
                txt = root / "labels" / row.split / (stem + ".txt")
                image.save(png)
                txt.write_text("".join(line + "\n" for line in labels), encoding="utf-8")
                label_counts[row.split] += len(labels)
                if not k:
                    original_files.append((png, txt))
        if use_monitor and positive:
            monitor.append(original_files)
    if not label_counts["train"] or (not use_monitor and not label_counts["val"]):
        raise ValueError("Check that training and validation each contain eligible labels.")
    if use_monitor:
        print("Monitoring on training copies. These are not held-out scores.")
        for i in np.random.default_rng(0).choice(len(monitor), min(6, len(monitor)), replace=False):
            for png, txt in monitor[i]:
                shutil.copyfile(png, root / "images" / "val" / png.name)
                shutil.copyfile(txt, root / "labels" / "val" / txt.name)
    config = {"path": str(root), "train": "images/train", "val": "images/val", "names": {0: "note"}}
    target = root / "data.yaml"
    target.write_text(yaml.safe_dump(config), encoding="utf-8")
    return target


def train(dataset, base, device, workers):
    from ultralytics import YOLO

    if not base.is_file():
        raise FileNotFoundError("Supply a trusted local yolo26n.pt initialization file.")
    model = YOLO(str(base.resolve()))
    model.train(data=str(dataset), project=str(dataset.parent / "runs"), name="train",
                device=device, workers=workers, epochs=40, patience=40, batch=16,
                imgsz=1024, seed=0, deterministic=True, rect=True, optimizer="auto",
                mosaic=0.0, flipud=0.0, fliplr=0.0, scale=0.0, translate=0.1,
                hsv_v=0.4, plots=False, verbose=False)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest", type=Path)
    cli.add_argument("output", type=Path, help="New dataset directory")
    cli.add_argument("--train", action="store_true", help="Start training after preparing tiles")
    cli.add_argument("--base", type=Path, default=Path("yolo26n.pt"))
    cli.add_argument("--device", default="cpu")
    cli.add_argument("--workers", type=int, default=0)
    args = cli.parse_args()
    dataset = prepare(args.manifest, args.output)
    print("Prepared:", dataset)
    if args.train:
        train(dataset, args.base, args.device, args.workers)
