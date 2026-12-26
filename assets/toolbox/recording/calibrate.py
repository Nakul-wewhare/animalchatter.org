"""Fit the SoundCam optical-to-FLIR homography from manually paired landmarks."""

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np


FLIR_SIZE = [2448, 2048]
SOUNDCAM_SIZE = [1280, 800]
MAP_WIDTH, MAP_HEIGHT = 80, 50


def read_points(points_path, frame_manifest):
    raw = points_path.read_bytes()
    document = json.loads(raw)
    if frame_manifest is not None:
        bundle = json.loads(frame_manifest.read_text(encoding="utf-8-sig"))
        checked = bundle["manifest"]
        bindings = [frame["binding"] for frame in checked["frames"]]
        if (document["bundle_id"] != bundle["bundle_id"]
                or document["dimensions"] != checked["dimensions"]
                or document["frame_bindings"] != bindings):
            raise ValueError("Point export and source-frame manifest describe different image bundles")
    dimensions = document.get("dimensions", {})
    size = {}
    for camera, default in (("flir", FLIR_SIZE), ("soundcam", SOUNDCAM_SIZE)):
        declared = np.asarray(dimensions.get(camera, default), dtype=float)
        if declared.shape != (2,) or not np.all(np.isfinite(declared) & (declared > 0)):
            raise ValueError(f"Invalid native {camera} image dimensions")
        size[camera] = declared
    groups = document["points"]
    if not groups:
        raise ValueError("At least one pair of images with matching landmarks is required")
    source, target, group_index = [], [], []
    for index, landmarks in enumerate(groups):
        marked = [pair for pair in landmarks if pair.get("flir") is not None or pair.get("soundcam") is not None]
        if not marked:
            continue
        for pair in marked:
            values = {}
            for camera in size:
                values[camera] = np.asarray(pair.get(camera), dtype=float)
                point = values[camera]
                if (point.shape != (2,) or not np.all(np.isfinite(point)
                                                     & (point >= 0)
                                                     & (point <= size[camera] - 1))):
                    raise ValueError(f"Pair {index + 1} contains an incomplete or out-of-bounds {camera} mark")
            source.append(values["soundcam"])
            target.append(values["flir"])
            group_index.append(index)
    if len(source) < 4:
        raise ValueError("Mark at least four corresponding points spread across the cage plane")
    return document, size, np.asarray(source), np.asarray(target), np.asarray(group_index), hashlib.sha256(raw).hexdigest()


def fit_homography(source, target):
    # Keep every marked correspondence, matching the published demonstration.
    matrix, _ = cv2.findHomography(source, target, method=0)
    if matrix is None or not np.isfinite(matrix).all() or abs(matrix[2, 2]) < 1e-12:
        raise ValueError("These landmarks do not determine a homography. Check their placement and spread")
    return matrix / matrix[2, 2]


def residuals(matrix, source, target):
    projected = cv2.perspectiveTransform(source[:, None, :], matrix)[:, 0, :]
    return np.linalg.norm(projected - target, axis=1)


def stats(errors):
    return {
        "n": len(errors), "median_px": float(np.median(errors)),
        "p95_px": float(np.percentile(errors, 95)), "max_px": float(np.max(errors)),
        "rms_px": float(np.sqrt(np.mean(np.square(errors)))),
    }


def calibrate(points, crop, frame_manifest):
    document, size, source, target, group, digest = read_points(points, frame_manifest)
    x, y, width, height = crop
    if min(x, y) < 0 or min(width, height) <= 0 or np.any(
            np.array([x + width, y + height]) > size["flir"]):
        raise ValueError("Crop must lie within the original native FLIR image")
    matrix = fit_homography(source, target)
    sw, sh = size["soundcam"]
    # A vanishing line inside the calibrated optical image makes the mapping unusable.
    corners = np.array([[0, 0, 1], [sw - 1, 0, 1], [0, sh - 1, 1], [sw - 1, sh - 1, 1]])
    denominators = corners @ matrix[2]
    if not (np.all(denominators > 0) or np.all(denominators < 0)):
        raise ValueError("The fitted perspective folds across the optical image. Review the common-plane points")
    sx, sy = sw / MAP_WIDTH, sh / MAP_HEIGHT
    grid = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1]])
    translate = np.array([[1, 0, -x], [0, 1, -y], [0, 0, 1]])
    heldout, all_errors = [], []
    for index in np.unique(group):
        test = group == index
        if np.count_nonzero(~test) < 4:
            heldout.append({"pair": int(index + 1), "error": "fewer than four training marks"})
            continue
        try:
            held_matrix = fit_homography(source[~test], target[~test])
        except ValueError as exc:
            heldout.append({"pair": int(index + 1), "error": str(exc)})
            continue
        error = residuals(held_matrix, source[test], target[test])
        all_errors.extend(error)
        heldout.append({"pair": int(index + 1), **stats(error), "residuals_px": error.tolist()})
    pooled = stats(np.array(all_errors)) if all_errors else None
    training = residuals(matrix, source, target)
    return {
        "format": "ohio-clip-kit-calibration-v1",
        "selected_model": "all-points homography",
        "points_sha256": digest,
        "frame_manifest_sha256": None if frame_manifest is None else hashlib.sha256(
            frame_manifest.read_bytes()).hexdigest(),
        "plane": document.get("plane") or None,
        "dimensions": {key: value.astype(int).tolist() for key, value in size.items()},
        "analysis_crop_native_xywh": list(crop),
        "H_soundcam_optical_to_flir_native": matrix.tolist(),
        "map_grid_to_soundcam_optical": grid.tolist(),
        "H_soundcam_map_to_flir_native": (matrix @ grid).tolist(),
        "crop_translation_native_to_cropped": translate.tolist(),
        "H_soundcam_map_to_flir_cropped": (translate @ matrix @ grid).tolist(),
        "training": stats(training), "training_residuals_px": training.tolist(),
        "leave_one_pair_out": heldout, "pooled_leave_one_pair_out": pooled,
        "spatial_review_radius_px_heldout_p95": None if pooled is None else pooled["p95_px"],
        "spatial_conservative_radius_px_heldout_max": None if pooled is None else pooled["max_px"],
        "geometry_limit": "Image registration on a chosen plane. Holds across depth or cage changes require review.",
        "acoustic_limit": "Pixel residuals do not measure acoustic localization error or establish caller identity.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("points", type=Path)
    parser.add_argument("--crop", type=int, nargs=4, metavar=("X", "Y", "WIDTH", "HEIGHT"), required=True)
    parser.add_argument("--frame-manifest", type=Path, help="Verify a Bat Talk point bundle's recorded bindings")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = calibrate(args.points, args.crop, args.frame_manifest)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=args.out.parent, delete=False) as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
        name = stream.name
    Path(name).replace(args.out)
    print(f"Wrote {args.out}")
    print(json.dumps({"training": result["training"], "held_out": result["pooled_leave_one_pair_out"]}, indent=2))


if __name__ == "__main__":
    main()
