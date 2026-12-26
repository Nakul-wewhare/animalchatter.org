# SPDX-License-Identifier: AGPL-3.0-only
# Animal Chatter, Nakul Wewhare, 2026-12-26.
# YOLO26n by Ultralytics, AGPL-3.0. See LICENSE.txt and README.md.
"""Export a trusted, locally trained, single-class Ultralytics YOLO26n checkpoint."""
import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from ultralytics import YOLO
from ultralytics.nn.modules.head import Detect
from ultralytics.nn.tasks import DetectionModel


def load_state(archive):
    """Restore editable, unfused YOLO26n from numerical tensors, never pickle."""
    # This checkpoint retained the backbone and classification branch widths
    # of the original 80-class network, replacing only the final logits.
    model = DetectionModel("yolo26n.yaml", verbose=False)
    head = model.model[-1]
    for branches in (head.cv3, head.one2one_cv3):
        for branch in branches:
            branch[-1] = torch.nn.Conv2d(branch[-1].in_channels, 1, 1)
    model.yaml["nc"] = model.nc = head.nc = 1
    head.no = 1 + 4 * head.reg_max
    model.names = {0: "note"}
    model.end2end = False
    with np.load(archive, allow_pickle=False) as tensors:
        model.load_state_dict({k: torch.from_numpy(tensors[k]) for k in tensors.files})
    return model.eval()


def save_state(model, destination):
    """Serialize numeric network parameters and buffers, not run metadata."""
    arrays = {key: t.detach().cpu().numpy() for key, t in model.state_dict().items()}
    if any(value.dtype.kind not in "fiu" for value in arrays.values()):
        raise ValueError("Expected numeric tensors only.")
    with destination.open("xb") as f:
        np.savez_compressed(f, **arrays)


@torch.no_grad()
def export(checkpoint, target, state=None):
    if target.exists():
        raise FileExistsError(target)
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    # Select the one-to-many xywh head before fusing; we do NMS in detect.py.
    if checkpoint.suffix == ".npz":
        model = load_state(checkpoint)
    elif checkpoint.suffix == ".pt":
        model = YOLO(str(checkpoint)).model.cpu().float().eval()
    else:
        raise ValueError("Expected the provided .npz or a trusted .pt checkpoint.")
    if state is not None:
        save_state(model, state)
    model.end2end = False
    model.fuse()
    for head in model.modules():
        if isinstance(head, Detect):
            head.export = True
            head.format = "onnx"
            head.dynamic = False

    torch.manual_seed(0)
    example = torch.rand(1, 3, 256, 1024)
    torch.onnx.export(model, example, str(target), dynamo=False, opset_version=17,
                      input_names=["image"], output_names=["boxes"])
    graph = onnx.load(target)
    onnx.helper.strip_doc_string(graph)
    onnx.checker.check_model(graph)
    export_bytes = graph.SerializeToString()
    if str(Path.home()).encode() in export_bytes:
        raise ValueError("Unexpected path in export. Do not distribute this file.")
    onnx.save(graph, target)
    session = ort.InferenceSession(str(target), providers=["CPUExecutionProvider"])
    actual = session.run(None, {"image": example.numpy()})[0]
    if actual.ndim != 3 or actual.shape[:2] != (1, 5):
        raise ValueError(f"Expected raw single-class predictions, got {actual.shape}.")
    expected = model(example).numpy()
    np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=1e-3)
    print(target, actual.shape, "max absolute error:", np.max(np.abs(actual - expected)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Released NPZ or your trusted last.pt")
    parser.add_argument("target", type=Path, help="New .onnx file")
    parser.add_argument("--state", type=Path, help="Also write unfused numeric tensors to NPZ")
    args = parser.parse_args()
    torch.set_num_threads(3)
    export(args.checkpoint, args.target, args.state)
