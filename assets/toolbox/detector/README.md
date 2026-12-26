# Animal Chatter · YOLO26n vampire bat note detector

Experimental, single-class **note** detection. This does not identify callers,
infer call types or recover the function of a sequence. Check boxes against
spectrograms and independent labels from your own recording conditions.

**GNU Affero General Public License v3.0** ([LICENSE.txt](LICENSE.txt)).
[Download the ONNX graph and parameters](https://animalchatter.org/assets/toolbox/detector/yolo26n.onnx) ·
[Download the corresponding source and editable tensors](https://animalchatter.org/assets/toolbox/detector/yolo-source.zip).

## Run locally

Extract the source ZIP into the notebook folder. Put the separate ONNX file
beside `detector/detect.py`. Run from the folder containing `detector/`, using
Python 3.11–3.13 in a fresh environment. Use your own mono WAV or the
[Panama excerpt](https://animalchatter.org/assets/toolbox/data/panama.wav).
The source ZIP contains no field recordings or training labels.

```sh
python -m pip install -r detector/requirements.txt
python detector/detect.py data/panama.wav predictions.csv
```

The output must be a new file. Alternatively:

```python
import soundfile as sf
from detector.detect import detect_notes

audio, rate = sf.read("data/panama.wav", dtype="float32")
notes = detect_notes(audio, rate)
print(notes[["start_sample", "end_sample", "low_hz", "high_hz", "score"]])
```

This implementation uses **mono 250,000 Hz** audio at the original level and
zero-based sample intervals, end excluded. Do not change a file's sample-rate
label. The ONNX session runs locally on CPU. No weights are downloaded by the
script. The sample clip produced 56 candidate notes; its 74 human annotations
are a separate reference, not a count the model is expected to match exactly.
The 56 candidate boundaries matched the original software on this excerpt.
That checks the port, not accuracy on new recordings.

## Rebuild or modify the model

The source ZIP includes `detector/yolo26n.npz`, the 708 numeric tensors of
the unfused trained network, and the unmodified [Ultralytics 8.4.175 source
distribution](https://pypi.org/project/ultralytics/8.4.175/#files) in
`detector/upstream/`. The archive includes the network definition and training
library. The editable model does not require the original research recordings,
a private checkpoint, a pickled Python object or the original training machine.
Use `training.txt` to install dependencies including the matching Ultralytics
release, then:

```sh
python -m pip install -r detector/training.txt
python detector/export.py detector/yolo26n.npz rebuilt.onnx
```

To modify the weights or architecture in Python:

```python
from pathlib import Path
from detector.export import load_state, save_state

model = load_state(Path("detector/yolo26n.npz"))
print(model.names)
# Modify the unfused torch model here. Keep the head compatible with detect.py.
save_state(model, Path("edited.npz"))
```

The loader builds YOLO26n with the original classification branch widths,
then replaces the final class logits with a single output and strictly loads
the arrays. Export fuses the network, selects the raw one-to-many head and
writes an opset-17 graph, input `image` (1 × 3 × 256 × 1024), output `boxes`
(1 × 5 × 5376, centre x/y, width, height, confidence). The export script checks
ONNX predictions against PyTorch. The supplied NPZ regenerated the released
ONNX byte-for-byte here (Python 3.13, torch 2.14.1, Ultralytics 8.4.175,
ONNX 1.24.0, ONNX Runtime 1.32.0). Other tool versions can serialize differently.

## Training on your own labelled clips

`train.py` is a portable implementation of the December pooled detector recipe
for new 250 kHz excerpts. Each WAV must be annotated throughout. Put one row
per file in a UTF-8 manifest, paths relative to the manifest:

```csv
wav,labels,split,quiet
day1.wav,day1.csv,train,day1_quiet.wav
day2.wav,day2.csv,val,day2_quiet.wav
```

Use independent recording sessions or individuals for validation and keep a
separate test set outside this manifest. If you supply training files only,
copies of up to six positive training excerpts are monitored as in the original
run. Those numbers show training progress only, **not held-out performance**.

Each labels CSV has `start_sample,end_sample,low_hz,high_hz` and optional
`type`. See the [Panama table](https://animalchatter.org/assets/toolbox/data/notes.csv)
for the format. Blank, u, e, f and l are all class 0. The codes f and l mark
social notes: a training tile containing either appears five times in total,
including other notes on that tile. Code o is another species (unlabelled
background); x masks uncertain time. Avoid overlapping x and positive labels.
Keep completely labelled negative examples; give empty tables the same headers.

The optional quiet WAV supplies a median spectrum from quiet audio recorded
with the same microphone, gain and session. Without it the script uses the
clip's per-frequency 20th percentile, as in the portable detector. The original
project used calibrated noise floors by microphone/session or triggered-clip
group, and could first screen continuous recordings for active regions. This
version scans every tile of short clips. It does not attempt to regenerate the
original private training collection or reproduce its scores.

```sh
# Inspect images and labels before training. Output directories must be new.
python detector/train.py manifest.csv preview
# Provide a trusted local Ultralytics YOLO26n initialization checkpoint.
python detector/train.py manifest.csv experiment --train --base yolo26n.pt --device cpu
python detector/export.py experiment/runs/train/weights/last.pt my_detector.onnx
```

Use only trusted local .pt files for training/export. To use your own ONNX,
place it under the name `yolo26n.onnx` in a separate copy of the detector
folder and restart Python. The released detector uses the **last** epoch,
not the best validation epoch. The original training run used pretrained
Ultralytics YOLO26n, 40 epochs, batch 16, patience 40, image size 1024,
rectangular batches, seed 0, automatic optimizer, MPS and 14 workers. The
script defaults to CPU and zero workers. Use `--device mps --workers 14`
to select the original hardware settings where supported. Mosaic, flips and
scaling are off; translation 0.1, HSV value jitter 0.4. Check the actual
training device and dependency versions before comparing runs.

## From samples to boxes

- Centred Hann window, 256 samples; hop 32. Render 0–125 kHz, high frequencies
  first, 0–40 dB above the noise floor in a 256 × 1024 greyscale image.
- Training uses 125 ms tiles with a right-aligned final window. Use annotated
  frequency edges, mask fragments shorter than 1 ms, skip tiles less than half
  usable, and retain negative tiles. Width and height floors are 0.006 and 0.03
  of the tile. Detection overlaps windows by half and retains centres in their
  owning core. These operations are in `train.py` and `detect.py`.
- Suppress within-tile boxes at IoU >0.7, merge near-duplicate boxes at area
  IoU ≥0.6, and link cut fragments across tiles (1 ms edge tolerance, frequency
  gap <5 kHz). Keep scores ≥0.25 plus uncovered candidates shorter than 5 ms
  above 0.05. Reject durations shorter than 1 ms. Check `diag_open_cut` for
  truncated notes. Overlapping notes can be genuine.

## Credits, notices and checksums

YOLO26n architecture and pretrained initialization: Ultralytics, including
Glenn Jocher and Jing Qiu, [upstream release](https://github.com/ultralytics/ultralytics/tree/v8.4.175).
Original vampire bat analysis, annotations workflow and Bioacoustics Toolbox:
Nakul Wewhare. Changes for this release, 26 December 2026: single-class
spectrogram detector fine-tuned on vampire bat notes, portable preparation,
tile-edge postprocessing, CPU inference, editable parameter export and reload.
The original upstream source is included unchanged with its notices.

This detector project, including the distributed model, is released under
GNU AGPL version 3 without warranty. Retain the notices and licence. If you
modify and serve this software over a network, provide users access to the
corresponding source as described in section 13. See the included licence
and [Ultralytics licensing information](https://www.ultralytics.com/license).

SHA-256:

```text
aa40a373d02ec3e9000fb072964871d7d527b26484a2d32552470b980ba14cbd  yolo26n.onnx
6a197d999158c231330537fffb2419df52b88d3af2e3d7160c560b54c71ce4fe  yolo26n.npz
3af729abd18170778ca4cef7c9bff96874fca8e1220995d9512d81ed010bbc84  upstream/ultralytics-8.4.175.tar.gz
9b09cc8bf347f0fc8a5f7657480587f25db09b34bf33b0652110fb03a8ad4fef  yolo26n.pt (initialization, not bundled)
```
