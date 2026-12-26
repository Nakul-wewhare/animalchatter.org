# Vampire bat models · experimental

The VAE downloads are inference exports, not training checkpoints.
YOLO detections for this file are included as a CSV. The detector and
its AGPL source are [separate downloads](https://animalchatter.org/methods/tools/#models). Place
the ONNX file(s) you need beside `inference.py` in `models/`. No downloads happen
during inference. Audio stays on your computer. Run from the toolbox root:

```sh
python -m pip install numpy pandas scipy "pillow>=9.1" "onnxruntime>=1.19" soundfile
```

```python
import soundfile as sf
import pandas as pd
from models.inference import encode_notes, decode_latents

x, fs = sf.read("data/panama.wav", dtype="float32")
predicted = pd.read_csv("data/detections.csv")   # for panama.wav only

print(predicted[["start_sample", "end_sample", "score"]].head())

# Start independently from the annotated notes rather than the predictions.
notes = pd.read_csv("data/notes.csv")
notes = notes[(notes.end_sample - notes.start_sample) >= round(0.005 * fs)]
z = encode_notes(x, fs, notes)                    # chatter-encoder.onnx
print(z.shape)                                    # (18, 32)
reconstructions = decode_latents(z)               # chatter-decoder.onnx; optional
```

Use mono floating-point audio at **250,000 Hz**, in full-scale units without
peak normalization. Boundaries are zero-based samples: `x[start_sample:end_sample]`.
These examples are for short clips. Check spectrograms against predicted boxes
before drawing biological conclusions.

## Segmentation: pooled December YOLO26n

The 40-epoch, single-class detector proposes **notes**, not call types, bat
identities or behavioral contexts. The example uses all 125 ms tiles (62.5 ms
hop) and estimates the 20th percentile noise level of each frequency bin from the
clip. For long recordings we may instead calibrate a floor for a microphone from
quiet periods. The two approaches need not yield the same detections.

The input is a centered 256-sample Hann spectrogram, hop 32, with 0–40 dB above
the floor rendered as 256 × 1024 pixels (high frequencies first). The code
suppresses duplicate boxes, joins fragments at tile edges, and keeps detections
at 0.25 confidence plus otherwise uncovered notes shorter than 5 ms at 0.05.
The minimum duration is 1 ms. Inspect `diag_open_cut` for possible truncation.

Model origin: [Ultralytics 8.4.175](https://github.com/ultralytics/ultralytics/tree/v8.4.175),
[AGPL-3.0](https://www.gnu.org/licenses/agpl-3.0.html). This export contains the
trained network graph and parameters. The separate detector download credits Ultralytics and includes the AGPL notice.

## Acoustic representation: Chatter VAE

I used the October image settings for this repertoire analysis. The model
trained on 60,000 note images over 20 epochs. Use notes ≥5 ms; longer than 50 ms
are center-cropped and shorter ones center-padded to 50 ms. Inputs use 2–120 kHz,
a centered 256-sample Hann spectrogram with hop 64, −80 to −40 dBFS, and a
128 × 128 image with low frequencies first. The 32 values per row are posterior
means, not random draws or call categories. Duration, recording level and noise
can affect these features. A decoder reconstruction is an image, not a waveform.

Source: [Chatter 0.1.6](https://github.com/masonyoungblood/chatter/tree/5eb75b704311684c51e0f6aaaeac528da57107e2)
([MIT notice](CHATTER-LICENSE.txt)). Each VAE graph stores its largest dense
matrix in half precision and casts it to single precision for computation.

## Checks on the supplied five seconds

On the example clip, the original detector and this CPU export returned the
same 56 candidate intervals, with identical start and end samples. The 74
annotations are a separate reference table. For its 18 notes ≥5 ms, input pixels
matched the original pipeline exactly and maximum absolute differences in the
latent means and reconstructed images were below 0.00008. These checks measure
agreement with the original software, **not** accuracy on new recordings.

SHA-256 for the ONNX files:

```text
aa40a373d02ec3e9000fb072964871d7d527b26484a2d32552470b980ba14cbd  yolo26n.onnx
48254fe33de902eb8f9d0bdf8876c0a6eee178dbf2441b5ff2b433155f0a93f7  chatter-encoder.onnx
f278a5c015c8a90f048299bc2d5fea98f53145bdc1c1894cdb117d4cd9d77376  chatter-decoder.onnx
```
