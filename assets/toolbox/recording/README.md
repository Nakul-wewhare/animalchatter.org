# Bat Talk | Offline recording tools

Try the measured timing example with Python 3 and NumPy. Unzip, open a terminal
in this folder and run:

    python -m pip install numpy
    python example.py

The six buzzer rises (cues.csv), first 1,810 exposure stamps (exposures.csv)
and 995 map ticks around seconds 20–30 (maps.csv) come from one vampire bat
food-sharing recording. Ticks are relative to the first SoundCam audio block.
The example fits both clocks, splits at five gaps, matches maps to exposures
and checks the fractional WAV positions against the archived analysis. The
first map is at sample 5330918.19, nearest frame 1199 (zero based). This checks
reproduction of the timing calculation, not real-world accuracy. Neither full
recordings nor hardware control software are bundled.

## Process your own recording

Use a clean Python environment and run:

    python -m pip install -r requirements.txt
    python align.py config.example.json --out review

Before the second command edit config.example.json and cues.example.json to
match **your** files and cue times. Paths are relative to the config. Use a new
output folder. This is the analysis script for our recording format, not a
generic reader for all vendor formats. It expects one continuous session:

- flir_video: a single video, indexed from the first saved exposure. Check
  frame count against the exposure table and inspect frame IDs for losses.
- avisoft_wav: unprocessed multichannel signed PCM16. The first channel's least
  significant bit carries exposure pulses. Channel 3 carries audible sync cues.
- frame_to_audio: CSV with saved_index and audio_sample, zero based, like
  exposures.csv but covering the full recording. Match the rising edge of each
  pulse to its saved exposure. Don't assume a missing frame has a saved index.
- soundcam_h5: processed HDF5 with sample_rate_hz attribute, audio/ticks (one
  device tick per block start), audio/samples (blocks by samples, advancing
  one tick per sample), maps/ticks (one per map), maps/values (N by 50 by 80).
  To read a completed Bat Talk v1 capture directly, install bat_adapters.py
  from the separate adapters ZIP alongside align.py. Replace soundcam_h5
  with soundcam_archive, the directory containing archive.json and complete.json.
- cue_offsets: two groups of three matched onset estimates. reference_seconds
  is relative to the first FLIR exposure; soundcam_seconds to audio/ticks[0].
  Inspect both audio traces and replace all six seeds to within 25 ms. The
  detector refines these on the raw recordings using 2.5–10 kHz RMS envelopes.
- start_flir_s and end_flir_s delimit the clip in seconds since exposure zero,
  excluding the end. Keep both buzzer groups in the full source files.

Check buzzer_alignment.png and buzzer_fit.json, including the falling edges not
used in the fit. Check extraction.json for DIN matches and missing data. Keep
source_peaks.npz timestamps and gap flags. See bat_talk_sync.py to map a
continuous run to frame_clock.npz. frame_plan.npz is for quarter-speed playback;
it is not the camera clock. excerpt_ch3.wav is native-speed mono audio.

## Match the two fields of view (optional)

Add soundcam_optical_video and soundcam_optical_frames to the config, pointing
to a video and a CSV with source_timestamp_ticks in saved order. align.py then
exports paired frames in review/calibration_pairs. Open mark_points.html locally,
load both views for each pair and mark fixed features on a single plane. Use
several pairs and at least ten widely spaced points per pair. Export points to
points.json and run, for example, for a full native 2448 by 2048 FLIR image:

    python calibrate.py points.json --crop 0 0 2448 2048 --out calibration.json

Review leave-one-pair-out errors before applying H_soundcam_map_to_flir_native
to a peak's (x, y, 1) column vector; divide x and y by the third component.
This assumes a registered 80 by 50 acoustic grid. Refit when either camera
moves. Validate acoustic location independently at relevant depths. A peak in
a map is not evidence by itself that a particular individual vocalized.
