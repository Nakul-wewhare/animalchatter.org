# Bat Talk | A single recording, from start-up to exposure timestamps

Adapted from the 2 December 2026 recorder transfer, not a copy of the
current lab installation. This is the portable part of the acquisition
code. It does not connect to hardware, install drivers or run a service.

## Try the recording order

    python capture.py

The demonstration uses only Python 3.9+ and runs immediately, without devices.
It requests three-pulse cues at saved frame counts 60 and 36,300, and
finishes at 36,660 frames. These are request thresholds, not observations.
Profile(10) is a one-cue preflight; Profile(30), Profile(60) and Profile(600)
include an opening and closing group with five and six seconds of guard time.
This is the compact profile, not the only configuration supported in the lab.

## Adapting record(rig, profile) to your installation

The controller follows paired_native_capture.py, run_native_soundcam_api_trials.py
and record_session60.py from the transfer. It uses a single trial and simplifies
shutdown: the half-second tail follows both camera and WAV completion here,
rather than overlapping file finalization. OfflineRig is a demonstration, not
a vendor driver. Supply your own adapters implementing the same methods:

1. soundcam(profile) is a context manager. Save the native maps (50 rows by 80
   columns), optical frames and unfiltered reference audio, each with actual
   packet ticks. require_written(kinds) must confirm data written for all three
   streams and check packet headers against the selected map band and focus.
   The example uses 10–90 kHz and 2 m, not a universal calibration.
2. avisoft(profile) starts continuous 250 kHz PCM16 recording. Require actual
   file growth before proceeding, not just a start acknowledgement. The saved
   first column must contain the exposure input in bit zero. The Dec 2 handoff
   describes five channels; the food-sharing example in the timing kit has four.
   guard(seconds) allows ongoing capture for that duration.
3. flir(profile) starts a fresh 2448 × 2048 Mono8, 60 fps acquisition, with no
   discarded leading frames. Our Blackfly S uses timed manual exposure, trigger
   off, Line1 output set to ExposureActive. We record this signal through the
   UltraSoundGate 1216H digital input as a timestamp, not an audio trigger.
   Verify electrical compatibility and polarity for your own hardware.
   Return actual fps and exposure_us. save_next() must save one complete frame
   and log saved_index, frame_id, camera_timestamp_ns; return the last two.
   Use bounded waits and a writer capable of keeping up with the camera.
4. request_cue() asks the cue controller for three synchronized LED/buzzer
   pulses (60 ms high, 60 ms gap between pulses). Return a ticket immediately;
   receipt(ticket) retrieves six pairs of elapsed microseconds and state. The
   receipt checks the controller only; measure audio onsets on both recorders.
5. require_healthy() must raise on writer failure, timeouts, low space, dropped
   packets or other acquisition errors. Each context manager must finalize
   only streams it started, even when callbacks fail. Keep partial recordings
   for inspection. Confirm frame counts, writer release, WAV continuity and
   cue visibility first on an empty setup. This example does not implement
   device discovery, the native packet writer, firmware, recovery or retries.

## Turn your archived exposure markers into a frame clock

    python -m pip install numpy
    python frame_clock.py original.wav frames.csv --exposure-us 13193

Use the applied exposure from your own camera log. frames.csv must have a
header with saved_index (starting at zero), frame_id (consecutive) and
camera_timestamp_ns (increasing). Start with one original RIFF PCM16 WAV,
4 or 5 channels, where every exposure corresponds to one saved video frame.
Confirm the frame count against the actual video, no leading discard and no
reported audio dropouts independently before interpreting the table.

This trimmed adaptation of extract_avisoft_din.py and validate_session60.py
requires low baseline and complete one-to-one pulses. It rejects extra pulses,
split recordings, and ambiguous or discontinuous inputs rather than guessing
an index offset. It checks pulse widths, periods and the relative camera/DIN
fit. Small residuals do not establish absolute timing accuracy.

The new frame_to_audio.csv goes directly into the separate timing toolkit
along with the original WAV, video, processed SoundCam HDF5 and measured
cue seeds. If you have a complete Bat Talk v1 SoundCam archive, the optional
read-only adapters let you use it directly in place of HDF5. The converter
never overwrites an existing output.
