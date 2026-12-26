# Bat Talk | Read-only adapters

Extract bat_adapters.py next to the current timing kit's align.py. The
adapters need NumPy, not vendor SDKs or drivers. The alignment kit still
requires its usual dependencies. These are adaptations of flir_record.py,
soundcam_api_archive.py and paired_soundcam_export.py in the 2 December
2026 transfer. Offline tests use fixtures, not live devices.

## Saved SoundCam recording

If you have analysis.h5, keep using it. Otherwise, in the timing kit's
config replace the soundcam_h5 entry with:

    "soundcam_archive": "my-recording"

This must be the directory containing archive.json, complete.json and the
segment-* folders of a completed **Bat Talk v1** API capture, not a generic
SoundCam export or a video. Keep all input files unchanged. Run align.py as
usual, with a new output folder. It reads the archive directly; no conversion
or second copy of the large files is needed. You still need the original
Avisoft WAV, FLIR video and frame table, and matched cue estimates.

    from bat_adapters import NativeSoundCam
    sc = NativeSoundCam("my-recording")
    print(sc["audio/ticks"][:3], sc["maps/ticks"][:3])
    print(sc["audio/samples"][0:2].shape)   # two 2048-sample blocks
    print(sc["maps/values"][0:2].shape)     # two 50 x 80 maps

This reader checks recorded checksums and index geometry for audio and maps,
uses the stored 195312.5 Hz tick clock and preserves gaps. It checks neither
optical data nor physical synchronization. For image pairs, supply the optical
video and frame log separately. Use a trusted, finalized archive. Hashes
detect accidental mismatches, not provenance.

## Already-running FLIR Blackfly S

If your Python program already has a PySpin camera object acquiring the
2448 by 2048 Mono8 profile and an image writer, wrap it as follows:

    from bat_adapters import FlirFrames
    stream = FlirFrames(camera, submit, fps=actual_fps, exposure_us=actual_exposure_us)
    frame_id, timestamp_ns = stream.save_next()

Provide the camera's applied settings. Your submit(saved_index, frame_id,
camera_timestamp_ns, pixels) callback should enqueue each frame and log the
first three fields together in that order using those CSV column names.
Signal failure by raising an exception. The adapter copies pixels before
releasing each borrowed image buffer. It checks incomplete frames, ID gaps
and timestamp order. No camera controls or recording start/stop are included.

For the recording example, your rig.flir(profile) context manager should
yield a new FlirFrames instance at frame zero. Your program still owns
device setup, acquisition boundaries and encoder throughput. Never mix two
readers on the same camera stream. Feed the finished CSV to frame_clock.py
with the original WAV and the applied exposure.
