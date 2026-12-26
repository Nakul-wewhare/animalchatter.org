"""One paired trial. Portable adaptation of the 2 Dec 2026 Bat Talk transfer.

This module supplies the orchestration, not camera drivers. Running it uses
only the offline example at the bottom. See README.md for adapter contracts.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from math import isclose


@dataclass(frozen=True)
class Profile:
    usable_s: int = 600
    channels: int = 4
    exposure_us: int = 13193
    fps: int = 60
    rate_hz: int = 250000
    map_band_hz: tuple = (10000, 90000)
    focus_mm: int = 2000

    def __post_init__(self):
        if self.usable_s not in (10, 30, 60, 600) or self.channels not in (4, 5):
            raise ValueError("This example covers 10, 30, 60 or 600 s and 4 or 5 channels")
        if self.exposure_us not in (13193, 16000) or self.fps != 60 or self.rate_hz != 250000:
            raise ValueError("Use the paired 60 fps, 250 kHz profile")
        if self.map_band_hz != (10000, 90000) or self.focus_mm != 2000:
            raise ValueError("This example uses the 10–90 kHz, 2 m map profile")

    @property
    def frame_count(self):
        # Preflight: only the opening cue, no interval for drift estimation.
        return self.fps * (10 if self.usable_s == 10 else 5 + self.usable_s + 6)

    @property
    def cue_counts(self):
        return (self.fps,) if self.usable_s == 10 else (self.fps, (5 + self.usable_s) * self.fps)


def check_receipt(edges):
    """Six controller transitions (elapsed microseconds, state), NOT audio times."""
    if [state for _, state in edges] != [1, 0, 1, 0, 1, 0]:
        raise ValueError("Incomplete LED/buzzer cue")
    for i, (elapsed, _) in enumerate(edges):
        if not isclose(elapsed - edges[0][0], i * 60000, rel_tol=0, abs_tol=5000):
            raise ValueError("Unexpected cue timing")


def record(rig, profile):
    """Run one trial with caller-provided adapters. No retries, loops over trials or deletion."""
    cue_receipts = []
    with rig.soundcam(profile) as sc:
        sc.require_written(("map", "video", "audio"))
        with rig.avisoft(profile) as av:
            av.require_growth()
            rig.guard(1.0)  # record a low DIN baseline before exposing the first frame
            with rig.flir(profile) as camera:
                if not isclose(camera.fps, 60, abs_tol=0.05, rel_tol=0):
                    raise ValueError("Check the applied FLIR frame rate")
                if not 0 < camera.exposure_us < 1e6 / camera.fps:
                    raise ValueError("Exposure must fit one frame")
                previous = None
                for saved in range(1, profile.frame_count + 1):
                    frame_id, stamp_ns = camera.save_next()
                    if previous and (frame_id != previous[0] + 1 or stamp_ns <= previous[1]):
                        raise ValueError("Discontinuous camera frame IDs or timestamps")
                    previous = frame_id, stamp_ns
                    if saved in profile.cue_counts:
                        # One nonblocking command per group; the controller times all six edges.
                        cue_receipts.append((saved, rig.request_cue()))
                    if saved % profile.fps == 0:
                        rig.require_healthy()
        rig.guard(0.5)  # leave a SoundCam tail after the FLIR frame budget
    for _, ticket in cue_receipts:
        check_receipt(rig.receipt(ticket))
    return [saved for saved, _ in cue_receipts]


class OfflineRig:
    """A timing demonstration only. No drivers, wall-clock waiting or files."""

    @contextmanager
    def stream(self, name):
        print("Start:", name)
        try:
            yield self
        finally:
            print("Finish:", name)

    def soundcam(self, profile):
        return self.stream("SoundCam")

    def avisoft(self, profile):
        return self.stream("Avisoft")

    def flir(self, profile):
        self.fps, self.exposure_us = profile.fps, profile.exposure_us
        self.saved = 0
        return self.stream("FLIR")

    def require_written(self, kinds):
        print("Check SoundCam writes:", *kinds)

    def require_growth(self):
        print("Check WAV growth")

    def guard(self, seconds):
        print(f"Guard: {seconds} s")

    def save_next(self):
        self.saved += 1
        return self.saved - 1, round((self.saved - 1) * 1e9 / self.fps)

    def require_healthy(self):
        pass  # No physical streams to check in this demo.

    def request_cue(self):
        print("Request cue after", self.saved, "frames")
        return self.saved

    def receipt(self, ticket):
        return [(i * 60000, 1 - i % 2) for i in range(6)]


if __name__ == "__main__":
    print("OFFLINE DEMO — no devices or recordings")
    plan = Profile()
    print("Cue requests:", record(OfflineRig(), plan))
    print("Planned frames:", plan.frame_count)
