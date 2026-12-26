"""Convenience functions for short recordings. Run the notebooks beside this file."""
from pathlib import Path
import numpy as np
import pandas as pd
import soundfile as sf

import animal_chatter as ac
from acoustics import (BlobParams, segment_blob, PanamaCepstralParams,
                       panama_cepstral_features_table, dtw_distance)

DATA = Path(__file__).with_name("data")
BAND = (15_000, 110_000)
SPEC = ac.SpectrogramParams(*BAND, n_fft=256, hop_length=32)


def example():
    """Return waveform, sampling frequency and manually annotated intervals."""
    x, rate = sf.read(DATA / "panama.wav", dtype="float32")
    return x, rate, pd.read_csv(DATA / "notes.csv")


def segment(x, rate, band=BAND):
    """Two original detectors, with settings for millisecond-scale notes."""
    options = dict(min_gap_s=0.001, min_duration_s=0.001, fine_split=False,
                   drop_isolated_short_events=False)
    energy = ac.segment_band_energy(x, rate, ac.BandEnergyParams(
        *band, threshold_mode="local", **options))
    blobs = segment_blob(x, rate, BlobParams(*band, **options))
    return energy, blobs


def units(x, events):
    """Extract waveforms without changing their order, rate or level."""
    if events.note_id.isna().any() or events.note_id.astype(str).duplicated().any():
        raise ValueError("Every interval needs a unique note_id.")
    for row in events.itertuples():
        i, j = row.start_sample, row.end_sample
        if not (0 <= i < j <= len(x) and i == int(i) and j == int(j)):
            raise ValueError(f"Invalid sample bounds for {row.note_id}")
        yield str(row.note_id), x[int(i):int(j)]


def measure(x, rate, events, spec=SPEC):
    """17 acoustic measurements; use ac.traditional_features_table for diagnostics."""
    return ac.traditional_features_table(units(x, events), rate, spec)[0]


def cepstra(x, rate, events, filterbank="mel", band=BAND):
    """Panama MFCC/LFCC workflow. Use 32 filters to reduce empty low-frequency filters."""
    settings = PanamaCepstralParams(*band, filterbank=filterbank, n_filters=32,
                                    clamp_high_to_nyquist=False)
    return panama_cepstral_features_table(units(x, events), rate, settings)


def frames(note, rate, spec=SPEC):
    """Linear magnitude frames in the same frequency band as measure()."""
    if spec.high_hz > rate / 2:
        raise ValueError("Set high_hz at or below half the sampling rate.")
    magnitude, hz, _ = ac.stft_magnitude(note, rate, spec)
    return magnitude[(hz >= spec.low_hz) & (hz <= spec.high_hz)].T


def cluster(features, k=3, min_size=5):
    """Compare three partitions in the original standardized feature space."""
    from sklearn.cluster import KMeans, AgglomerativeClustering, HDBSCAN
    scaled, _ = ac.standardize_features(features, fit_population="all")
    models = {
        "kmeans": KMeans(n_clusters=k, n_init=20, random_state=7),
        "ward": AgglomerativeClustering(n_clusters=k, linkage="ward"),
        "hdbscan": HDBSCAN(min_cluster_size=min_size, copy=True),
    }
    return pd.DataFrame({name: model.fit_predict(scaled)
                         for name, model in models.items()}, index=scaled.index)
