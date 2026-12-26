"""Sequence metrics adapted from run_analyses.py, Dhati et al. (2026).

Arjun Mandyam Dhati, Nakul Wewhare, Neeraj S. Devasthale, Saranya Sundar,
Anand Krishnan & Nihar Parulekar. https://doi.org/10.5281/zenodo.24635572
CC BY 4.0, https://creativecommons.org/licenses/by/4.0/
See README.txt for modifications and sample selection.
"""
from bisect import bisect_left
from collections import Counter
from itertools import groupby
from math import fsum, sqrt
from pathlib import Path

from sequence_tools import _bouts, _pairs, _transitions, read_sessions


def read_parrots(path=Path(__file__).with_name("alexandrine.csv")):
    """Read the annotated sequences and four groups of archived simulations."""
    return read_sessions(path)


def transition_matrix(sequences, include_repeats=True):
    """Conditional P(next | current). Optionally drop self-transitions, then renormalize."""
    counts = _pairs(_bouts(sequences))
    if not include_repeats:
        counts = {pair: n for pair, n in counts.items() if pair[0] != pair[1]}
    return _transitions(counts)


def calculate_cooccurrence_probabilities(sequences, d=5):
    """P(y | x) across a complete d-position window after x, within each sequence."""
    if not isinstance(d, int) or d < 1:
        raise ValueError("Choose a positive integer look-ahead.")
    pairs = Counter()
    for seq in _bouts(sequences):
        for start in range(len(seq) - d):
            for following in seq[start + 1:start + 1 + d]:
                pairs[seq[start], following] += 1
    return _transitions(pairs)


def ngram_distribution(sequences, n):
    """Relative frequencies of all overlapping n-grams. No cross-bout windows."""
    if not isinstance(n, int) or n < 1:
        raise ValueError("Choose a positive integer n.")
    counts = Counter(seq[i:i + n] for seq in _bouts(sequences)
                     for i in range(len(seq) - n + 1))
    total = sum(counts.values())
    if not total:
        raise ValueError("No sequence is long enough for that n.")
    return {word: count / total for word, count in counts.most_common()}


def ngram_distance(first, second):
    """Euclidean distance, with the study's 1e-5 replacement for missing n-grams."""
    return sqrt(fsum((first.get(key, 1e-5) - second.get(key, 1e-5)) ** 2
                     for key in first.keys() | second.keys()))


def run_length_curves(sequences):
    """For each note, scale run counts by their maximum, not by their sum."""
    counts = Counter()
    for seq in _bouts(sequences):
        for note, run in groupby(seq):
            counts[note, sum(1 for _ in run)] += 1
    curves = {}
    for (note, length), count in sorted(counts.items()):
        curves.setdefault(note, {})[length] = count
    for curve in curves.values():
        peak = max(curve.values())
        for length in curve:
            curve[length] /= peak
    return curves


def model_curve_on_real_x(real_curve, model_curve):
    """Linear interpolation at observed run lengths, extending endpoints as in np.interp."""
    xs = sorted(model_curve)
    if not xs:
        raise ValueError("The model curve is empty.")
    values = {}
    for x in real_curve:
        j = bisect_left(xs, x)
        if j == 0 or j == len(xs):
            values[x] = model_curve[xs[0] if j == 0 else xs[-1]]
        else:
            lo, hi = xs[j - 1], xs[j]
            values[x] = model_curve[lo] + (x - lo) / (hi - lo) * (model_curve[hi] - model_curve[lo])
    return values


def sse_per_note(observed, simulated):
    """Sum of squared run-curve errors for each observed note. None if absent in model."""
    expected = run_length_curves(simulated)
    scores = {}
    for note, real in run_length_curves(observed).items():
        if note not in expected:
            scores[note] = None
            continue
        model = model_curve_on_real_x(real, expected[note])
        scores[note] = fsum((real[x] - model[x]) ** 2 for x in real)
    return scores


if __name__ == "__main__":
    groups = read_parrots()
    observed = groups.pop("observed")
    print("Alexandrine parakeet sequences:", len(observed))
    for model, bouts in groups.items():
        distances = [ngram_distance(ngram_distribution(observed, n), ngram_distribution(bouts, n))
                     for n in (2, 5)]
        print(model, "2-gram distance, 5-gram distance, 'd' run error:",
              *distances, sse_per_note(observed, bouts)["d"])
