"""Selected sequence measures for labelled bouts (standard library, Python 3.9+).

Adapted from Wewhare, Burkart & Wierucka, script_3_sequence_spaces.ipynb.
Copyright (c) 2026 Nakul Wewhare, Judith M. Burkart, and Kaja Wierucka.
MIT; see LICENSE-CODE. See README.txt for provenance and data attribution.
"""
import csv
import math
from collections import Counter, defaultdict
from itertools import combinations, groupby
from pathlib import Path


def read_sessions(path=Path(__file__).with_name("marmoset.csv")):
    """Read group_id,sequence with one non-empty string per bout; IDs are strings."""
    groups = defaultdict(list)
    with open(path, encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            groups[row["group_id"]].append(row["sequence"])
    if not groups or any(not key or not key.strip() for key in groups):
        raise ValueError("Expected group_id,sequence with non-empty session IDs.")
    return {key: _bouts(bouts) for key, bouts in groups.items()}


def _bouts(sequences):
    if isinstance(sequences, str):
        raise ValueError("Pass a list of bouts, e.g. ['AAP', 'AA'], not a string.")
    bouts = tuple(sequences)
    if not bouts or any(not isinstance(s, str) or not s or any(c.isspace() for c in s)
                        for s in bouts):
        raise ValueError("Pass non-empty bouts, one character per note, no spaces.")
    return bouts


def _pairs(bouts):
    return Counter((a, b) for seq in bouts for a, b in zip(seq, seq[1:]))


def _normalize(counts, guard=0.0):
    total = sum(counts.values()) + guard
    return {key: n / total for key, n in counts.items()}


def _transitions(pairs):
    totals = Counter()
    for (a, b), n in pairs.items():
        totals[a] += n
    return {(a, b): n / totals[a] for (a, b), n in pairs.items()}


def _runs(bouts, label):
    if not isinstance(label, str) or len(label) != 1:
        raise ValueError("Use one character per label.")
    return Counter(sum(1 for _ in run) for seq in bouts
                   for token, run in groupby(seq) if token == label)


def profiles(sequences, label="A"):
    """Nonzero coordinates of three marmoset profiles. Missing entries mean zero."""
    bouts = _bouts(sequences)
    pairs = _pairs(bouts)
    runs = _runs(bouts, label)
    return {
        "bigram": _normalize(pairs, 1e-3),
        "transition_probability": _transitions(pairs),
        "phee_repeat": _normalize({k: n for k, n in runs.items() if 2 <= k <= 5}, 1e-3),
    }


def smith_waterman(first, second, match=2, mismatch=-1, gap=-1):
    """Best local alignment score; by default use the marmoset study's scores."""
    previous = [0] * (len(second) + 1)
    best = 0
    for a in first:
        current = [0]
        for j, b in enumerate(second, 1):
            score = max(0, previous[j - 1] + (match if a == b else mismatch),
                        previous[j] + gap, current[-1] + gap)
            current.append(score)
            best = max(best, score)
        previous = current
    return best


def repertoire_similarity(first, second):
    """Mean Smith-Waterman score scaled by log(combined length) for each pair."""
    first, second = _bouts(first), _bouts(second)
    return sum(smith_waterman(a, b) / math.log(len(a) + len(b))
               for a in first for b in second) / (len(first) * len(second))


def compare_sessions(sessions, label="A"):
    """Compare all session pairs together; local distance uses this set's maximum."""
    if len(sessions) < 3:
        raise ValueError("Use at least three sessions. For two use repertoire_similarity.")
    bouts = {key: _bouts(seqs) for key, seqs in sessions.items()}
    vectors = {key: profiles(seqs, label) for key, seqs in bouts.items()}
    scores = {(i, j): repertoire_similarity(bouts[i], bouts[j])
              for i, j in combinations(bouts, 2)}
    maximum = max(scores.values())
    results = {}
    for pair, score in scores.items():
        i, j = pair
        row = {}
        for name, a in vectors[i].items():
            b = vectors[j][name]
            row[name] = math.sqrt(sum((a.get(k, 0) - b.get(k, 0)) ** 2
                                      for k in a.keys() | b.keys()))
        row["local_alignment"] = maximum - score
        results[pair] = row
    return results


if __name__ == "__main__":
    data = read_sessions()
    print("Marmoset sessions 0 and 1:", compare_sessions(data)["0", "1"])
