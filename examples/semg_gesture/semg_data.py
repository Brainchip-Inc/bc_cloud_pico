"""Shipped data and protocol for the sEMG tutorial notebook `ninapro_db2_tenns_r.ipynb`.

Holds the constants the whole example shares, loads subject 23's held-out passes and the cohort
table, and rebuilds the training and scoring protocol from the shipped recording excerpt.
"""

import csv

import numpy as np

SAMPLE_RATE = 2000          # Hz, the DB2 acquisition rate
CHUNK = 16                  # input samples consumed per output step
STEP_MS = CHUNK / SAMPLE_RATE * 1000.0      # 8.0 ms between decisions
NUM_CLASSES = 50            # 49 gestures plus rest
REST = 0                    # the rest class id
NUM_CHANNELS = 12           # electrodes in DB2
TRAIN_LENGTH = 8208         # training crop for this subject, in input samples
SUBJECT = 23


def load_test_segments(path):
    """Load subject 23's held-out passes and the per-step label columns that go with them.

    Args:
        path: path to the shipped test-segment archive.

    Returns:
        Dict with the int16 streams, and per-pass label, since-onset, gesture and repetition
        columns. Each stream is one repetition segment: half the preceding rest, the movement,
        half the following rest.
    """
    archive = np.load(path)
    lengths = archive["length"]
    bounds = np.cumsum(archive["step_counts"])[:-1]
    return {
        "streams": [archive["emg"][i, : lengths[i]] for i in range(lengths.size)],
        "labels": np.split(archive["labels"], bounds),
        "since_onset_ms": np.split(archive["since_onset_ms"], bounds),
        "gesture": archive["gesture"],
        "repetition": archive["repetition"],
        "discard_chunks": int(archive["discard_chunks"]),
    }


def print_test_set_summary(test):
    """Print how many passes, samples and scored decisions the held-out set holds.

    Args:
        test: the dict returned by load_test_segments.
    """
    total_samples = sum(stream.shape[0] for stream in test["streams"])
    total_steps = sum(labels.size for labels in test["labels"])

    print(f"{len(test['streams'])} held-out passes for subject {SUBJECT} "
          f"(49 gestures x repetitions 2 and 5)")
    print(f"{total_samples:,} input samples = "
          f"{total_samples / SAMPLE_RATE / 60:.1f} minutes of signal")
    print(f"{total_steps:,} scored decisions after the 1 s cold-start discard of each pass")
    print(f"pass lengths: {min(s.shape[0] for s in test['streams']) / SAMPLE_RATE:.1f} s to "
          f"{max(s.shape[0] for s in test['streams']) / SAMPLE_RATE:.1f} s")


def gesture_bursts(restimulus, rerepetition):
    """Find contiguous movement bursts in a label track.

    Args:
        restimulus: (T,) realigned label track, 0 for rest.
        rerepetition: (T,) repetition index track.

    Returns:
        List of (start, stop, gesture, repetition) with stop exclusive, in time order.
    """
    active = (np.asarray(restimulus) > 0).astype(np.int8)
    edges = np.diff(np.concatenate([[0], active, [0]]))
    starts, stops = np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)
    return [
        (int(a), int(b), int(restimulus[a]), int(rerepetition[a]))
        for a, b in zip(starts, stops)
    ]


def repetition_segments(restimulus, rerepetition, lead_ms=4000.0, tail_ms=2000.0):
    """Cut the recording into one tiling segment per repetition.

    The rest between two consecutive movements is split at its midpoint, so consecutive segments
    share a boundary and together cover the recording without overlap.

    Args:
        restimulus: (T,) realigned label track.
        rerepetition: (T,) repetition index track.
        lead_ms: rest kept before the first movement, which has no predecessor to split with.
        tail_ms: rest kept after the last movement, for the same reason.

    Returns:
        List of dicts with lo, hi, onset, offset, gesture and repetition.
    """
    bursts = gesture_bursts(restimulus, rerepetition)
    total = int(np.asarray(restimulus).size)
    lead = int(round(lead_ms / 1000.0 * SAMPLE_RATE))
    tail = int(round(tail_ms / 1000.0 * SAMPLE_RATE))

    segments = []
    for index, (onset, offset, gesture, repetition) in enumerate(bursts):
        lo = max(0, onset - lead) if index == 0 else (bursts[index - 1][1] + onset) // 2
        hi = (min(total, offset + tail) if index == len(bursts) - 1
              else (offset + bursts[index + 1][0]) // 2)
        segments.append({"lo": lo, "hi": hi, "onset": onset, "offset": offset,
                         "gesture": gesture, "repetition": repetition})
    return segments


def fuse_runs(segments, repetitions):
    """Fuse adjacent segments belonging to the given repetitions into training runs.

    Args:
        segments: output of repetition_segments, in time order.
        repetitions: the repetition ids that belong to this split.

    Returns:
        List of dicts with lo, hi and the member segments.
    """
    keep = set(repetitions)
    runs = []
    for segment in segments:
        if segment["repetition"] not in keep:
            continue
        if runs and runs[-1]["hi"] == segment["lo"]:
            runs[-1]["hi"] = segment["hi"]
            runs[-1]["members"].append(segment)
        else:
            runs.append({"lo": segment["lo"], "hi": segment["hi"], "members": [segment]})
    return runs


def print_training_runs(excerpt, segments, train_runs):
    """Print the excerpt's length, its segment count, and each training run with its members.

    Args:
        excerpt: the shipped contiguous excerpt, with emg and both label tracks.
        segments: repetition segments covering the excerpt.
        train_runs: fused training runs over the same segments.
    """
    print(f"excerpt: {excerpt['emg'].shape[0] / SAMPLE_RATE:.1f} s of continuous recording, "
          f"{len(segments)} repetition segments")
    for run in train_runs:
        members = ", ".join(f"g{m['gesture']} r{m['repetition']}" for m in run["members"])
        print(f"  training run {(run['hi'] - run['lo']) / SAMPLE_RATE:6.1f} s  [{members}]")


def load_cohort(path):
    """Read the per-subject float and int8 accuracies from the shipped cohort table.

    Args:
        path: path to the cohort CSV.

    Returns:
        (float accuracies, int8 accuracies), each an array in percent with one entry per subject.
    """
    with open(path, newline="") as handle:
        cohort = list(csv.DictReader(handle))
    return (np.array([float(row["accuracy_float"]) for row in cohort]),
            np.array([float(row["accuracy_int8"]) for row in cohort]))
