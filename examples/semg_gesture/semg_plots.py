"""Figures for the sEMG tutorial notebook: the shared style, and one function per figure.

The closing literature comparison is not here; it ships as a static image made by
`img/make_accuracy_plot.py`.
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Rectangle

from semg_data import CHUNK, NUM_CLASSES, REST, SAMPLE_RATE, STEP_MS, SUBJECT, TRAIN_LENGTH
from semg_evaluation import debounced_state, detection_latency_ms, with_hold

PALETTE = {
    "signal": "#1f3b63",
    "rest": "#eceff3",
    "movement": "#2f6fb2",
    "test": "#e8a33d",
    "accent": "#d2601a",
    "ours": "#0b6bcb",
    "grid": "#d8dde3",
}

STYLE = {
    "figure.dpi": 110,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#8b959f",
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": PALETTE["grid"],
    "grid.linewidth": 0.6,
    "font.size": 10,
    "legend.frameon": False,
}


def apply_plot_style():
    """Apply the tutorial's figure style to every plot drawn after this call."""
    plt.rcParams.update(STYLE)


def plot_segment_signal(stream, labels, gesture, repetition, discard_chunks):
    """Plot all 12 electrodes of one held-out pass with the labelled movement shaded.

    Args:
        stream: (T, 12) int16 samples of one pass.
        labels: (n_steps,) per-step class ids for the scored part of the pass.
        gesture: the gesture id of this pass.
        repetition: the repetition id of this pass.
        discard_chunks: output steps dropped at the start of the pass, for the time axis.
    """
    seconds = np.arange(stream.shape[0]) / SAMPLE_RATE
    offset = 2.2 * np.abs(stream).max() / 32768.0
    normalised = stream / 32768.0

    figure, axes = plt.subplots(figsize=(11, 5.2))
    for channel in range(stream.shape[1]):
        axes.plot(seconds, normalised[:, channel] + channel * offset,
                  color=PALETTE["signal"], linewidth=0.35)

    discard_s = discard_chunks * CHUNK / SAMPLE_RATE
    step_seconds = discard_s + np.arange(labels.size) * STEP_MS / 1000.0
    moving = labels != REST
    if moving.any():
        axes.axvspan(step_seconds[moving][0], step_seconds[moving][-1],
                     color=PALETTE["movement"], alpha=0.13, zorder=0)

    axes.set_yticks([channel * offset for channel in range(stream.shape[1])])
    axes.set_yticklabels([f"ch {channel + 1}" for channel in range(stream.shape[1])])
    axes.set_xlabel("time within the pass (s)")
    axes.set_xlim(0, seconds[-1])
    axes.set_ylim(-offset, stream.shape[1] * offset)
    axes.grid(axis="y", visible=False)
    axes.set_title(f"Subject {SUBJECT}, gesture {gesture}, repetition {repetition}: "
                   f"rest, one movement, rest")
    axes.legend(handles=[Patch(facecolor=PALETTE["movement"], alpha=0.13,
                               label="labelled movement")],
                loc="lower right", ncol=1)
    figure.tight_layout()
    plt.show()


def plot_class_balance(labels_per_pass, streams):
    """Plot the share of scored steps per class and the distribution of movement durations.

    Args:
        labels_per_pass: list of (n_steps,) per-step label arrays, one per pass.
        streams: list of (T, 12) passes, used for their total duration.
    """
    labels = np.concatenate(labels_per_pass)
    counts = np.bincount(labels, minlength=NUM_CLASSES)
    durations = [float((one != REST).sum()) * STEP_MS / 1000.0 for one in labels_per_pass]
    pass_lengths = [stream.shape[0] / SAMPLE_RATE for stream in streams]

    figure, (left, right) = plt.subplots(1, 2, figsize=(11, 3.6),
                                         gridspec_kw={"width_ratios": [2, 1]})
    left.bar([0], [counts[REST]], color=PALETTE["accent"], width=0.9,
             label=f"rest, {counts[REST] / counts.sum():.0%} of all decisions")
    left.bar(np.arange(1, NUM_CLASSES), counts[1:], color=PALETTE["movement"], width=0.9,
             label="one gesture")
    left.set_yscale("log")
    left.set_xlabel("class (0 = rest)")
    left.set_ylabel("scored steps (log scale)")
    left.set_title("Scored decisions per class")
    left.set_ylim(top=counts.max() * 4)
    left.legend(loc="upper right")

    right.hist(durations, bins=14, color=PALETTE["movement"], label="movement")
    right.hist(pass_lengths, bins=14, color=PALETTE["accent"], alpha=0.55, label="whole pass")
    right.set_xlabel("seconds")
    right.set_ylabel("passes")
    right.set_title("Movement and pass duration")
    right.legend(loc="upper right")
    figure.tight_layout()
    plt.show()


def plot_protocol(excerpt, segments, train_runs, test_reps=(2, 5), crop_length=TRAIN_LENGTH):
    """Draw the three stages of the protocol over one stretch of real recording.

    Args:
        excerpt: the shipped contiguous excerpt, with emg and both label tracks.
        segments: repetition segments covering the excerpt.
        train_runs: fused training runs over the same segments.
        test_reps: repetitions held out for scoring.
        crop_length: training crop length in input samples.
    """
    envelope = np.abs(excerpt["emg"].astype(np.float32)).mean(axis=1) / 32768.0
    smooth = np.convolve(envelope, np.ones(400) / 400, mode="same")
    seconds = np.arange(smooth.size) / SAMPLE_RATE

    figure, axes = plt.subplots(3, 1, figsize=(12, 7.2), sharex=True,
                                gridspec_kw={"height_ratios": [3, 1.5, 1.2]})

    axes[0].plot(seconds, smooth, color=PALETTE["signal"], linewidth=0.8)
    top = smooth.max() * 1.12
    for segment in segments:
        held_out = segment["repetition"] in test_reps
        colour = PALETTE["test"] if held_out else PALETTE["movement"]
        axes[0].axvspan(segment["lo"] / SAMPLE_RATE, segment["hi"] / SAMPLE_RATE,
                        color=colour, alpha=0.13, zorder=0)
        axes[0].axvline(segment["hi"] / SAMPLE_RATE, color="white", linewidth=1.2, zorder=1)
        axes[0].plot([segment["onset"] / SAMPLE_RATE, segment["offset"] / SAMPLE_RATE],
                     [top * 0.06, top * 0.06], color=colour, linewidth=5, solid_capstyle="butt")
        axes[0].text((segment["lo"] + segment["hi"]) / 2 / SAMPLE_RATE, top * 0.93,
                     f"g{segment['gesture']} r{segment['repetition']}", ha="center",
                     fontsize=8.5, color=colour, fontweight="bold")
    axes[0].set_ylim(0, top)
    axes[0].set_ylabel("mean |sEMG|")
    axes[0].set_title("1. The recording, cut into segments that tile it: "
                      "half the preceding rest, the movement, half the following rest")
    axes[0].grid(visible=False)

    for run in train_runs:
        axes[1].add_patch(Rectangle((run["lo"] / SAMPLE_RATE, 0.28),
                                    (run["hi"] - run["lo"]) / SAMPLE_RATE, 0.44,
                                    facecolor=PALETTE["movement"], alpha=0.18,
                                    edgecolor=PALETTE["movement"], linewidth=1.4))
        members = " + ".join(f"g{m['gesture']} r{m['repetition']}" for m in run["members"])
        axes[1].text((run["lo"] + run["hi"]) / 2 / SAMPLE_RATE, 0.80, members,
                     ha="center", fontsize=8.5, color=PALETTE["movement"], fontweight="bold")
        if (run["hi"] - run["lo"]) >= crop_length:
            crop_start = (run["lo"] + run["hi"] - crop_length) / 2 / SAMPLE_RATE
            axes[1].add_patch(Rectangle((crop_start, 0.36), crop_length / SAMPLE_RATE, 0.28,
                                        facecolor=PALETTE["movement"], alpha=0.55,
                                        edgecolor="none"))
    axes[1].set_ylim(0, 1)
    axes[1].set_yticks([])
    axes[1].set_title(f"2. Training: adjacent training repetitions fuse into runs, and a "
                      f"{crop_length / SAMPLE_RATE:.1f} s crop (solid) must sit inside one run")
    axes[1].grid(visible=False)

    discard_s = 1.0
    for segment in segments:
        if segment["repetition"] not in test_reps:
            continue
        start, stop = segment["lo"] / SAMPLE_RATE, segment["hi"] / SAMPLE_RATE
        axes[2].add_patch(Rectangle((start, 0.22), discard_s, 0.36,
                                    facecolor=PALETTE["test"], alpha=0.8, edgecolor="none"))
        axes[2].add_patch(Rectangle((start + discard_s, 0.22), stop - start - discard_s, 0.36,
                                    facecolor=PALETTE["test"], alpha=0.28,
                                    edgecolor=PALETTE["test"], linewidth=1.2))
        axes[2].text(start, 0.68, "state reset", ha="left", va="bottom", fontsize=8.5,
                     color=PALETTE["accent"], fontweight="bold")
        axes[2].text(start + discard_s / 2, 0.10, f"{discard_s:.0f} s\ndiscarded", ha="center",
                     va="top", fontsize=7.5, color="#6b7580")
        axes[2].text(start + discard_s, 0.40, " every 8 ms step scored", ha="left",
                     va="center", fontsize=7.5, color="#6b7580")
    axes[2].set_ylim(-0.15, 1)
    axes[2].set_yticks([])
    axes[2].set_xlabel("time in the recording (s)")
    axes[2].set_title("3. Scoring: one independent pass per held-out repetition, each from a "
                      "reset state, first second discarded (solid)")
    axes[2].grid(visible=False)

    figure.legend(handles=[
        Patch(facecolor=PALETTE["movement"], alpha=0.3, label="training repetitions 1, 3, 4, 6"),
        Patch(facecolor=PALETTE["test"], alpha=0.4, label="held-out repetitions 2, 5"),
    ], loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.02))
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    plt.show()


def plot_step_predictions(logits, labels, gesture, repetition, discard_chunks):
    """Plot the 50-way prediction at every 8 ms step of one pass against the truth.

    Args:
        logits: (n_steps, 50) logits for this pass.
        labels: (n_steps,) true class per step.
        gesture: the pass's gesture id.
        repetition: the pass's repetition id.
        discard_chunks: steps dropped at the start of the pass, for the time axis.
    """
    predicted = logits.argmax(axis=1)
    seconds = (discard_chunks + np.arange(labels.size)) * STEP_MS / 1000.0
    correct = predicted == labels
    moving = labels != REST

    figure, axes = plt.subplots(figsize=(11, 4))
    if moving.any():
        axes.axvspan(seconds[moving][0], seconds[moving][-1],
                     color=PALETTE["movement"], alpha=0.10, zorder=0)
    axes.step(seconds, labels, where="post", color="#5a6570", linewidth=1.6,
              label="ground truth", zorder=1)
    axes.scatter(seconds[correct], predicted[correct], s=7, color=PALETTE["ours"],
                 label="predicted, correct", zorder=2)
    axes.scatter(seconds[~correct], predicted[~correct], s=9, color=PALETTE["accent"],
                 label="predicted, wrong", zorder=3)
    axes.set_xlabel("time within the pass (s)")
    axes.set_ylabel("class (0 = rest)")
    axes.set_ylim(-2, NUM_CLASSES + 1)
    axes.set_title(f"Subject {SUBJECT}, gesture {gesture}, repetition {repetition}: "
                   f"one decision every {STEP_MS:.0f} ms, "
                   f"{correct.mean() * 100:.0f} % of steps correct")
    axes.legend(loc="upper right", ncol=3)
    figure.tight_layout()
    plt.show()


def contiguous_runs(mask):
    """Return (start, stop) index pairs for each contiguous True run in a boolean mask."""
    edges = np.diff(np.concatenate([[0], mask.astype(np.int8), [0]]))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def plot_trigger_timeline(indices, probabilities, labels_per_pass, gestures, repetitions,
                          threshold, debounce_steps, hold_steps):
    """Draw ground truth, P(gesture) and the downstream wake window for several passes.

    Args:
        indices: which passes to draw, in order.
        probabilities: list of (n_steps,) P(gesture) arrays, one per pass.
        labels_per_pass: list of (n_steps,) true class arrays, one per pass.
        gestures: gesture id per pass.
        repetitions: repetition id per pass.
        threshold: P(gesture) at which the trigger fires.
        debounce_steps: consecutive steps required before asserting.
        hold_steps: steps kept awake after the trigger last asserted.
    """
    figure, axes = plt.subplots(3, 1, figsize=(12, 5.6), sharex=True,
                                gridspec_kw={"height_ratios": [0.5, 3, 0.5]})
    offset_s, awake_total, shown_total = 0.0, 0, 0
    gap_s = 0.4

    for position, index in enumerate(indices):
        probability = probabilities[index]
        pass_labels = labels_per_pass[index]
        state = debounced_state(probability >= threshold, debounce_steps)
        awake = with_hold(state, hold_steps)
        awake_total += int(awake.sum())
        shown_total += awake.size
        seconds = offset_s + np.arange(probability.size) * STEP_MS / 1000.0

        axes[0].add_patch(Rectangle((seconds[0], 0.2), seconds[-1] - seconds[0], 0.6,
                                    facecolor=PALETTE["rest"], edgecolor="none"))
        moving = pass_labels != REST
        if moving.any():
            onset, release = seconds[moving][0], seconds[moving][-1]
            axes[0].add_patch(Rectangle((onset, 0.2), release - onset, 0.6,
                                        facecolor=PALETTE["movement"], edgecolor="none"))
            axes[1].axvline(onset, color=PALETTE["movement"], linewidth=1.1, linestyle="--")
            latency = detection_latency_ms(state, pass_labels)
            if not np.isnan(latency):
                axes[1].axvline(onset + latency / 1000.0, color=PALETTE["accent"], linewidth=1.6)
                axes[1].annotate(f"{latency:.0f} ms", xy=(onset + latency / 2000.0, 1.07),
                                 ha="center", fontsize=9, color=PALETTE["accent"],
                                 fontweight="bold")
        axes[0].text((seconds[0] + seconds[-1]) / 2, 1.15,
                     f"gesture {gestures[index]}, repetition {repetitions[index]}",
                     ha="center", fontsize=9, fontweight="bold", color=PALETTE["signal"])

        axes[1].plot(seconds, probability, color=PALETTE["signal"], linewidth=0.9)
        axes[1].fill_between(seconds, 0, 1, where=state, color=PALETTE["movement"], alpha=0.12)
        axes[2].add_patch(Rectangle((seconds[0], 0.2), seconds[-1] - seconds[0], 0.6,
                                    facecolor=PALETTE["rest"], edgecolor="none"))
        for start, stop in contiguous_runs(awake):
            axes[2].add_patch(Rectangle((seconds[start], 0.2),
                                        (stop - start) * STEP_MS / 1000.0, 0.6,
                                        facecolor=PALETTE["accent"], edgecolor="none"))
        if position < len(indices) - 1:
            for axis in axes:
                axis.axvline(seconds[-1] + gap_s / 2, color="#b6bdc5", linewidth=1.0,
                             linestyle=":")
        offset_s = seconds[-1] + gap_s

    axes[0].set_ylim(0, 1.35)
    axes[0].set_yticks([])
    axes[0].set_ylabel("ground\ntruth", rotation=0, ha="right", va="center")
    axes[0].grid(visible=False)

    axes[1].axhline(threshold, color="#444c55", linewidth=1.2, linestyle="--")
    axes[1].text(0.0, threshold - 0.04, f"threshold {threshold:.2f}", va="top", fontsize=9,
                 color="#444c55")
    axes[1].set_ylim(0, 1.18)
    axes[1].set_yticks([0.0, 0.5, 1.0])
    axes[1].set_ylabel("P(gesture)\n= 1 - P(rest)")

    axes[2].set_ylim(0, 1)
    axes[2].set_yticks([])
    axes[2].set_ylabel("downstream\nsystem", rotation=0, ha="right", va="center")
    axes[2].set_xlabel("time (s), dotted lines separate independent passes, "
                       "each from a reset state")
    axes[2].grid(visible=False)
    axes[2].text(offset_s - gap_s, 0.93,
                 f"asleep {100 * (1 - awake_total / shown_total):.0f} % of the time shown",
                 ha="right", va="center", fontsize=9, color="#444c55")

    figure.legend(handles=[
        Patch(facecolor=PALETTE["movement"], label="hand is moving (ground truth)"),
        Patch(facecolor=PALETTE["accent"], label=f"downstream awake "
              f"({debounce_steps * STEP_MS:.0f} ms debounce, {hold_steps * STEP_MS:.0f} ms hold)"),
    ], loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.03))
    figure.suptitle(f"Subject {SUBJECT}, int8 model, three consecutive held-out passes", y=0.99)
    figure.tight_layout(rect=(0.02, 0.05, 0.98, 0.97))
    plt.show()
