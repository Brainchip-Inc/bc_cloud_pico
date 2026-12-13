"""Streaming evaluation and the wake trigger for the sEMG tutorial notebook.

Streams held-out passes through a stateful model the way a device would, scores the per-step
decisions, builds the trigger from the model's own rest probability, and prints the results the
notebook reports.
"""

import numpy as np
import tensorflow as tf
from quantizeml.layers import reset_states, update_batch_size

from semg_data import CHUNK, NUM_CLASSES, REST, STEP_MS, SUBJECT


def stream_passes(stateful_model, passes, discard_chunks, batch_size=None):
    """Stream each pass from a reset state and return its per-step logits.

    Passes in a batch are zero-padded to the longest so they advance in lockstep. Padding cannot
    contaminate a result because it sits after a pass has ended, and those outputs are dropped.

    Args:
        stateful_model: the converted model, float or quantized.
        passes: list of (T, C) int16 streams, each a whole number of chunks long.
        discard_chunks: leading output steps dropped from every pass, the cold start.
        batch_size: passes advanced concurrently. Defaults to all of them.

    Returns:
        List of (n_steps, num_classes) float arrays, one per pass, in input order.
    """
    batch_size = batch_size or len(passes)
    stateful_model = update_batch_size(stateful_model, batch_size)
    # Without tf.function every 8 ms chunk pays eager overhead, and a quantized recurrent chain is
    # expensive per call. The shapes are fixed, so it traces once.
    traced = tf.function(stateful_model, reduce_retracing=True)

    results = [None] * len(passes)
    order = sorted(range(len(passes)), key=lambda i: passes[i].shape[0])
    num_channels = passes[0].shape[1]

    for start in range(0, len(order), batch_size):
        group = order[start : start + batch_size]
        chunks_each = [passes[i].shape[0] // CHUNK for i in group]
        longest = max(chunks_each)
        batch = np.zeros((batch_size, longest * CHUNK, num_channels), dtype=np.int16)
        for slot, index in enumerate(group):
            batch[slot, : passes[index].shape[0]] = passes[index]

        reset_states(stateful_model)
        outputs = [np.asarray(traced(batch[:, at : at + CHUNK, :]))
                   for at in range(0, longest * CHUNK, CHUNK)]
        collected = np.concatenate(outputs, axis=1)
        for slot, index in enumerate(group):
            results[index] = collected[slot, discard_chunks : chunks_each[slot]]
    return results


def print_mode_agreement(conv_logits, stream_logits):
    """Print how closely the streaming logits reproduce the conv-mode logits on the same crops.

    Args:
        conv_logits: (n_crops, n_steps, num_classes) logits from the conv-mode model.
        stream_logits: logits of the same shape from streaming the same crops.
    """
    largest = float(np.abs(conv_logits - stream_logits).max())
    agreement = float((conv_logits.argmax(-1) == stream_logits.argmax(-1)).mean())
    print(f"conv mode vs streaming over {conv_logits.shape[0]} crops x {conv_logits.shape[1]} "
          f"output steps")
    print(f"  max absolute difference : {largest:.3e}")
    print(f"  logit standard deviation: {conv_logits.std():.3e}")
    print(f"  relative to that scale  : {largest / conv_logits.std():.3e}")
    print(f"  argmax agreement        : {agreement * 100:.3f} %")


def score_steps(logits, labels):
    """Score per-step logits with both the 49-class and 50-class decision rules.

    The 50-way argmax is what the device emits. The 49-way rule deletes the rest logit so rest can
    never be the answer, which is the rule the published DB2 results use, since their models have no
    rest class at all.

    Args:
        logits: (n_steps, 50) concatenated over every pass, cold starts already dropped.
        labels: (n_steps,) per-step class ids.

    Returns:
        Dict with acc_49, acc_50, rest_fp_rate and the step counts behind them.
    """
    moving = labels != REST
    predicted_50 = logits.argmax(axis=1)
    gesture_ids = np.delete(np.arange(NUM_CLASSES), REST)
    predicted_49 = gesture_ids[np.delete(logits, REST, axis=1).argmax(axis=1)]

    return {
        "acc_49": float((predicted_49[moving] == labels[moving]).mean()),
        "acc_50": float((predicted_50[moving] == labels[moving]).mean()),
        "rest_fp_rate": float((predicted_50[~moving] != REST).mean()),
        "n_gesture_steps": int(moving.sum()),
        "n_rest_steps": int((~moving).sum()),
    }


def print_scores(scores, num_decisions, precision):
    """Print the three per-step metrics from score_steps, each with what it measures.

    Args:
        scores: the dict returned by score_steps.
        num_decisions: total scored decisions behind the scores.
        precision: which model was scored, such as "int8", for the header line.
    """
    print(f"subject {SUBJECT}, {precision}, {num_decisions:,} scored decisions")
    print(f"  acc_49       {scores['acc_49'] * 100:6.2f} %   "
          f"gesture steps only, rest deleted from the argmax, over "
          f"{scores['n_gesture_steps']:,} steps")
    print(f"  acc_50       {scores['acc_50'] * 100:6.2f} %   "
          f"same steps, but the model may also answer 'rest'")
    print(f"  rest_fp_rate {scores['rest_fp_rate'] * 100:6.2f} %   "
          f"of the {scores['n_rest_steps']:,} rest steps name a gesture")


def gesture_probability(logits):
    """Return P(any gesture) = 1 - softmax(logits)[rest], computed stably in float64.

    Args:
        logits: (n_steps, num_classes) per-step logits.

    Returns:
        (n_steps,) probability that the hand is moving.
    """
    shifted = np.asarray(logits, dtype=np.float64)
    shifted = shifted - shifted.max(axis=1, keepdims=True)
    exponentiated = np.exp(shifted)
    return 1.0 - exponentiated[:, REST] / exponentiated.sum(axis=1)


def fit_rest_threshold(probabilities, labels_per_pass, false_alarm_rate):
    """Pick the P(gesture) threshold that fires on a given fraction of rest steps.

    Args:
        probabilities: list of (n_steps,) P(gesture) arrays, one per pass.
        labels_per_pass: list of (n_steps,) true class arrays, one per pass.
        false_alarm_rate: fraction of rest steps allowed above the threshold.

    Returns:
        The threshold, as a float.
    """
    rest_scores = np.concatenate([
        probability[pass_labels == REST]
        for probability, pass_labels in zip(probabilities, labels_per_pass)
    ])
    return float(np.quantile(rest_scores, 1.0 - false_alarm_rate))


def debounced_state(above, debounce_steps):
    """Assert only after the score has stayed above the threshold for several steps.

    Args:
        above: (n_steps,) boolean, whether the score cleared the threshold.
        debounce_steps: consecutive steps required before the trigger asserts.

    Returns:
        (n_steps,) boolean trigger state.
    """
    needed = max(int(debounce_steps), 1)
    indices = np.arange(above.size)
    last_low = np.maximum.accumulate(np.where(~above, indices, -1))
    return above & ((indices - last_low) >= needed)


def with_hold(state, hold_steps):
    """Extend an asserted trigger forward, so a brief dip does not drop the downstream system.

    Args:
        state: (n_steps,) boolean trigger state.
        hold_steps: steps to stay awake after the trigger last asserted.

    Returns:
        (n_steps,) boolean awake state.
    """
    if hold_steps <= 0:
        return state
    indices = np.arange(state.size)
    last_high = np.maximum.accumulate(np.where(state, indices, -1))
    return state | ((last_high >= 0) & ((indices - last_high) <= hold_steps))


def detection_latency_ms(state, labels):
    """Milliseconds from the true movement onset to the trigger asserting inside that movement.

    Args:
        state: (n_steps,) boolean trigger state for one pass.
        labels: (n_steps,) true class per step for the same pass.

    Returns:
        Latency in ms, or nan when the trigger never asserts during the movement.
    """
    moving = np.flatnonzero(labels != REST)
    if moving.size == 0:
        return float("nan")
    first, last = moving[0], moving[-1]
    asserted = np.flatnonzero(state[first : last + 1])
    return float(asserted[0]) * STEP_MS if asserted.size else float("nan")


def summarise_trigger(probabilities, labels_per_pass, threshold, debounce_steps, hold_steps):
    """Apply the trigger to every pass and summarise latency, misses and duty cycle.

    Args:
        probabilities: list of (n_steps,) P(gesture) arrays, one per pass.
        labels_per_pass: list of (n_steps,) true class arrays, one per pass.
        threshold: P(gesture) at which the trigger fires.
        debounce_steps: consecutive steps required before asserting.
        hold_steps: steps kept awake after the trigger last asserted.

    Returns:
        Dict with the per-pass latencies, the miss count and the awake fraction.
    """
    latencies, awake_steps, total_steps, misses = [], 0, 0, 0
    awake_rest_steps, rest_steps = 0, 0
    for probability, pass_labels in zip(probabilities, labels_per_pass):
        state = debounced_state(probability >= threshold, debounce_steps)
        awake = with_hold(state, hold_steps)
        latency = detection_latency_ms(state, pass_labels)
        if np.isnan(latency):
            misses += 1
        else:
            latencies.append(latency)
        awake_steps += int(awake.sum())
        total_steps += awake.size
        resting = pass_labels == REST
        awake_rest_steps += int(awake[resting].sum())
        rest_steps += int(resting.sum())
    return {
        "latencies_ms": np.array(latencies),
        "misses": misses,
        "awake_fraction": awake_steps / total_steps,
        "awake_fraction_while_resting": awake_rest_steps / rest_steps,
        "n_passes": len(labels_per_pass),
    }


def print_trigger_summary(trigger, labels, debounce_steps, hold_steps):
    """Print detections, latency and how long the downstream system stays awake.

    Args:
        trigger: the dict returned by summarise_trigger.
        labels: (n_steps,) true class per step, concatenated over every pass.
        debounce_steps: consecutive steps required before asserting.
        hold_steps: steps kept awake after the trigger last asserted.
    """
    latencies = trigger["latencies_ms"]
    rest_fraction = float((labels == REST).mean())

    print(f"over {trigger['n_passes']} held-out passes, "
          f"{debounce_steps * STEP_MS:.0f} ms debounce and {hold_steps * STEP_MS:.0f} ms hold:")
    print(f"  movements detected      : {latencies.size} of {trigger['n_passes']} "
          f"({trigger['misses']} missed)")
    print(f"  detection latency       : median {np.median(latencies):.0f} ms, "
          f"25th to 75th percentile {np.percentile(latencies, 25):.0f} to "
          f"{np.percentile(latencies, 75):.0f} ms")
    print(f"  downstream awake        : {trigger['awake_fraction'] * 100:.0f} % of these passes, "
          f"which are {100 - 100 * rest_fraction:.0f} % movement by construction")
    awake_at_rest = trigger["awake_fraction_while_resting"] * 100
    print(f"  downstream awake at rest: {awake_at_rest:.0f} % of "
          f"rest steps, so asleep {100 - awake_at_rest:.0f} % of the "
          f"time the hand is still")


def print_cohort_summary(cohort_float, cohort_int8, int8_scores, float_scores):
    """Print the 40-subject float and int8 results next to the subject reproduced in the notebook.

    Args:
        cohort_float: per-subject float accuracies, in percent.
        cohort_int8: per-subject int8 accuracies, in percent.
        int8_scores: score_steps result for this notebook's int8 run.
        float_scores: score_steps result for this notebook's float run.
    """
    print(f"NinaPro DB2, all {cohort_int8.size} subjects, 49 gesture classes, chance about 2 %")
    print(f"  float : {cohort_float.mean():.2f} %, "
          f"standard deviation {cohort_float.std(ddof=1):.2f}")
    print(f"  int8  : {cohort_int8.mean():.2f} %, "
          f"standard deviation {cohort_int8.std(ddof=1):.2f}")
    print(f"  quantization costs {cohort_float.mean() - cohort_int8.mean():.2f} points on average")
    print(f"  per-subject range, int8: {cohort_int8.min():.1f} % to {cohort_int8.max():.1f} %")
    print(f"  subject {SUBJECT}, reproduced in this notebook: "
          f"{int8_scores['acc_49'] * 100:.2f} % int8, {float_scores['acc_49'] * 100:.2f} % float")
