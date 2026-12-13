"""The TENNs-R model and its Akida Pico checks for the sEMG tutorial notebook.

Builds the conv-mode model, reports what the streaming conversion and quantization produce, pads
the input row to the width Pico needs, and maps a converted model onto the shipped or resized Pico
memory budgets.
"""

from collections import Counter

import akida
import numpy as np
import tensorflow as tf
from akida_models.layer_blocks import kernelized_block
from tf_keras.layers import Input, Rescaling, SpatialDropout1D
from tf_keras.models import Model

from semg_data import NUM_CLASSES

DEPLOY_CHANNELS = 16        # Pico needs a power-of-two packed input row

FPGA_SRAM = {"stsram_32b": 448, "fsram_64b": 8192, "tsram_51b": 892, "evsram_32b": 256}


def build_tenns_r(input_length, num_channels, num_classes,
                  channels=(16, 32, 64, 128, 192, 256), subsampling=(2, 2, 2, 2, 1, 1),
                  num_coeffs=32, repeat=2, dropout=0.1):
    """Build the conv-mode TENNs-R model that emits logits at every output timestep.

    Args:
        input_length: crop length in input samples. It must stay divisible by the running
            subsampling product, and it disappears at export: the deployed recurrence has no window.
        num_channels: input channels.
        num_classes: output channels of the head.
        channels: output channels per block.
        subsampling: temporal decimation per block. The product is the output cadence in samples.
        num_coeffs: state space coefficients per block; times repeat this is the state width.
        repeat: how many times the coefficients are repeated into timescale bands.
        dropout: SpatialDropout1D rate after each block.

    Returns:
        A Keras model mapping (batch, input_length, num_channels) int16 to
        (batch, input_length // prod(subsampling), num_classes) logits.
    """
    inputs = Input(shape=(input_length, num_channels), dtype=tf.int16, name="input")
    features = Rescaling(1.0 / 2**15, 0.0, name="rescaling")(inputs)

    for index, (width, stride) in enumerate(zip(channels, subsampling)):
        features = kernelized_block(
            features,
            num_coeffs,
            width,
            subsampling=(stride if stride > 1 else None),
            add_batchnorm=True,
            relu_activation="ReLU",
            repeat=repeat,
            name=f"ssm_layer_{index}",
        )
        features = SpatialDropout1D(dropout, name=f"ssm_layer_{index}/dropout")(features)

    logits = kernelized_block(
        features,
        num_coeffs,
        num_classes,
        subsampling=False,
        add_batchnorm=False,
        relu_activation=False,
        repeat=repeat,
        name="ssm_layer_head",
    )
    return Model(inputs, logits, name="tenn_recurrent")


def print_conversion_summary(model, stateful):
    """Print both graphs' interfaces, the layer types after conversion, and the live state size.

    Args:
        model: the conv-mode training model.
        stateful: the same model after convert_to_stateful.
    """
    print(f"training graph : input {model.input_shape}, output {model.output_shape}, "
          f"{model.count_params():,} parameters")
    print(f"deployed graph : input {stateful.input_shape}, output {stateful.output_shape}, "
          f"{stateful.count_params():,} parameters")
    print("\nlayer types after conversion:")
    counts = Counter(layer.__class__.__name__ for layer in stateful.layers)
    for name, count in counts.most_common():
        print(f"  {name:<20} {count}")

    recurrent = [layer for layer in stateful.layers
                 if layer.__class__.__name__ == "StatefulRecurrent"]
    state_values = sum(64 * 2 for _ in recurrent)
    print(f"\n{len(recurrent)} recurrent layers x 64 states x 2 (real and imaginary) "
          f"= {state_values} values")
    print(f"live state carried between calls: {state_values * 2:,} bytes at 16 bits, "
          f"constant however long the stream runs")


def print_projection_footprint(quantized):
    """Print the size of the quantized model's int8 projection kernels, which dominate its weights.

    Args:
        quantized: the stateful model after quantizeml quantization.
    """
    projection_kernels = sum(
        int(np.prod(weight.shape)) for layer in quantized.layers
        if "StatefulProjection" in layer.__class__.__name__
        for weight in layer.weights if len(weight.shape) == 2
    )
    print(f"int8 projection kernels: {projection_kernels:,} weights, "
          f"so {projection_kernels:,} bytes ({projection_kernels / 1024:.1f} KiB) at one byte each")
    print("the projections are about 99 % of the deployed model; "
          "the recurrent matrices are the rest")


def map_to_pico(model_to_map, device, label):
    """Map a converted model onto a Pico device and report the outcome.

    Args:
        model_to_map: the model from cnn2snn.convert.
        device: the Akida device to map onto.
        label: a short name for this attempt, used in the printout.

    Returns:
        Dict of per-memory word occupancy when the mapping succeeds, otherwise None.
    """
    print(f"--- {label} ---")
    try:
        model_to_map.map(device, hw_only=True)
    except Exception as failure:
        print(f"REFUSED\n{failure}\n")
        return None
    occupancy = dict(zip(
        ("stsram_32b", "fsram_64b", "tsram_51b", "evsram_32b"),
        (int(words) for words in list(akida.compute_minimal_memory(model_to_map))[2:]),
    ))
    print(f"MAPPED, {len(model_to_map.sequences)} hardware sequence, occupancy {occupancy}\n")
    return occupancy


def pad_input_channels(source, num_channels):
    """Rebuild the model with a wider input and zero-pad the first projection's weights.

    The added channels are multiplied by zero, so the padded model computes exactly the same
    function as long as the extra channels are fed zeros.

    Args:
        source: the trained conv-mode model.
        num_channels: the wider input width, a power-of-two packed row for Pico.

    Returns:
        A conv-mode model with num_channels inputs and the same behaviour.
    """
    padded = build_tenns_r(source.input_shape[1], num_channels, NUM_CLASSES)
    for original, target in zip(source.weights, padded.weights):
        values = original.numpy()
        if values.shape != target.shape:
            widened = np.zeros(target.shape, dtype=values.dtype)
            widened[: values.shape[0]] = values
            values = widened
        target.assign(values)
    return padded


def pad_channels(streams, num_channels):
    """Zero-pad a batch of int16 streams up to the deploy channel count."""
    widened = np.zeros((*streams.shape[:-1], num_channels), dtype=streams.dtype)
    widened[..., : streams.shape[-1]] = streams
    return widened


def print_padding_check(model, padded_model, crops):
    """Print how far the zero-padded model's output is from the original's on the same crops.

    Args:
        model: the trained 12-channel conv-mode model.
        padded_model: the same model rebuilt by pad_input_channels.
        crops: list of (T, 12) int16 held-out crops to compare on.
    """
    check = np.stack(crops)
    difference = float(np.abs(
        np.asarray(model(check, training=False))
        - np.asarray(padded_model(pad_channels(check, DEPLOY_CHANNELS), training=False))
    ).max())
    print(f"12-channel and zero-padded 16-channel models differ by {difference:.1e} "
          f"on {check.shape[0]} held-out crops")
    print(f"parameters: {model.count_params():,} at 12 channels, "
          f"{padded_model.count_params():,} at 16")


def pico_ip_device(stsram=1, fsram=1, tsram=1, evsram=1):
    """Build a virtual Pico IP whose four SRAMs are multiples of the FPGA board's.

    The Pico IP is synthesised with configurable SRAM, so a model that overflows the board can still
    be legal IP. The mapper remains the authority on whether a configuration actually covers it.

    Args:
        stsram: multiplier on the state memory.
        fsram: multiplier on the weight memory.
        tsram: multiplier on the descriptor memory.
        evsram: multiplier on the event memory.

    Returns:
        An akida.Device with the scaled memory configuration.
    """
    size = akida.NP.SramSize(
        FPGA_SRAM["stsram_32b"] * stsram,
        FPGA_SRAM["fsram_64b"] * fsram,
        FPGA_SRAM["tsram_51b"] * tsram,
        FPGA_SRAM["evsram_32b"] * evsram,
    )
    # include_hrc=False matters: create_device defaults it to True, and no real Pico has an HRC.
    return akida.create_device(1, 0, include_hrc=False, hw_version=akida.Pico_FPGA,
                               sram_size=size)
