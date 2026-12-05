"""Where every parameter lives inside the 19 133-long chromosome.

The official code (official/morphing-rovers.py) reads the chromosome in this order:

    [ 4 masks of 11x11 ]  [ 146 biases ]  [ 18 496 weights ]  [ 7 integers ]
           484                 146              18 496              7

Biases and weights are stored in the order in which PyTorch registers the layers of
`Controller` (inp, conv, conv2, lin2, lin3, lin4, recurr, output). This module turns that
order into named blocks, so the rest of our code can say  set_block(x, "w_out", ...)  instead
of computing indices by hand.

Note: in the official code the 7 integers are used as
    [pool1, pool2, act_conv1, act_h1, act_conv2, act_h2, act_h3]
(the challenge web page lists the activations in a different order; the code is what counts).
"""

from __future__ import annotations

import numpy as np

MASK_SIZE = 11
NUM_MODES = 4
NUM_MASK_PARAMS = NUM_MODES * MASK_SIZE * MASK_SIZE          # 484
STATE_SIZE = NUM_MODES + 5                                    # 9 inputs (see Rover.update_rover_state)
HIDDEN = 40

# (name, shape) in the exact order of the chromosome.
BIAS_BLOCKS = [
    ("b_h1", (HIDDEN,)),          # inp:    state -> h1
    ("b_conv1", (8,)),            # conv:   terrain -> 8 feature maps
    ("b_conv2", (16,)),           # conv2:  8 -> 16 feature maps
    ("b_h2", (HIDDEN,)),          # lin3:   h1 -> h2 (lin2 has no bias)
    ("b_h3", (HIDDEN,)),          # lin4:   h2 -> h3 (recurr has no bias)
    ("b_out", (2,)),              # output: h3 -> [mode command, angle command]
]
WEIGHT_BLOCKS = [
    ("w_h1", (HIDDEN, STATE_SIZE)),
    ("w_conv1", (8, 1, 11, 11)),
    ("w_conv2", (16, 8, 4, 4)),
    ("w_conv_h2", (HIDDEN, 256)),
    ("w_h1_h2", (HIDDEN, HIDDEN)),
    ("w_h2_h3", (HIDDEN, HIDDEN)),
    ("w_h3_h3", (HIDDEN, HIDDEN)),
    ("w_out", (2, HIDDEN)),
]
HYPER_NAMES = ["pool1", "pool2", "act_conv1", "act_h1", "act_conv2", "act_h2", "act_h3"]

# Activation ids understood by the official code.
SIGMOID, HARD_SIGMOID, TANH, HARD_TANH, SOFTSIGN, SOFTPLUS, RELU = range(7)
MAX_POOL, AVG_POOL = 0, 1


def _build_index() -> tuple[dict[str, tuple[int, int, tuple]], int]:
    """Compute (start, end, shape) for every named block. Runs once at import time: O(number of blocks)."""
    index = {}
    pos = 0
    for m in range(NUM_MODES):
        size = MASK_SIZE * MASK_SIZE
        index[f"mask{m}"] = (pos, pos + size, (MASK_SIZE, MASK_SIZE))
        pos += size
    for name, shape in BIAS_BLOCKS + WEIGHT_BLOCKS:
        size = int(np.prod(shape))
        index[name] = (pos, pos + size, shape)
        pos += size
    index["hyper"] = (pos, pos + len(HYPER_NAMES), (len(HYPER_NAMES),))
    pos += len(HYPER_NAMES)
    return index, pos


INDEX, CHROMOSOME_SIZE = _build_index()
NUM_BIASES = sum(int(np.prod(s)) for _, s in BIAS_BLOCKS)        # 146
NUM_WEIGHTS = sum(int(np.prod(s)) for _, s in WEIGHT_BLOCKS)     # 18 496
MASK_CENTRES = [INDEX[f"mask{m}"][0] + (MASK_SIZE * MASK_SIZE) // 2 for m in range(NUM_MODES)]
MASK_BOUND = 100.0      # official bounds of every mask value: [-100, 100]
CENTRE_MIN = 1e-16      # the centre value of a mask must be > 0 (official lower bound)


def clip_masks(forms) -> np.ndarray:
    """Copy of (k, 11, 11) masks (or one 11x11 mask) inside the official bounds: values in [-100, 100],
    centre > 0. Every search step that changes masks goes through here."""
    out = np.clip(np.asarray(forms, dtype=float), -MASK_BOUND, MASK_BOUND)
    out[..., MASK_SIZE // 2, MASK_SIZE // 2] = np.maximum(out[..., MASK_SIZE // 2, MASK_SIZE // 2], CENTRE_MIN)
    return out


def zeros() -> np.ndarray:
    """An all-zero chromosome with valid hyper-parameters (max pooling, sigmoid everywhere)."""
    x = np.zeros(CHROMOSOME_SIZE)
    for c in MASK_CENTRES:          # mask centres must be >= CENTRE_MIN
        x[c] = 1.0
    return x


def get_block(x, name: str) -> np.ndarray:
    """View of one named block, reshaped to its original shape (writes go back into x)."""
    start, end, shape = INDEX[name]
    return np.asarray(x)[start:end].reshape(shape)


def set_block(x: np.ndarray, name: str, values) -> None:
    """Copy `values` into the named block of x (shape must match)."""
    start, end, shape = INDEX[name]
    x[start:end] = np.asarray(values, dtype=float).reshape(-1)


def masks(x) -> np.ndarray:
    """The 4 rover-form masks as an array of shape (4, 11, 11)."""
    return np.asarray(x)[:NUM_MASK_PARAMS].reshape(NUM_MODES, MASK_SIZE, MASK_SIZE)


def set_masks(x: np.ndarray, forms) -> None:
    """Write 4 masks of shape (4, 11, 11) into the mask genes of x (in place)."""
    x[:NUM_MASK_PARAMS] = np.asarray(forms, dtype=float).reshape(-1)


def set_hyper(x: np.ndarray, **values: int) -> None:
    """Set integer hyper-parameters by name, e.g. set_hyper(x, act_h3=HARD_TANH)."""
    start = INDEX["hyper"][0]
    for name, value in values.items():
        x[start + HYPER_NAMES.index(name)] = int(value)


def clip_to_bounds(x: np.ndarray, lower, upper) -> np.ndarray:
    """Project x into the official bounds and round the integer genes. O(n)."""
    y = np.clip(np.asarray(x, dtype=float), lower, upper)
    start = INDEX["hyper"][0]
    y[start:] = np.round(y[start:])
    return y
