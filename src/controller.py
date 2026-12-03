"""Hand-designed controller: write weights into the neural network so it steers straight to the target.

How the official network computes the steering command (see Controller.forward):

    h1  = act_h1( W_h1 . s + b_h1 )                    s[2] = angle_to_target / pi   in [-1, 1]
    h2  = act_h2( W_conv_h2 . conv(terrain) + W_h1_h2 . h1 + b_h2 )
    h3  = act_h3( W_h2_h3 . h2 + W_h3_h3 . h3_previous + b_h3 )
    out = W_out . h3 + b_out
    omega = clamp(out[1], -1, 1) * pi/4                 (turn per time step)

With Hard-Tanh activations (identity on [-1, 1]) and one "wire" neuron in every layer we get

    out[1] = gain * angle_to_target / pi

so omega = clamp(gain/pi * angle, -1, 1) * pi/4. With gain = 4 the rover turns exactly by the
angle error (at most 45 degrees per step): a proportional controller with no overshoot.

The mode command out[0] is just a constant bias: if it is > 0 the rover asks, whenever the cooldown
allows it, to switch to the form that is fastest on the terrain under it ("greedy morphing").

All terrain (convolution) weights are 0, so the terrain does not influence the steering here;
the optimisers in algorithms.py are free to change that.
"""

from __future__ import annotations

import numpy as np

import layout

STATE_ANGLE = 2           # index of angle_to_target/pi in the state vector s
WIRE = 0                  # which hidden neuron carries the signal in every layer


def steering_chromosome(forms=None, gain: float = 4.0, mode_bias: float = 1.0) -> np.ndarray:
    """A full chromosome: given masks (or all-ones masks) + the straight-to-target controller.

    Time O(n) with n = 19 133 (one pass to build the vector), space O(n).
    """
    x = layout.zeros()
    if forms is None:
        forms = np.ones((layout.NUM_MODES, layout.MASK_SIZE, layout.MASK_SIZE))
    layout.set_masks(x, forms)

    layout.set_hyper(x, pool1=layout.MAX_POOL, pool2=layout.MAX_POOL,
                     act_conv1=layout.HARD_TANH, act_h1=layout.HARD_TANH, act_conv2=layout.HARD_TANH,
                     act_h2=layout.HARD_TANH, act_h3=layout.HARD_TANH)

    layout.get_block(x, "w_h1")[WIRE, STATE_ANGLE] = 1.0      # h1[0] = angle/pi
    layout.get_block(x, "w_h1_h2")[WIRE, WIRE] = 1.0          # h2[0] = h1[0]
    layout.get_block(x, "w_h2_h3")[WIRE, WIRE] = 1.0          # h3[0] = h2[0]
    layout.get_block(x, "w_out")[1, WIRE] = gain              # out[1] = gain * angle/pi
    layout.get_block(x, "b_out")[0] = mode_bias               # out[0] > 0  -> always allowed to morph
    return x
