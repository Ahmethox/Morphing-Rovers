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

The mode command out[0] decides when to morph (the rover then takes the form that is fastest on the
terrain under it). Two policies:
  * theta = None: out[0] = mode_bias > 0, i.e. morph whenever the cooldown allows it ("greedy");
  * theta in (0, 1]: a second wire carries s[0] = efficiency of the previous step and
        out[0] = SWITCH_GAIN * (theta - efficiency),
    so the rover only morphs when its current form is slower than theta. This avoids spending the
    8-step cooldown on short terrain changes (see fastsim.py, which models exactly this rule).

All terrain (convolution) weights are 0, so the terrain does not influence the steering here;
the optimisers in algorithms.py are free to change that.
"""

from __future__ import annotations

import numpy as np

import layout

STATE_EFFICIENCY = 0      # index of the previous velocity factor in the state vector s
STATE_ANGLE = 2           # index of angle_to_target/pi in the state vector s
WIRE = 0                  # hidden neuron that carries the angle in every layer
WIRE_EFF = 1              # hidden neuron that carries the efficiency in every layer
SWITCH_GAIN = 10.0
STATE_DISTANCE = 3        # index of distance_to_target / original_distance in the state vector s
WIRE_NEAR = 2             # free layer-1 neuron used by add_terminal_offset ("close to the sample")
WIRE_NEAR_MORPH = 3       # free layer-1 neuron used by add_endgame_threshold
NEAR_SHARPNESS = 100.0    # largest weight the official bounds allow: the switch takes 2 % of the distance


def steering_chromosome(forms=None, gain: float = 4.0, mode_bias: float = 1.0,
                        theta: float | None = None) -> np.ndarray:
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
    if theta is None:
        layout.get_block(x, "b_out")[0] = mode_bias           # out[0] > 0  -> always allowed to morph
    else:
        layout.get_block(x, "w_h1")[WIRE_EFF, STATE_EFFICIENCY] = 1.0      # h1[1] = efficiency
        layout.get_block(x, "w_h1_h2")[WIRE_EFF, WIRE_EFF] = 1.0
        layout.get_block(x, "w_h2_h3")[WIRE_EFF, WIRE_EFF] = 1.0
        layout.get_block(x, "w_out")[0, WIRE_EFF] = -SWITCH_GAIN
        layout.get_block(x, "b_out")[0] = SWITCH_GAIN * theta              # out[0] = 10 (theta - eff)
    return x


def add_terminal_offset(x, radius: float, offset_deg: float) -> np.ndarray:
    """Copy of x whose rover aims `offset_deg` degrees beside the sample once it is close to it.

    "Close" means relative distance d/d0 < radius (d0 = distance at the start). A free layer-1 neuron computes

        near = hardtanh(K * (radius - d/d0))          = -1 far away, +1 close, a ramp over 2/K in between

    and it is added onto the angle wire of layer 2:  h2[0] = angle/pi + c * (near + 1) / 2  with c = offset/180.
    The proportional controller drives out[1] = gain * h2[0] to 0, so close to the sample the rover holds the
    target at offset_deg beside its heading and arrives on a curve instead of a straight line (terminal
    guidance). Far from the sample nothing changes. Time O(n) for the copy, space O(n).
    """
    return _add_near_term(x, WIRE_NEAR, radius, WIRE, offset_deg / 180.0)


def add_endgame_threshold(x, radius: float, delta: float) -> np.ndarray:
    """Copy of x whose morph threshold drops from theta to theta - delta once the rover is close to the sample.

    Same "near" signal as add_terminal_offset (own free neuron, d/d0 < radius), added onto the efficiency wire:
    h2[1] = v_prev + delta * (near + 1)/2, so out[0] = 10 (theta - h2[1]) and the rover morphs close to the
    sample only if v_prev < theta - delta. delta > 0: fewer form changes at the end of the route, where the
    8-step cooldown may cost more than the new form can still gain. Time O(n) for the copy, space O(n).
    """
    return _add_near_term(x, WIRE_NEAR_MORPH, radius, WIRE_EFF, delta)


def _add_near_term(x, neuron: int, radius: float, wire: int, c: float) -> np.ndarray:
    """Copy of x where free layer-1 `neuron` computes near = hardtanh(K (radius - d/d0)) and layer-2 `wire`
    gets + c (near + 1)/2: 0 far from the sample, c close to it (a ramp over 2/K of the start distance)."""
    x = np.array(x, dtype=float, copy=True)
    layout.get_block(x, "w_h1")[neuron, STATE_DISTANCE] = -NEAR_SHARPNESS
    layout.get_block(x, "b_h1")[neuron] = NEAR_SHARPNESS * radius
    layout.get_block(x, "w_h1_h2")[wire, neuron] = c / 2
    layout.get_block(x, "b_h2")[wire] = c / 2
    return x


# --- the "masks + theta" search space (485 genes) shared by the fast-simulator and trust-region searches ----
SHAPE_GENES = 4 * 11 * 11 + 1             # 484 mask values, then theta


def read_theta(x) -> float:
    """Morph threshold theta of a chromosome built by steering_chromosome (b_out[0] = SWITCH_GAIN * theta)."""
    return float(layout.get_block(x, "b_out")[0] / SWITCH_GAIN)


def read_gain(x) -> float:
    """Steering gain of a chromosome built by steering_chromosome (weight of the angle wire into out[1])."""
    return float(layout.get_block(x, "w_out")[1, WIRE])


def shape_vector(x) -> np.ndarray:
    """z = (484 mask values, theta) of a chromosome."""
    return np.append(layout.masks(x).reshape(-1), read_theta(x))


def shape_bounds() -> tuple[np.ndarray, np.ndarray]:
    """Official mask bounds [-100, 100] (centre value > 0) and theta in [0, 1]."""
    lower, upper = np.full(SHAPE_GENES, -layout.MASK_BOUND), np.full(SHAPE_GENES, layout.MASK_BOUND)
    lower[layout.MASK_CENTRES] = layout.CENTRE_MIN
    lower[-1], upper[-1] = 0.0, 1.0
    return lower, upper


def shape_forms(z) -> np.ndarray:
    """The 4 masks (4, 11, 11) of a shape vector."""
    return np.asarray(z[:SHAPE_GENES - 1]).reshape(4, 11, 11)


def shape_chromosome(z, gain: float = 4.0) -> np.ndarray:
    """Steering chromosome with the masks and theta of shape vector z."""
    return steering_chromosome(forms=shape_forms(z), gain=gain, theta=float(z[-1]))
