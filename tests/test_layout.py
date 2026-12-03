"""Our chromosome layout must agree exactly with how the official code reads the chromosome."""

import importlib

import numpy as np
import pytest

import esa_problem
import layout


@pytest.fixture(scope="module")
def official():
    esa_problem.load_udp("morphing-rovers")          # makes sure data + code are in place
    return importlib.import_module("official.morphing-rovers")


def test_sizes_match_the_official_constants(official):
    assert layout.CHROMOSOME_SIZE == 19133
    assert layout.NUM_BIASES == official.NUM_BIASES == 146
    assert layout.NUM_WEIGHTS == official.NUM_WEIGHTS == 18496
    assert layout.MASK_CENTRES == official.MASK_CENTRES


def test_every_block_lands_in_the_right_layer(official):
    rng = np.random.default_rng(0)
    x = rng.uniform(-1, 1, layout.CHROMOSOME_SIZE)
    x[layout.INDEX["hyper"][0]:] = [0, 1, 2, 3, 4, 5, 2]
    net = official.Rover(x).Control
    layers = {
        "b_h1": net.inp.bias, "b_conv1": net.conv.bias, "b_conv2": net.conv2.bias,
        "b_h2": net.lin3.bias, "b_h3": net.lin4.bias, "b_out": net.output.bias,
        "w_h1": net.inp.weight, "w_conv1": net.conv.weight, "w_conv2": net.conv2.weight,
        "w_conv_h2": net.lin2.weight, "w_h1_h2": net.lin3.weight, "w_h2_h3": net.lin4.weight,
        "w_h3_h3": net.recurr.weight, "w_out": net.output.weight,
    }
    for name, param in layers.items():
        np.testing.assert_allclose(param.numpy(), layout.get_block(x, name), rtol=1e-6, err_msg=name)
    np.testing.assert_allclose(official.Rover(x).form_masks.numpy(), layout.masks(x), rtol=1e-6)


def test_zeros_is_inside_the_bounds():
    udp = esa_problem.load_udp("morphing-rovers")
    lower, upper = map(np.array, udp.get_bounds())
    x = layout.zeros()
    assert np.all(lower <= x) and np.all(x <= upper)
    assert np.array_equal(layout.clip_to_bounds(x * 1000, lower, upper) <= upper, np.ones_like(x, bool))
