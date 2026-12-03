"""The random-feature morph policy must reduce to the threshold policy and use terrain-only features."""

import importlib

import numpy as np
import pytest
import torch

import controller
import esa_problem
import fastsim
import morphpolicy


@pytest.fixture(scope="module")
def official():
    esa_problem.load_udp("morphing-rovers")
    return importlib.import_module("official.morphing-rovers")


def test_zero_readout_equals_threshold_policy_on_tracks():
    rng = np.random.default_rng(0)
    v = rng.uniform(0.12, 1.0, (4, 500))
    for theta in [0.3, 0.6]:
        a = np.full(500, 10 * theta)                    # w = 0, b = 10 theta, c = 10
        assert morphpolicy.run_track(v, 499.0, a, 10.0) == fastsim.run_track(v, 499.0, theta)


def test_features_ignore_the_state_and_steering_is_unchanged(official):
    x0 = controller.steering_chromosome(theta=0.4)
    x = morphpolicy.random_feature_chromosome(x0, seed=1)
    net = official.Rover(x).Control
    view = torch.rand(1, 1, 89, 89) * 0.2 - 0.1
    s1 = torch.Tensor([[0.2, 0.5, 0.1, 0.8, 0.3, 1, 0, 0, 0]])
    s2 = torch.Tensor([[0.9, 0.0, -0.4, 0.2, -0.1, 0, 0, 1, 0]])
    _, turn1, h1 = net(view, s1, torch.zeros(1, 40))
    _, turn2, h2 = net(view, s2, torch.zeros(1, 40))
    assert torch.allclose(h1[:, 2:], h2[:, 2:])                   # features depend on terrain only
    ref = official.Rover(x0).Control
    assert torch.allclose(turn1, ref(view, s1, torch.zeros(1, 40))[1], atol=1e-6)   # steering untouched


def test_apply_writes_the_readout_into_the_morph_output(official):
    x = morphpolicy.random_feature_chromosome(controller.steering_chromosome(theta=0.4), seed=2)
    params = np.random.default_rng(3).normal(0, 1, 40)
    y = morphpolicy.apply(x, params)
    net = official.Rover(y).Control
    view = torch.rand(1, 1, 89, 89) * 0.2 - 0.1
    state = torch.Tensor([[0.35, 0.0, 0.1, 0.8, 0.3, 1, 0, 0, 0]])
    mode, _, h3 = net(view, state, torch.zeros(1, 40))
    phi = morphpolicy.features(x, view[0].numpy())[0]
    expected = phi @ params[:38] - params[38] * 0.35 + params[39]
    assert float(mode[0]) == pytest.approx(expected, abs=1e-4)
