"""DAgger building blocks (Decision 8): the oracle, the training targets and the masked Adam training."""

import numpy as np
import pytest

import controller
import imitation
import layout

PATH = np.array([[t, 0.0] for t in range(101)], dtype=float)        # straight path along +x


def test_oracle_heading_looks_ahead_along_the_path():
    assert imitation.oracle_heading(np.array([0.0, 0.0]), PATH) == pytest.approx(0.0)
    assert imitation.oracle_heading(np.array([95.0, 0.0]), PATH) == pytest.approx(0.0)    # end: last point
    # 30 px beside the path every path point is >= 30 px away, so the closest one is the target
    assert imitation.oracle_heading(np.array([0.0, 30.0]), PATH) == pytest.approx(-np.pi / 2)
    # 10 px beside the start: target (sqrt(30^2 - 10^2), 0) = (28.28, 0)
    expected = np.arctan2(-10.0, np.ceil(np.sqrt(30 ** 2 - 10 ** 2)))
    assert imitation.oracle_heading(np.array([0.0, 10.0]), PATH) == pytest.approx(expected)


def test_turn_target_is_the_angle_error_in_units_of_45_degrees_clipped():
    p = np.array([0.0, 0.0])
    assert imitation.turn_target(p, -np.pi / 8, PATH) == pytest.approx(0.5)
    assert imitation.turn_target(p, np.pi / 8, PATH) == pytest.approx(-0.5)
    assert imitation.turn_target(p, -np.pi / 2, PATH) == 1.0                        # clipped
    assert imitation.turn_target(p, 3.0, PATH) == -1.0                              # wraps to -3.0 -> clipped


def test_prepare_keeps_the_wires():
    x = controller.steering_chromosome(theta=0.4)
    y = imitation.prepare(x, seed=1)
    for name in ["w_conv_h2", "w_h1_h2", "w_h2_h3", "w_h1"]:
        assert np.array_equal(layout.get_block(y, name)[:imitation.FROZEN],
                              layout.get_block(x, name)[:imitation.FROZEN])
        assert np.any(layout.get_block(y, name)[imitation.FROZEN:] != 0)          # free part initialised
    assert np.array_equal(layout.get_block(y, "w_out")[0], layout.get_block(x, "w_out")[0])   # morph row


def test_training_lowers_the_loss_and_never_touches_frozen_weights():
    rng = np.random.default_rng(0)
    n = 32
    views = rng.normal(0, 0.05, (n, 89, 89)).astype(np.float32)
    states = rng.uniform(-1, 1, (n, 9)).astype(np.float32)
    targets = np.clip(states[:, 2] * 4 + 0.3 * np.sign(views[:, 44, 50]), -1, 1).astype(np.float32)
    x = imitation.prepare(controller.steering_chromosome(theta=0.4), seed=0)
    log = []
    y = imitation.train(x, (views, states, targets), epochs=3, lr=3e-3, batch=16, log=log.append)
    mse = [float(m.split("mse ")[1]) for m in log]
    assert mse[-1] < mse[0]
    for name in ["w_h1", "w_h2_h3", "w_conv_h2"]:
        assert np.allclose(layout.get_block(y, name)[:imitation.FROZEN],
                           layout.get_block(x, name)[:imitation.FROZEN])
    assert np.allclose(layout.get_block(y, "w_out")[0], layout.get_block(x, "w_out")[0])
    assert np.allclose(layout.get_block(y, "w_out")[1, :imitation.FROZEN],
                       layout.get_block(x, "w_out")[1, :imitation.FROZEN])
    assert np.allclose(layout.get_block(y, "w_h3_h3"), layout.get_block(x, "w_h3_h3"))   # no memory learnt
