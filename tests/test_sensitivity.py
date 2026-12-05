"""scripts/sensitivity.py moves exactly one parameter along its line and leaves the chromosome otherwise unchanged."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import sensitivity  # noqa: E402
import controller  # noqa: E402
import layout  # noqa: E402


@pytest.fixture(scope="module")
def x():
    return controller.steering_chromosome(theta=0.3, gain=4.0)


def test_theta_line(x):
    y = sensitivity.with_theta(x, 0.37)
    assert controller.read_theta(y) == pytest.approx(0.37)
    assert controller.read_gain(y) == controller.read_gain(x)
    assert np.count_nonzero(y != x) == 1
    assert np.array_equal(sensitivity.with_theta(x, controller.read_theta(x)), x)


def test_gain_line(x):
    y = sensitivity.with_gain(x, 5.5)
    assert controller.read_gain(y) == 5.5
    assert controller.read_theta(y) == controller.read_theta(x)
    assert np.count_nonzero(y != x) == 1


def test_scale_line_changes_one_mask_only(x):
    y = sensitivity.with_scale(x, 2, 1.03)
    before, after = layout.masks(x), layout.masks(y)
    assert np.allclose(after[2], np.clip(before[2] * 1.03, -100, 100))
    assert np.array_equal(np.delete(after, 2, axis=0), np.delete(before, 2, axis=0))
    assert controller.read_theta(y) == controller.read_theta(x) and controller.read_gain(y) == controller.read_gain(x)
