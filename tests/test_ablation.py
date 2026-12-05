"""The ablation variants of scripts/ablation.py change exactly the genes they claim to change (Decision 17)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import ablation  # noqa: E402
import controller  # noqa: E402
import layout  # noqa: E402
import morphpolicy  # noqa: E402


@pytest.fixture(scope="module")
def x():
    """A submitted-like chromosome: steering controller + a non-zero random-feature read-out."""
    rng = np.random.default_rng(0)
    base = morphpolicy.random_feature_chromosome(controller.steering_chromosome(theta=0.3), seed=1, smooth=True)
    params = np.concatenate([rng.normal(0, 0.1, 38), [controller.SWITCH_GAIN, controller.SWITCH_GAIN * 0.3]])
    return morphpolicy.apply(base, params)


def changed(a, b):
    return set(np.flatnonzero(a != b))


def test_full_solution_is_unchanged(x):
    assert np.array_equal(ablation.variant(x, "full solution"), x)


def test_readout_off_touches_only_the_readout(x):
    y = ablation.variant(x, "morph read-out off")
    assert np.all(layout.get_block(y, "w_out")[0, morphpolicy.FREE] == 0)
    assert controller.read_theta(y) == controller.read_theta(x)
    assert len(changed(x, y)) == 38


@pytest.mark.parametrize("name, sign", [("never morph", -1), ("morph whenever allowed", 1)])
def test_morph_always_or_never(x, name, sign):
    y = ablation.variant(x, name)
    # out[0] = w.h[FREE] - 10 e + b with e in [0, 1], |h| <= 1: the bias decides the sign alone
    assert sign * layout.get_block(y, "b_out")[0] > controller.SWITCH_GAIN + 1
    assert np.all(layout.get_block(y, "w_out")[0, morphpolicy.FREE] == 0)


def test_gain_and_forms(x):
    assert controller.read_gain(ablation.variant(x, "gain x2")) == pytest.approx(2 * controller.read_gain(x))
    assert controller.read_gain(ablation.variant(x, "gain x0.5")) == pytest.approx(0.5 * controller.read_gain(x))
    assert np.all(layout.masks(ablation.variant(x, "all-ones forms")) == 1)
    assert controller.read_theta(ablation.variant(x, "theta from the GA")) == pytest.approx(0.35)


def test_unknown_variant_is_an_error(x):
    with pytest.raises(ValueError):
        ablation.variant(x, "no such variant")
