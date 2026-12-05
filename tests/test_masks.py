"""Mask design: the vectorised velocity must equal the official one; the search must never get worse."""

import importlib

import numpy as np
import pytest
import torch

import esa_problem
import layout
import masks


@pytest.fixture(scope="module")
def official():
    esa_problem.load_udp("morphing-rovers")
    return importlib.import_module("official.morphing-rovers")


def _random_patches(n, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.normal(0, 5, (n, 11, 11)) + 1
    p[:, 5, 5] = 1.0                      # like the official mode_view: centre height is 1
    return p


def test_velocity_matrix_equals_official_velocity_function(official):
    forms = _random_patches(4, seed=1)
    patches = _random_patches(20, seed=2)
    v = masks.velocity_matrix(forms, patches)
    for i in range(4):
        for j in range(20):
            ref = float(official.velocity_function(torch.Tensor(forms[i]), torch.Tensor(patches[j])))
            assert v[i, j] == pytest.approx(ref, abs=1e-5)


def test_identical_form_and_patch_give_full_speed():
    p = _random_patches(3)
    assert np.allclose(np.diag(masks.velocity_matrix(p, p)), 1.0)


def test_kmeans_beats_its_seed_and_refinement_never_gets_worse():
    patches = np.concatenate([_random_patches(60, s) * (s + 1) for s in range(3)])
    forms, history = masks.velocity_kmeans(patches, k=4, seed=0)
    assert forms.shape == (4, 11, 11)
    assert history[-1] <= history[0]
    refined, hist = masks.refine_es(forms, patches, iterations=50)
    assert all(b <= a for a, b in zip(hist, hist[1:]))
    assert np.all(refined[:, 5, 5] >= 1e-16) and np.all(np.abs(refined) <= 100)


def test_refine_es_equals_the_plain_one_fifth_rule_loop():
    """refine_es runs on optimizers.one_plus_one_es; it must give exactly what the plain loop gives."""
    rng = np.random.default_rng(5)
    patches, forms = rng.normal(1, 3, (200, 11, 11)), rng.normal(1, 3, (4, 11, 11))
    # reference: the hand-written (1+1)-ES loop refine_es used before the refactor
    r = np.random.default_rng(7)
    best, best_cost, sigma = forms.copy(), masks.surrogate_cost(forms, patches), 0.5
    history = [best_cost]
    for _ in range(300):
        child = layout.clip_masks(best + sigma * r.standard_normal(best.shape))
        cost = masks.surrogate_cost(child, patches)
        if cost <= best_cost:
            best, best_cost, sigma = child, cost, sigma * 1.5 ** 0.25
        else:
            sigma *= 1.5 ** (-1 / 16)
        history.append(best_cost)
    refined, hist = masks.refine_es(forms, patches, iterations=300, sigma=0.5, seed=7)
    assert np.array_equal(refined, best)
    assert np.allclose(hist, history)
