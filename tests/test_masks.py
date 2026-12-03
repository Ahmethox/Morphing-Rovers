"""Mask design: the vectorised velocity must equal the official one; the search must never get worse."""

import importlib

import numpy as np
import pytest
import torch

import esa_problem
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
