"""Property checks for the confidence scorers."""

import numpy as np
import pytest

from src.confidence import entropy_confidence, margin_confidence


def test_margin_peaked_is_confident():
    peaked = np.array([[0.95, 0.03, 0.02]])
    flat = np.array([[1 / 3, 1 / 3, 1 / 3]])
    assert margin_confidence(peaked)[0] > 0.8
    assert margin_confidence(flat)[0] == pytest.approx(0.0, abs=1e-9)


def test_entropy_peaked_is_confident():
    peaked = np.array([[0.98, 0.01, 0.01]])
    flat = np.array([[1 / 3, 1 / 3, 1 / 3]])
    assert entropy_confidence(peaked)[0] > 0.8
    assert entropy_confidence(flat)[0] == pytest.approx(0.0, abs=1e-9)


def test_confidence_in_unit_interval():
    rng = np.random.default_rng(1)
    logits = rng.normal(size=(50, 4))
    proba = np.exp(logits)
    proba /= proba.sum(axis=1, keepdims=True)
    for scorer in (margin_confidence, entropy_confidence):
        c = scorer(proba)
        assert c.shape == (50,)
        assert np.all(c >= 0.0)
        assert np.all(c <= 1.0)


def test_confidence_monotone_with_sharpness():
    # As a two class distribution sharpens, both scorers should not decrease.
    ps = np.linspace(0.5, 0.99, 20)
    proba = np.stack([ps, 1 - ps], axis=1)
    for scorer in (margin_confidence, entropy_confidence):
        c = scorer(proba)
        assert np.all(np.diff(c) >= -1e-9)


def test_single_vector_input():
    c = margin_confidence(np.array([0.7, 0.2, 0.1]))
    assert c.shape == (1,)
