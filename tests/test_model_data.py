"""Sanity checks for the synthetic data and the model wrapper."""

import numpy as np
import pytest

from src.data import make_dataset
from src.model import LinearClassifier, softmax


def test_dataset_shapes_and_labels():
    ds = make_dataset(n_per_class=50, n_classes=3, dim=8, seed=3)
    assert ds.x.shape == (150, 8)
    assert ds.y.shape == (150,)
    assert set(np.unique(ds.y).tolist()) == {0, 1, 2}
    assert ds.x.dtype == np.float32


def test_dataset_is_reproducible():
    a = make_dataset(seed=7)
    b = make_dataset(seed=7)
    assert np.array_equal(a.x, b.x)
    assert np.array_equal(a.y, b.y)


def test_softmax_rows_sum_to_one():
    logits = np.array([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]])
    p = softmax(logits)
    assert np.allclose(p.sum(axis=1), 1.0)
    assert np.all(p >= 0.0)


def test_model_learns_separable_data():
    train = make_dataset(n_per_class=200, n_classes=3, dim=16, seed=0)
    test = make_dataset(n_per_class=200, n_classes=3, dim=16, seed=1)
    model = LinearClassifier(dim=16, n_classes=3, seed=0)
    model.fit(train.x, train.y, epochs=200)
    acc = float((model.predict(test.x) == test.y).mean())
    # Well separated Gaussians: a linear model should clear this easily.
    assert acc > 0.8


def test_predict_proba_shape_and_normalization():
    train = make_dataset(n_per_class=40, n_classes=4, dim=8, seed=2)
    model = LinearClassifier(dim=8, n_classes=4, seed=2).fit(train.x, train.y, epochs=50)
    p = model.predict_proba(train.x[:5])
    assert p.shape == (5, 4)
    assert np.allclose(p.sum(axis=1), 1.0)


def test_predict_before_fit_raises():
    model = LinearClassifier(dim=4, n_classes=2)
    with pytest.raises(RuntimeError):
        model.predict_proba(np.zeros((1, 4)))
