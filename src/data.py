"""Synthetic image like data for the annotator.

We avoid any download. Each "image" is a flat feature vector drawn from a class
conditional Gaussian. Classes have distinct means so a linear model can learn
them, while overlapping tails create genuinely ambiguous cases. Those ambiguous
cases are what the confidence gate should send to human review.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Dataset:
    """A simple container for features and integer labels."""

    x: np.ndarray  # shape (n, d), float32
    y: np.ndarray  # shape (n,), int64

    def __len__(self) -> int:
        return int(self.x.shape[0])


def make_dataset(
    n_per_class: int = 200,
    n_classes: int = 3,
    dim: int = 16,
    separation: float = 2.5,
    noise: float = 1.0,
    seed: int = 0,
) -> Dataset:
    """Generate a class conditional Gaussian dataset.

    Args:
        n_per_class: samples drawn per class.
        n_classes: number of classes.
        dim: feature dimensionality (a stand in for flattened image features).
        separation: distance between class mean centers. Larger means easier.
        noise: standard deviation of the per sample Gaussian noise.
        seed: random seed for reproducibility.

    Returns:
        A Dataset with shuffled samples.
    """
    if n_classes < 2:
        raise ValueError("n_classes must be at least 2")
    if dim < n_classes:
        raise ValueError("dim must be at least n_classes for distinct means")

    rng = np.random.default_rng(seed)

    # Place each class mean along its own axis so centers are equidistant.
    means = np.zeros((n_classes, dim), dtype=np.float64)
    for c in range(n_classes):
        means[c, c] = separation

    xs = []
    ys = []
    for c in range(n_classes):
        pts = rng.normal(loc=means[c], scale=noise, size=(n_per_class, dim))
        xs.append(pts)
        ys.append(np.full(n_per_class, c, dtype=np.int64))

    x = np.concatenate(xs, axis=0).astype(np.float32)
    y = np.concatenate(ys, axis=0)

    perm = rng.permutation(len(y))
    return Dataset(x=x[perm], y=y[perm])
