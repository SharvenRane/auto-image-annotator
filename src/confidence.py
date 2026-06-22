"""Confidence scoring from a probability distribution.

Two scorers are provided. Both return a value in the interval [0, 1] where
higher means more confident. The annotator uses one of them to decide whether a
prediction is trustworthy enough to accept automatically.
"""

from __future__ import annotations

import numpy as np


def margin_confidence(proba: np.ndarray) -> np.ndarray:
    """Top one minus top two margin.

    The gap between the most likely and second most likely class. A wide gap
    means the model strongly prefers one class. The raw margin already lives in
    [0, 1] for a probability vector, so no rescaling is needed.

    Args:
        proba: array of shape (n, n_classes) or (n_classes,).

    Returns:
        Array of confidences of shape (n,). A single vector yields shape (1,).
    """
    p = np.atleast_2d(np.asarray(proba, dtype=np.float64))
    if p.shape[1] < 2:
        raise ValueError("need at least two classes to compute a margin")
    part = np.partition(p, -2, axis=1)
    top1 = part[:, -1]
    top2 = part[:, -2]
    return np.clip(top1 - top2, 0.0, 1.0)


def entropy_confidence(proba: np.ndarray) -> np.ndarray:
    """One minus normalized Shannon entropy.

    A peaked distribution has low entropy and therefore high confidence. A flat
    distribution has maximum entropy and confidence near zero. Entropy is
    normalized by log(n_classes) so the result stays in [0, 1].

    Args:
        proba: array of shape (n, n_classes) or (n_classes,).

    Returns:
        Array of confidences of shape (n,).
    """
    p = np.atleast_2d(np.asarray(proba, dtype=np.float64))
    n_classes = p.shape[1]
    if n_classes < 2:
        raise ValueError("need at least two classes to compute entropy")
    eps = 1e-12
    safe = np.clip(p, eps, 1.0)
    ent = -(safe * np.log(safe)).sum(axis=1)
    norm = ent / np.log(n_classes)
    return np.clip(1.0 - norm, 0.0, 1.0)
