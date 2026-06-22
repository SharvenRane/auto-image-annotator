"""A small model wrapper around a torch linear classifier.

The wrapper hides training and inference behind a clean interface so the
annotator does not care what model produced the probabilities. Swapping in a
deeper network or a pretrained backbone would only touch this file.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


def softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over the last axis."""
    logits = np.asarray(logits, dtype=np.float64)
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


class LinearClassifier:
    """A logistic regression style classifier trained with plain SGD."""

    def __init__(self, dim: int, n_classes: int, seed: int = 0):
        torch.manual_seed(seed)
        self.dim = int(dim)
        self.n_classes = int(n_classes)
        self._net = nn.Linear(self.dim, self.n_classes)
        self._fitted = False

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        epochs: int = 200,
        lr: float = 0.1,
        weight_decay: float = 1e-4,
    ) -> "LinearClassifier":
        """Train the linear layer on CPU with cross entropy loss."""
        xt = torch.as_tensor(np.asarray(x), dtype=torch.float32)
        yt = torch.as_tensor(np.asarray(y), dtype=torch.long)

        opt = torch.optim.Adam(
            self._net.parameters(), lr=lr, weight_decay=weight_decay
        )
        loss_fn = nn.CrossEntropyLoss()

        self._net.train()
        for _ in range(int(epochs)):
            opt.zero_grad()
            logits = self._net(xt)
            loss = loss_fn(logits, yt)
            loss.backward()
            opt.step()

        self._fitted = True
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Return class probabilities of shape (n, n_classes)."""
        if not self._fitted:
            raise RuntimeError("model is not fitted; call fit first")
        xt = torch.as_tensor(np.asarray(x), dtype=torch.float32)
        self._net.eval()
        with torch.no_grad():
            logits = self._net(xt).cpu().numpy()
        return softmax(logits)

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Return the argmax class label for each row."""
        return self.predict_proba(x).argmax(axis=-1).astype(np.int64)
