"""The annotation agent that gates predictions on confidence.

Flow for each image:
  1. ask the model for class probabilities,
  2. score the confidence of that distribution,
  3. if confidence clears the threshold, accept the predicted label,
     otherwise route the case to the review queue.

The agent reports both the accepted annotations and the queue, so a caller can
measure how much work was deferred to humans and how clean the accepted set is.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional

import numpy as np

from .confidence import margin_confidence
from .review_queue import ReviewItem, ReviewQueue


@dataclass
class Annotation:
    """An automatically accepted label."""

    item_id: int
    predicted_label: int
    confidence: float


class Annotator:
    """Confidence gated auto annotator with a human review fallback."""

    def __init__(
        self,
        model,
        threshold: float = 0.5,
        scorer: Callable[[np.ndarray], np.ndarray] = margin_confidence,
    ):
        if not (0.0 <= threshold <= 1.0):
            raise ValueError("threshold must lie in [0, 1]")
        self.model = model
        self.threshold = float(threshold)
        self.scorer = scorer
        self.queue = ReviewQueue()
        self.accepted: List[Annotation] = []
        # accepted indices map back into the batch passed to annotate_batch
        self._accepted_index: List[int] = []
        self._queued_index: List[int] = []

    def reset(self) -> None:
        """Clear accepted annotations and the review queue."""
        self.queue = ReviewQueue()
        self.accepted = []
        self._accepted_index = []
        self._queued_index = []

    def annotate_batch(
        self, x: np.ndarray, true_labels: Optional[np.ndarray] = None
    ) -> None:
        """Annotate a batch, accepting confident cases and queuing the rest.

        Args:
            x: feature matrix of shape (n, dim).
            true_labels: optional ground truth, carried into queue items so
                synthetic experiments can audit accuracy. Never used to decide
                acceptance.
        """
        self.reset()
        x = np.asarray(x)
        proba = self.model.predict_proba(x)
        preds = proba.argmax(axis=1).astype(int)
        conf = self.scorer(proba)

        for i in range(x.shape[0]):
            c = float(conf[i])
            label = int(preds[i])
            truth = None if true_labels is None else int(true_labels[i])
            if c >= self.threshold:
                self.accepted.append(
                    Annotation(item_id=i, predicted_label=label, confidence=c)
                )
                self._accepted_index.append(i)
            else:
                self.queue.enqueue(
                    ReviewItem(
                        item_id=i,
                        features=x[i],
                        predicted_label=label,
                        confidence=c,
                        true_label=truth,
                    )
                )
                self._queued_index.append(i)

    @property
    def accepted_indices(self) -> np.ndarray:
        """Batch positions that were auto accepted."""
        return np.asarray(self._accepted_index, dtype=np.int64)

    @property
    def queued_indices(self) -> np.ndarray:
        """Batch positions that were routed to human review."""
        return np.asarray(self._queued_index, dtype=np.int64)

    def accepted_labels(self) -> np.ndarray:
        """Predicted labels for the accepted set, in accept order."""
        return np.asarray([a.predicted_label for a in self.accepted], dtype=np.int64)
