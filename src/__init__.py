"""Auto image annotator: a small annotation agent with confidence gated review.

The package exposes a synthetic data generator, a lightweight model wrapper,
a confidence scorer, a human review queue, and an annotator that ties them
together.
"""

from .data import make_dataset
from .model import LinearClassifier, softmax
from .confidence import margin_confidence, entropy_confidence
from .review_queue import ReviewQueue, ReviewItem
from .annotator import Annotator, Annotation

__all__ = [
    "make_dataset",
    "LinearClassifier",
    "softmax",
    "margin_confidence",
    "entropy_confidence",
    "ReviewQueue",
    "ReviewItem",
    "Annotator",
    "Annotation",
]
