"""End to end behavior checks for the confidence gated annotator.

These tests encode the core contract:
  * confident predictions are auto accepted,
  * unconfident ones land in the review queue,
  * the accepted subset is cleaner than the full set.
"""

import numpy as np
import pytest

from src.annotator import Annotator
from src.confidence import margin_confidence
from src.data import make_dataset
from src.model import LinearClassifier


def train_split(seed=0):
    train = make_dataset(n_per_class=200, n_classes=3, dim=16, seed=seed)
    test = make_dataset(n_per_class=200, n_classes=3, dim=16, seed=seed + 1)
    model = LinearClassifier(dim=16, n_classes=3, seed=seed)
    model.fit(train.x, train.y, epochs=200)
    return model, test


def test_high_confidence_predictions_are_auto_accepted():
    model, test = train_split()
    ann = Annotator(model, threshold=0.5, scorer=margin_confidence)
    ann.annotate_batch(test.x, true_labels=test.y)

    # Some cases must auto accept on this separable data.
    assert len(ann.accepted) > 0
    # Every accepted case has confidence at or above the threshold.
    for a in ann.accepted:
        assert a.confidence >= ann.threshold


def test_low_confidence_predictions_go_to_queue():
    model, test = train_split()
    ann = Annotator(model, threshold=0.5, scorer=margin_confidence)
    ann.annotate_batch(test.x, true_labels=test.y)

    # With overlapping tails some cases are ambiguous and must be queued.
    assert len(ann.queue) > 0
    for item in ann.queue.pending:
        assert item.confidence < ann.threshold


def test_accepted_and_queued_partition_the_batch():
    model, test = train_split()
    ann = Annotator(model, threshold=0.5)
    ann.annotate_batch(test.x, true_labels=test.y)

    n = len(test)
    assert len(ann.accepted) + len(ann.queue) == n
    acc = set(ann.accepted_indices.tolist())
    que = set(ann.queued_indices.tolist())
    assert acc.isdisjoint(que)
    assert acc | que == set(range(n))


def test_accepted_subset_is_more_accurate_than_full_set():
    model, test = train_split()
    ann = Annotator(model, threshold=0.5, scorer=margin_confidence)
    ann.annotate_batch(test.x, true_labels=test.y)

    full_preds = model.predict(test.x)
    full_acc = float((full_preds == test.y).mean())

    acc_idx = ann.accepted_indices
    accepted_preds = ann.accepted_labels()
    accepted_truth = test.y[acc_idx]
    accepted_acc = float((accepted_preds == accepted_truth).mean())

    # Gating on confidence should clean up the accepted set.
    assert accepted_acc > full_acc


def test_higher_threshold_accepts_fewer():
    model, test = train_split()
    low = Annotator(model, threshold=0.2)
    high = Annotator(model, threshold=0.8)
    low.annotate_batch(test.x, true_labels=test.y)
    high.annotate_batch(test.x, true_labels=test.y)
    assert len(high.accepted) <= len(low.accepted)


def test_human_review_resolves_queue_with_oracle():
    model, test = train_split()
    ann = Annotator(model, threshold=0.5)
    ann.annotate_batch(test.x, true_labels=test.y)

    queued = len(ann.queue)
    # An oracle human supplies the true label for each queued case.
    while not ann.queue.is_empty():
        nxt = ann.queue.peek()
        ann.queue.resolve_next(label=nxt.true_label)

    assert ann.queue.is_empty()
    assert len(ann.queue.resolved) == queued
    for item in ann.queue.resolved:
        assert item.resolved_label == item.true_label


def test_threshold_validation():
    model, _ = train_split()
    with pytest.raises(ValueError):
        Annotator(model, threshold=1.5)
