"""Behavior checks for the review queue."""

import numpy as np
import pytest

from src.review_queue import ReviewItem, ReviewQueue


def make_item(i):
    return ReviewItem(
        item_id=i,
        features=np.zeros(3),
        predicted_label=0,
        confidence=0.1,
        true_label=1,
    )


def test_fifo_order():
    q = ReviewQueue()
    for i in range(3):
        q.enqueue(make_item(i))
    assert len(q) == 3
    first = q.resolve_next(label=5)
    assert first.item_id == 0
    assert first.resolved is True
    assert first.resolved_label == 5
    assert q.peek().item_id == 1


def test_resolve_moves_to_resolved_list():
    q = ReviewQueue()
    q.enqueue(make_item(0))
    q.enqueue(make_item(1))
    q.resolve_next(label=9)
    assert len(q) == 1
    assert len(q.resolved) == 1
    assert q.resolved[0].resolved_label == 9


def test_empty_queue_raises():
    q = ReviewQueue()
    assert q.is_empty()
    assert q.peek() is None
    with pytest.raises(IndexError):
        q.resolve_next(label=0)


def test_enqueue_type_checked():
    q = ReviewQueue()
    with pytest.raises(TypeError):
        q.enqueue("not an item")
