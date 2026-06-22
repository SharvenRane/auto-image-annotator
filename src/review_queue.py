"""A human review queue for low confidence annotations.

Items enter the queue first in first out. A human (or in tests an oracle) can
pop the next item, supply the correct label, and the queue records the
resolution. This mirrors a real annotation tool where uncertain predictions are
escalated to a person.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, List, Optional


@dataclass
class ReviewItem:
    """One unit of work waiting for or completed by a human."""

    item_id: int
    features: Any
    predicted_label: int
    confidence: float
    true_label: Optional[int] = None  # known only in synthetic experiments
    resolved_label: Optional[int] = None
    resolved: bool = False


class ReviewQueue:
    """First in first out queue with simple resolution tracking."""

    def __init__(self) -> None:
        self._pending: Deque[ReviewItem] = deque()
        self._resolved: List[ReviewItem] = []

    def __len__(self) -> int:
        return len(self._pending)

    @property
    def pending(self) -> List[ReviewItem]:
        return list(self._pending)

    @property
    def resolved(self) -> List[ReviewItem]:
        return list(self._resolved)

    def enqueue(self, item: ReviewItem) -> None:
        """Add an item to the back of the pending queue."""
        if not isinstance(item, ReviewItem):
            raise TypeError("can only enqueue ReviewItem instances")
        self._pending.append(item)

    def peek(self) -> Optional[ReviewItem]:
        """Look at the next item without removing it."""
        return self._pending[0] if self._pending else None

    def resolve_next(self, label: int) -> ReviewItem:
        """Pop the front item and record the human supplied label."""
        if not self._pending:
            raise IndexError("review queue is empty")
        item = self._pending.popleft()
        item.resolved_label = int(label)
        item.resolved = True
        self._resolved.append(item)
        return item

    def is_empty(self) -> bool:
        return len(self._pending) == 0
