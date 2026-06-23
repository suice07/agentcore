from __future__ import annotations

from typing import List

from .events import Event


class TraceRecorder:
    """In-memory trace hook for tests, examples, and lightweight debugging."""

    def __init__(self) -> None:
        self.events: List[Event] = []

    def __call__(self, event: Event) -> None:
        self.events.append(event)

    def types(self) -> List[str]:
        return [event.type for event in self.events]

