from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Sequence

from .messages import Message


@dataclass
class ContextSnapshot:
    original_messages: int
    active_messages: int
    original_chars: int
    active_chars: int
    summary_chars: int = 0


class TrimContextManager:
    """Simple context projector that keeps system messages and recent history."""

    def __init__(self, max_chars: int = 24000, keep_last: int = 20):
        self.max_chars = max_chars
        self.keep_last = keep_last
        self.last_snapshot: Optional[ContextSnapshot] = None

    def project(self, messages: Sequence[Message]) -> List[Message]:
        system = [m for m in messages if m.role == "system"]
        rest = [m for m in messages if m.role != "system"][-self.keep_last :]
        active = system + rest
        while active and total_chars(active) > self.max_chars and len(rest) > 1:
            rest.pop(0)
            active = system + rest
        self.last_snapshot = ContextSnapshot(
            original_messages=len(messages),
            active_messages=len(active),
            original_chars=total_chars(messages),
            active_chars=total_chars(active),
        )
        return active


Summarizer = Callable[[Sequence[Message], Optional[str]], str]


class SummaryContextManager(TrimContextManager):
    """Context manager that summarizes older messages before trimming.

    The summarizer receives `(messages_to_compact, previous_summary)` and
    returns a new summary string. If no summarizer is supplied, a deterministic
    extractive summary is used so tests and offline examples remain stable.
    """

    def __init__(
        self,
        max_chars: int = 24000,
        keep_last: int = 20,
        summarizer: Optional[Summarizer] = None,
    ) -> None:
        super().__init__(max_chars=max_chars, keep_last=keep_last)
        self.summarizer = summarizer or default_summarizer
        self.summary: Optional[str] = None

    def project(self, messages: Sequence[Message]) -> List[Message]:
        system_messages = [m for m in messages if m.role == "system"]
        rest = [m for m in messages if m.role != "system"]
        recent = rest[-self.keep_last :]
        older = rest[: max(0, len(rest) - len(recent))]

        summary_message = None
        if older and total_chars(system_messages + recent) < total_chars(messages):
            self.summary = self.summarizer(older, self.summary)
            summary_message = Message(
                role="system",
                content="Session summary:\n" + self.summary,
                metadata={"kind": "summary"},
            )

        active = system_messages + ([summary_message] if summary_message else []) + recent
        while active and total_chars(active) > self.max_chars and len(recent) > 1:
            recent.pop(0)
            active = system_messages + ([summary_message] if summary_message else []) + recent

        summary_chars = len(self.summary or "")
        self.last_snapshot = ContextSnapshot(
            original_messages=len(messages),
            active_messages=len(active),
            original_chars=total_chars(messages),
            active_chars=total_chars(active),
            summary_chars=summary_chars,
        )
        return active


def default_summarizer(messages: Sequence[Message], previous: Optional[str]) -> str:
    parts = []
    if previous:
        parts.append(previous)
    for msg in messages[-12:]:
        text = (msg.content or "").strip().replace("\n", " ")
        if len(text) > 180:
            text = text[:177] + "..."
        if text:
            parts.append(f"- {msg.role}: {text}")
    joined = "\n".join(parts)
    return joined[-4000:]


def total_chars(messages: Sequence[Message]) -> int:
    return sum(len(m.content or "") for m in messages)
