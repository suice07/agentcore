from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from threading import Lock
from typing import Dict, Optional


@dataclass
class TaskEntry:
    id: str
    type: str
    description: str
    status: str = "running"
    result: str = ""
    error: str = ""
    started_at: datetime = field(default_factory=datetime.utcnow)
    ended_at: Optional[datetime] = None


class TaskRuntime:
    def __init__(self) -> None:
        self._lock = Lock()
        self._seq = 0
        self._tasks: Dict[str, TaskEntry] = {}

    def next_id(self, prefix: str) -> str:
        with self._lock:
            self._seq += 1
            return f"{prefix}-{self._seq}"

    def register(self, entry: TaskEntry) -> None:
        with self._lock:
            self._tasks[entry.id] = entry

    def complete(self, task_id: str, result: str = "", error: str = "") -> None:
        with self._lock:
            entry = self._tasks[task_id]
            entry.status = "failed" if error else "completed"
            entry.result = result
            entry.error = error
            entry.ended_at = datetime.utcnow()

    def get(self, task_id: str) -> Optional[TaskEntry]:
        with self._lock:
            return self._tasks.get(task_id)

    def list(self):
        with self._lock:
            return list(self._tasks.values())

