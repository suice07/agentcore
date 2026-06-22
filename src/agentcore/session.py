from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Iterable, List, Optional

from .messages import Message, ToolCall, Usage
from .task import TaskEntry


class FileSessionStore:
    """JSON-backed session persistence for messages and background tasks."""

    def __init__(self, root: str) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def save_messages(self, session_id: str, messages: Iterable[Message]) -> Path:
        path = self.root / f"{session_id}.messages.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for msg in messages:
                f.write(json.dumps(message_to_dict(msg), ensure_ascii=False) + "\n")
        return path

    def load_messages(self, session_id: str) -> List[Message]:
        path = self.root / f"{session_id}.messages.jsonl"
        if not path.exists():
            return []
        messages = []
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    messages.append(message_from_dict(json.loads(line)))
        return messages

    def save_tasks(self, session_id: str, tasks: Iterable[TaskEntry]) -> Path:
        path = self.root / f"{session_id}.tasks.json"
        with path.open("w", encoding="utf-8") as f:
            json.dump([task_to_dict(t) for t in tasks], f, ensure_ascii=False, indent=2)
        return path

    def load_tasks(self, session_id: str) -> List[TaskEntry]:
        path = self.root / f"{session_id}.tasks.json"
        if not path.exists():
            return []
        with path.open("r", encoding="utf-8") as f:
            return [task_from_dict(item) for item in json.load(f)]


def message_to_dict(msg: Message) -> dict:
    return {
        "role": msg.role,
        "content": msg.content,
        "tool_calls": [{"id": c.id, "name": c.name, "args": c.args} for c in msg.tool_calls],
        "tool_call_id": msg.tool_call_id,
        "name": msg.name,
        "usage": usage_to_dict(msg.usage) if msg.usage else None,
        "metadata": msg.metadata,
        "created_at": msg.created_at.isoformat(),
    }


def message_from_dict(data: dict) -> Message:
    usage = usage_from_dict(data["usage"]) if data.get("usage") else None
    return Message(
        role=data["role"],
        content=data.get("content") or "",
        tool_calls=[ToolCall(c["id"], c["name"], c.get("args") or {}) for c in data.get("tool_calls") or []],
        tool_call_id=data.get("tool_call_id"),
        name=data.get("name"),
        usage=usage,
        metadata=data.get("metadata") or {},
        created_at=parse_dt(data.get("created_at")),
    )


def usage_to_dict(usage: Usage) -> dict:
    return {
        "input_tokens": usage.input_tokens,
        "output_tokens": usage.output_tokens,
        "total_tokens": usage.total_tokens,
        "cost": usage.cost,
    }


def usage_from_dict(data: dict) -> Usage:
    return Usage(
        input_tokens=int(data.get("input_tokens") or 0),
        output_tokens=int(data.get("output_tokens") or 0),
        total_tokens=int(data.get("total_tokens") or 0),
        cost=float(data.get("cost") or 0),
    )


def task_to_dict(task: TaskEntry) -> dict:
    return {
        "id": task.id,
        "type": task.type,
        "description": task.description,
        "status": task.status,
        "result": task.result,
        "error": task.error,
        "started_at": task.started_at.isoformat(),
        "ended_at": task.ended_at.isoformat() if task.ended_at else None,
    }


def task_from_dict(data: dict) -> TaskEntry:
    return TaskEntry(
        id=data["id"],
        type=data["type"],
        description=data.get("description") or "",
        status=data.get("status") or "running",
        result=data.get("result") or "",
        error=data.get("error") or "",
        started_at=parse_dt(data.get("started_at")),
        ended_at=parse_dt(data.get("ended_at")) if data.get("ended_at") else None,
    )


def parse_dt(value: Optional[str]) -> datetime:
    if not value:
        return datetime.utcnow()
    return datetime.fromisoformat(value)

