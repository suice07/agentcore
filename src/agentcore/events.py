from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from .messages import Message


@dataclass
class Event:
    type: str
    message: Optional[Message] = None
    tool: Optional[str] = None
    tool_call_id: Optional[str] = None
    args: Optional[Dict[str, Any]] = None
    result: Any = None
    error: Optional[BaseException] = None
    summary: Dict[str, Any] = field(default_factory=dict)


AGENT_START = "agent_start"
AGENT_END = "agent_end"
TURN_START = "turn_start"
MESSAGE_START = "message_start"
MESSAGE_UPDATE = "message_update"
MESSAGE_END = "message_end"
TOOL_EXEC_START = "tool_exec_start"
TOOL_EXEC_UPDATE = "tool_exec_update"
TOOL_EXEC_END = "tool_exec_end"
ERROR = "error"
