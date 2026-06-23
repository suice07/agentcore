from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Protocol


@dataclass
class ToolSpec:
    name: str
    description: str
    schema: Dict[str, Any]
    capability: str = "unknown"


@dataclass
class ValidationResult:
    ok: bool
    message: str = ""
    error_code: Optional[int] = None


@dataclass
class ToolOutput:
    content: str
    details: Dict[str, Any] = field(default_factory=dict)
    is_error: bool = False


class Tool(Protocol):
    name: str
    description: str
    schema: Dict[str, Any]
    capability: str
    concurrency_safe: bool
    interrupt_behavior: str

    def execute(self, args: Dict[str, Any]) -> ToolOutput:
        ...

    def validate(self, args: Dict[str, Any]) -> ValidationResult:
        return ValidationResult(ok=True)

    def preview(self, args: Dict[str, Any]) -> Optional[str]:
        return None


class BaseTool:
    name = "tool"
    description = ""
    capability = "unknown"
    concurrency_safe = False
    interrupt_behavior = "continue"
    schema: Dict[str, Any] = {"type": "object", "properties": {}}

    def spec(self) -> ToolSpec:
        return ToolSpec(self.name, self.description, self.schema, self.capability)

    def validate(self, args: Dict[str, Any]) -> ValidationResult:
        return ValidationResult(ok=True)

    def preview(self, args: Dict[str, Any]) -> Optional[str]:
        return None
