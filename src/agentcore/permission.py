from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional


@dataclass
class GateRequest:
    tool_name: str
    args: Dict[str, Any]
    preview: Optional[str] = None
    capability: str = "unknown"


@dataclass
class GateDecision:
    allowed: bool = True
    reason: str = ""


ToolGate = Callable[[GateRequest], GateDecision]


class PermissionEngine:
    """Tiny policy helper that can be adapted to Agent(tool_gate=...).

    Modes intentionally mirror agentcore's flavor:
    - trust: allow everything
    - auto: allow read/write, ask for exec/network
    - balanced: allow read, ask for side effects
    - strict: allow read, deny everything else unless explicitly allowed
    """

    def __init__(self, mode: str = "balanced", approver: Optional[ToolGate] = None):
        self.mode = mode
        self.approver = approver
        self.always_allow = set()

    def allow_tool(self, name: str) -> None:
        self.always_allow.add(name)

    def gate(self, req: GateRequest) -> GateDecision:
        if req.tool_name in self.always_allow or self.mode == "trust":
            return GateDecision(True)

        capability = req.capability or classify_tool(req.tool_name)
        if self.mode == "strict":
            return GateDecision(capability == "read", "strict mode denies side effects")
        if self.mode == "auto" and capability in {"read", "write"}:
            return GateDecision(True)
        if self.mode == "balanced" and capability == "read":
            return GateDecision(True)
        if self.approver:
            return self.approver(req)
        return GateDecision(False, f"approval required for {req.tool_name}")


def classify_tool(name: str) -> str:
    if name in {"read", "ls", "grep", "glob"}:
        return "read"
    if name in {"write", "edit"}:
        return "write"
    if name in {"bash", "shell"}:
        return "exec"
    return "unknown"
