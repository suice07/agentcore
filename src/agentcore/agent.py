from __future__ import annotations

import json
from typing import Callable, Dict, List, Optional, Sequence

from .context import TrimContextManager
from .events import (
    AGENT_END,
    AGENT_START,
    ERROR,
    MESSAGE_END,
    MESSAGE_START,
    TOOL_EXEC_END,
    TOOL_EXEC_START,
    TOOL_EXEC_UPDATE,
    TURN_START,
    Event,
)
from .messages import Message, assistant, system, tool_result, user
from .models import ChatModel
from .permission import GateDecision, GateRequest, ToolGate
from .tools import Tool, ToolOutput, ToolSpec, ValidationResult


Listener = Callable[[Event], None]


class Agent:
    def __init__(
        self,
        model: ChatModel,
        system_prompt: str = "",
        tools: Optional[Sequence[Tool]] = None,
        max_turns: int = 40,
        context_manager: Optional[TrimContextManager] = None,
        tool_gate: Optional[ToolGate] = None,
    ) -> None:
        self.model = model
        self.messages: List[Message] = []
        if system_prompt:
            self.messages.append(system(system_prompt))
        self.tools: Dict[str, Tool] = {t.name: t for t in tools or []}
        self.max_turns = max_turns
        self.context_manager = context_manager
        self.tool_gate = tool_gate
        self.listeners: List[Listener] = []
        self.is_running = False
        self.last_error: Optional[BaseException] = None

    def subscribe(self, listener: Listener) -> Callable[[], None]:
        self.listeners.append(listener)

        def unsubscribe() -> None:
            if listener in self.listeners:
                self.listeners.remove(listener)

        return unsubscribe

    def emit(self, event: Event) -> None:
        for listener in list(self.listeners):
            listener(event)

    def prompt(self, text: str) -> Message:
        return self.prompt_messages([user(text)])

    def export_messages(self) -> List[Message]:
        return list(self.messages)

    def import_messages(self, messages: Sequence[Message]) -> None:
        if self.is_running:
            raise RuntimeError("cannot import messages while agent is running")
        self.messages = list(messages)

    def prompt_messages(self, prompts: Sequence[Message]) -> Message:
        if self.is_running:
            raise RuntimeError("agent is already running")

        self.is_running = True
        self.last_error = None
        new_messages: List[Message] = []
        turn_count = 0
        tool_calls = 0

        try:
            self.emit(Event(AGENT_START))
            for msg in prompts:
                self._commit(msg, new_messages)

            while turn_count < self.max_turns:
                turn_count += 1
                self.emit(Event(TURN_START, summary={"turn": turn_count}))
                view = self._project_messages()
                specs = [tool_spec(t) for t in self.tools.values()]
                msg = self.model.generate(view, specs)
                if msg.role != "assistant":
                    msg = assistant(msg.content, msg.tool_calls)
                self._commit(msg, new_messages)

                if not msg.tool_calls:
                    self.emit(Event(AGENT_END, message=msg, summary={"turns": turn_count, "tool_calls": tool_calls}))
                    return msg

                for call in msg.tool_calls:
                    tool_calls += 1
                    result_msg = self._execute_tool_call(call.id, call.name, call.args)
                    self._commit(result_msg, new_messages)

            raise RuntimeError(f"max_turns exceeded: {self.max_turns}")
        except BaseException as exc:
            self.last_error = exc
            self.emit(Event(ERROR, error=exc))
            self.emit(Event(AGENT_END, error=exc, summary={"turns": turn_count, "tool_calls": tool_calls}))
            raise
        finally:
            self.is_running = False

    def _project_messages(self) -> List[Message]:
        if self.context_manager is None:
            return list(self.messages)
        return self.context_manager.project(self.messages)

    def _commit(self, msg: Message, new_messages: List[Message]) -> None:
        self.emit(Event(MESSAGE_START, message=msg))
        self.messages.append(msg)
        new_messages.append(msg)
        self.emit(Event(MESSAGE_END, message=msg))

    def _execute_tool_call(self, call_id: str, name: str, args: Dict) -> Message:
        tool = self.tools.get(name)
        if tool is None:
            return tool_result(call_id, name, f"unknown tool: {name}", is_error=True)

        self.emit(Event(TOOL_EXEC_START, tool=name, tool_call_id=call_id, args=args))

        validation = validate_tool(tool, args)
        if not validation.ok:
            return self._finish_tool(call_id, name, ToolOutput(validation.message, is_error=True))

        preview = preview_tool(tool, args)
        if preview:
            self.emit(Event(TOOL_EXEC_UPDATE, tool=name, tool_call_id=call_id, result=preview))

        decision = self._decide_tool(tool, name, args, preview)
        if not decision.allowed:
            reason = decision.reason or "tool call denied"
            return self._finish_tool(call_id, name, ToolOutput(reason, is_error=True))

        try:
            output = tool.execute(args)
        except BaseException as exc:
            output = ToolOutput(str(exc), is_error=True)
        return self._finish_tool(call_id, name, output)

    def _decide_tool(self, tool: Tool, name: str, args: Dict, preview: Optional[str]) -> GateDecision:
        if self.tool_gate is None:
            return GateDecision(True)
        capability = getattr(tool, "capability", "unknown")
        decision = self.tool_gate(GateRequest(name, args, preview, capability))
        return decision or GateDecision(True)

    def _finish_tool(self, call_id: str, name: str, output: ToolOutput) -> Message:
        self.emit(Event(TOOL_EXEC_END, tool=name, tool_call_id=call_id, result=output.content, summary=output.details))
        return tool_result(call_id, name, output.content, is_error=output.is_error)


def tool_spec(tool: Tool) -> ToolSpec:
    if hasattr(tool, "spec"):
        return tool.spec()  # type: ignore[attr-defined]
    return ToolSpec(tool.name, tool.description, tool.schema, getattr(tool, "capability", "unknown"))


def validate_tool(tool: Tool, args: Dict) -> ValidationResult:
    fn = getattr(tool, "validate", None)
    if fn is None:
        return ValidationResult(True)
    return fn(args)


def preview_tool(tool: Tool, args: Dict) -> Optional[str]:
    fn = getattr(tool, "preview", None)
    if fn is None:
        return None
    return fn(args)


def dumps_result(value) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False)
