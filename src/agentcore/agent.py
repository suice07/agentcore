from __future__ import annotations

import json
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from threading import Condition, Event as ThreadEvent, RLock, Thread
from typing import Callable, Deque, Dict, Iterator, List, Optional, Sequence, Union

from .context import TrimContextManager
from .events import (
    AGENT_END,
    AGENT_START,
    ERROR,
    MESSAGE_END,
    MESSAGE_START,
    MESSAGE_UPDATE,
    TOOL_EXEC_END,
    TOOL_EXEC_START,
    TOOL_EXEC_UPDATE,
    TURN_START,
    Event,
)
from .messages import Message, StreamDelta, ToolCall, Usage, assistant, system, tool_result, user
from .models import ChatModel
from .permission import GateDecision, GateRequest, ToolGate
from .tools import Tool, ToolOutput, ToolSpec, ValidationResult


Listener = Callable[[Event], None]
TraceHook = Callable[[Event], None]


class AgentAborted(RuntimeError):
    """Raised when an in-flight run is cancelled at a cooperative boundary."""


class Agent:
    def __init__(
        self,
        model: ChatModel,
        system_prompt: str = "",
        tools: Optional[Sequence[Tool]] = None,
        max_turns: int = 40,
        context_manager: Optional[TrimContextManager] = None,
        tool_gate: Optional[ToolGate] = None,
        max_tool_concurrency: int = 1,
        trace_hooks: Optional[Sequence[TraceHook]] = None,
    ) -> None:
        self.model = model
        self.messages: List[Message] = []
        if system_prompt:
            self.messages.append(system(system_prompt))
        self.tools: Dict[str, Tool] = {t.name: t for t in tools or []}
        self.max_turns = max_turns
        self.context_manager = context_manager
        self.tool_gate = tool_gate
        self.max_tool_concurrency = max(1, max_tool_concurrency)
        self.listeners: List[Listener] = []
        self.trace_hooks: List[TraceHook] = list(trace_hooks or [])
        self.total_usage = Usage()
        self.is_running = False
        self.last_error: Optional[BaseException] = None
        self._emit_lock = RLock()
        self._state = Condition(RLock())
        self._abort = ThreadEvent()
        self._steering: Deque[Message] = deque()
        self._follow_ups: Deque[Message] = deque()
        self._pending: Deque[Message] = deque()

    def subscribe(self, listener: Listener) -> Callable[[], None]:
        self.listeners.append(listener)

        def unsubscribe() -> None:
            if listener in self.listeners:
                self.listeners.remove(listener)

        return unsubscribe

    def emit(self, event: Event) -> None:
        with self._emit_lock:
            for hook in list(self.trace_hooks):
                hook(event)
            for listener in list(self.listeners):
                listener(event)

    def add_trace_hook(self, hook: TraceHook) -> Callable[[], None]:
        self.trace_hooks.append(hook)

        def remove() -> None:
            if hook in self.trace_hooks:
                self.trace_hooks.remove(hook)

        return remove

    def steer(self, message: Union[Message, str]) -> None:
        """Deliver a message after the current model call or tool batch."""
        msg = self._as_message(message)
        with self._state:
            (self._steering if self.is_running else self._pending).append(msg)

    def follow_up(self, message: Union[Message, str]) -> None:
        """Queue a message for when the current run would otherwise finish."""
        msg = self._as_message(message)
        with self._state:
            (self._follow_ups if self.is_running else self._pending).append(msg)

    def inject(self, message: Union[Message, str]) -> str:
        """Steer a running agent, resume an assistant-tail session, or queue input."""
        msg = self._as_message(message)
        with self._state:
            if self.is_running:
                self._steering.append(msg)
                return "steered_current_run"
            self._pending.append(msg)
            if self.messages and self.messages[-1].role == "assistant":
                self._begin_run_locked()
                Thread(target=self._resume_in_background, daemon=True).start()
                return "resumed_idle_run"
            return "queued"

    def abort(self) -> bool:
        """Request cooperative cancellation of the current run."""
        with self._state:
            if not self.is_running:
                return False
            self._abort.set()
            return True

    def wait_for_idle(self, timeout: Optional[float] = None) -> bool:
        with self._state:
            return self._state.wait_for(lambda: not self.is_running, timeout=timeout)

    def continue_run(self) -> Message:
        """Resume from existing history and queued input without a new prompt."""
        return self._run_messages(())

    def clear_steering_queue(self) -> None:
        with self._state:
            self._steering.clear()

    def clear_follow_up_queue(self) -> None:
        with self._state:
            self._follow_ups.clear()

    def _as_message(self, message: Union[Message, str]) -> Message:
        return user(message) if isinstance(message, str) else message

    def _begin_run_locked(self) -> None:
        if self.is_running:
            raise RuntimeError("agent is already running")
        self.is_running = True
        self.last_error = None
        self._abort.clear()

    def _begin_run(self) -> None:
        with self._state:
            self._begin_run_locked()

    def _end_run(self) -> None:
        with self._state:
            self._pending.extend(self._steering)
            self._pending.extend(self._follow_ups)
            self._steering.clear()
            self._follow_ups.clear()
            self.is_running = False
            self._state.notify_all()

    def _resume_in_background(self) -> None:
        try:
            self._run_messages((), reserved=True)
        except BaseException:
            # _run_messages records the error and emits AGENT_END.
            pass

    def _check_abort(self) -> None:
        if self._abort.is_set():
            raise AgentAborted("agent run aborted")

    def _drain_queue(self, queue: Deque[Message], new_messages: List[Message]) -> bool:
        with self._state:
            batch = list(queue)
            queue.clear()
        for msg in batch:
            self._commit(msg, new_messages)
        return bool(batch)

    def prompt(self, text: str) -> Message:
        return self.prompt_messages([user(text)])

    def prompt_stream(self, text: str) -> Iterator[str]:
        return self.prompt_messages_stream([user(text)])

    def prompt_messages_stream(self, prompts: Sequence[Message]) -> Iterator[str]:
        stream = getattr(self.model, "stream", None)
        if stream is None:
            raise RuntimeError("model does not support streaming")

        self._begin_run()
        new_messages: List[Message] = []
        turn_count = 0
        tool_calls = 0

        try:
            self.emit(Event(AGENT_START))
            self._drain_queue(self._pending, new_messages)
            for msg in prompts:
                self._commit(msg, new_messages)

            while turn_count < self.max_turns:
                self._check_abort()
                self._drain_queue(self._steering, new_messages)
                turn_count += 1
                self.emit(Event(TURN_START, summary={"turn": turn_count}))
                msg = assistant("")
                self.emit(Event(MESSAGE_START, message=msg))
                chunks: List[str] = []
                streamed_calls = StreamedToolCallBuilder()
                specs = [tool_spec(t) for t in self.tools.values()]

                for chunk in stream(self._project_messages(), specs):
                    self._check_abort()
                    if isinstance(chunk, StreamDelta):
                        if chunk.content:
                            chunks.append(chunk.content)
                            msg.content = "".join(chunks)
                            self.emit(Event(MESSAGE_UPDATE, message=msg, result=chunk.content))
                            yield chunk.content
                        if chunk.tool_call_index is not None:
                            streamed_calls.add(chunk)
                        continue
                    chunks.append(chunk)
                    msg.content = "".join(chunks)
                    self.emit(Event(MESSAGE_UPDATE, message=msg, result=chunk))
                    yield chunk

                self._check_abort()
                msg.tool_calls = streamed_calls.build()
                self.messages.append(msg)
                new_messages.append(msg)
                self.emit(Event(MESSAGE_END, message=msg))
                if not msg.tool_calls:
                    steered = self._drain_queue(self._steering, new_messages)
                    followed = self._drain_queue(self._follow_ups, new_messages) if not steered else False
                    if steered or followed:
                        continue
                    self.emit(Event(AGENT_END, message=msg, summary=self._run_summary(turn_count, tool_calls)))
                    return
                tool_calls += len(msg.tool_calls)
                for result_msg in self._execute_tool_calls(msg.tool_calls):
                    self._commit(result_msg, new_messages)

            raise RuntimeError(f"max_turns exceeded: {self.max_turns}")
        except AgentAborted as exc:
            self.last_error = exc
            self.emit(Event(AGENT_END, error=exc, summary={**self._run_summary(turn_count, tool_calls), "aborted": True}))
            raise
        except Exception as exc:
            self.last_error = exc
            self.emit(Event(ERROR, error=exc))
            self.emit(Event(AGENT_END, error=exc, summary=self._run_summary(turn_count, tool_calls)))
            raise
        finally:
            self._end_run()

    def export_messages(self) -> List[Message]:
        return list(self.messages)

    def import_messages(self, messages: Sequence[Message]) -> None:
        if self.is_running:
            raise RuntimeError("cannot import messages while agent is running")
        self.messages = list(messages)

    def prompt_messages(self, prompts: Sequence[Message]) -> Message:
        return self._run_messages(prompts)

    def _run_messages(self, prompts: Sequence[Message], reserved: bool = False) -> Message:
        if not reserved:
            self._begin_run()
        new_messages: List[Message] = []
        turn_count = 0
        tool_calls = 0

        try:
            self.emit(Event(AGENT_START))
            self._drain_queue(self._pending, new_messages)
            for msg in prompts:
                self._commit(msg, new_messages)

            while turn_count < self.max_turns:
                self._check_abort()
                self._drain_queue(self._steering, new_messages)
                turn_count += 1
                self.emit(Event(TURN_START, summary={"turn": turn_count}))
                view = self._project_messages()
                specs = [tool_spec(t) for t in self.tools.values()]
                msg = self.model.generate(view, specs)
                self._check_abort()
                if msg.role != "assistant":
                    msg = assistant(msg.content, msg.tool_calls)
                self.total_usage.add(msg.usage)
                self._commit(msg, new_messages)

                if not msg.tool_calls:
                    steered = self._drain_queue(self._steering, new_messages)
                    followed = self._drain_queue(self._follow_ups, new_messages) if not steered else False
                    if steered or followed:
                        continue
                    self.emit(Event(AGENT_END, message=msg, summary=self._run_summary(turn_count, tool_calls)))
                    return msg

                tool_calls += len(msg.tool_calls)
                for result_msg in self._execute_tool_calls(msg.tool_calls):
                    self._commit(result_msg, new_messages)

            raise RuntimeError(f"max_turns exceeded: {self.max_turns}")
        except AgentAborted as exc:
            self.last_error = exc
            self.emit(Event(AGENT_END, error=exc, summary={**self._run_summary(turn_count, tool_calls), "aborted": True}))
            raise
        except BaseException as exc:
            self.last_error = exc
            self.emit(Event(ERROR, error=exc))
            self.emit(Event(AGENT_END, error=exc, summary=self._run_summary(turn_count, tool_calls)))
            raise
        finally:
            self._end_run()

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

    def _execute_tool_calls(self, calls) -> List[Message]:
        results: List[Message] = []
        safe_batch = []

        def flush_safe_batch() -> None:
            if not safe_batch:
                return
            if self._abort.is_set():
                for call in safe_batch:
                    results.append(tool_result(call.id, call.name, "tool call cancelled", is_error=True))
                safe_batch.clear()
                return
            if self.max_tool_concurrency <= 1 or len(safe_batch) == 1:
                for call in safe_batch:
                    if self._abort.is_set():
                        results.append(tool_result(call.id, call.name, "tool call cancelled", is_error=True))
                    else:
                        results.append(self._execute_tool_call(call.id, call.name, call.args))
            else:
                with ThreadPoolExecutor(max_workers=min(self.max_tool_concurrency, len(safe_batch))) as pool:
                    futures = [pool.submit(self._execute_tool_call, call.id, call.name, call.args) for call in safe_batch]
                    for future in futures:
                        results.append(future.result())
            safe_batch.clear()

        for call in calls:
            if self._abort.is_set():
                flush_safe_batch()
                results.append(tool_result(call.id, call.name, "tool call cancelled", is_error=True))
                continue
            tool = self.tools.get(call.name)
            if tool is not None and getattr(tool, "concurrency_safe", False):
                safe_batch.append(call)
                continue
            flush_safe_batch()
            results.append(self._execute_tool_call(call.id, call.name, call.args))
        flush_safe_batch()
        return results

    def _decide_tool(self, tool: Tool, name: str, args: Dict, preview: Optional[str]) -> GateDecision:
        if self.tool_gate is None:
            return GateDecision(True)
        capability = getattr(tool, "capability", "unknown")
        decision = self.tool_gate(GateRequest(name, args, preview, capability))
        return decision or GateDecision(True)

    def _finish_tool(self, call_id: str, name: str, output: ToolOutput) -> Message:
        self.emit(Event(TOOL_EXEC_END, tool=name, tool_call_id=call_id, result=output.content, summary=output.details))
        return tool_result(call_id, name, output.content, is_error=output.is_error)

    def _run_summary(self, turn_count: int, tool_calls: int) -> Dict:
        return {
            "turns": turn_count,
            "tool_calls": tool_calls,
            "usage": {
                "input_tokens": self.total_usage.input_tokens,
                "output_tokens": self.total_usage.output_tokens,
                "total_tokens": self.total_usage.total_tokens,
                "cost": self.total_usage.cost,
            },
        }


def tool_spec(tool: Tool) -> ToolSpec:
    if hasattr(tool, "spec"):
        return tool.spec()  # type: ignore[attr-defined]
    return ToolSpec(tool.name, tool.description, tool.schema, getattr(tool, "capability", "unknown"))


class StreamedToolCallBuilder:
    def __init__(self) -> None:
        self._calls: Dict[int, Dict[str, str]] = {}

    def add(self, delta: StreamDelta) -> None:
        if delta.tool_call_index is None:
            return
        item = self._calls.setdefault(delta.tool_call_index, {"id": "", "name": "", "arguments": ""})
        if delta.tool_call_id:
            item["id"] = delta.tool_call_id
        if delta.tool_call_name:
            item["name"] = delta.tool_call_name
        if delta.tool_call_arguments_replace:
            item["arguments"] = delta.tool_call_arguments
        elif delta.tool_call_arguments:
            item["arguments"] += delta.tool_call_arguments

    def build(self) -> List[ToolCall]:
        calls: List[ToolCall] = []
        for index in sorted(self._calls):
            item = self._calls[index]
            name = item["name"]
            if not name:
                continue
            raw_args = item["arguments"] or "{}"
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError:
                args = {"_raw": raw_args}
            calls.append(ToolCall(item["id"] or name or f"tool-call-{index}", name, args))
        return calls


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
