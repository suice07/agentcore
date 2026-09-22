from __future__ import annotations

import asyncio
from typing import AsyncIterator, Callable, Optional, Sequence

from .agent import Agent
from .context import TrimContextManager
from .events import AGENT_END, Event
from .messages import Message
from .models import ChatModel
from .permission import ToolGate
from .tools import Tool


TraceHook = Callable[[Event], None]


class AsyncAgent:
    """Async facade for Agent.

    The core loop stays synchronous and dependency-free. This wrapper runs it
    in the default executor and bridges events into asyncio consumers.
    """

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
        self.agent = Agent(
            model,
            system_prompt,
            tools,
            max_turns,
            context_manager,
            tool_gate,
            max_tool_concurrency,
            trace_hooks,
        )

    @property
    def messages(self):
        return self.agent.messages

    def subscribe(self, listener):
        return self.agent.subscribe(listener)

    def steer(self, message):
        self.agent.steer(message)

    def follow_up(self, message):
        self.agent.follow_up(message)

    def inject(self, message) -> str:
        return self.agent.inject(message)

    def abort(self) -> bool:
        return self.agent.abort()

    async def wait_for_idle(self, timeout: Optional[float] = None) -> bool:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self.agent.wait_for_idle, timeout)

    async def continue_run(self) -> Message:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self.agent.continue_run)

    async def prompt(self, text: str) -> Message:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self.agent.prompt, text)

    async def prompt_messages(self, prompts: Sequence[Message]) -> Message:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self.agent.prompt_messages, prompts)

    async def prompt_stream(self, text: str) -> AsyncIterator[str]:
        queue: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def run() -> None:
            try:
                for chunk in self.agent.prompt_stream(text):
                    loop.call_soon_threadsafe(queue.put_nowait, chunk)
                loop.call_soon_threadsafe(queue.put_nowait, None)
            except BaseException as exc:
                loop.call_soon_threadsafe(queue.put_nowait, exc)

        task = loop.run_in_executor(None, run)
        while True:
            item = await queue.get()
            if item is None:
                break
            if isinstance(item, BaseException):
                raise item
            yield item
        await task

    async def prompt_events(self, text: str) -> AsyncIterator[Event]:
        queue: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def on_event(ev: Event) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, ev)

        unsubscribe = self.agent.subscribe(on_event)
        task = loop.run_in_executor(None, self.agent.prompt, text)
        try:
            while True:
                ev = await queue.get()
                yield ev
                if ev.type == AGENT_END:
                    break
            await task
        finally:
            unsubscribe()

    async def prompt_stream_events(self, text: str) -> AsyncIterator[Event]:
        queue: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()

        def on_event(ev: Event) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, ev)

        def run() -> None:
            for _ in self.agent.prompt_stream(text):
                pass

        unsubscribe = self.agent.subscribe(on_event)
        task = loop.run_in_executor(None, run)
        try:
            while True:
                ev = await queue.get()
                yield ev
                if ev.type == AGENT_END:
                    break
            await task
        finally:
            unsubscribe()
