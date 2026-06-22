from __future__ import annotations

import asyncio
from typing import AsyncIterator, Optional, Sequence

from .agent import Agent
from .context import TrimContextManager
from .events import AGENT_END, Event
from .messages import Message
from .models import ChatModel
from .permission import ToolGate
from .tools import Tool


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
    ) -> None:
        self.agent = Agent(model, system_prompt, tools, max_turns, context_manager, tool_gate)

    @property
    def messages(self):
        return self.agent.messages

    def subscribe(self, listener):
        return self.agent.subscribe(listener)

    async def prompt(self, text: str) -> Message:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self.agent.prompt, text)

    async def prompt_messages(self, prompts: Sequence[Message]) -> Message:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(None, self.agent.prompt_messages, prompts)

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

