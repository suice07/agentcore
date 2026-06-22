from __future__ import annotations

import json
import os
import urllib.request
from typing import Callable, Dict, Iterable, Optional, Protocol, Sequence, Union

from .messages import Message, ToolCall, Usage
from .tools import ToolSpec


class ChatModel(Protocol):
    def generate(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> Message:
        """Return the next assistant message."""


class MockModel:
    """Small deterministic model for tests and examples.

    `responses` can contain Message objects or callables taking
    `(messages, tools) -> Message`.
    """

    def __init__(self, responses: Iterable[Union[Message, Callable[[Sequence[Message], Sequence[ToolSpec]], Message]]]):
        self._responses = list(responses)
        self.calls = 0

    def generate(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> Message:
        if self.calls >= len(self._responses):
            raise RuntimeError("MockModel has no more responses")
        item = self._responses[self.calls]
        self.calls += 1
        if callable(item):
            return item(messages, tools)
        return item


Transport = Callable[[Dict, Dict[str, str]], Dict]


class OpenAIChatModel:
    """Minimal OpenAI-compatible Chat Completions adapter.

    It intentionally uses only the standard library. Pass a custom `transport`
    for tests or for routing through an internal gateway. The default transport
    calls `POST {base_url}/chat/completions`.
    """

    def __init__(
        self,
        model: str,
        api_key: Optional[str] = None,
        base_url: str = "https://api.openai.com/v1",
        temperature: float = 0.0,
        max_tokens: Optional[int] = None,
        transport: Optional[Transport] = None,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.transport = transport or self._http_transport

    def generate(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> Message:
        payload = {
            "model": self.model,
            "messages": [message_to_openai(m) for m in messages],
            "temperature": self.temperature,
        }
        if self.max_tokens is not None:
            payload["max_tokens"] = self.max_tokens
        if tools:
            payload["tools"] = [tool_to_openai(t) for t in tools]

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        data = self.transport(payload, headers)
        choice = data["choices"][0]["message"]
        usage = data.get("usage") or {}
        calls = []
        for raw in choice.get("tool_calls") or []:
            fn = raw.get("function") or {}
            raw_args = fn.get("arguments") or "{}"
            try:
                args = json.loads(raw_args)
            except json.JSONDecodeError:
                args = {"_raw": raw_args}
            calls.append(ToolCall(raw.get("id") or fn.get("name") or "tool-call", fn.get("name", ""), args))
        return Message(
            role="assistant",
            content=choice.get("content") or "",
            tool_calls=calls,
            usage=Usage(
                input_tokens=int(usage.get("prompt_tokens") or 0),
                output_tokens=int(usage.get("completion_tokens") or 0),
                total_tokens=int(usage.get("total_tokens") or 0),
            ),
        )

    def _http_transport(self, payload: Dict, headers: Dict[str, str]) -> Dict:
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:  # nosec: caller controls base_url
            return json.loads(resp.read().decode("utf-8"))


def message_to_openai(msg: Message) -> Dict:
    if msg.role == "assistant" and msg.tool_calls:
        return {
            "role": "assistant",
            "content": msg.content or None,
            "tool_calls": [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": json.dumps(c.args, ensure_ascii=False)},
                }
                for c in msg.tool_calls
            ],
        }
    if msg.role == "tool":
        return {"role": "tool", "tool_call_id": msg.tool_call_id, "content": msg.content}
    return {"role": msg.role, "content": msg.content}


def tool_to_openai(tool: ToolSpec) -> Dict:
    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.schema,
        },
    }
