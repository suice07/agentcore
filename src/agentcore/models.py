from __future__ import annotations

import json
import os
import urllib.request
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Protocol, Sequence, Union

from .messages import Message, StreamDelta, ToolCall, Usage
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
StreamTransport = Callable[[Dict, Dict[str, str]], Iterable[Union[str, Dict]]]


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
        stream_transport: Optional[StreamTransport] = None,
    ) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY", "")
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self._custom_transport = transport is not None
        self._custom_stream_transport = stream_transport is not None
        self.transport = transport or self._http_transport
        self.stream_transport = stream_transport or self._http_stream_transport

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

    def stream(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> Iterator[Union[str, StreamDelta]]:
        payload = {
            "model": self.model,
            "messages": [message_to_openai(m) for m in messages],
            "temperature": self.temperature,
            "stream": True,
        }
        if self.max_tokens is not None:
            payload["max_tokens"] = self.max_tokens
        if tools:
            payload["tools"] = [tool_to_openai(t) for t in tools]
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        for event in self.stream_transport(payload, headers):
            data = parse_stream_event(event)
            if not data:
                continue
            delta = ((data.get("choices") or [{}])[0]).get("delta") or {}
            content = delta.get("content")
            if content:
                yield content
            for raw_call in delta.get("tool_calls") or []:
                fn = raw_call.get("function") or {}
                yield StreamDelta(
                    tool_call_index=int(raw_call.get("index") or 0),
                    tool_call_id=raw_call.get("id"),
                    tool_call_name=fn.get("name"),
                    tool_call_arguments=fn.get("arguments") or "",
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

    def _http_stream_transport(self, payload: Dict, headers: Dict[str, str]) -> Iterable[Union[str, Dict]]:
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:  # nosec: caller controls base_url
            for raw in resp:
                line = raw.decode("utf-8").strip()
                if line:
                    yield line


class OpenAIResponsesModel(OpenAIChatModel):
    """Minimal OpenAI Responses API adapter.

    This is intentionally text-first. Function-call parsing is supported for
    simple `function_call` output items, while advanced Responses API item
    types can be handled later without changing the ChatModel protocol.
    """

    endpoint = "/responses"

    def generate(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> Message:
        payload = {"model": self.model, "input": [message_to_responses(m) for m in messages]}
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if self.max_tokens is not None:
            payload["max_output_tokens"] = self.max_tokens
        if tools:
            payload["tools"] = [tool_to_responses(t) for t in tools]
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        data = self._transport_to_endpoint(payload, headers, self.endpoint)
        usage = data.get("usage") or {}
        return Message(
            role="assistant",
            content=responses_text(data),
            tool_calls=responses_tool_calls(data),
            usage=Usage(
                input_tokens=int(usage.get("input_tokens") or 0),
                output_tokens=int(usage.get("output_tokens") or 0),
                total_tokens=int(usage.get("total_tokens") or 0),
            ),
        )

    def stream(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> Iterator[Union[str, StreamDelta]]:
        payload = {"model": self.model, "input": [message_to_responses(m) for m in messages], "stream": True}
        if self.temperature is not None:
            payload["temperature"] = self.temperature
        if self.max_tokens is not None:
            payload["max_output_tokens"] = self.max_tokens
        if tools:
            payload["tools"] = [tool_to_responses(t) for t in tools]
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        for event in self._http_stream_endpoint(payload, headers, self.endpoint):
            data = parse_stream_event(event)
            if not data:
                continue
            event_type = data.get("type")
            if event_type == "response.output_text.delta" and data.get("delta"):
                yield data["delta"]
            elif event_type == "response.output_item.added":
                item = data.get("item") or {}
                if item.get("type") == "function_call":
                    yield StreamDelta(
                        tool_call_index=int(data.get("output_index") or 0),
                        tool_call_id=item.get("call_id") or item.get("id"),
                        tool_call_name=item.get("name"),
                        tool_call_arguments=item.get("arguments") or "",
                        tool_call_arguments_replace=True,
                    )
            elif event_type == "response.function_call_arguments.delta":
                yield StreamDelta(
                    tool_call_index=int(data.get("output_index") or 0),
                    tool_call_arguments=data.get("delta") or "",
                )
            elif event_type == "response.output_item.done":
                item = data.get("item") or {}
                if item.get("type") == "function_call":
                    yield StreamDelta(
                        tool_call_index=int(data.get("output_index") or 0),
                        tool_call_id=item.get("call_id") or item.get("id"),
                        tool_call_name=item.get("name"),
                        tool_call_arguments=item.get("arguments") or "",
                        tool_call_arguments_replace=True,
                    )
            elif event_type == "response.function_call_arguments.done":
                yield StreamDelta(
                    tool_call_index=int(data.get("output_index") or 0),
                    tool_call_arguments=data.get("arguments") or "",
                    tool_call_arguments_replace=True,
                )

    def _transport_to_endpoint(self, payload: Dict, headers: Dict[str, str], endpoint: str) -> Dict:
        if self._custom_transport:
            return self.transport(payload, headers)
        req = urllib.request.Request(
            f"{self.base_url}{endpoint}",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:  # nosec: caller controls base_url
            return json.loads(resp.read().decode("utf-8"))

    def _http_stream_endpoint(self, payload: Dict, headers: Dict[str, str], endpoint: str) -> Iterable[Union[str, Dict]]:
        if self._custom_stream_transport:
            return self.stream_transport(payload, headers)
        req = urllib.request.Request(
            f"{self.base_url}{endpoint}",
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:  # nosec: caller controls base_url
            return [raw.decode("utf-8").strip() for raw in resp if raw.strip()]


class AnthropicMessagesModel:
    def __init__(self, model: str, api_key: Optional[str] = None, base_url: str = "https://api.anthropic.com/v1", max_tokens: int = 1024, transport: Optional[Transport] = None) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self.base_url = base_url.rstrip("/")
        self.max_tokens = max_tokens
        self.transport = transport or self._http_transport

    def generate(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> Message:
        system_text = "\n".join(m.content for m in messages if m.role == "system" and m.content)
        payload = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [message_to_anthropic(m) for m in messages if m.role != "system"],
        }
        if system_text:
            payload["system"] = system_text
        if tools:
            payload["tools"] = [tool_to_anthropic(t) for t in tools]
        headers = {"Content-Type": "application/json", "anthropic-version": "2023-06-01"}
        if self.api_key:
            headers["x-api-key"] = self.api_key
        data = self.transport(payload, headers)
        usage = data.get("usage") or {}
        return Message(
            role="assistant",
            content="".join(part.get("text", "") for part in data.get("content", []) if part.get("type") == "text"),
            tool_calls=[ToolCall(part.get("id") or part.get("name") or "tool-call", part.get("name", ""), part.get("input") or {}) for part in data.get("content", []) if part.get("type") == "tool_use"],
            usage=Usage(input_tokens=int(usage.get("input_tokens") or 0), output_tokens=int(usage.get("output_tokens") or 0), total_tokens=int(usage.get("input_tokens") or 0) + int(usage.get("output_tokens") or 0)),
        )

    def _http_transport(self, payload: Dict, headers: Dict[str, str]) -> Dict:
        req = urllib.request.Request(f"{self.base_url}/messages", data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=120) as resp:  # nosec: caller controls base_url
            return json.loads(resp.read().decode("utf-8"))


class GeminiGenerateModel:
    def __init__(self, model: str, api_key: Optional[str] = None, base_url: str = "https://generativelanguage.googleapis.com/v1beta", transport: Optional[Transport] = None) -> None:
        self.model = model
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self.base_url = base_url.rstrip("/")
        self.transport = transport or self._http_transport

    def generate(self, messages: Sequence[Message], tools: Sequence[ToolSpec]) -> Message:
        payload = {"contents": [message_to_gemini(m) for m in messages if m.role != "system"]}
        system_text = "\n".join(m.content for m in messages if m.role == "system" and m.content)
        if system_text:
            payload["systemInstruction"] = {"parts": [{"text": system_text}]}
        if tools:
            payload["tools"] = [{"functionDeclarations": [tool_to_gemini(t) for t in tools]}]
        headers = {"Content-Type": "application/json"}
        data = self.transport(payload, headers)
        candidate = (data.get("candidates") or [{}])[0]
        parts = ((candidate.get("content") or {}).get("parts") or [])
        usage = data.get("usageMetadata") or {}
        return Message(
            role="assistant",
            content="".join(part.get("text", "") for part in parts),
            tool_calls=[ToolCall((part.get("functionCall") or {}).get("name", "tool-call"), (part.get("functionCall") or {}).get("name", ""), (part.get("functionCall") or {}).get("args") or {}) for part in parts if part.get("functionCall")],
            usage=Usage(input_tokens=int(usage.get("promptTokenCount") or 0), output_tokens=int(usage.get("candidatesTokenCount") or 0), total_tokens=int(usage.get("totalTokenCount") or 0)),
        )

    def _http_transport(self, payload: Dict, headers: Dict[str, str]) -> Dict:
        suffix = f":generateContent?key={self.api_key}" if self.api_key else ":generateContent"
        req = urllib.request.Request(f"{self.base_url}/models/{self.model}{suffix}", data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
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


def parse_stream_event(event: Union[str, Dict]) -> Optional[Dict]:
    if isinstance(event, dict):
        return event
    line = event.strip()
    if not line or line == "data: [DONE]" or line == "[DONE]":
        return None
    if line.startswith("data:"):
        line = line[5:].strip()
    if not line:
        return None
    return json.loads(line)


def message_to_responses(msg: Message) -> Dict:
    if msg.role == "tool":
        return {"role": "tool", "content": msg.content, "tool_call_id": msg.tool_call_id}
    return {"role": msg.role, "content": msg.content}


def tool_to_responses(tool: ToolSpec) -> Dict:
    return {"type": "function", "name": tool.name, "description": tool.description, "parameters": tool.schema}


def responses_text(data: Dict) -> str:
    if data.get("output_text"):
        return data["output_text"]
    chunks: List[str] = []
    for item in data.get("output") or []:
        if item.get("type") == "message":
            for part in item.get("content") or []:
                if part.get("type") in {"output_text", "text"}:
                    chunks.append(part.get("text", ""))
    return "".join(chunks)


def responses_tool_calls(data: Dict) -> List[ToolCall]:
    calls: List[ToolCall] = []
    for item in data.get("output") or []:
        if item.get("type") == "function_call":
            raw_args = item.get("arguments") or "{}"
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
            except json.JSONDecodeError:
                args = {"_raw": raw_args}
            calls.append(ToolCall(item.get("call_id") or item.get("id") or item.get("name") or "tool-call", item.get("name", ""), args))
    return calls


def message_to_anthropic(msg: Message) -> Dict:
    if msg.role == "tool":
        return {"role": "user", "content": [{"type": "tool_result", "tool_use_id": msg.tool_call_id, "content": msg.content}]}
    if msg.role == "assistant" and msg.tool_calls:
        content = []
        if msg.content:
            content.append({"type": "text", "text": msg.content})
        for call in msg.tool_calls:
            content.append({"type": "tool_use", "id": call.id, "name": call.name, "input": call.args})
        return {"role": "assistant", "content": content}
    role = "assistant" if msg.role == "assistant" else "user"
    return {"role": role, "content": msg.content}


def tool_to_anthropic(tool: ToolSpec) -> Dict:
    return {"name": tool.name, "description": tool.description, "input_schema": tool.schema}


def message_to_gemini(msg: Message) -> Dict:
    role = "model" if msg.role == "assistant" else "user"
    if msg.role == "tool":
        return {"role": "function", "parts": [{"functionResponse": {"name": msg.name or "tool", "response": {"content": msg.content}}}]}
    parts = []
    if msg.content:
        parts.append({"text": msg.content})
    for call in msg.tool_calls:
        parts.append({"functionCall": {"name": call.name, "args": call.args}})
    return {"role": role, "parts": parts or [{"text": ""}]}


def tool_to_gemini(tool: ToolSpec) -> Dict:
    return {"name": tool.name, "description": tool.description, "parameters": tool.schema}
