# agentcore

`agentcore` is a small, dependency-free Python agent runtime inspired by the design of `voocel/agentcore`. It focuses on the execution core of an AI agent rather than trying to be a full LangChain-style ecosystem.

The project is meant to be easy to read, embed, and extend: a minimal agent loop, structured messages, tool calling, event subscriptions, permission gates, context projection, sub-agent delegation, and simple session persistence.

## What It Includes

- `Agent`: synchronous multi-turn agent loop with tool calling.
- `AsyncAgent`: async facade for `await agent.prompt(...)` and async event iteration.
- `Message` / `ToolCall`: structured conversation and tool-call primitives.
- `Event`: lifecycle events for UI, logs, and debugging.
- Text streaming via `prompt_stream(...)` and `message_update` events for models that expose `stream(...)`.
- `Tool` ABI: small tool protocol with `execute`, `validate`, and `preview` hooks.
- Built-in tools: `read`, `write`, `edit`, and `bash`.
- `FileReadState`: read-before-write/edit protection for existing files.
- `PermissionEngine`: simple strict/balanced/auto/trust tool gate.
- `TrimContextManager`: keeps system messages and recent history.
- `SummaryContextManager`: summarizes older messages with a pluggable summarizer.
- Safe tool-call batching with opt-in `concurrency_safe` tools.
- `SubAgentTool`: single, parallel, chain, and background delegation with stoppable background tasks.
- `TraceRecorder` and trace hooks for lightweight instrumentation.
- Provider adapters: `OpenAIChatModel`, `OpenAIResponsesModel`, `AnthropicMessagesModel`, and `GeminiGenerateModel`.
- `FileSessionStore`: JSONL/JSON persistence for messages and background tasks.

## Quick Start

```bash
cd /Users/auier/code/agentcore
PYTHONPATH=src python3 examples/single.py
PYTHONPATH=src python3 -m unittest discover -s tests
```

## Minimal Example

```python
from agentcore import Agent, MockModel, ReadTool, ToolCall, assistant

model = MockModel([
    assistant(tool_calls=[ToolCall("call-1", "read", {"path": "README.md"})]),
    assistant("I read the README."),
])

agent = Agent(
    model=model,
    system_prompt="You are a coding assistant.",
    tools=[ReadTool(".")],
)

agent.subscribe(lambda ev: print(ev.type, ev.tool or ""))
final = agent.prompt("Read the README")
print(final.content)
```

## OpenAI-Compatible Model

```python
from agentcore import Agent, OpenAIChatModel, ReadTool

model = OpenAIChatModel("gpt-4o-mini")
agent = Agent(model, tools=[ReadTool(".")])
```

`OpenAIChatModel` reads `OPENAI_API_KEY` by default. You can also pass `base_url` for an internal gateway or a custom `transport(payload, headers)` for tests.

For the Responses API, use `OpenAIResponsesModel` with the same constructor style:

```python
from agentcore import Agent, OpenAIResponsesModel

agent = Agent(OpenAIResponsesModel("gpt-4.1-mini"))
```

## Streaming Text

```python
from agentcore import Agent, OpenAIChatModel

agent = Agent(OpenAIChatModel("gpt-4o-mini"))

for chunk in agent.prompt_stream("Write one sentence"):
    print(chunk, end="")
```

Streaming currently covers text-only turns. Tool calls still use the normal `prompt(...)` loop.

## Async Events

```python
from agentcore import AsyncAgent, MockModel, assistant

agent = AsyncAgent(MockModel([assistant("done")]))

async for ev in agent.prompt_events("hello"):
    print(ev.type)
```

## Session Persistence

```python
from agentcore import FileSessionStore

store = FileSessionStore(".agentcore_sessions")
store.save_messages("demo", agent.export_messages())
agent.import_messages(store.load_messages("demo"))
```

## Current Scope

This is a compact runtime, not a full application framework. It deliberately avoids hard dependencies so the core can run on a plain Python 3.9 environment.

Still simplified compared with the Go project:

- streaming is text-first and does not execute streamed tool-call deltas yet;
- provider adapters are intentionally minimal and use standard-library HTTP;
- default summary compression is extractive unless you inject a model-backed summarizer;
- tool concurrency is opt-in per tool, and cancellation is cooperative for background tasks.

## Development

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 -m unittest discover -s tests
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 examples/single.py
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 examples/subagents.py
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 examples/async_and_session.py
```
