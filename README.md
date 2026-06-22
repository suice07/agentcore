# agentcore

`agentcore` is a small, dependency-free Python agent runtime inspired by the design of `voocel/agentcore`. It focuses on the execution core of an AI agent rather than trying to be a full LangChain-style ecosystem.

The project is meant to be easy to read, embed, and extend: a minimal agent loop, structured messages, tool calling, event subscriptions, permission gates, context projection, sub-agent delegation, and simple session persistence.

## What It Includes

- `Agent`: synchronous multi-turn agent loop with tool calling.
- `AsyncAgent`: async facade for `await agent.prompt(...)` and async event iteration.
- `Message` / `ToolCall`: structured conversation and tool-call primitives.
- `Event`: lifecycle events for UI, logs, and debugging.
- `Tool` ABI: small tool protocol with `execute`, `validate`, and `preview` hooks.
- Built-in tools: `read`, `write`, `edit`, and `bash`.
- `FileReadState`: read-before-write/edit protection for existing files.
- `PermissionEngine`: simple strict/balanced/auto/trust tool gate.
- `TrimContextManager`: keeps system messages and recent history.
- `SummaryContextManager`: summarizes older messages with a pluggable summarizer.
- `SubAgentTool`: single, parallel, chain, and background delegation.
- `OpenAIChatModel`: standard-library OpenAI-compatible Chat Completions adapter.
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

- no true token-by-token streaming yet;
- only OpenAI-compatible Chat Completions is included as a real provider adapter;
- default summary compression is extractive unless you inject a model-backed summarizer;
- tool execution concurrency and cancellation are intentionally basic.

## Development

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 -m unittest discover -s tests
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 examples/single.py
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 examples/subagents.py
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 examples/async_and_session.py
```

