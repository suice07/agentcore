# agentcore

`agentcore` is a small, dependency-free Python agent runtime inspired by the design of `voocel/agentcore`. It focuses on the execution core of an AI agent rather than trying to be a full LangChain-style ecosystem.

The project is meant to be easy to read, embed, and extend: a minimal agent loop, structured messages, tool calling, event subscriptions, permission gates, context projection, sub-agent delegation, and simple session persistence.

## What It Includes

- `Agent`: synchronous multi-turn agent loop with tool calling.
- `AsyncAgent`: async facade for `await agent.prompt(...)` and async event iteration.
- `Message` / `ToolCall`: structured conversation and tool-call primitives.
- `Event`: lifecycle events for UI, logs, and debugging.
- Text streaming via `prompt_stream(...)` and `message_update` events, including streamed tool-call deltas for supported providers.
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
- Run control: `steer`, `follow_up`, `inject`, `abort`, `continue_run`, and `wait_for_idle`.

## Quick Start

```bash
git clone https://github.com/suice07/agentcore.git
cd agentcore
PYTHONPATH=src python3 examples/single.py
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

`OpenAIChatModel` reads `OPENAI_API_KEY` by default. You can also pass `base_url` for an internal gateway or a custom `transport(payload, headers)` for local stubs and proxies.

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

When a supported provider streams tool-call deltas, `Agent` aggregates the call, executes the tool, and continues the next streamed turn. Text chunks are yielded as they arrive; tool results are emitted through the normal tool execution events.

## Async Events

```python
from agentcore import AsyncAgent, MockModel, assistant

agent = AsyncAgent(MockModel([assistant("done")]))

async for ev in agent.prompt_events("hello"):
    print(ev.type)
```

## Run Control

Call control methods from another thread while `prompt()` is running:

```python
from agentcore import Agent, AgentAborted

agent = Agent(model)
# Assume another thread has started agent.prompt("Do the task").
agent.steer("Check the latest requirements")  # enters the next model turn
agent.follow_up("Summarize the outcome")  # runs after the current answer
agent.abort()  # requests cancellation
agent.wait_for_idle(timeout=10)
```

`inject(message)` returns `steered_current_run`, `resumed_idle_run`, or `queued`.
An idle assistant-tail session resumes in a background thread. Inspect `last_error`
after `wait_for_idle()` if that background run fails. Use `continue_run()` to resume
existing history and queued input synchronously. `AsyncAgent` exposes the same
control methods, plus async `wait_for_idle()` and `continue_run()`.

Cancellation is cooperative: it is checked between model calls, streamed chunks,
and tool calls. A blocking provider request or tool must return before cancellation
can complete. A cancelled synchronous run raises `AgentAborted`; the final
`agent_end` event has `summary["aborted"] == True`.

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

- streamed tool-call delta execution currently covers OpenAI Chat Completions and basic OpenAI Responses function-call events;
- provider adapters are intentionally minimal and use standard-library HTTP;
- default summary compression is extractive unless you inject a model-backed summarizer;
- tool concurrency is opt-in per tool, and cancellation is cooperative for background tasks.

## Development

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 examples/single.py
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 examples/subagents.py
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 examples/async_and_session.py
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 -m unittest discover -s tests -v
```
