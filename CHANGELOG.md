# Changelog

## 0.3.0

- Add cooperative run control: `steer`, `follow_up`, `inject`, `abort`,
  `continue_run`, and `wait_for_idle` on `Agent` and `AsyncAgent`.
- Preserve tool-call/result history when cancellation arrives during a tool batch.
- Support streamed tool-call deltas in OpenAI Chat Completions and basic OpenAI
  Responses function-call events.
- Add concurrent run-control tests and document cancellation boundaries.

Cancellation is cooperative. A blocking model request or tool must return before
the run can stop.
