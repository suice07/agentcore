import threading
import unittest

from agentcore import Agent, AgentAborted, BaseTool, MockModel, StreamDelta, ToolCall, ToolOutput, assistant


class BlockingModel:
    def __init__(self, response):
        self.entered = threading.Event()
        self.release = threading.Event()
        self.response = response

    def generate(self, messages, tools):
        self.entered.set()
        if not self.release.wait(2):
            raise TimeoutError("model was not released")
        return self.response


class BlockingTool(BaseTool):
    name = "block"
    schema = {"type": "object", "properties": {}}

    def __init__(self):
        self.entered = threading.Event()
        self.release = threading.Event()

    def execute(self, args):
        self.entered.set()
        if not self.release.wait(2):
            raise TimeoutError("tool was not released")
        return ToolOutput("done")


def run_in_thread(fn):
    outcome = {}

    def runner():
        try:
            outcome["result"] = fn()
        except BaseException as exc:
            outcome["error"] = exc

    thread = threading.Thread(target=runner)
    thread.start()
    return thread, outcome


class RunControlTests(unittest.TestCase):
    def test_steer_during_model_call_reaches_next_turn(self):
        model = BlockingModel(assistant("first"))

        class SecondModel:
            def __init__(self):
                self.calls = 0

            def generate(self, messages, tools):
                self.calls += 1
                if self.calls == 1:
                    return model.generate(messages, tools)
                self_messages = [msg.content for msg in messages]
                self_test.assertIn("change course", self_messages)
                return assistant("second")

        self_test = self
        agent = Agent(SecondModel())
        thread, outcome = run_in_thread(lambda: agent.prompt("start"))
        self.assertTrue(model.entered.wait(1))
        agent.steer("change course")
        model.release.set()
        thread.join(2)
        self.assertFalse(thread.is_alive())
        self.assertNotIn("error", outcome)
        self.assertEqual(outcome["result"].content, "second")

    def test_follow_up_runs_after_first_answer(self):
        blocking = BlockingModel(assistant("first"))
        seen = []

        def first(messages, tools):
            seen.append([msg.content for msg in messages])
            return blocking.generate(messages, tools)

        def second(messages, tools):
            seen.append([msg.content for msg in messages])
            return assistant("second")

        agent = Agent(MockModel([first, second]))
        thread, outcome = run_in_thread(lambda: agent.prompt("start"))
        self.assertTrue(blocking.entered.wait(1))
        agent.follow_up("extra")
        blocking.release.set()
        thread.join(2)
        self.assertFalse(thread.is_alive())
        self.assertEqual(outcome["result"].content, "second")
        self.assertNotIn("extra", seen[0])
        self.assertIn("extra", seen[1])

    def test_abort_during_tool_batch_preserves_tool_results(self):
        tool = BlockingTool()
        model = MockModel([
            assistant(tool_calls=[ToolCall("a", "block", {}), ToolCall("b", "block", {})]),
        ])
        agent = Agent(model, tools=[tool])
        thread, outcome = run_in_thread(lambda: agent.prompt("start"))
        self.assertTrue(tool.entered.wait(1))
        self.assertTrue(agent.abort())
        tool.release.set()
        thread.join(2)
        self.assertFalse(thread.is_alive())
        self.assertIsInstance(outcome.get("error"), AgentAborted)
        results = [msg for msg in agent.messages if msg.role == "tool"]
        self.assertEqual([msg.tool_call_id for msg in results], ["a", "b"])
        self.assertTrue(results[1].metadata["is_error"])
        self.assertTrue(agent.wait_for_idle(0))

    def test_inject_resumes_assistant_tail(self):
        agent = Agent(MockModel([assistant("first"), assistant("second")]))
        agent.prompt("start")
        self.assertEqual(agent.inject("next"), "resumed_idle_run")
        self.assertTrue(agent.wait_for_idle(2))
        self.assertEqual(agent.messages[-1].content, "second")
        self.assertEqual(agent.messages[-2].content, "next")

    def test_inject_queues_before_first_run(self):
        agent = Agent(MockModel([assistant("done")]))
        self.assertEqual(agent.inject("queued"), "queued")
        self.assertEqual(agent.continue_run().content, "done")
        self.assertEqual(agent.messages[0].content, "queued")

    def test_abort_during_model_call_does_not_commit_response(self):
        model = BlockingModel(assistant("too late"))
        agent = Agent(model)
        thread, outcome = run_in_thread(lambda: agent.prompt("start"))
        self.assertTrue(model.entered.wait(1))
        self.assertTrue(agent.abort())
        model.release.set()
        thread.join(2)
        self.assertIsInstance(outcome.get("error"), AgentAborted)
        self.assertEqual([msg.role for msg in agent.messages], ["user"])

    def test_abort_stream_at_chunk_boundary(self):
        class StreamModel:
            def stream(self, messages, tools):
                yield "first"
                yield "second"

        agent = Agent(StreamModel())
        stream = agent.prompt_stream("start")
        self.assertEqual(next(stream), "first")
        self.assertTrue(agent.abort())
        with self.assertRaises(AgentAborted):
            next(stream)
        self.assertTrue(agent.wait_for_idle(0))
        self.assertEqual([msg.role for msg in agent.messages], ["user"])

    def test_streamed_tool_call_continues_to_next_turn(self):
        class EchoTool(BaseTool):
            name = "echo"
            schema = {"type": "object", "properties": {"text": {"type": "string"}}}

            def execute(self, args):
                return ToolOutput(args["text"])

        class StreamModel:
            def __init__(self):
                self.calls = 0

            def stream(self, messages, tools):
                self.calls += 1
                if self.calls == 1:
                    yield StreamDelta(tool_call_index=0, tool_call_id="call-1", tool_call_name="echo", tool_call_arguments='{"text":')
                    yield StreamDelta(tool_call_index=0, tool_call_arguments='"hello"}')
                else:
                    self_test.assertEqual(messages[-1].content, "hello")
                    yield "done"

        self_test = self
        agent = Agent(StreamModel(), tools=[EchoTool()])
        self.assertEqual("".join(agent.prompt_stream("start")), "done")
        self.assertEqual([msg.role for msg in agent.messages], ["user", "assistant", "tool", "assistant"])


if __name__ == "__main__":
    unittest.main()
