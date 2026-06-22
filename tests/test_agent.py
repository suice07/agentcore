import tempfile
import unittest
from pathlib import Path

from agentcore import (
    Agent,
    AsyncAgent,
    FileReadState,
    FileSessionStore,
    MockModel,
    OpenAIChatModel,
    PermissionEngine,
    ReadTool,
    SubAgentConfig,
    SubAgentTool,
    SummaryContextManager,
    ToolCall,
    ToolOutput,
    WriteTool,
    assistant,
)
from agentcore.tools import BaseTool


class AgentTests(unittest.TestCase):
    def test_tool_call_then_final_answer(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "hello.txt").write_text("hello")
            model = MockModel(
                [
                    assistant(tool_calls=[ToolCall("1", "read", {"path": "hello.txt"})]),
                    assistant("done"),
                ]
            )
            events = []
            agent = Agent(model, tools=[ReadTool(tmp)])
            agent.subscribe(lambda ev: events.append(ev.type))
            final = agent.prompt("read hello")
            self.assertEqual(final.content, "done")
            self.assertIn("tool_exec_start", events)
            self.assertEqual(agent.messages[-2].role, "tool")
            self.assertIn("hello", agent.messages[-2].content)

    def test_write_requires_full_read(self):
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, "hello.txt").write_text("hello")
            state = FileReadState()
            model = MockModel(
                [
                    assistant(tool_calls=[ToolCall("1", "write", {"path": "hello.txt", "content": "bye"})]),
                    assistant("saw validation error"),
                ]
            )
            agent = Agent(model, tools=[WriteTool(tmp, state)])
            agent.prompt("overwrite")
            tool_msg = agent.messages[-2]
            self.assertTrue(tool_msg.metadata["is_error"])
            self.assertIn("fully read", tool_msg.content)

    def test_subagent_single(self):
        child = SubAgentConfig("scout", "scout", MockModel([assistant("child result")]))
        parent_model = MockModel(
            [
                assistant(tool_calls=[ToolCall("1", "subagent", {"agent": "scout", "task": "work"})]),
                assistant("parent done"),
            ]
        )
        agent = Agent(parent_model, tools=[SubAgentTool(child)])
        final = agent.prompt("delegate")
        self.assertEqual(final.content, "parent done")
        self.assertIn("child result", agent.messages[-2].content)

    def test_openai_adapter_parses_tool_calls(self):
        def transport(payload, headers):
            self.assertEqual(payload["model"], "gpt-test")
            self.assertIn("tools", payload)
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call-1",
                                    "type": "function",
                                    "function": {"name": "read", "arguments": '{"path":"README.md"}'},
                                }
                            ],
                        }
                    }
                ],
                "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
            }

        model = OpenAIChatModel("gpt-test", api_key="test", transport=transport)
        msg = model.generate([assistant("hello")], [ReadTool(".").spec()])
        self.assertEqual(msg.tool_calls[0].name, "read")
        self.assertEqual(msg.tool_calls[0].args["path"], "README.md")
        self.assertEqual(msg.usage.total_tokens, 5)

    def test_async_agent_prompt(self):
        import asyncio

        async def run():
            agent = AsyncAgent(MockModel([assistant("async done")]))
            final = await agent.prompt("hello")
            return final.content

        self.assertEqual(asyncio.run(run()), "async done")

    def test_summary_context_manager(self):
        model = MockModel([assistant("final")])
        manager = SummaryContextManager(max_chars=120, keep_last=2)
        agent = Agent(model, system_prompt="sys", context_manager=manager)
        for i in range(8):
            agent.messages.append(assistant("old message " + str(i) + " " + ("x" * 30)))
        agent.prompt("now")
        self.assertIsNotNone(manager.summary)
        self.assertGreater(manager.last_snapshot.summary_chars, 0)

    def test_permission_uses_tool_capability(self):
        class CustomWriteTool(BaseTool):
            name = "custom_write"
            capability = "write"

            def execute(self, args):
                return ToolOutput("wrote")

        model = MockModel(
            [
                assistant(tool_calls=[ToolCall("1", "custom_write", {})]),
                assistant("done"),
            ]
        )
        agent = Agent(model, tools=[CustomWriteTool()], tool_gate=PermissionEngine(mode="balanced").gate)
        agent.prompt("write")
        self.assertTrue(agent.messages[-2].metadata["is_error"])
        self.assertIn("approval required", agent.messages[-2].content)

    def test_file_session_store_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = FileSessionStore(tmp)
            messages = [assistant("hello", [ToolCall("1", "read", {"path": "x"})])]
            store.save_messages("s1", messages)
            loaded = store.load_messages("s1")
            self.assertEqual(loaded[0].content, "hello")
            self.assertEqual(loaded[0].tool_calls[0].args["path"], "x")


if __name__ == "__main__":
    unittest.main()
