from agentcore import Agent, MockModel, ReadTool, ToolCall, assistant


def main() -> None:
    model = MockModel(
        [
            assistant(tool_calls=[ToolCall("call-1", "read", {"path": "README.md", "limit": 20})]),
            assistant("README 已读取。这个项目是一个轻量 Python agent runtime。"),
        ]
    )
    agent = Agent(model, system_prompt="你是一个编程助手。", tools=[ReadTool(".")])
    agent.subscribe(lambda ev: print(f"[{ev.type}] {ev.tool or ''}"))
    final = agent.prompt("读 README 并总结")
    print("\nAssistant:", final.content)


if __name__ == "__main__":
    main()
