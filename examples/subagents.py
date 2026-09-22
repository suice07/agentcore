from agentcore import Agent, MockModel, SubAgentConfig, SubAgentTool, ToolCall, assistant


def main() -> None:
    scout = SubAgentConfig(
        name="scout",
        description="快速探索者",
        model=MockModel([assistant("scout 发现：目录里有 README、src 和 examples。")]),
    )
    parent_model = MockModel(
        [
            assistant(tool_calls=[ToolCall("call-1", "subagent", {"agent": "scout", "task": "看看项目结构"})]),
            assistant("子 agent 已完成探索，我会基于它的发现继续。"),
        ]
    )
    agent = Agent(parent_model, tools=[SubAgentTool(scout)])
    print(agent.prompt("委派 scout 探索项目").content)


if __name__ == "__main__":
    main()
