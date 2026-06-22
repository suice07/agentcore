import asyncio
import tempfile

from agentcore import AsyncAgent, FileSessionStore, MockModel, SummaryContextManager, assistant


async def main() -> None:
    manager = SummaryContextManager(max_chars=200, keep_last=4)
    agent = AsyncAgent(MockModel([assistant("async session done")]), context_manager=manager)

    async for ev in agent.prompt_events("hello async"):
        print(ev.type)

    with tempfile.TemporaryDirectory() as tmp:
        store = FileSessionStore(tmp)
        store.save_messages("demo", agent.messages)
        loaded = store.load_messages("demo")
        print(f"saved and loaded {len(loaded)} messages")


if __name__ == "__main__":
    asyncio.run(main())

