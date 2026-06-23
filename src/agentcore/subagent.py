from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from threading import Event as ThreadEvent, Thread
from typing import Any, Dict, List, Optional

from .agent import Agent
from .models import ChatModel
from .task import TaskEntry, TaskRuntime
from .tools import BaseTool, Tool, ToolOutput


@dataclass
class SubAgentConfig:
    name: str
    description: str
    model: ChatModel
    system_prompt: str = ""
    tools: List[Tool] = None  # type: ignore[assignment]
    max_turns: int = 20

    def __post_init__(self) -> None:
        if self.tools is None:
            self.tools = []


class SubAgentTool(BaseTool):
    name = "subagent"
    description = "Delegate work to configured sub-agents. Supports single, parallel, chain, and background modes."
    schema = {
        "type": "object",
        "properties": {
            "agent": {"type": "string"},
            "task": {"type": "string"},
            "tasks": {"type": "array"},
            "chain": {"type": "array"},
            "background": {"type": "boolean"},
            "description": {"type": "string"},
        },
    }

    def __init__(self, *configs: SubAgentConfig, task_runtime: Optional[TaskRuntime] = None) -> None:
        self.configs = {cfg.name: cfg for cfg in configs}
        self.task_runtime = task_runtime

    def execute(self, args: Dict[str, Any]) -> ToolOutput:
        if args.get("background"):
            return self._background(args)
        if "tasks" in args:
            return self._parallel(args["tasks"])
        if "chain" in args:
            return self._chain(args["chain"])
        return self._single(args["agent"], args["task"])

    def _single(self, agent_name: str, task: str) -> ToolOutput:
        output = self._run(agent_name, task)
        return ToolOutput(output, {"agent": agent_name, "task": task})

    def _parallel(self, tasks: List[Dict[str, str]]) -> ToolOutput:
        results = []
        with ThreadPoolExecutor(max_workers=min(4, max(1, len(tasks)))) as pool:
            futures = {pool.submit(self._run, item["agent"], item["task"]): item for item in tasks}
            for future in as_completed(futures):
                item = futures[future]
                try:
                    results.append({"agent": item["agent"], "task": item["task"], "output": future.result()})
                except BaseException as exc:
                    results.append({"agent": item["agent"], "task": item["task"], "error": str(exc)})
        return ToolOutput(str(results), {"results": results})

    def _chain(self, chain: List[Dict[str, str]]) -> ToolOutput:
        previous = ""
        results = []
        for step, item in enumerate(chain, start=1):
            task = item["task"].replace("{previous}", previous)
            previous = self._run(item["agent"], task)
            results.append({"step": step, "agent": item["agent"], "output": previous})
        return ToolOutput(previous, {"results": results})

    def _background(self, args: Dict[str, Any]) -> ToolOutput:
        if self.task_runtime is None:
            raise RuntimeError("background mode requires TaskRuntime")
        task_id = self.task_runtime.next_id("subagent")
        stop_event = ThreadEvent()
        entry = TaskEntry(task_id, "subagent", args.get("description") or args["task"])
        entry.cancel = stop_event.set
        self.task_runtime.register(entry)

        def worker() -> None:
            try:
                result = self._run(args["agent"], args["task"])
                if stop_event.is_set():
                    return
                self.task_runtime.complete(task_id, result=result)
            except BaseException as exc:
                if stop_event.is_set():
                    return
                self.task_runtime.complete(task_id, error=str(exc))

        Thread(target=worker, daemon=True).start()
        return ToolOutput(f"started background subagent task {task_id}", {"task_id": task_id})

    def _run(self, agent_name: str, task: str) -> str:
        cfg = self.configs.get(agent_name)
        if cfg is None:
            raise ValueError(f"unknown subagent: {agent_name}")
        agent = Agent(cfg.model, cfg.system_prompt, cfg.tools, max_turns=cfg.max_turns)
        return agent.prompt(task).content
