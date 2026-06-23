from __future__ import annotations

import difflib
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

from .tools import BaseTool, ToolOutput, ValidationResult


@dataclass
class FileStamp:
    mtime_ns: int
    size: int
    partial: bool = False


class FileReadState:
    def __init__(self) -> None:
        self._stamps: Dict[str, FileStamp] = {}

    def set(self, path: Path, partial: bool = False) -> None:
        stat = path.stat()
        self._stamps[str(path.resolve())] = FileStamp(stat.st_mtime_ns, stat.st_size, partial)

    def get(self, path: Path) -> Optional[FileStamp]:
        return self._stamps.get(str(path.resolve()))


class WorkspaceTool(BaseTool):
    def __init__(self, root: str = ".") -> None:
        self.root = Path(root).resolve()

    def resolve(self, value: str) -> Path:
        path = Path(value)
        if not path.is_absolute():
            path = self.root / path
        return path.resolve()


class ReadTool(WorkspaceTool):
    name = "read"
    capability = "read"
    concurrency_safe = True
    description = "Read a file or list a directory inside the workspace."
    schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "offset": {"type": "integer"},
            "limit": {"type": "integer"},
        },
        "required": ["path"],
    }

    def __init__(self, root: str = ".", state: Optional[FileReadState] = None, max_bytes: int = 50000) -> None:
        super().__init__(root)
        self.state = state
        self.max_bytes = max_bytes

    def execute(self, args: Dict[str, Any]) -> ToolOutput:
        path = self.resolve(args["path"])
        if path.is_dir():
            entries = []
            for child in sorted(path.iterdir(), key=lambda p: p.name):
                entries.append(child.name + ("/" if child.is_dir() else ""))
            return ToolOutput("\n".join(entries), {"path": str(path), "kind": "directory"})
        if not path.exists():
            raise FileNotFoundError(str(path))
        data = path.read_bytes()
        if b"\x00" in data[:4096]:
            raise ValueError(f"cannot read binary file: {path}")
        text = data.decode("utf-8", errors="replace")
        lines = text.splitlines()
        offset = int(args.get("offset") or 1)
        limit = int(args.get("limit") or 2000)
        selected = lines[max(offset - 1, 0) : max(offset - 1, 0) + limit]
        numbered = []
        total_bytes = 0
        for idx, line in enumerate(selected, start=offset):
            rendered = f"{idx}\t{line}"
            total_bytes += len(rendered.encode("utf-8"))
            if total_bytes > self.max_bytes:
                numbered.append("... [truncated]")
                break
            numbered.append(rendered)
        partial = offset != 1 or limit < len(lines)
        if self.state is not None:
            self.state.set(path, partial=partial)
        return ToolOutput("\n".join(numbered), {"path": str(path), "partial": partial})


class WriteTool(WorkspaceTool):
    name = "write"
    capability = "write"
    description = "Write a complete file. Existing files require a prior full read when state is enabled."
    schema = {
        "type": "object",
        "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
        "required": ["path", "content"],
    }

    def __init__(self, root: str = ".", state: Optional[FileReadState] = None) -> None:
        super().__init__(root)
        self.state = state

    def validate(self, args: Dict[str, Any]) -> ValidationResult:
        path = self.resolve(args["path"])
        if self.state is None or not path.exists():
            return ValidationResult(True)
        stamp = self.state.get(path)
        if stamp is None or stamp.partial:
            return ValidationResult(False, "File has not been fully read yet. Read it before writing.", 2)
        stat = path.stat()
        if stat.st_mtime_ns != stamp.mtime_ns or stat.st_size != stamp.size:
            return ValidationResult(False, "File changed since it was read. Read it again before writing.", 3)
        return ValidationResult(True)

    def preview(self, args: Dict[str, Any]) -> Optional[str]:
        path = self.resolve(args["path"])
        new = args["content"].splitlines(keepends=True)
        old = path.read_text(errors="replace").splitlines(keepends=True) if path.exists() else []
        return "".join(difflib.unified_diff(old, new, fromfile=str(path), tofile=str(path)))[:4000]

    def execute(self, args: Dict[str, Any]) -> ToolOutput:
        path = self.resolve(args["path"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(args["content"])
        return ToolOutput(f"wrote {len(args['content'])} chars to {path}", {"path": str(path)})


class EditTool(WorkspaceTool):
    name = "edit"
    capability = "write"
    description = "Replace text in an existing file. Requires prior full read when state is enabled."
    schema = {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "old": {"type": "string"},
            "new": {"type": "string"},
            "replace_all": {"type": "boolean"},
        },
        "required": ["path", "old", "new"],
    }

    def __init__(self, root: str = ".", state: Optional[FileReadState] = None) -> None:
        super().__init__(root)
        self.state = state

    def validate(self, args: Dict[str, Any]) -> ValidationResult:
        return WriteTool(str(self.root), self.state).validate({"path": args["path"], "content": ""})

    def preview(self, args: Dict[str, Any]) -> Optional[str]:
        path = self.resolve(args["path"])
        old_text = path.read_text(errors="replace")
        new_text = apply_replace(old_text, args["old"], args["new"], bool(args.get("replace_all")))
        return "".join(difflib.unified_diff(old_text.splitlines(True), new_text.splitlines(True), fromfile=str(path), tofile=str(path)))[:4000]

    def execute(self, args: Dict[str, Any]) -> ToolOutput:
        path = self.resolve(args["path"])
        old_text = path.read_text(errors="replace")
        new_text = apply_replace(old_text, args["old"], args["new"], bool(args.get("replace_all")))
        path.write_text(new_text)
        return ToolOutput(f"edited {path}", {"path": str(path)})


class BashTool(WorkspaceTool):
    name = "bash"
    capability = "exec"
    interrupt_behavior = "cancel"
    description = "Execute a shell command in the workspace."
    schema = {
        "type": "object",
        "properties": {
            "command": {"type": "string"},
            "timeout": {"type": "integer"},
            "workdir": {"type": "string"},
        },
        "required": ["command"],
    }

    def execute(self, args: Dict[str, Any]) -> ToolOutput:
        workdir = self.resolve(args.get("workdir") or ".")
        proc = subprocess.run(
            args["command"],
            shell=True,
            cwd=str(workdir),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=int(args.get("timeout") or 120),
        )
        output = proc.stdout[-50000:]
        return ToolOutput(output, {"exit_code": proc.returncode}, is_error=proc.returncode != 0)


def apply_replace(content: str, old: str, new: str, replace_all: bool = False) -> str:
    count = content.count(old)
    if count == 0:
        raise ValueError("old text not found")
    if count > 1 and not replace_all:
        raise ValueError("old text is not unique; pass replace_all=true")
    return content.replace(old, new) if replace_all else content.replace(old, new, 1)
