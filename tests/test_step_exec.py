from __future__ import annotations
from pathlib import Path
from typing import Any
import pytest
from agent_cli.config import AgentConfig
from agent_cli.step_exec import execute_guarded_tool
from agent_cli.tools import ToolResult

def test_execute_guarded_tool_blocks_any_repeated_signature(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = 0

    def fake_run_tool(*_args: Any, **_kwargs: Any) -> ToolResult:
        nonlocal calls
        calls += 1
        return ToolResult(True, "bash exit=0: emerge --info", "ok output", "bash:[('command', 'emerge --info')]")

    monkeypatch.setattr("agent_cli.step_exec.run_tool", fake_run_tool)
    cfg, seen = AgentConfig(workdir=tmp_path), set()

    first = execute_guarded_tool("bash", {"command": "emerge --info"}, cfg, 10, None, None, None, seen)  # type: ignore[arg-type]
    second = execute_guarded_tool("bash", {"command": "emerge --info"}, cfg, 10, None, None, None, seen)  # type: ignore[arg-type]
    assert first.ok
    assert not second.ok
    assert "заблокирован повтор" in second.summary
    assert calls == 1
