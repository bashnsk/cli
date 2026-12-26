from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from agent_cli.config import AgentConfig
from agent_cli.step_exec import execute_guarded_tool

def test_execute_guarded_tool_blocks_repeated_failed_signature(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = 0

    def fake_run_tool(*_args: Any, **_kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        from agent_cli.tools import ToolResult

        return ToolResult(False, "web_search fail", "timeout", "web_search:[('query', 'test')]")

    monkeypatch.setattr("agent_cli.step_exec.run_tool", fake_run_tool)
    cfg = AgentConfig(workdir=tmp_path)
    blocked: set[str] = set()

    first = execute_guarded_tool("web_search", {"query": "test"}, cfg, 10, None, None, None, blocked)  # type: ignore[arg-type]
    second = execute_guarded_tool("web_search", {"query": "test"}, cfg, 10, None, None, None, blocked)  # type: ignore[arg-type]
    assert not first.ok
    assert not second.ok
    assert "заблокирован повтор" in second.summary
    assert calls == 1
