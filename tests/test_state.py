from __future__ import annotations
from pathlib import Path
from types import SimpleNamespace
import pytest
from agent_cli.config import AgentConfig
from agent_cli.repl_cmds import handle_slash
from agent_cli.ui import AgentUI

def test_model_switch_persists_across_directories(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    state_file = tmp_path / "global" / "state.json"
    dir_a, dir_b = tmp_path / "dir_a", tmp_path / "dir_b"
    dir_a.mkdir()
    dir_b.mkdir()
    monkeypatch.setenv("AGENT_STATE_FILE", str(state_file))
    monkeypatch.delenv("AGENT_MODEL", raising=False)
    monkeypatch.delenv("AGENT_CRITIC_MODEL", raising=False)

    monkeypatch.chdir(dir_a)
    cfg_a, ui = AgentConfig(), AgentUI(quiet=True)
    unloaded: list[str] = []
    fake_engine = SimpleNamespace(client=SimpleNamespace(unload=lambda m: unloaded.append(m)))
    assert handle_slash("/model qwen2.5-coder:14b", cfg_a, fake_engine, ui)  # type: ignore[arg-type]
    assert handle_slash("/model critic deepseek-r1:14b", cfg_a, fake_engine, ui)  # type: ignore[arg-type]
    assert unloaded == ["qwen3.5:9b"]

    monkeypatch.chdir(dir_b)
    cfg_b = AgentConfig()
    assert cfg_b.model == "qwen2.5-coder:14b"
    assert cfg_b.active_critic_model == "deepseek-r1:14b"
