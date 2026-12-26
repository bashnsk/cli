from __future__ import annotations
from agent_cli.cli import parse_args
from agent_cli.config import AgentConfig
from agent_cli.profiles import apply_profile, complete_line
from agent_cli.repl_cmds import handle_slash
from agent_cli.ui import AgentUI

def test_apply_profile_fast_and_deep() -> None:
    cfg = AgentConfig()
    apply_profile(cfg, "fast")
    assert (cfg.num_ctx, cfg.max_steps, cfg.temperature) == (8192, 6, 0.1)
    apply_profile(cfg, "deep")
    assert (cfg.num_ctx, cfg.max_steps, cfg.temperature) == (32768, 18, 0.25)

def test_repl_profile_and_model_completion() -> None:
    cfg, ui = AgentConfig(), AgentUI()
    assert parse_args(["--profile", "deep", "проверка"]).profile == "deep"
    assert handle_slash("/profile fast", cfg, None, ui)  # type: ignore[arg-type]
    assert (cfg.num_ctx, cfg.max_steps) == (8192, 6)
    models = ["qwen3.5:9b", "qwen4:35b-a3b-q4_K_M", "deepseek-r1:14b"]
    assert complete_line("/model qwen", "qwen", 0, models) == "qwen3.5:9b"
    assert complete_line("/model qwen", "qwen", 1, models) == "qwen4:35b-a3b-q4_K_M"
    assert complete_line("/model critic deep", "deep", 0, models) == "deepseek-r1:14b"
