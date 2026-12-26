from __future__ import annotations
from agent_cli.cli import parse_args
from agent_cli.config import AgentConfig
from agent_cli.profiles import apply_profile, complete_slash

def test_apply_profile_fast_and_deep() -> None:
    cfg = AgentConfig()
    apply_profile(cfg, "fast")
    assert (cfg.num_ctx, cfg.max_steps, cfg.temperature) == (8192, 6, 0.1)
    apply_profile(cfg, "deep")
    assert (cfg.num_ctx, cfg.max_steps, cfg.temperature) == (32768, 18, 0.25)

def test_parse_profile_and_slash_completion() -> None:
    args = parse_args(["--profile", "deep", "проверка"])
    assert args.profile == "deep"
    assert complete_slash("/hi", 0) == "/history"
    assert complete_slash("/hi", 1) == "/history show "
    assert complete_slash("/hi", 2) is None
    assert complete_slash("/ex", 0) == "/export "
