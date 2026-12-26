from __future__ import annotations
from pathlib import Path
import pytest
from rich.console import Console
from agent_cli.report import render_markdown_report
from agent_cli.ui import AgentUI

def test_result_header_and_report_include_model_and_avg_tps(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ui = AgentUI()
    ui.console = Console(width=140)
    ui.final_answer(
        "проверено",
        tmp_path / "run.json",
        18.4,
        3,
        model="qwen3.5:9b / критик: deepseek-r1:14b",
        avg_tps=82.4,
    )
    out = capsys.readouterr().out
    assert "qwen3.5:9b / критик: deepseek-r1:14b" in out
    assert "82.4 tok/s" in out

    md = render_markdown_report(
        {
            "timestamp": "2026-12-26_23-30-00",
            "task": "проверка",
            "model": "qwen3.5:9b",
            "critic_model": "deepseek-r1:14b",
            "elapsed_seconds": 18.4,
            "avg_tok_per_s": 82.4,
            "verified_steps": [],
            "answer": "проверено",
        }
    )
    assert "средняя скорость: 82.4 tok/s" in md
