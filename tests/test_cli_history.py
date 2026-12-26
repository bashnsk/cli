from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_cli.cli import _export_latest_report, _show_history_entry, parse_args
from agent_cli.ui import AgentUI

def test_parse_timeout_proxy_and_history_export(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = parse_args(["--timeout", "30", "--proxy", "http://127.0.0.1:8080", "проверка"])
    assert args.timeout == 30.0
    assert args.proxy == "http://127.0.0.1:8080"

    stamp = "2026-12-26_19-00-00"
    record = {
        "timestamp": stamp,
        "task": "тестовая задача",
        "model": "qwen3.5:9b",
        "critic_model": "qwen3.5:9b",
        "elapsed_seconds": 1.5,
        "verified_steps": [],
        "answer": "готовый отчёт",
    }
    (tmp_path / f"{stamp}.json").write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    (tmp_path / f"{stamp}.md").write_text("# Тест\n\nготовый отчёт\n", encoding="utf-8")

    _show_history_entry(tmp_path, 1, AgentUI())
    assert "готовый отчёт" in capsys.readouterr().out

    exported = _export_latest_report(tmp_path, "out/report.md", tmp_path)
    assert exported.is_file()
    assert "готовый отчёт" in exported.read_text(encoding="utf-8")
