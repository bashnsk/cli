from __future__ import annotations

from pathlib import Path

import pytest

from agent_cli.input_ux import complete_export_path, merge_task_with_stdin


def test_merge_task_with_stdin() -> None:
    assert merge_task_with_stdin("проверь", "") == "проверь"
    merged = merge_task_with_stdin("найди ошибку", "Traceback: line 1")
    assert "найди ошибку" in merged
    assert "Traceback: line 1" in merged
    auto = merge_task_with_stdin("", "status=ok")
    assert "status=ok" in auto


def test_complete_export_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    (tmp_path / "report.md").write_text("ok", encoding="utf-8")
    (tmp_path / "notes").mkdir()
    monkeypatch.chdir(tmp_path)
    assert complete_export_path("rep", 0) == "report.md"
    assert complete_export_path("rep", 1) is None
    assert complete_export_path("not", 0) == "notes/"
