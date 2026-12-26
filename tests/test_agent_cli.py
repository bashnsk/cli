from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from agent_cli.cli import _export_latest_report, _show_history_entry, parse_args
from agent_cli.ollama_client import _extract_json
from agent_cli.safety import detect_danger
from agent_cli.tools import _strip_html, run_tool
from agent_cli.ui import AgentUI


def test_detect_danger_flags_destructive_commands() -> None:
    assert detect_danger("rm -rf /tmp/test")
    assert detect_danger("emerge -av www-client/lynx")
    assert detect_danger("rc-service ollama restart")
    assert detect_danger("echo x > /dev/nvme0n1")
    assert detect_danger("df -h /home/bash/NVMe4Tb") == []
    assert detect_danger("rc-status default") == []


def test_extract_json_handles_think_tags_and_multiline_strings() -> None:
    raw = '<think>размышление</think>\n{"action": "final", "answer": "строка 1\nстрока 2"}'
    parsed = _extract_json(raw)
    assert parsed["action"] == "final"
    assert "строка 1" in parsed["answer"]


def test_extract_json_raises_on_garbage() -> None:
    with pytest.raises(ValueError):
        _extract_json("ответ без json")


def test_strip_html_removes_scripts_and_tags() -> None:
    html_doc = "<html><script>alert(1)</script><body><h1>Привет &amp; мир</h1></body></html>"
    assert _strip_html(html_doc) == "Привет & мир"


def test_write_read_and_search_file(tmp_path: Path) -> None:
    res_w = run_tool(
        "write_file",
        {"path": "note.txt", "content": "alpha\nbeta marker\ngamma\n"},
        tmp_path,
    )
    assert res_w.ok

    res_r = run_tool("read_file", {"path": "note.txt", "start_line": 2, "end_line": 2}, tmp_path)
    assert res_r.ok
    assert "2: beta marker" in res_r.output

    res_s = run_tool("search_text", {"pattern": "beta marker", "path": "."}, tmp_path)
    assert res_s.ok
    assert "note.txt" in res_s.output


def test_danger_confirmation_rejection(tmp_path: Path) -> None:
    res = run_tool(
        "bash",
        {"command": "rm -f nonexistent.tmp"},
        tmp_path,
        confirm_fn=lambda _cmd, _reasons: False,
    )
    assert not res.ok
    assert "отклонён" in res.summary


def test_web_search_builds_clean_url_and_passes_proxy(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen: list[tuple[str, str]] = []

    def fake_fetch(url: str, timeout: int, proxy: str = "") -> tuple[bool, str]:
        seen.append((url, proxy))
        return True, "ok"

    monkeypatch.setattr("agent_cli.tools._fetch_url", fake_fetch)
    res = run_tool(
        "web_search",
        {"query": "погода в Сочи"},
        tmp_path,
        proxy="socks5h://127.0.0.1:1080",
    )
    assert res.ok
    url, seen_proxy = seen[0]
    parts = urlsplit(url)
    assert parts.scheme == "https"
    assert parts.netloc == ".".join(("lite", "duckduckgo", "com"))
    assert parts.path == "/lite/"
    assert parse_qs(parts.query) == {"q": ["погода в Сочи"]}
    assert seen_proxy == "socks5h://127.0.0.1:1080"


def test_parse_timeout_proxy_and_history_export(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    args = parse_args(["--timeout", "30", "--proxy", "http://127.0.0.1:8080", "проверка"])
    assert args.timeout == 30.0
    assert args.proxy == "http://127.0.0.1:8080"

    stamp = "2026-12-26_19-00-00"
    (tmp_path / f"{stamp}.json").write_text(
        json.dumps(
            {
                "timestamp": stamp,
                "task": "тестовая задача",
                "model": "qwen3.5:9b",
                "critic_model": "qwen3.5:9b",
                "elapsed_seconds": 1.5,
                "verified_steps": [],
                "answer": "готовый отчёт",
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (tmp_path / f"{stamp}.md").write_text("# Тест\n\nготовый отчёт\n", encoding="utf-8")
    _show_history_entry(tmp_path, 1, AgentUI())
    out = capsys.readouterr().out
    assert "готовый отчёт" in out

    exported = _export_latest_report(tmp_path, "out/report.md", tmp_path)
    assert exported.is_file()
    assert "готовый отчёт" in exported.read_text(encoding="utf-8")
