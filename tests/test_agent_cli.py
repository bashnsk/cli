from __future__ import annotations

from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import pytest

from agent_cli.ollama_client import _extract_json
from agent_cli.safety import detect_danger
from agent_cli.tools import _strip_html, run_tool

def test_detect_danger_flags_destructive_commands() -> None:
    assert detect_danger("rm -rf /tmp/test")
    assert detect_danger("emerge -av www-client/lynx")
    assert detect_danger("rc-service ollama restart")
    assert detect_danger("echo x > /dev/nvme0n1")
    assert detect_danger("df -h /home/bash/NVMe4Tb") == []
    assert detect_danger("rc-status default") == []

def test_extract_json_handles_think_tags_and_multiline_strings() -> None:
    parsed = _extract_json('<think>мысль</think>\n{"action": "final", "answer": "строка 1\nстрока 2"}')
    assert parsed["action"] == "final"
    assert "строка 1" in parsed["answer"]

def test_extract_json_raises_on_garbage() -> None:
    with pytest.raises(ValueError):
        _extract_json("ответ без json")

def test_strip_html_removes_scripts_and_tags() -> None:
    assert _strip_html("<html><script>alert(1)</script><body><h1>Привет &amp; мир</h1></body></html>") == "Привет & мир"

def test_write_read_and_search_file(tmp_path: Path) -> None:
    assert run_tool("write_file", {"path": "note.txt", "content": "alpha\nbeta marker\ngamma\n"}, tmp_path).ok
    res_r = run_tool("read_file", {"path": "note.txt", "start_line": 2, "end_line": 2}, tmp_path)
    assert res_r.ok and "2: beta marker" in res_r.output
    res_s = run_tool("search_text", {"pattern": "beta marker", "path": "."}, tmp_path)
    assert res_s.ok and "note.txt" in res_s.output

def test_danger_confirmation_rejection(tmp_path: Path) -> None:
    res = run_tool("bash", {"command": "rm -f nonexistent.tmp"}, tmp_path, confirm_fn=lambda _c, _r: False)
    assert not res.ok and "отклонён" in res.summary

def test_web_search_builds_clean_url_and_passes_proxy(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    seen: list[tuple[str, str]] = []
    monkeypatch.setattr("agent_cli.tools._fetch_url", lambda url, timeout, proxy="": (seen.append((url, proxy)) or (True, "ok")))
    res = run_tool("web_search", {"query": "погода в Сочи"}, tmp_path, proxy="socks5h://127.0.0.1:1080")
    assert res.ok
    parts = urlsplit(seen[0][0])
    assert (parts.scheme, parts.netloc, parts.path) == ("https", ".".join(("lite", "duckduckgo", "com")), "/lite/")
    assert parse_qs(parts.query) == {"q": ["погода в Сочи"]}
    assert seen[0][1] == "socks5h://127.0.0.1:1080"
