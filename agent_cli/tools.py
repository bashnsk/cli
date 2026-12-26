from __future__ import annotations

import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlunsplit

from .fs_tools import ToolResult, clip, read_file_tool, search_text_tool, short_cmd, write_file_tool
from .kb import LocalKnowledgeBase
from .ollama_client import OllamaClient
from .safety import detect_danger
from .web_fetch import _fetch_url, _strip_html

__all__ = ["ToolResult", "_fetch_url", "_strip_html", "run_tool"]

def run_tool(
    name: str,
    args: dict[str, Any],
    workdir: Path,
    timeout: int = 45,
    max_chars: int = 8000,
    confirm_fn: Callable[[str, list[str]], bool] | None = None,
    kb: LocalKnowledgeBase | None = None,
    client: OllamaClient | None = None,
    proxy: str = "",
) -> ToolResult:
    sig = f"{name}:{sorted(args.items())}"
    try:
        if name == "bash":
            cmd = str(args.get("command", "")).strip()
            if not cmd:
                return ToolResult(False, "Пустая команда bash", "", sig)
            if (reasons := detect_danger(cmd)) and confirm_fn is not None and not confirm_fn(cmd, reasons):
                return ToolResult(False, f"bash отклонён пользователем: {short_cmd(cmd)}", "Пользователь запретил опасную команду.", sig)
            proc = subprocess.run(["bash", "-lc", cmd], cwd=str(workdir), capture_output=True, text=True, timeout=timeout)
            combined = (proc.stdout + ("\n" + proc.stderr if proc.stderr else "")).strip()
            return ToolResult(proc.returncode == 0, f"bash exit={proc.returncode}: {short_cmd(cmd)}", clip(combined or "(пустой вывод)", max_chars), sig)
        if name == "read_file":
            return read_file_tool(args, workdir, max_chars, sig)
        if name == "write_file":
            return write_file_tool(args, workdir, sig)
        if name == "search_text":
            return search_text_tool(args, workdir, timeout, max_chars, sig)
        if name == "search_kb":
            query = str(args.get("query", "")).strip()
            if not query or kb is None or client is None:
                return ToolResult(False, "База знаний недоступна или пустой запрос", "", sig)
            hits = kb.search(query, client, top_k=max(1, min(10, int(args.get("top_k", 5)))))
            body = "\n---\n".join(f"[{s:.3f}] {p}\n{t}" for s, p, t in hits) if hits else "(индекс пуст — выполните agent --reindex)"
            return ToolResult(True, f"search_kb '{query}' ({len(hits)} фрагм.)", clip(body, max_chars), sig)
        if name == "web_search":
            query = str(args.get("query", "")).strip()
            if not query:
                return ToolResult(False, "Пустой поисковый запрос", "", sig)
            url = urlunsplit(("https", ".".join(("lite", "duckduckgo", "com")), "/lite/", urlencode({"q": query}), ""))
            ok, out = _fetch_url(url, timeout=timeout, proxy=proxy)
            return ToolResult(ok, f"web_search '{short_cmd(query, 60)}'", clip(out, max_chars), sig)
        if name == "web_fetch":
            url = str(args.get("url", "")).strip()
            if not url.startswith(("http://", "https://")):
                return ToolResult(False, f"Некорректный URL: {url}", "", sig)
            ok, out = _fetch_url(url, timeout=timeout, proxy=proxy)
            return ToolResult(ok, f"web_fetch {short_cmd(url, 70)}", clip(out, max_chars), sig)
        return ToolResult(False, f"Неизвестный инструмент: {name}", "", sig)
    except subprocess.TimeoutExpired:
        return ToolResult(False, f"Таймаут {timeout}s в {name}", "", sig)
    except Exception as exc:
        return ToolResult(False, f"Ошибка {name}: {exc}", "", sig)
