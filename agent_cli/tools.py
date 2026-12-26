from __future__ import annotations

import html
import os
import re
import shutil
import subprocess
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlunsplit

from .kb import LocalKnowledgeBase
from .ollama_client import OllamaClient
from .safety import detect_danger

@dataclass
class ToolResult:
    ok: bool
    summary: str
    output: str
    signature: str

def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = limit // 2
    tail = limit - head - 40
    return f"{text[:head]}\n... [обрезано {len(text) - limit} симв.] ...\n{text[-tail:]}"

def _short_cmd(cmd: str, limit: int = 100) -> str:
    return cmd if len(cmd) <= limit else cmd[: limit - 3] + "..."

def _resolve(workdir: Path, raw_path: str) -> Path:
    p = Path(raw_path).expanduser()
    return p if p.is_absolute() else (workdir / p).resolve()

def _strip_html(raw: str) -> str:
    no_scripts = re.sub(r"<(script|style).*?>.*?</\1>", " ", raw, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", no_scripts)
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()

def _fetch_url(url: str, timeout: int, proxy: str = "") -> tuple[bool, str]:
    errors: list[str] = []
    proxy_url = proxy.strip()
    child_env = os.environ.copy()
    if proxy_url:
        child_env["http_proxy"] = proxy_url
        child_env["https_proxy"] = proxy_url
        child_env["HTTP_PROXY"] = proxy_url
        child_env["HTTPS_PROXY"] = proxy_url

    lynx = shutil.which("lynx")
    if lynx:
        cmd = [
            lynx,
            "-dump",
            "-display_charset=utf-8",
            "-assume_charset=utf-8",
            "-width=120",
            "-connect_timeout=15",
            "-read_timeout=20",
            url,
        ]
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env=child_env,
        )
        out = (proc.stdout or "").strip()
        if proc.returncode == 0 and out:
            return True, out
        errors.append(f"lynx: {(proc.stderr or f'exit={proc.returncode}').strip()[:200]}")
    else:
        errors.append("lynx не найден в PATH")

    curl = shutil.which("curl")
    if curl:
        curl_cmd = [curl, "-fsSL", "--max-time", str(min(20, timeout)), "-A", "Mozilla/5.0"]
        if proxy_url:
            curl_cmd.extend(["--proxy", proxy_url])
        curl_cmd.append(url)
        proc = subprocess.run(
            curl_cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env=child_env,
        )
        raw = (proc.stdout or "").strip()
        if proc.returncode == 0 and raw:
            cleaned = _strip_html(raw) if "<html" in raw.lower() or "<body" in raw.lower() else raw
            return True, cleaned
        errors.append(f"curl: {(proc.stderr or f'exit={proc.returncode}').strip()[:200]}")

    return False, "; ".join(errors) or "не удалось загрузить URL"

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
            reasons = detect_danger(cmd)
            if reasons and confirm_fn is not None and not confirm_fn(cmd, reasons):
                return ToolResult(
                    False,
                    f"bash отклонён пользователем: {_short_cmd(cmd)}",
                    "Пользователь запретил опасную команду; выбери безопасный способ.",
                    sig,
                )
            proc = subprocess.run(
                ["bash", "-lc", cmd],
                cwd=str(workdir),
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            combined = (proc.stdout + ("\n" + proc.stderr if proc.stderr else "")).strip()
            ok = proc.returncode == 0
            label = f"bash exit={proc.returncode}: {_short_cmd(cmd)}"
            return ToolResult(ok, label, _clip(combined or "(пустой вывод)", max_chars), sig)

        if name == "read_file":
            path = _resolve(workdir, str(args.get("path", "")))
            if not path.is_file():
                return ToolResult(False, f"Файл не найден: {path}", "", sig)
            start = max(1, int(args.get("start_line", 1)))
            end = int(args.get("end_line", start + 240))
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            chunk = [f"{i}: {lines[i - 1]}" for i in range(start, min(end, len(lines)) + 1)]
            return ToolResult(
                True,
                f"read_file {path.name} [{start}-{min(end, len(lines))}/{len(lines)}]",
                _clip("\n".join(chunk) or "(файл пуст)", max_chars),
                sig,
            )

        if name == "write_file":
            path = _resolve(workdir, str(args.get("path", "")))
            content = str(args.get("content", ""))
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            n_lines = len(content.splitlines())
            return ToolResult(
                True,
                f"write_file {path} ({n_lines} строк, {len(content)} байт)",
                f"Записано {len(content)} байт в {path}",
                sig,
            )

        if name == "search_text":
            pattern = str(args.get("pattern", "")).strip()
            target = _resolve(workdir, str(args.get("path", ".")))
            if not pattern:
                return ToolResult(False, "Пустой шаблон поиска", "", sig)
            rg = shutil.which("rg")
            cmd = (
                [rg, "-n", "--no-heading", "--max-count", "80", pattern, str(target)]
                if rg
                else ["grep", "-rnE", pattern, str(target)]
            )
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
            ok = proc.returncode in (0, 1)
            out = proc.stdout.strip() or "(совпадений нет)"
            return ToolResult(ok, f"search '{pattern}'", _clip(out, max_chars), sig)

        if name == "search_kb":
            query = str(args.get("query", "")).strip()
            top_k = max(1, min(10, int(args.get("top_k", 5))))
            if not query or kb is None or client is None:
                return ToolResult(False, "База знаний недоступна или пустой запрос", "", sig)
            hits = kb.search(query, client, top_k=top_k)
            if not hits:
                return ToolResult(
                    True,
                    f"search_kb '{query}' (0 совпадений)",
                    "(индекс пуст — выполните agent --reindex)",
                    sig,
                )
            formatted = [f"[{score:.3f}] {fpath}\n{snippet}" for score, fpath, snippet in hits]
            return ToolResult(
                True,
                f"search_kb '{query}' ({len(hits)} фрагм.)",
                _clip("\n---\n".join(formatted), max_chars),
                sig,
            )

        if name == "web_search":
            query = str(args.get("query", "")).strip()
            if not query:
                return ToolResult(False, "Пустой поисковый запрос", "", sig)
            domain = ".".join(("lite", "duckduckgo", "com"))
            url = urlunsplit(("https", domain, "/lite/", urlencode({"q": query}), ""))
            ok, out = _fetch_url(url, timeout=timeout, proxy=proxy)
            return ToolResult(ok, f"web_search '{_short_cmd(query, 60)}'", _clip(out, max_chars), sig)

        if name == "web_fetch":
            url = str(args.get("url", "")).strip()
            if not url.startswith(("http://", "https://")):
                return ToolResult(False, f"Некорректный URL: {url}", "", sig)
            ok, out = _fetch_url(url, timeout=timeout, proxy=proxy)
            return ToolResult(ok, f"web_fetch {_short_cmd(url, 70)}", _clip(out, max_chars), sig)

        return ToolResult(False, f"Неизвестный инструмент: {name}", "", sig)
    except subprocess.TimeoutExpired:
        return ToolResult(False, f"Таймаут {timeout}s в {name}", "", sig)
    except Exception as exc:
        return ToolResult(False, f"Ошибка {name}: {exc}", "", sig)
