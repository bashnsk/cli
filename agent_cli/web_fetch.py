from __future__ import annotations

import html
import os
import re
import shutil
import subprocess

def _strip_html(raw: str) -> str:
    no_scripts = re.sub(r"<(script|style).*?>.*?</\1>", " ", raw, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", no_scripts)
    return re.sub(r"\s+", " ", html.unescape(text)).strip()

def _proxy_env(proxy_url: str) -> dict[str, str]:
    env = os.environ.copy()
    if proxy_url:
        for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
            env[key] = proxy_url
    return env

def _fetch_url(url: str, timeout: int, proxy: str = "") -> tuple[bool, str]:
    errors: list[str] = []
    proxy_url = proxy.strip()
    env = _proxy_env(proxy_url)

    if lynx := shutil.which("lynx"):
        cmd = [
            lynx, "-dump", "-display_charset=utf-8", "-assume_charset=utf-8",
            "-width=120", "-connect_timeout=15", "-read_timeout=20", url,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, env=env)
        out = (proc.stdout or "").strip()
        if proc.returncode == 0 and out:
            return True, out
        errors.append(f"lynx: {(proc.stderr or f'exit={proc.returncode}').strip()[:200]}")
    else:
        errors.append("lynx не найден в PATH")

    if curl := shutil.which("curl"):
        cmd = [curl, "-fsSL", "--max-time", str(min(20, timeout)), "-A", "Mozilla/5.0"]
        if proxy_url:
            cmd.extend(["--proxy", proxy_url])
        cmd.append(url)
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout, env=env)
        raw = (proc.stdout or "").strip()
        if proc.returncode == 0 and raw:
            cleaned = _strip_html(raw) if "<html" in raw.lower() or "<body" in raw.lower() else raw
            return True, cleaned
        errors.append(f"curl: {(proc.stderr or f'exit={proc.returncode}').strip()[:200]}")

    return False, "; ".join(errors) or "не удалось загрузить URL"
