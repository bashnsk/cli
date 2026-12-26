from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

@dataclass
class ToolResult:
    ok: bool
    summary: str
    output: str
    signature: str

def clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = limit // 2
    return f"{text[:head]}\n... [обрезано {len(text) - limit} симв.] ...\n{text[-(limit - head - 40):]}"

def short_cmd(cmd: str, limit: int = 100) -> str:
    return cmd if len(cmd) <= limit else cmd[: limit - 3] + "..."

def _resolve(workdir: Path, raw_path: str) -> Path:
    p = Path(raw_path).expanduser()
    return p if p.is_absolute() else (workdir / p).resolve()

def read_file_tool(args: dict[str, Any], workdir: Path, max_chars: int, sig: str) -> ToolResult:
    path = _resolve(workdir, str(args.get("path", "")))
    if not path.is_file():
        return ToolResult(False, f"Файл не найден: {path}", "", sig)
    start = max(1, int(args.get("start_line", 1)))
    end = int(args.get("end_line", start + 240))
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    last = min(end, len(lines))
    chunk = [f"{i}: {lines[i - 1]}" for i in range(start, last + 1)]
    return ToolResult(True, f"read_file {path.name} [{start}-{last}/{len(lines)}]", clip("\n".join(chunk) or "(файл пуст)", max_chars), sig)

def write_file_tool(args: dict[str, Any], workdir: Path, sig: str) -> ToolResult:
    path = _resolve(workdir, str(args.get("path", "")))
    content = str(args.get("content", ""))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return ToolResult(True, f"write_file {path} ({len(content.splitlines())} строк, {len(content)} байт)", f"Записано {len(content)} байт в {path}", sig)

def search_text_tool(args: dict[str, Any], workdir: Path, timeout: int, max_chars: int, sig: str) -> ToolResult:
    pattern = str(args.get("pattern", "")).strip()
    target = _resolve(workdir, str(args.get("path", ".")))
    if not pattern:
        return ToolResult(False, "Пустой шаблон поиска", "", sig)
    rg = shutil.which("rg")
    cmd = [rg, "-n", "--no-heading", "--max-count", "80", pattern, str(target)] if rg else ["grep", "-rnE", pattern, str(target)]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return ToolResult(proc.returncode in (0, 1), f"search '{pattern}'", clip(proc.stdout.strip() or "(совпадений нет)", max_chars), sig)
