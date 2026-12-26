from __future__ import annotations

import glob
import sys
from pathlib import Path

from .profiles import complete_line

HISTORY_FILE = Path("/home/bash/NVMe4Tb/_AI/agents/cli_agent/runs/.repl_history")


def read_piped_stdin(max_chars: int = 12000) -> str:
    if sys.stdin.isatty():
        return ""
    raw = sys.stdin.read().strip()
    if len(raw) <= max_chars:
        return raw
    return f"{raw[:max_chars]}\n... [stdin обрезан: {len(raw) - max_chars} симв.]"


def merge_task_with_stdin(task: str, piped: str) -> str:
    if not piped:
        return task.strip()
    base = task.strip() or "Проанализируй переданные данные и дай краткий вывод с фактами."
    return f"{base}\n\nВходные данные из stdin:\n```\n{piped}\n```"


def complete_export_path(text: str, state: int) -> str | None:
    pattern = f"{text}*" if text else "*"
    matches = [
        f"{p}/" if Path(p).is_dir() else p
        for p in sorted(glob.glob(pattern))
    ]
    return matches[state] if state < len(matches) else None


def setup_interactive_readline(ollama_url: str, history_file: Path = HISTORY_FILE) -> None:
    try:
        import readline
    except ImportError:
        return
    from .profiles import _MODEL_CACHE, fetch_ollama_models

    if ollama_url:
        _MODEL_CACHE[:] = fetch_ollama_models(ollama_url)
    history_file.parent.mkdir(parents=True, exist_ok=True)
    if history_file.is_file():
        try:
            readline.read_history_file(str(history_file))
        except OSError:
            pass
    readline.set_history_length(500)
    readline.set_completer_delims(" \t\n;")

    def _completer(text: str, state: int) -> str | None:
        buf = readline.get_line_buffer()
        if buf.startswith("/export "):
            return complete_export_path(text, state)
        return complete_line(buf, text, state)

    readline.set_completer(_completer)
    readline.parse_and_bind("tab: complete")


def save_readline_history(history_file: Path = HISTORY_FILE) -> None:
    try:
        import readline

        history_file.parent.mkdir(parents=True, exist_ok=True)
        readline.write_history_file(str(history_file))
    except Exception:
        pass
