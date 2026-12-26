from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .engine import render_markdown_report
from .ui import AgentUI


def load_recent_runs(runs_dir: Path, limit: int = 10) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in (sorted(runs_dir.glob("*.json"), reverse=True)[:limit] if runs_dir.is_dir() else ()):
        try:
            if isinstance(data := json.loads(path.read_text(encoding="utf-8")), dict):
                rows.append(data)
        except (json.JSONDecodeError, OSError):
            continue
    return rows


def _entry_markdown(runs_dir: Path, entry: dict[str, Any]) -> tuple[str, str]:
    stamp = str(entry.get("timestamp", "")).strip()
    md_path = runs_dir / f"{stamp}.md"
    text = (
        md_path.read_text(encoding="utf-8", errors="replace")
        if stamp and md_path.is_file()
        else render_markdown_report(entry)
    )
    return stamp, text


def _show_history_entry(runs_dir: Path, index: int, ui: AgentUI) -> None:
    rows = load_recent_runs(runs_dir, limit=max(10, index)) if index >= 1 else []
    if index < 1 or index > len(rows):
        ui.error("Номер запуска должен быть >= 1." if index < 1 else f"Запуск #{index} не найден (доступно: {len(rows)}).")
        return
    stamp, md_text = _entry_markdown(runs_dir, rows[index - 1])
    ui.show_report(f"Отчёт #{index} · {stamp or 'без метки'}", md_text)


def _export_latest_report(runs_dir: Path, raw_target: str, workdir: Path) -> Path:
    if not (rows := load_recent_runs(runs_dir, limit=1)):
        raise ValueError("Нет ни одного завершённого запуска для экспорта.")
    _, content = _entry_markdown(runs_dir, rows[0])
    target = Path(raw_target).expanduser()
    out_path = target if target.is_absolute() else (workdir / target).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(content, encoding="utf-8")
    return out_path
