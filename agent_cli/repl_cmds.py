from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .config import AgentConfig
from .engine import AgentEngine, render_markdown_report
from .ui import AgentUI

def load_recent_runs(runs_dir: Path, limit: int = 10) -> list[dict[str, Any]]:
    if not runs_dir.is_dir():
        return []
    rows: list[dict[str, Any]] = []
    for path in sorted(runs_dir.glob("*.json"), reverse=True)[:limit]:
        try:
            if isinstance(data := json.loads(path.read_text(encoding="utf-8")), dict):
                rows.append(data)
        except (json.JSONDecodeError, OSError):
            continue
    return rows

def _show_history_entry(runs_dir: Path, index: int, ui: AgentUI) -> None:
    if index < 1:
        ui.error("Номер запуска должен быть >= 1.")
        return
    rows = load_recent_runs(runs_dir, limit=max(10, index))
    if index > len(rows):
        ui.error(f"Запуск #{index} не найден (доступно: {len(rows)}).")
        return
    entry = rows[index - 1]
    stamp = str(entry.get("timestamp", "")).strip()
    md_path = runs_dir / f"{stamp}.md"
    md_text = md_path.read_text(encoding="utf-8", errors="replace") if stamp and md_path.is_file() else render_markdown_report(entry)
    ui.show_report(f"Отчёт #{index} · {stamp or 'без метки'}", md_text)

def _export_latest_report(runs_dir: Path, raw_target: str, workdir: Path) -> Path:
    rows = load_recent_runs(runs_dir, limit=1)
    if not rows:
        raise ValueError("Нет ни одного завершённого запуска для экспорта.")
    entry = rows[0]
    stamp = str(entry.get("timestamp", "")).strip()
    md_path = runs_dir / f"{stamp}.md"
    content = md_path.read_text(encoding="utf-8", errors="replace") if stamp and md_path.is_file() else render_markdown_report(entry)
    target = Path(raw_target).expanduser()
    out_path = target if target.is_absolute() else (workdir / target).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(content, encoding="utf-8")
    return out_path

def handle_slash(prompt: str, cfg: AgentConfig, engine: AgentEngine, ui: AgentUI) -> bool:
    parts = prompt.split(maxsplit=1)
    cmd, tokens = parts[0].lower(), prompt.split()
    if cmd == "/export":
        if len(parts) < 2 or not parts[1].strip():
            ui.error("Использование: /export <путь_к_файлу.md>")
            return True
        try:
            ui.info(f"Отчёт сохранён: {_export_latest_report(cfg.runs_dir, parts[1].strip(), cfg.workdir)}")
        except Exception as exc:
            ui.error(str(exc))
        return True
    if cmd == "/history":
        if len(tokens) >= 2 and tokens[1].lower() == "show":
            if len(tokens) < 3 or not tokens[2].isdigit():
                ui.error("Использование: /history show <номер>")
            else:
                _show_history_entry(cfg.runs_dir, int(tokens[2]), ui)
            return True
        limit = int(tokens[1]) if len(tokens) > 1 and tokens[1].isdigit() else 10
        ui.show_history(load_recent_runs(cfg.runs_dir, limit=max(1, min(50, limit))))
        return True
    if cmd == "/model":
        if len(tokens) >= 3 and tokens[1].lower() == "critic":
            target, old = tokens[2].strip(), cfg.active_critic_model
            cfg.critic_model = "" if target.lower() == "same" else target
            if old != cfg.active_critic_model and old != cfg.model:
                engine.client.unload(old)
        elif len(tokens) >= 2 and tokens[1].strip() != cfg.model:
            engine.client.unload(cfg.model)
            cfg.model = tokens[1].strip()
        ui.info(f"Модель: {cfg.model} | Критик: {cfg.active_critic_model}")
        return True
    return False
