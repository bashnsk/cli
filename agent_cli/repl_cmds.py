from __future__ import annotations
import json
from pathlib import Path
from typing import Any
from .config import AgentConfig
from .engine import AgentEngine, render_markdown_report
from .profiles import PROFILES, apply_profile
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
    return stamp, (md_path.read_text(encoding="utf-8", errors="replace") if stamp and md_path.is_file() else render_markdown_report(entry))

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

def handle_slash(prompt: str, cfg: AgentConfig, engine: AgentEngine, ui: AgentUI) -> bool:
    parts, tokens = prompt.split(maxsplit=1), prompt.split()
    cmd = parts[0].lower()
    if cmd == "/profile":
        if len(tokens) < 2 or tokens[1] not in PROFILES:
            ui.info(f"Профили: {', '.join(PROFILES)} | ctx={cfg.num_ctx}, шаги={cfg.max_steps}, temp={cfg.temperature}")
            return True
        apply_profile(cfg, tokens[1])
        ui.info(f"Профиль {tokens[1]}: ctx={cfg.num_ctx}, шаги={cfg.max_steps}, temp={cfg.temperature}")
        return True
    if cmd == "/export":
        try:
            ui.info(f"Отчёт сохранён: {_export_latest_report(cfg.runs_dir, parts[1].strip(), cfg.workdir)}") if len(parts) >= 2 and parts[1].strip() else ui.error("Использование: /export <путь_к_файлу.md>")
        except Exception as exc:
            ui.error(str(exc))
        return True
    if cmd == "/history":
        if len(tokens) >= 2 and tokens[1].lower() == "show":
            _show_history_entry(cfg.runs_dir, int(tokens[2]), ui) if len(tokens) >= 3 and tokens[2].isdigit() else ui.error("Использование: /history show <номер>")
            return True
        ui.show_history(load_recent_runs(cfg.runs_dir, limit=max(1, min(50, int(tokens[1]) if len(tokens) > 1 and tokens[1].isdigit() else 10))))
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
