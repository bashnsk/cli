from __future__ import annotations
from .config import AgentConfig
from .engine import AgentEngine
from .history_io import _export_latest_report, _show_history_entry, load_recent_runs
from .profiles import PROFILES, apply_profile
from .state import save_model_state
from .ui import AgentUI
__all__ = ["_export_latest_report", "_show_history_entry", "handle_slash", "load_recent_runs"]
def handle_slash(prompt: str, cfg: AgentConfig, engine: AgentEngine, ui: AgentUI) -> bool:
    parts, tokens = prompt.split(maxsplit=1), prompt.split()
    cmd = parts[0].lower()
    if cmd == "/auto":
        arg = tokens[1].lower() if len(tokens) > 1 else ""
        cfg.auto_approve = (not cfg.auto_approve) if not arg else arg in {"on", "1", "yes", "true", "да"}
        ui.info(f"Автоподтверждение опасных команд: {'ВКЛ' if cfg.auto_approve else 'ВЫКЛ'}")
        return True
    if cmd == "/retry":
        rows = load_recent_runs(cfg.runs_dir, limit=1)
        last_task = str(rows[0].get("task", "")).strip() if rows else ""
        engine.run(last_task) if last_task else ui.error("Нет предыдущей задачи для повтора.")
        return True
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
        changed = False
        if len(tokens) >= 3 and tokens[1].lower() == "critic":
            target, old = tokens[2].strip(), cfg.active_critic_model
            cfg.critic_model = "" if target.lower() == "same" else target
            if old != cfg.active_critic_model and old != cfg.model:
                engine.client.unload(old)
            changed = True
        elif len(tokens) >= 2 and tokens[1].strip() != cfg.model:
            engine.client.unload(cfg.model)
            cfg.model = tokens[1].strip()
            changed = True
        if changed:
            save_model_state(cfg.model, cfg.critic_model, cfg.state_file)
        ui.info(f"Модель: {cfg.model} | Критик: {cfg.active_critic_model}")
        return True
    return False
