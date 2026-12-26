from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from .config import AgentConfig
from .engine import AgentEngine, render_markdown_report
from .ui import AgentUI

def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="agent",
        description="Универсальный локальный ИИ-агент в терминале (Ollama)",
    )
    parser.add_argument("task", nargs="*", help="Текст задачи (если пусто — интерактивный режим)")
    parser.add_argument("-m", "--model", help="Основная модель Ollama (по умолчанию qwen3.5:9b)")
    parser.add_argument(
        "-c", "--critic-model", help="Отдельная модель критика (по умолчанию совпадает с основной)"
    )
    parser.add_argument("--ctx", type=int, help="Размер контекста num_ctx (по умолчанию 16384)")
    parser.add_argument("--max-steps", type=int, help="Максимум шагов (по умолчанию 12)")
    parser.add_argument(
        "--timeout",
        type=float,
        help="Общий лимит времени на одну задачу в секундах",
    )
    parser.add_argument(
        "--proxy",
        help="HTTP/HTTPS/SOCKS прокси для web_search и web_fetch (либо переменная AGENT_PROXY)",
    )
    parser.add_argument("-y", "--yes", action="store_true", help="Не спрашивать подтверждение опасных команд")
    parser.add_argument("--reindex", action="store_true", help="Обновить локальный индекс nomic-embed-text")
    parser.add_argument(
        "--kb-dir",
        action="append",
        dest="kb_dirs",
        metavar="PATH",
        help="Каталог для индексации базы знаний (можно указать несколько раз)",
    )
    return parser.parse_args(argv)

def _load_recent_runs(runs_dir: Path, limit: int = 10) -> list[dict[str, Any]]:
    if not runs_dir.is_dir():
        return []
    files = sorted(runs_dir.glob("*.json"), reverse=True)[:limit]
    rows: list[dict[str, Any]] = []
    for path in files:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                rows.append(data)
        except (json.JSONDecodeError, OSError):
            continue
    return rows

def _show_history_entry(runs_dir: Path, index: int, ui: AgentUI) -> None:
    if index < 1:
        ui.error("Номер запуска должен быть >= 1.")
        return
    rows = _load_recent_runs(runs_dir, limit=max(10, index))
    if index > len(rows):
        ui.error(f"Запуск #{index} не найден (доступно: {len(rows)}).")
        return
    entry = rows[index - 1]
    stamp = str(entry.get("timestamp", "")).strip()
    md_path = runs_dir / f"{stamp}.md"
    if stamp and md_path.is_file():
        md_text = md_path.read_text(encoding="utf-8", errors="replace")
    else:
        md_text = render_markdown_report(entry)
    ui.show_report(f"Отчёт #{index} · {stamp or 'без метки'}", md_text)

def _export_latest_report(runs_dir: Path, raw_target: str, workdir: Path) -> Path:
    rows = _load_recent_runs(runs_dir, limit=1)
    if not rows:
        raise ValueError("Нет ни одного завершённого запуска для экспорта.")
    entry = rows[0]
    stamp = str(entry.get("timestamp", "")).strip()
    md_path = runs_dir / f"{stamp}.md"
    content = (
        md_path.read_text(encoding="utf-8", errors="replace")
        if stamp and md_path.is_file()
        else render_markdown_report(entry)
    )
    target = Path(raw_target).expanduser()
    out_path = target if target.is_absolute() else (workdir / target).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(content, encoding="utf-8")
    return out_path

def _handle_slash(prompt: str, cfg: AgentConfig, engine: AgentEngine, ui: AgentUI) -> bool:
    parts = prompt.split(maxsplit=1)
    cmd = parts[0].lower()

    if cmd == "/export":
        if len(parts) < 2 or not parts[1].strip():
            ui.error("Использование: /export <путь_к_файлу.md>")
            return True
        try:
            saved = _export_latest_report(cfg.runs_dir, parts[1].strip(), cfg.workdir)
            ui.info(f"Отчёт сохранён: {saved}")
        except Exception as exc:
            ui.error(str(exc))
        return True

    tokens = prompt.split()
    if cmd == "/history":
        if len(tokens) >= 2 and tokens[1].lower() == "show":
            if len(tokens) < 3 or not tokens[2].isdigit():
                ui.error("Использование: /history show <номер>")
                return True
            _show_history_entry(cfg.runs_dir, int(tokens[2]), ui)
            return True
        limit = int(tokens[1]) if len(tokens) > 1 and tokens[1].isdigit() else 10
        ui.show_history(_load_recent_runs(cfg.runs_dir, limit=max(1, min(50, limit))))
        return True

    if cmd == "/model":
        if len(tokens) == 1:
            ui.info(f"Модель: {cfg.model} | Критик: {cfg.active_critic_model}")
            return True
        if tokens[1].lower() == "critic" and len(tokens) >= 3:
            target = tokens[2].strip()
            old_critic = cfg.active_critic_model
            cfg.critic_model = "" if target.lower() == "same" else target
            if old_critic != cfg.active_critic_model and old_critic != cfg.model:
                engine.client.unload(old_critic)
            ui.info(f"Критик переключён на: {cfg.active_critic_model}")
            return True
        new_model = tokens[1].strip()
        if new_model != cfg.model:
            engine.client.unload(cfg.model)
            cfg.model = new_model
        ui.info(f"Основная модель: {cfg.model} | Критик: {cfg.active_critic_model}")
        return True

    return False

def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    cfg = AgentConfig()
    if args.model:
        cfg.model = args.model
    if args.critic_model:
        cfg.critic_model = args.critic_model
    if args.ctx:
        cfg.num_ctx = args.ctx
    if args.max_steps:
        cfg.max_steps = args.max_steps
    if args.timeout is not None:
        if args.timeout <= 0:
            raise SystemExit("--timeout должен быть положительным числом секунд.")
        cfg.task_timeout = args.timeout
    if args.proxy is not None:
        cfg.proxy = args.proxy.strip()
    if args.kb_dirs:
        cfg.kb_roots = [Path(p).expanduser() for p in args.kb_dirs]
    cfg.auto_approve = bool(args.yes)

    ui = AgentUI()
    ui.banner(cfg.model, cfg.active_critic_model, cfg.workdir)
    engine = AgentEngine(cfg, ui)
    try:
        if args.reindex:
            engine.reindex_kb()
            if not args.task:
                return 0

        inline_task = " ".join(args.task).strip()
        if inline_task:
            engine.run(inline_task)
            return 0

        ui.console.print(
            "[dim]Интерактивный режим. Команды: /history, /history show <#>, /export <файл>, /model, 'exit'.[/dim]"
        )
        while True:
            try:
                prompt = ui.console.input("\n[bold cyan]agent>[/bold cyan] ").strip()
            except (EOFError, KeyboardInterrupt):
                ui.console.print()
                break
            if not prompt:
                continue
            if prompt.lower() in {"exit", "quit", "q"}:
                break
            if prompt.startswith("/") and _handle_slash(prompt, cfg, engine, ui):
                continue
            engine.run(prompt)
        return 0
    except Exception as exc:
        ui.error(str(exc))
        return 1
    finally:
        engine.close()

if __name__ == "__main__":
    raise SystemExit(main())
