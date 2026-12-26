from __future__ import annotations

import argparse
import sys

from .config import AgentConfig
from .engine import AgentEngine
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
    parser.add_argument("-y", "--yes", action="store_true", help="Не спрашивать подтверждение опасных команд")
    parser.add_argument("--reindex", action="store_true", help="Обновить локальный индекс nomic-embed-text")
    return parser.parse_args(argv)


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

        ui.console.print("[dim]Интерактивный режим. Введите задачу или 'exit' для выхода.[/dim]")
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
            engine.run(prompt)
        return 0
    except Exception as exc:
        ui.error(str(exc))
        return 1
    finally:
        engine.close()


if __name__ == "__main__":
    raise SystemExit(main())
