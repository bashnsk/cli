from __future__ import annotations
import argparse, sys
from pathlib import Path
from .config import AgentConfig
from .engine import AgentEngine
from .input_ux import merge_task_with_stdin, read_piped_stdin, save_readline_history, setup_interactive_readline
from .profiles import apply_profile
from .repl_cmds import _export_latest_report, _show_history_entry, handle_slash
from .ui import AgentUI
__all__ = ["_export_latest_report", "_show_history_entry", "main", "parse_args"]
def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="agent", description="Локальный ИИ-агент в терминале (Ollama)")
    p.add_argument("task", nargs="*", help="Текст задачи (или пайп через stdin)")
    p.add_argument("-m", "--model", help="Основная модель Ollama (по умолчанию qwen3.5:9b)")
    p.add_argument("-c", "--critic-model", help="Отдельная модель критика")
    p.add_argument("--profile", choices=["fast", "deep"], help="Профиль: fast или deep")
    p.add_argument("--ctx", type=int, help="Размер контекста num_ctx")
    p.add_argument("--max-steps", type=int, help="Максимум шагов")
    p.add_argument("--timeout", type=float, help="Общий лимит времени на задачу в секундах")
    p.add_argument("--proxy", help="HTTP/HTTPS/SOCKS прокси (либо AGENT_PROXY)")
    p.add_argument("-y", "--yes", action="store_true", help="Не спрашивать подтверждение опасных команд")
    p.add_argument("--reindex", action="store_true", help="Обновить индекс nomic-embed-text")
    p.add_argument("--kb-dir", action="append", dest="kb_dirs", metavar="PATH", help="Каталог индексации")
    return p.parse_args(argv)
def _build_config(args: argparse.Namespace) -> AgentConfig:
    cfg = AgentConfig()
    apply_profile(cfg, args.profile)
    cfg.model, cfg.critic_model = args.model or cfg.model, args.critic_model or cfg.critic_model
    cfg.num_ctx, cfg.max_steps = args.ctx or cfg.num_ctx, args.max_steps or cfg.max_steps
    if args.timeout is not None:
        if args.timeout <= 0:
            raise SystemExit("--timeout должен быть положительным числом секунд.")
        cfg.task_timeout = args.timeout
    cfg.proxy = args.proxy.strip() if args.proxy is not None else cfg.proxy
    cfg.kb_roots = [Path(p).expanduser() for p in args.kb_dirs] if args.kb_dirs else cfg.kb_roots
    cfg.auto_approve = bool(args.yes)
    return cfg
def main(argv: list[str] | None = None) -> int:
    args, piped = parse_args(sys.argv[1:] if argv is None else argv), read_piped_stdin()
    cfg, ui = _build_config(args), AgentUI()
    ui.banner(cfg.model, cfg.active_critic_model, cfg.workdir)
    engine = AgentEngine(cfg, ui)
    try:
        if args.reindex:
            engine.reindex_kb()
            if not args.task and not piped:
                return 0
        if inline_task := merge_task_with_stdin(" ".join(args.task), piped):
            engine.run(inline_task)
            return 0
        setup_interactive_readline(cfg.ollama_url)
        ui.console.print("[dim]Команды (Tab): /history, /history show <#>, /export <файл>, /profile, /model, 'exit'.[/dim]")
        while True:
            try:
                prompt = ui.console.input("\n[bold cyan]agent>[/bold cyan] ").strip()
            except (EOFError, KeyboardInterrupt):
                ui.console.print()
                break
            if prompt and not (prompt.startswith("/") and handle_slash(prompt, cfg, engine, ui)):
                if prompt.lower() in {"exit", "quit", "q"}:
                    break
                engine.run(prompt)
        return 0
    except Exception as exc:
        ui.error(str(exc))
        return 1
    finally:
        save_readline_history()
        engine.close()
if __name__ == "__main__":
    raise SystemExit(main())
