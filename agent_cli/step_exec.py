from __future__ import annotations
from typing import Any, Callable
from .config import AgentConfig
from .kb import LocalKnowledgeBase
from .ollama_client import OllamaClient
from .prompts import PLANNER_PROMPT
from .tools import ToolResult, run_tool

FINALIZE_NOTE = "Лимит шагов исчерпан. Верни ТОЛЬКО action='final' строго по фактам из verified_steps."

def call_signature(name: str, args: dict[str, Any]) -> str:
    return f"{name}:{sorted(args.items())}"

def prompt_confirm(cfg: AgentConfig, console: Any, cmd: str, reasons: list[str]) -> bool:
    if cfg.auto_approve:
        return True
    ans = console.input(f"[red]Опасная команда ({', '.join(reasons)}):[/red] {cmd}\n[yellow]Выполнить? [y=да / a=все в сессии / N=нет]: [/yellow]").strip().lower()
    if ans in {"a", "all", "все", "всё"}:
        cfg.auto_approve = True
        return True
    return ans in {"y", "yes", "д", "да"}

def execute_guarded_tool(
    name: str,
    args: dict[str, Any],
    cfg: AgentConfig,
    timeout: int,
    confirm_fn: Any,
    kb: LocalKnowledgeBase,
    client: OllamaClient,
    blocked: set[str],
) -> ToolResult:
    sig = call_signature(name, args)
    if sig in blocked:
        return ToolResult(False, f"заблокирован повтор {name}", "Этот вызов уже завершился ошибкой ранее; выбери другой инструмент или аргументы.", sig)
    res = run_tool(name, args, cfg.workdir, timeout=timeout, max_chars=cfg.max_output_chars, confirm_fn=confirm_fn, kb=kb, client=client, proxy=cfg.proxy)
    if not res.ok:
        blocked.add(sig)
    return res

def finalize_if_needed(
    task: str,
    model: str,
    verified: list[dict[str, str]],
    ask_json: Callable[..., tuple[dict[str, Any], dict[str, Any]]],
    review_fn: Callable[[str, list[dict[str, str]], str], tuple[bool, str]],
) -> str:
    payload = {"task": task, "note": FINALIZE_NOTE, "verified_steps": verified}
    forced, _ = ask_json(model, PLANNER_PROMPT, payload, "[cyan]Финальная сводка по собранным фактам[/cyan]", "cyan", 0.1)
    cand = str(forced.get("answer", "")).strip()
    return cand if cand and review_fn(task, verified, cand)[0] else ""
