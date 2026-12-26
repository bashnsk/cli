from __future__ import annotations
from typing import Any, Callable
from .config import AgentConfig
from .kb import LocalKnowledgeBase
from .ollama_client import OllamaClient
from .prompts import PLANNER_PROMPT
from .tools import ToolResult, run_tool

KNOWN_TOOLS = {"bash", "read_file", "write_file", "search_text", "search_kb", "web_search", "web_fetch"}
FINALIZE_NOTE = (
    "Лимит шагов исчерпан. Инструменты отключены. "
    "Верни СТРОГО JSON {\"action\": \"final\", \"thought\": \"итог\", \"answer\": \"ответ в Markdown по фактам\"}."
)
SCHEMA_HINT = f"Допустимые tool: {', '.join(sorted(KNOWN_TOOLS))}. Пример: {{\"action\":\"tool\",\"tool\":\"bash\",\"args\":{{\"command\":\"emerge --info\"}}}}."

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

def execute_guarded_tool(name: str, args: dict[str, Any], cfg: AgentConfig, timeout: int, confirm_fn: Any, kb: LocalKnowledgeBase, client: OllamaClient, seen: set[str]) -> ToolResult:
    if name not in KNOWN_TOOLS and isinstance(args.get("command"), str) and args["command"].strip():
        name, args = "bash", {"command": args["command"].strip()}
    sig = call_signature(name, args)
    if sig in seen:
        return ToolResult(False, f"заблокирован повтор {name or 'пустого вызова'}", f"Не повторяй этот вызов. {SCHEMA_HINT}", sig)
    seen.add(sig)
    if name not in KNOWN_TOOLS or not args:
        return ToolResult(False, f"неполный вызов: {name or 'без имени'}", SCHEMA_HINT, sig)
    return run_tool(name, args, cfg.workdir, timeout=timeout, max_chars=cfg.max_output_chars, confirm_fn=confirm_fn, kb=kb, client=client, proxy=cfg.proxy)

def record_step(res: ToolResult, verified: list[dict[str, str]], dead_ends: list[str], repeat_streak: int) -> int:
    streak = repeat_streak + 1 if res.summary.startswith("заблокирован повтор") else 0
    if res.ok:
        verified.append({"tool": res.summary, "output": res.output})
    elif (ban := f"Запрет {res.signature} ({res.summary}): {res.output[:200]}") not in dead_ends:
        dead_ends.append(ban)
    return streak

def _dedupe_verified(verified: list[dict[str, str]]) -> list[dict[str, str]]:
    uniq, keys = [], set()
    for item in verified:
        key = (item.get("tool", ""), item.get("output", "")[:200])
        if key not in keys:
            keys.add(key)
            uniq.append(item)
    return uniq

def finalize_if_needed(task: str, model: str, verified: list[dict[str, str]], ask_json: Callable[..., tuple[dict[str, Any], dict[str, Any]]], review_fn: Callable[[str, list[dict[str, str]], str], tuple[bool, str]]) -> str:
    facts, last_cand, last_reason = _dedupe_verified(verified), "", ""
    for _ in range(2):
        forced, _ = ask_json(model, PLANNER_PROMPT, {"task": task, "note": FINALIZE_NOTE, "verified_steps": facts}, "[cyan]Финальная сводка по собранным фактам[/cyan]", "cyan", 0.1)
        texts = [v.strip() for k, v in forced.items() if k not in {"action", "tool"} and isinstance(v, str) and v.strip()]
        if cand := str(forced.get("answer") or forced.get("thought") or (max(texts, key=len) if texts else "")).strip():
            ok, reason = review_fn(task, facts, cand)
            if ok:
                return cand
            last_cand, last_reason = cand, reason
    return f"{last_cand}\n\n---\n> **Замечание критика:** {last_reason}" if last_cand else ""
