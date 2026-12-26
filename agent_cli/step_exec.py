from __future__ import annotations

from typing import Any

from .config import AgentConfig
from .kb import LocalKnowledgeBase
from .ollama_client import OllamaClient
from .tools import ToolResult, run_tool

def call_signature(name: str, args: dict[str, Any]) -> str:
    return f"{name}:{sorted(args.items())}"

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
        return ToolResult(
            False,
            f"заблокирован повтор {name}",
            "Этот вызов уже завершился ошибкой ранее; выбери другой инструмент или аргументы.",
            sig,
        )
    res = run_tool(
        name,
        args,
        cfg.workdir,
        timeout=timeout,
        max_chars=cfg.max_output_chars,
        confirm_fn=confirm_fn,
        kb=kb,
        client=client,
        proxy=cfg.proxy,
    )
    if not res.ok:
        blocked.add(sig)
    return res
