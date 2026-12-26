from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import AgentConfig
from .kb import LocalKnowledgeBase
from .ollama_client import OllamaClient
from .prompts import CRITIC_PROMPT, PLANNER_PROMPT
from .report import render_markdown_report, save_run_artifacts
from .step_exec import execute_guarded_tool
from .ui import AgentUI

__all__ = ["AgentEngine", "render_markdown_report"]

class AgentEngine:
    def __init__(self, cfg: AgentConfig, ui: AgentUI) -> None:
        self.cfg, self.ui = cfg, ui
        self.client = OllamaClient(cfg.ollama_url)
        self.kb = LocalKnowledgeBase(cfg.kb_index_path, cfg.embed_model)

    def close(self) -> None:
        self.client.close()

    def reindex_kb(self) -> None:
        with self.ui.console.status(f"[cyan]Индексация ({self.cfg.embed_model})...[/cyan]", spinner="dots"):
            updated, total = self.kb.index_dirs(self.cfg.kb_roots, self.client)
        self.client.unload(self.cfg.embed_model)
        self.ui.info(f"Индекс обновлён: {updated} файлов, всего фрагментов: {total}.")

    def _ask_json(self, model: str, sys_msg: str, payload: dict[str, Any], title: str, style: str, temp: float) -> tuple[dict[str, Any], dict[str, Any]]:
        msgs = [{"role": "system", "content": sys_msg}, {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]
        with self.ui.stream_box(title, border_style=style) as on_token:
            return self.client.chat_json(model, msgs, num_ctx=self.cfg.num_ctx, temperature=temp, on_token=on_token)

    def run(self, task: str) -> Path:
        started = time.monotonic()
        deadline = started + self.cfg.task_timeout if self.cfg.task_timeout else None
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        verified, dead_ends, blocked = [], [], set()
        final_text, timed_out = "", False
        confirm_cb = None if self.cfg.auto_approve else self.ui.confirm_command
        self.ui.task_header(task)

        for step in range(1, self.cfg.max_steps + 1):
            if deadline is not None and time.monotonic() >= deadline:
                timed_out = True
                break
            ctx = {"task": task, "workdir": str(self.cfg.workdir), "verified_steps": verified[-8:], "dead_ends_do_not_repeat": dead_ends[-12:]}
            decision, stats = self._ask_json(self.cfg.model, PLANNER_PROMPT, ctx, f"[cyan]Шаг {step}/{self.cfg.max_steps}: генерация ({self.cfg.model})[/cyan]", "cyan", self.cfg.temperature)
            action, thought = str(decision.get("action", "tool")).strip(), str(decision.get("thought", "")).strip()
            if action == "final":
                cand = str(decision.get("answer", "")).strip()
                verdict, c_stats = self._ask_json(self.cfg.active_critic_model, CRITIC_PROMPT, {"task": task, "verified_facts": verified[-10:], "candidate_answer": cand}, f"[magenta]Критик ({self.cfg.active_critic_model})[/magenta]", "magenta", 0.0)
                ok, reason = bool(verdict.get("approved", False)), str(verdict.get("reason", "")).strip() or "Без комментария"
                self.ui.critic_verdict(ok, reason, c_stats["tok_per_s"])
                if ok and cand:
                    final_text = cand
                    break
                dead_ends.append(f"Отклонённый ответ: {reason[:160]}")
                continue
            step_timeout = self.cfg.cmd_timeout if deadline is None else max(1, min(self.cfg.cmd_timeout, int(deadline - time.monotonic())))
            t_name = str(decision.get("tool", "")).strip()
            t_args = decision.get("args") if isinstance(decision.get("args"), dict) else {}
            res = execute_guarded_tool(t_name, t_args, self.cfg, step_timeout, confirm_cb, self.kb, self.client, blocked)
            self.ui.step_tool(step, self.cfg.max_steps, t_name, thought, res.ok, res.summary, stats["tok_per_s"], detail=res.output)
            if res.ok:
                verified.append({"tool": res.summary, "output": res.output})
            elif (ban := f"Запрет {res.signature} ({res.summary}): {res.output[:140]}") not in dead_ends:
                dead_ends.append(ban)

        if not final_text:
            final_text = f"Лимит времени (**{self.cfg.task_timeout:g} с**). Успешных шагов: **{len(verified)}**." if timed_out else f"Итог не подтверждён критиком. Успешных шагов: **{len(verified)}**."
        elapsed = time.monotonic() - started
        rec = {"timestamp": stamp, "task": task, "model": self.cfg.model, "critic_model": self.cfg.active_critic_model, "elapsed_seconds": round(elapsed, 2), "verified_steps": verified, "dead_ends": dead_ends, "answer": final_text}
        run_file = save_run_artifacts(self.cfg.runs_dir, stamp, rec)
        self.ui.final_answer(final_text, run_file, elapsed, len(verified))
        return run_file
