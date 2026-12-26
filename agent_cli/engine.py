from __future__ import annotations
import json, time
from datetime import datetime
from pathlib import Path
from typing import Any
from .config import AgentConfig
from .kb import LocalKnowledgeBase
from .ollama_client import OllamaClient
from .prompts import CRITIC_PROMPT, PLANNER_PROMPT
from .report import render_markdown_report, save_run_artifacts
from .step_exec import execute_guarded_tool, finalize_if_needed, prompt_confirm, record_step
from .ui import AgentUI
__all__ = ["AgentEngine", "render_markdown_report"]
class AgentEngine:
    def __init__(self, cfg: AgentConfig, ui: AgentUI) -> None:
        self.cfg, self.ui, self._tps_samples = cfg, ui, []
        self.client, self.kb = OllamaClient(cfg.ollama_url), LocalKnowledgeBase(cfg.kb_index_path, cfg.embed_model)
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
            parsed, stats = self.client.chat_json(model, msgs, num_ctx=self.cfg.num_ctx, temperature=temp, on_token=on_token)
        if (tps := float(stats.get("tok_per_s") or 0.0)) > 0:
            self._tps_samples.append(tps)
        return parsed, stats
    def _review_final(self, task: str, verified: list[dict[str, str]], cand: str) -> tuple[bool, str]:
        verdict, c_stats = self._ask_json(self.cfg.active_critic_model, CRITIC_PROMPT, {"task": task, "verified_facts": verified, "candidate_answer": cand}, f"[magenta]Критик ({self.cfg.active_critic_model})[/magenta]", "magenta", 0.0)
        ok, reason = bool(verdict.get("approved", False)), str(verdict.get("reason", "")).strip() or "Без комментария"
        self.ui.critic_verdict(ok, reason, c_stats["tok_per_s"])
        return ok, reason
    def _confirm(self, cmd: str, reasons: list[str]) -> bool:
        return prompt_confirm(self.cfg, self.ui.console, cmd, reasons)
    def run(self, task: str) -> Path:
        started, stamp, self._tps_samples = time.monotonic(), datetime.now().strftime("%Y-%m-%d_%H-%M-%S"), []
        deadline = started + self.cfg.task_timeout if self.cfg.task_timeout else None
        verified, dead_ends, blocked, final_text, timed_out, streak = [], [], set(), "", False, 0
        self.ui.task_header(task)
        for step in range(1, self.cfg.max_steps + 1):
            if deadline is not None and time.monotonic() >= deadline:
                timed_out = True
                break
            ctx = {"task": task, "step": step, "max_steps": self.cfg.max_steps, "workdir": str(self.cfg.workdir), "verified_steps": verified, "dead_ends_do_not_repeat": dead_ends}
            decision, stats = self._ask_json(self.cfg.model, PLANNER_PROMPT, ctx, f"[cyan]Шаг {step}/{self.cfg.max_steps}: генерация ({self.cfg.model})[/cyan]", "cyan", self.cfg.temperature)
            action, thought = str(decision.get("action", "tool")).strip(), str(decision.get("thought", "")).strip()
            if action == "final":
                cand = str(decision.get("answer", "")).strip()
                ok, reason = self._review_final(task, verified, cand)
                if ok and cand:
                    final_text = cand
                    break
                dead_ends.append(f"Отклонённый ответ: {reason[:200]}")
                continue
            step_timeout = self.cfg.cmd_timeout if deadline is None else max(1, min(self.cfg.cmd_timeout, int(deadline - time.monotonic())))
            t_name, t_args = str(decision.get("tool", "")).strip(), (decision.get("args") if isinstance(decision.get("args"), dict) else {})
            res = execute_guarded_tool(t_name, t_args, self.cfg, step_timeout, self._confirm, self.kb, self.client, blocked)
            self.ui.step_tool(step, self.cfg.max_steps, t_name, thought, res.ok, res.summary, stats["tok_per_s"], detail=res.output)
            if (streak := record_step(res, verified, dead_ends, streak)) >= 3:
                break
        if not final_text and not timed_out:
            final_text = finalize_if_needed(task, self.cfg.model, verified, self._ask_json, self._review_final)
        final_text = final_text or (f"Лимит времени (**{self.cfg.task_timeout:g} с**). Успешных шагов: **{len(verified)}**." if timed_out else f"Ответ не сформирован в пределах лимита шагов ({self.cfg.max_steps}). Успешных шагов: **{len(verified)}**.")
        elapsed, avg_tps = time.monotonic() - started, (round(sum(self._tps_samples) / len(self._tps_samples), 1) if self._tps_samples else 0.0)
        label = self.cfg.model if self.cfg.active_critic_model == self.cfg.model else f"{self.cfg.model} / критик: {self.cfg.active_critic_model}"
        run_file = save_run_artifacts(self.cfg.runs_dir, stamp, {"timestamp": stamp, "task": task, "model": self.cfg.model, "critic_model": self.cfg.active_critic_model, "elapsed_seconds": round(elapsed, 2), "avg_tok_per_s": avg_tps, "verified_steps": verified, "dead_ends": dead_ends, "answer": final_text})
        self.ui.final_answer(final_text, run_file, elapsed, len(verified), model=label, avg_tps=avg_tps)
        return run_file
