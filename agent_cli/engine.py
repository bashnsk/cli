from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from .config import AgentConfig
from .kb import LocalKnowledgeBase
from .ollama_client import OllamaClient
from .tools import run_tool
from .ui import AgentUI

PLANNER_PROMPT = """Ты универсальный автономный ИИ-агент в Linux.
Система работает на Gentoo Linux с OpenRC (без systemd): для служб используй rc-status и rc-service, не systemctl.
Доступные инструменты:
- bash: {"command": "команда"}
- read_file: {"path": "путь", "start_line": 1, "end_line": 200}
- write_file: {"path": "путь", "content": "полное содержимое"}
- search_text: {"pattern": "regex", "path": "."}
- search_kb: {"query": "смысловой запрос по локальным проектам и заметкам", "top_k": 5}
- web_search: {"query": "поисковый запрос в интернет через lynx"}
- web_fetch: {"url": "https://..."}

Отвечай СТРОГО одним JSON-объектом:
1) Для вызова инструмента:
{"action": "tool", "thought": "краткая цель шага", "tool": "bash", "args": {"command": "..."}}
2) Для финального ответа (только когда есть реальные факты из вывода инструментов или задача чисто текстовая):
{"action": "final", "thought": "итог проверки", "answer": "подробный ответ в Markdown с точными данными и кликабельными ссылками [название](url)"}

Правила:
- Не выдумывай числа, пути, статусы, URL или свежие факты: сначала проверь инструментом.
- Для свежей информации из сети сначала вызывай web_search, затем при необходимости web_fetch по найденному URL.
- Если web_search или web_fetch упал, не повторяй тот же вызов: переключись на другой инструмент (например, bash с curl к открытому API вроде wttr.in или https://open-meteo.com).
- Никогда не повторяй ветки из списка запрещённых тупиков (dead_ends); ищи альтернативный способ.
- Отвечай на русском языке."""

CRITIC_PROMPT = """Ты строгий технический критик.
Проверь, подтверждён ли черновик ответа фактическими данными из выполненных инструментов.
Если в ответе есть выдуманные числа, пути, версии, статусы или утверждения, которые не следуют из фактов инструментов (и задача требовала проверки системы/файлов), ОТКЛОНИ ответ.

Отвечай СТРОГО одним JSON-объектом:
{"approved": true, "reason": "краткое обоснование"}
или
{"approved": false, "reason": "каких именно фактов не хватает и чем их проверить"}"""

def render_markdown_report(record: dict[str, Any]) -> str:
    steps_md = "\n".join(
        f"- `{item.get('tool', '')}`" for item in record.get("verified_steps", [])
    ) or "- (инструменты не вызывались)"
    return (
        f"# Отчёт запуска {record.get('timestamp', '')}\n\n"
        f"- **Задача:** {record.get('task', '')}\n"
        f"- **Модель:** `{record.get('model', '')}` (критик: `{record.get('critic_model', '')}`)\n"
        f"- **Время выполнения:** {record.get('elapsed_seconds', 0)} с\n\n"
        f"## Проверенные шаги\n\n{steps_md}\n\n"
        f"## Итоговый ответ\n\n{record.get('answer', '')}\n"
    )

class AgentEngine:
    def __init__(self, cfg: AgentConfig, ui: AgentUI) -> None:
        self.cfg = cfg
        self.ui = ui
        self.client = OllamaClient(cfg.ollama_url)
        self.kb = LocalKnowledgeBase(cfg.kb_index_path, cfg.embed_model)

    def close(self) -> None:
        self.client.close()

    def reindex_kb(self) -> None:
        with self.ui.console.status(
            f"[cyan]Индексация базы знаний ({self.cfg.embed_model})...[/cyan]",
            spinner="dots",
        ):
            updated, total = self.kb.index_dirs(self.cfg.kb_roots, self.client)
        self.client.unload(self.cfg.embed_model)
        self.ui.info(f"Индекс обновлён: {updated} новых/изменённых файлов, всего фрагментов: {total}.")

    def run(self, task: str) -> Path:
        started = time.monotonic()
        deadline = started + self.cfg.task_timeout if self.cfg.task_timeout else None
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.cfg.runs_dir.mkdir(parents=True, exist_ok=True)
        run_file = self.cfg.runs_dir / f"{stamp}.json"
        report_file = self.cfg.runs_dir / f"{stamp}.md"

        verified_steps: list[dict[str, str]] = []
        dead_ends: list[str] = []
        final_text = ""
        timed_out = False
        confirm_cb = None if self.cfg.auto_approve else self.ui.confirm_command

        self.ui.task_header(task)

        for step in range(1, self.cfg.max_steps + 1):
            if deadline is not None and time.monotonic() >= deadline:
                timed_out = True
                break

            context_payload = {
                "task": task,
                "workdir": str(self.cfg.workdir),
                "verified_steps": verified_steps[-8:],
                "dead_ends_do_not_repeat": dead_ends[-12:],
            }
            messages = [
                {"role": "system", "content": PLANNER_PROMPT},
                {"role": "user", "content": json.dumps(context_payload, ensure_ascii=False)},
            ]
            with self.ui.stream_box(
                f"[cyan]Шаг {step}/{self.cfg.max_steps}: генерация ({self.cfg.model})[/cyan]",
                border_style="cyan",
            ) as on_token:
                decision, stats = self.client.chat_json(
                    self.cfg.model,
                    messages,
                    num_ctx=self.cfg.num_ctx,
                    temperature=self.cfg.temperature,
                    on_token=on_token,
                )

            action = str(decision.get("action", "tool")).strip()
            thought = str(decision.get("thought", "")).strip()

            if action == "final":
                candidate = str(decision.get("answer", "")).strip()
                critic_input = {
                    "task": task,
                    "verified_facts": verified_steps[-10:],
                    "candidate_answer": candidate,
                }
                with self.ui.stream_box(
                    f"[magenta]Критик проверяет факты ({self.cfg.active_critic_model})[/magenta]",
                    border_style="magenta",
                ) as on_token:
                    verdict, c_stats = self.client.chat_json(
                        self.cfg.active_critic_model,
                        [
                            {"role": "system", "content": CRITIC_PROMPT},
                            {"role": "user", "content": json.dumps(critic_input, ensure_ascii=False)},
                        ],
                        num_ctx=self.cfg.num_ctx,
                        temperature=0.0,
                        on_token=on_token,
                    )
                approved = bool(verdict.get("approved", False))
                reason = str(verdict.get("reason", "")).strip() or "Без комментария"
                self.ui.critic_verdict(approved, reason, c_stats["tok_per_s"])
                if approved and candidate:
                    final_text = candidate
                    break
                dead_ends.append(f"Отклонённый ответ без фактов: {reason[:160]}")
                continue

            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    timed_out = True
                    break
                step_timeout = max(1, min(self.cfg.cmd_timeout, int(remaining)))
            else:
                step_timeout = self.cfg.cmd_timeout

            tool_name = str(decision.get("tool", "")).strip()
            tool_args = decision.get("args") if isinstance(decision.get("args"), dict) else {}
            res = run_tool(
                tool_name,
                tool_args,
                self.cfg.workdir,
                timeout=step_timeout,
                max_chars=self.cfg.max_output_chars,
                confirm_fn=confirm_cb,
                kb=self.kb,
                client=self.client,
                proxy=self.cfg.proxy,
            )
            self.ui.step_tool(
                step,
                self.cfg.max_steps,
                tool_name,
                thought,
                res.ok,
                res.summary,
                stats["tok_per_s"],
                detail=res.output,
            )
            if res.ok:
                verified_steps.append({"tool": res.summary, "output": res.output})
            else:
                ban = f"Запрет повторного вызова {res.signature} ({res.summary}): {res.output[:140]}"
                if ban not in dead_ends:
                    dead_ends.append(ban)

        if not final_text:
            if timed_out:
                final_text = (
                    f"Достигнут общий лимит времени задачи (**{self.cfg.task_timeout:g} с**).\n\n"
                    f"Собрано успешных шагов: **{len(verified_steps)}**."
                )
            else:
                final_text = (
                    "Не удалось получить подтверждённый критиком итог за отведённые шаги.\n\n"
                    f"Собрано успешных шагов: **{len(verified_steps)}**."
                )

        elapsed = time.monotonic() - started
        record: dict[str, Any] = {
            "timestamp": stamp,
            "task": task,
            "model": self.cfg.model,
            "critic_model": self.cfg.active_critic_model,
            "elapsed_seconds": round(elapsed, 2),
            "verified_steps": verified_steps,
            "dead_ends": dead_ends,
            "answer": final_text,
        }
        run_file.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        report_file.write_text(render_markdown_report(record), encoding="utf-8")
        self.ui.final_answer(final_text, run_file, elapsed, len(verified_steps))
        return run_file
