from __future__ import annotations

import json
from pathlib import Path
from typing import Any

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

def save_run_artifacts(runs_dir: Path, stamp: str, record: dict[str, Any]) -> Path:
    runs_dir.mkdir(parents=True, exist_ok=True)
    run_file = runs_dir / f"{stamp}.json"
    report_file = runs_dir / f"{stamp}.md"
    run_file.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    report_file.write_text(render_markdown_report(record), encoding="utf-8")
    return run_file
