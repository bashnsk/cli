from __future__ import annotations

from pathlib import Path
from typing import Any

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

def render_banner(console: Console, model: str, critic_model: str, workdir: Path) -> None:
    grid = Table.grid(padding=(0, 2))
    grid.add_column(style="bold cyan")
    grid.add_column(style="white")
    grid.add_row("Модель:", model)
    grid.add_row("Критик:", critic_model)
    grid.add_row("Каталог:", str(workdir))
    console.print(Panel(grid, title="[bold green]agent[/bold green] · локальный ИИ-агент (Ollama)", border_style="bright_blue", expand=False))

def render_history_table(console: Console, items: list[dict[str, Any]]) -> None:
    if not items:
        console.print("[cyan]История запусков пока пуста.[/cyan]")
        return
    table = Table(title="Последние запуски (/history show <#>)", border_style="bright_blue")
    for col, kw in (("#", {"justify": "right", "style": "bold yellow", "no_wrap": True}), ("Время", {"style": "cyan", "no_wrap": True}), ("Модель", {"style": "green"}), ("Шаги", {"justify": "right"}), ("Задача", {"style": "white"})):
        table.add_column(col, **kw)
    for idx, row in enumerate(items, start=1):
        preview = str(row.get("task", "")).replace("\n", " ")
        table.add_row(str(idx), str(row.get("timestamp", "")), str(row.get("model", "")), str(len(row.get("verified_steps", []))), preview if len(preview) <= 60 else preview[:57] + "...")
    console.print(table)

def render_markdown_panel(console: Console, title: str, text: str, style: str = "bright_blue", subtitle: str | None = None) -> None:
    console.print(Panel(Markdown(text), title=title, subtitle=subtitle, border_style=style, padding=(1, 2)))

def render_step_panel(console: Console, step: int, max_steps: int, tool: str, thought: str, ok: bool, summary: str, tps: float, detail: str) -> None:
    badge = "[bold green]OK[/bold green]" if ok else "[bold red]FAIL[/bold red]"
    speed = f"[dim]{tps:.1f} tok/s[/dim]" if tps > 0 else ""
    body = Text(f"{thought}\n", style="italic dim") if thought else Text()
    body.append(f"→ {summary}", style="green" if ok else "red")
    if not ok and detail:
        body.append(f"\n  причина: {detail.strip().splitlines()[0][:180]}", style="dim red")
    console.print(Panel(body, title=f"[cyan]Шаг {step}/{max_steps}[/cyan] · [bold]{tool}[/bold] · {badge} {speed}", border_style="green" if ok else "red", padding=(0, 1)))
