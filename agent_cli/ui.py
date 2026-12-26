from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from rich.console import Console
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

class AgentUI:
    def __init__(self) -> None:
        self.console = Console()

    def banner(self, model: str, critic_model: str, workdir: Path) -> None:
        grid = Table.grid(padding=(0, 2))
        grid.add_column(style="bold cyan")
        grid.add_column(style="white")
        grid.add_row("Модель:", model)
        grid.add_row("Критик:", critic_model)
        grid.add_row("Каталог:", str(workdir))
        self.console.print(
            Panel(
                grid,
                title="[bold green]agent[/bold green] · локальный ИИ-агент (Ollama)",
                border_style="bright_blue",
                expand=False,
            )
        )

    def task_header(self, task: str) -> None:
        self.console.print()
        self.console.print(Rule("[bold yellow]Задача[/bold yellow]", style="yellow"))
        self.console.print(Text(task, style="bold white"))
        self.console.print()

    @contextmanager
    def stream_box(self, title: str, border_style: str = "cyan") -> Iterator:
        def _render(text: str = "", tokens: int = 0, tps: float = 0.0) -> Panel:
            tail = text[-480:].replace("\n", " ") if text else "ожидание первого токена..."
            subtitle = f"[dim]{tokens} ток. · {tps:.1f} tok/s[/dim]" if tokens else ""
            return Panel(
                Text(tail, style="dim white"),
                title=title,
                subtitle=subtitle,
                border_style=border_style,
                padding=(0, 1),
            )

        with Live(_render(), console=self.console, refresh_per_second=12, transient=True) as live:
            def _update(text: str, tokens: int, tps: float) -> None:
                live.update(_render(text, tokens, tps))

            yield _update

    def confirm_command(self, command: str, reasons: list[str]) -> bool:
        body = Text()
        body.append("Причины: " + ", ".join(reasons) + "\n", style="bold yellow")
        body.append(command, style="bold white")
        self.console.print(
            Panel(
                body,
                title="[bold red]Требуется подтверждение опасной команды[/bold red]",
                border_style="red",
                padding=(0, 1),
            )
        )
        try:
            ans = self.console.input("[bold yellow]Выполнить? [y/N]: [/bold yellow]").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return False
        return ans in {"y", "yes", "д", "да"}

    def show_history(self, items: list[dict[str, Any]]) -> None:
        if not items:
            self.info("История запусков пока пуста.")
            return
        table = Table(
            title="Последние запуски (/history show <#>)",
            border_style="bright_blue",
        )
        table.add_column("#", justify="right", style="bold yellow", no_wrap=True)
        table.add_column("Время", style="cyan", no_wrap=True)
        table.add_column("Модель", style="green")
        table.add_column("Шаги", justify="right")
        table.add_column("Задача", style="white")
        for idx, row in enumerate(items, start=1):
            task_preview = str(row.get("task", "")).replace("\n", " ")
            if len(task_preview) > 60:
                task_preview = task_preview[:57] + "..."
            table.add_row(
                str(idx),
                str(row.get("timestamp", "")),
                str(row.get("model", "")),
                str(len(row.get("verified_steps", []))),
                task_preview,
            )
        self.console.print(table)

    def show_report(self, title: str, markdown_text: str) -> None:
        self.console.print(
            Panel(
                Markdown(markdown_text),
                title=f"[bold cyan]{title}[/bold cyan]",
                border_style="bright_blue",
                padding=(1, 2),
            )
        )

    def step_tool(
        self,
        step: int,
        max_steps: int,
        tool: str,
        thought: str,
        ok: bool,
        summary: str,
        tps: float,
        detail: str = "",
    ) -> None:
        badge = "[bold green]OK[/bold green]" if ok else "[bold red]FAIL[/bold red]"
        speed = f"[dim]{tps:.1f} tok/s[/dim]" if tps > 0 else ""
        body = Text()
        if thought:
            body.append(f"{thought}\n", style="italic dim")
        body.append(f"→ {summary}", style="green" if ok else "red")
        if not ok and detail:
            first_line = detail.strip().splitlines()[0][:180]
            body.append(f"\n  причина: {first_line}", style="dim red")
        self.console.print(
            Panel(
                body,
                title=f"[cyan]Шаг {step}/{max_steps}[/cyan] · [bold]{tool}[/bold] · {badge} {speed}",
                border_style="green" if ok else "red",
                padding=(0, 1),
            )
        )

    def critic_verdict(self, approved: bool, reason: str, tps: float) -> None:
        style = "green" if approved else "magenta"
        label = "ПРИНЯТО" if approved else "ОТКЛОНЕНО"
        speed = f" [dim]({tps:.1f} tok/s)[/dim]" if tps > 0 else ""
        self.console.print(
            Panel(
                Text(reason, style="white"),
                title=f"[bold {style}]Критик: {label}[/bold {style}]{speed}",
                border_style=style,
                padding=(0, 1),
            )
        )

    def final_answer(self, answer: str, run_file: Path, elapsed_s: float, steps_done: int) -> None:
        self.console.print()
        self.console.print(
            Panel(
                Markdown(answer),
                title=f"[bold green]Результат[/bold green] · {steps_done} шагов · {elapsed_s:.1f}с",
                subtitle=f"[dim]лог: {run_file}[/dim]",
                border_style="bright_green",
                padding=(1, 2),
            )
        )

    def info(self, msg: str) -> None:
        self.console.print(f"[cyan]{msg}[/cyan]")

    def error(self, msg: str) -> None:
        self.console.print(f"[bold red]Ошибка:[/bold red] {msg}")
