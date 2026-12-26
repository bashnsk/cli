from __future__ import annotations

from pathlib import Path

MAX_LINES = 70

def test_python_modules_stay_within_line_limit() -> None:
    root = Path(__file__).resolve().parent.parent
    files = list((root / "agent_cli").glob("*.py")) + list((root / "tests").glob("*.py"))
    too_long = [
        f"{p.relative_to(root)} ({len(p.read_text(encoding='utf-8').splitlines())} строк)"
        for p in sorted(files)
        if len(p.read_text(encoding="utf-8").splitlines()) > MAX_LINES
    ]
    assert not too_long, f"Превышен лимит {MAX_LINES} строк: {', '.join(too_long)}"
