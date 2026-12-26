from __future__ import annotations
from typing import Any

SLASH_COMPLETIONS = (
    "/history",
    "/history show ",
    "/export ",
    "/model",
    "/model critic ",
    "exit",
    "quit",
)

PROFILES: dict[str, dict[str, Any]] = {
    "fast": {"num_ctx": 8192, "max_steps": 6, "temperature": 0.1},
    "deep": {"num_ctx": 32768, "max_steps": 18, "temperature": 0.25},
}

def apply_profile(cfg: Any, profile: str | None) -> None:
    if not profile:
        return
    preset = PROFILES.get(profile)
    if preset is None:
        raise SystemExit(f"Неизвестный профиль: {profile} (доступны: {', '.join(PROFILES)})")
    cfg.num_ctx = int(preset["num_ctx"])
    cfg.max_steps = int(preset["max_steps"])
    cfg.temperature = float(preset["temperature"])

def complete_slash(text: str, state: int) -> str | None:
    matches = [item for item in SLASH_COMPLETIONS if item.startswith(text)]
    return matches[state] if state < len(matches) else None

def setup_readline() -> None:
    try:
        import readline
    except ImportError:
        return
    readline.set_completer_delims(" \t\n;")
    readline.set_completer(complete_slash)
    readline.parse_and_bind("tab: complete")
