from __future__ import annotations
import json
from typing import Any
from urllib.request import urlopen

SLASH_COMPLETIONS = (
    "/history",
    "/history show ",
    "/export ",
    "/model ",
    "/model critic ",
    "/profile fast",
    "/profile deep",
    "exit",
    "quit",
)
PROFILES: dict[str, dict[str, Any]] = {
    "fast": {"num_ctx": 8192, "max_steps": 6, "temperature": 0.1},
    "deep": {"num_ctx": 32768, "max_steps": 18, "temperature": 0.25},
}
_MODEL_CACHE: list[str] = []

def apply_profile(cfg: Any, profile: str | None) -> None:
    if not profile:
        return
    if (preset := PROFILES.get(profile)) is None:
        raise SystemExit(f"Неизвестный профиль: {profile} (доступны: {', '.join(PROFILES)})")
    cfg.num_ctx, cfg.max_steps, cfg.temperature = int(preset["num_ctx"]), int(preset["max_steps"]), float(preset["temperature"])

def fetch_ollama_models(ollama_url: str) -> list[str]:
    try:
        with urlopen(f"{ollama_url.rstrip('/')}/api/tags", timeout=1.5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return sorted(str(m["name"]) for m in data.get("models", []) if isinstance(m, dict) and m.get("name"))
    except Exception:
        return []

def complete_line(line: str, text: str, state: int, models: list[str] | None = None) -> str | None:
    pool = _MODEL_CACHE if models is None else models
    if line.startswith("/model critic ") or line.startswith("/model "):
        matches = [m for m in pool if m.startswith(text)]
    else:
        matches = [item for item in SLASH_COMPLETIONS if item.startswith(text)]
    return matches[state] if state < len(matches) else None

def setup_readline(ollama_url: str = "") -> None:
    try:
        import readline
    except ImportError:
        return
    if ollama_url:
        _MODEL_CACHE[:] = fetch_ollama_models(ollama_url)
    readline.set_completer_delims(" \t\n;")
    readline.set_completer(lambda text, state: complete_line(readline.get_line_buffer(), text, state))
    readline.parse_and_bind("tab: complete")
