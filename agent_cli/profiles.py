from __future__ import annotations
import json
from typing import Any
from urllib.request import urlopen

SLASH_COMPLETIONS = (
    "/auto",
    "/history",
    "/history show ",
    "/export ",
    "/retry",
    "/model ",
    "/model critic ",
    "/profile fast",
    "/profile deep",
    "exit",
    "quit",
)
PROFILES: dict[str, dict[str, Any]] = {
    "fast": {"max_steps": 12, "temperature": 0.1},
    "deep": {"max_steps": 48, "temperature": 0.25},
}
_MODEL_CACHE: list[str] = []

def apply_profile(cfg: Any, profile: str | None) -> None:
    if not profile:
        return
    if (preset := PROFILES.get(profile)) is None:
        raise SystemExit(f"Неизвестный профиль: {profile} (доступны: {', '.join(PROFILES)})")
    cfg.max_steps, cfg.temperature = int(preset["max_steps"]), float(preset["temperature"])
    if "num_ctx" in preset:
        cfg.num_ctx = int(preset["num_ctx"])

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
