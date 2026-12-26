from __future__ import annotations
import json
from pathlib import Path
from typing import Any

DEFAULT_STATE_FILE = Path("/home/bash/NVMe4Tb/_AI/agents/cli_agent/state.json")

def load_state(path: Path = DEFAULT_STATE_FILE) -> dict[str, str]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return {k: str(v) for k, v in data.items() if k in {"model", "critic_model"} and isinstance(v, str)} if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}

def save_model_state(model: str, critic_model: str, path: Path = DEFAULT_STATE_FILE) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"model": model.strip(), "critic_model": critic_model.strip()}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
