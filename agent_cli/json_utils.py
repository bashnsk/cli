from __future__ import annotations

import json
import re
from typing import Any

def extract_json(text: str) -> dict[str, Any]:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    candidates = [cleaned]
    if match := re.search(r"\{.*\}", cleaned, flags=re.DOTALL):
        candidates.append(match.group(0))
    for item in candidates:
        try:
            if isinstance(obj := json.loads(item, strict=False), dict):
                return obj
        except json.JSONDecodeError:
            continue
    raise ValueError(f"Модель вернула невалидный JSON: {cleaned[:300]}")
