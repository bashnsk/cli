from __future__ import annotations

import math

ALLOWED_EXTS = {".py", ".sh", ".md", ".txt", ".toml", ".yaml", ".yml", ".json"}
SKIP_DIRS = {".git", ".venv", "__pycache__", "node_modules", ".cache", "runs"}

def chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> list[str]:
    cleaned = text.strip()
    if not cleaned:
        return []
    step = max(1, chunk_size - overlap)
    return [part for pos in range(0, len(cleaned), step) if (part := cleaned[pos : pos + chunk_size].strip())]

def cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    denom = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / denom if denom else 0.0
