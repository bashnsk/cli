from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from .ollama_client import OllamaClient

ALLOWED_EXTS = {".py", ".sh", ".md", ".txt", ".toml", ".yaml", ".yml", ".json"}
SKIP_DIRS = {".git", ".venv", "__pycache__", "node_modules", ".cache", "runs"}


def _chunk_text(text: str, chunk_size: int = 900, overlap: int = 150) -> list[str]:
    cleaned = text.strip()
    if not cleaned:
        return []
    chunks: list[str] = []
    pos = 0
    step = max(1, chunk_size - overlap)
    while pos < len(cleaned):
        part = cleaned[pos : pos + chunk_size].strip()
        if part:
            chunks.append(part)
        pos += step
    return chunks


def _cosine(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


class LocalKnowledgeBase:
    """Инкрементальный индекс локальных файлов на базе nomic-embed-text:latest."""

    def __init__(self, index_path: Path, embed_model: str) -> None:
        self.index_path = index_path
        self.embed_model = embed_model

    def _load(self) -> dict[str, Any]:
        if self.index_path.is_file():
            try:
                data = json.loads(self.index_path.read_text(encoding="utf-8"))
                if isinstance(data, dict) and data.get("model") == self.embed_model:
                    return data
            except (json.JSONDecodeError, OSError):
                pass
        return {"model": self.embed_model, "files": {}}

    def _save(self, data: dict[str, Any]) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.index_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    def index_dirs(self, roots: list[Path], client: OllamaClient) -> tuple[int, int]:
        data = self._load()
        files_map: dict[str, Any] = data["files"]
        updated = 0
        total_chunks = 0

        for root in roots:
            if not root.exists():
                continue
            for path in root.rglob("*"):
                if not path.is_file() or path.suffix.lower() not in ALLOWED_EXTS:
                    continue
                if any(part in SKIP_DIRS for part in path.parts):
                    continue
                try:
                    stat = path.stat()
                except OSError:
                    continue
                if stat.st_size > 256_000:
                    continue
                key = str(path.resolve())
                cached = files_map.get(key)
                if cached and cached.get("mtime") == stat.st_mtime and cached.get("size") == stat.st_size:
                    total_chunks += len(cached.get("chunks", []))
                    continue
                text = path.read_text(encoding="utf-8", errors="replace")
                parts = _chunk_text(text)
                if not parts:
                    continue
                vectors = client.embed_texts(self.embed_model, parts)
                files_map[key] = {
                    "mtime": stat.st_mtime,
                    "size": stat.st_size,
                    "chunks": [{"text": p, "vec": v} for p, v in zip(parts, vectors)],
                }
                updated += 1
                total_chunks += len(parts)

        self._save(data)
        return updated, total_chunks

    def search(self, query: str, client: OllamaClient, top_k: int = 5) -> list[tuple[float, str, str]]:
        data = self._load()
        files_map: dict[str, Any] = data.get("files", {})
        if not files_map:
            return []
        q_vec = client.embed_texts(self.embed_model, [query])[0]
        scored: list[tuple[float, str, str]] = []
        for file_path, meta in files_map.items():
            for ch in meta.get("chunks", []):
                score = _cosine(q_vec, ch.get("vec", []))
                scored.append((score, file_path, ch.get("text", "")))
        scored.sort(key=lambda item: item[0], reverse=True)
        return scored[:top_k]
