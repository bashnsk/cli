from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .kb_utils import ALLOWED_EXTS, SKIP_DIRS, chunk_text, cosine
from .ollama_client import OllamaClient

class LocalKnowledgeBase:
    """Инкрементальный индекс локальных файлов на базе nomic-embed-text:latest."""

    def __init__(self, index_path: Path, embed_model: str) -> None:
        self.index_path, self.embed_model = index_path, embed_model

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
        data, updated, total = self._load(), 0, 0
        files_map: dict[str, Any] = data["files"]
        for root in (r for r in roots if r.exists()):
            for path in root.rglob("*"):
                if not path.is_file() or path.suffix.lower() not in ALLOWED_EXTS or any(p in SKIP_DIRS for p in path.parts):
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
                    total += len(cached.get("chunks", []))
                    continue
                if not (parts := chunk_text(path.read_text(encoding="utf-8", errors="replace"))):
                    continue
                vectors = client.embed_texts(self.embed_model, parts)
                files_map[key] = {"mtime": stat.st_mtime, "size": stat.st_size, "chunks": [{"text": p, "vec": v} for p, v in zip(parts, vectors)]}
                updated, total = updated + 1, total + len(parts)
        self._save(data)
        return updated, total

    def search(self, query: str, client: OllamaClient, top_k: int = 5) -> list[tuple[float, str, str]]:
        files_map: dict[str, Any] = self._load().get("files", {})
        if not files_map:
            return []
        q_vec = client.embed_texts(self.embed_model, [query])[0]
        scored = [(cosine(q_vec, ch.get("vec", [])), fp, ch.get("text", "")) for fp, meta in files_map.items() for ch in meta.get("chunks", [])]
        return sorted(scored, key=lambda item: item[0], reverse=True)[:top_k]
