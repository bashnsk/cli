from __future__ import annotations

import json
import re
import time
from collections.abc import Callable
from typing import Any

import httpx


class OllamaClient:
    """Последовательный клиент Ollama: не более одной активной модели в VRAM."""

    def __init__(self, base_url: str, timeout: float = 300.0) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout)
        self._loaded_model: str | None = None

    def close(self) -> None:
        self._client.close()

    def unload(self, model: str) -> None:
        try:
            self._client.post(
                "/api/generate",
                json={"model": model, "prompt": "", "stream": False, "keep_alive": 0},
                timeout=30.0,
            )
        except httpx.HTTPError:
            pass
        if self._loaded_model == model:
            self._loaded_model = None

    def ensure_single_model(self, model: str) -> None:
        if self._loaded_model and self._loaded_model != model:
            self.unload(self._loaded_model)
        self._loaded_model = model

    def chat_json(
        self,
        model: str,
        messages: list[dict[str, str]],
        num_ctx: int = 16384,
        temperature: float = 0.2,
        on_token: Callable[[str, int, float], None] | None = None,
        retries: int = 2,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        self.ensure_single_model(model)
        dialog = list(messages)
        last_err: Exception | None = None

        for attempt in range(retries + 1):
            payload: dict[str, Any] = {
                "model": model,
                "messages": dialog,
                "stream": True,
                "format": "json",
                "keep_alive": "15m",
                "options": {"num_ctx": num_ctx, "temperature": temperature},
            }
            parts: list[str] = []
            tokens = 0
            eval_count = 0
            eval_ns = 0
            t0 = time.monotonic()

            with self._client.stream("POST", "/api/chat", json=payload) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    if not line:
                        continue
                    chunk = json.loads(line)
                    delta = chunk.get("message", {}).get("content", "")
                    if delta:
                        parts.append(delta)
                        tokens += 1
                        elapsed = max(0.05, time.monotonic() - t0)
                        if on_token is not None:
                            on_token("".join(parts), tokens, tokens / elapsed)
                    if chunk.get("done"):
                        eval_count = int(chunk.get("eval_count") or tokens)
                        eval_ns = int(chunk.get("eval_duration") or 0)

            raw = "".join(parts)
            try:
                parsed = _extract_json(raw)
                tps = round(eval_count / (eval_ns / 1e9), 1) if eval_ns > 0 else 0.0
                return parsed, {"eval_tokens": eval_count, "tok_per_s": tps, "model": model}
            except ValueError as exc:
                last_err = exc
                if attempt < retries:
                    dialog.append({"role": "assistant", "content": raw[:1200]})
                    dialog.append(
                        {
                            "role": "user",
                            "content": "Предыдущий ответ не распарсился как JSON. Верни СТРОГО один валидный JSON-объект без лишнего текста, экранируя переводы строк как \\n.",
                        }
                    )

        assert last_err is not None
        raise last_err

    def embed_texts(self, model: str, texts: list[str]) -> list[list[float]]:
        self.ensure_single_model(model)
        resp = self._client.post(
            "/api/embed",
            json={"model": model, "input": texts, "keep_alive": "2m"},
        )
        resp.raise_for_status()
        data = resp.json()
        return list(data.get("embeddings") or [])


def _extract_json(text: str) -> dict[str, Any]:
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    candidates = [cleaned]
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        candidates.append(match.group(0))
    for item in candidates:
        try:
            obj = json.loads(item, strict=False)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    raise ValueError(f"Модель вернула невалидный JSON: {cleaned[:300]}")
