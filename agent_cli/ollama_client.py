from __future__ import annotations
import json, re, time
from collections.abc import Callable
from typing import Any
import httpx
from .json_utils import extract_json as _extract_json
__all__ = ["OllamaClient", "_extract_json"]
_LOOP_RE = re.compile(r"(.{4,30}?)\1{5,}", re.DOTALL)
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
            self._client.post("/api/generate", json={"model": model, "prompt": "", "stream": False, "keep_alive": 0}, timeout=30.0)
        except httpx.HTTPError:
            pass
        if self._loaded_model == model:
            self._loaded_model = None
    def ensure_single_model(self, model: str) -> None:
        if self._loaded_model and self._loaded_model != model:
            self.unload(self._loaded_model)
        self._loaded_model = model
    def _stream_once(self, payload: dict[str, Any], on_token: Callable[[str, int, float], None] | None) -> tuple[str, int, int]:
        parts, tokens, eval_count, eval_ns, t0 = [], 0, 0, 0, time.monotonic()
        with self._client.stream("POST", "/api/chat", json=payload) as resp:
            resp.raise_for_status()
            for line in resp.iter_lines():
                if not line:
                    continue
                chunk = json.loads(line)
                if delta := chunk.get("message", {}).get("content", ""):
                    parts.append(delta)
                    tokens += 1
                    text = "".join(parts)
                    if on_token is not None:
                        on_token(text, tokens, tokens / max(0.05, time.monotonic() - t0))
                    if tokens >= 40 and tokens % 20 == 0 and _LOOP_RE.search(text[-240:]):
                        break
                if chunk.get("done"):
                    eval_count, eval_ns = int(chunk.get("eval_count") or tokens), int(chunk.get("eval_duration") or 0)
        return "".join(parts), eval_count or tokens, eval_ns
    def chat_json(self, model: str, messages: list[dict[str, str]], num_ctx: int | None = None, temperature: float = 0.2, on_token: Callable[[str, int, float], None] | None = None, retries: int = 2) -> tuple[dict[str, Any], dict[str, Any]]:
        self.ensure_single_model(model)
        dialog, last_err = list(messages), None
        opts: dict[str, Any] = {"temperature": temperature, "repeat_penalty": 1.15, "num_predict": 2048}
        if num_ctx is not None:
            opts["num_ctx"] = num_ctx
        for attempt in range(retries + 1):
            payload = {"model": model, "messages": dialog, "stream": True, "format": "json", "keep_alive": "15m", "options": opts}
            raw, eval_count, eval_ns = self._stream_once(payload, on_token)
            try:
                tps = round(eval_count / (eval_ns / 1e9), 1) if eval_ns > 0 else 0.0
                return _extract_json(raw), {"eval_tokens": eval_count, "tok_per_s": tps, "model": model}
            except ValueError as exc:
                last_err = exc
                if attempt < retries:
                    dialog.extend([{"role": "assistant", "content": raw[:600]}, {"role": "user", "content": "Верни СТРОГО один валидный JSON-объект без повторов слов, экранируя переводы строк как \\n."}])
        raise last_err  # type: ignore[misc]
    def embed_texts(self, model: str, texts: list[str]) -> list[list[float]]:
        self.ensure_single_model(model)
        resp = self._client.post("/api/embed", json={"model": model, "input": texts, "keep_alive": "2m"})
        resp.raise_for_status()
        return list(resp.json().get("embeddings") or [])
