from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path("/home/bash/NVMe4Tb/_AI/agents/cli_agent")

def _default_kb_roots() -> list[Path]:
    raw = os.getenv("AGENT_KB_DIRS", "").strip()
    if raw:
        return [Path(p).expanduser() for p in raw.split(os.pathsep) if p.strip()]
    return [
        Path("/home/bash/NVMe4Tb/_AI/agents"),
        Path("/home/bash/NVMe4Tb/_AI/universal_agent"),
    ]

def _default_task_timeout() -> float | None:
    raw = os.getenv("AGENT_TASK_TIMEOUT", "").strip()
    if not raw:
        return None
    val = float(raw)
    return val if val > 0 else None

@dataclass
class AgentConfig:
    ollama_url: str = field(
        default_factory=lambda: f"http://{os.getenv('OLLAMA_HOST', '127.0.0.1:11434').rstrip('/')}"
    )
    model: str = field(default_factory=lambda: os.getenv("AGENT_MODEL", "qwen3.5:9b"))
    critic_model: str = field(
        default_factory=lambda: os.getenv("AGENT_CRITIC_MODEL", "")
    )
    embed_model: str = field(
        default_factory=lambda: os.getenv("AGENT_EMBED_MODEL", "nomic-embed-text:latest")
    )
    proxy: str = field(default_factory=lambda: os.getenv("AGENT_PROXY", "").strip())
    num_ctx: int = field(default_factory=lambda: int(os.getenv("AGENT_NUM_CTX", "16384")))
    temperature: float = field(
        default_factory=lambda: float(os.getenv("AGENT_TEMPERATURE", "0.2"))
    )
    max_steps: int = field(default_factory=lambda: int(os.getenv("AGENT_MAX_STEPS", "12")))
    cmd_timeout: int = field(default_factory=lambda: int(os.getenv("AGENT_CMD_TIMEOUT", "45")))
    task_timeout: float | None = field(default_factory=_default_task_timeout)
    max_output_chars: int = 8000
    auto_approve: bool = False
    runs_dir: Path = field(
        default_factory=lambda: Path(os.getenv("AGENT_RUNS_DIR", str(BASE_DIR / "runs")))
    )
    kb_index_path: Path = field(
        default_factory=lambda: Path(os.getenv("AGENT_KB_INDEX", str(BASE_DIR / "kb_index.json")))
    )
    kb_roots: list[Path] = field(default_factory=_default_kb_roots)
    workdir: Path = field(default_factory=Path.cwd)

    @property
    def active_critic_model(self) -> str:
        return self.critic_model.strip() or self.model
