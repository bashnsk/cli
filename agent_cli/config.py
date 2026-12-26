from __future__ import annotations
import os
from dataclasses import dataclass, field
from pathlib import Path
from .state import DEFAULT_STATE_FILE, load_state

BASE_DIR = Path("/home/bash/NVMe4Tb/_AI/agents/cli_agent")

def _default_state_file() -> Path:
    return Path(os.getenv("AGENT_STATE_FILE", str(DEFAULT_STATE_FILE))).expanduser()

def _default_model() -> str:
    return os.getenv("AGENT_MODEL") or load_state(_default_state_file()).get("model") or "qwen3.5:9b"

def _default_critic_model() -> str:
    if (env_val := os.getenv("AGENT_CRITIC_MODEL")) is not None:
        return env_val
    return load_state(_default_state_file()).get("critic_model", "")

def _default_num_ctx() -> int | None:
    raw = os.getenv("AGENT_NUM_CTX", "").strip()
    return int(raw) if raw and int(raw) > 0 else None

def _default_kb_roots() -> list[Path]:
    raw = os.getenv("AGENT_KB_DIRS", "").strip()
    if raw:
        return [Path(p).expanduser() for p in raw.split(os.pathsep) if p.strip()]
    return [Path("/home/bash/NVMe4Tb/_AI/agents"), Path("/home/bash/NVMe4Tb/_AI/universal_agent")]

def _default_task_timeout() -> float | None:
    raw = os.getenv("AGENT_TASK_TIMEOUT", "").strip()
    return float(raw) if raw and float(raw) > 0 else None

@dataclass
class AgentConfig:
    ollama_url: str = field(default_factory=lambda: f"http://{os.getenv('OLLAMA_HOST', '127.0.0.1:11434').rstrip('/')}")
    state_file: Path = field(default_factory=_default_state_file)
    model: str = field(default_factory=_default_model)
    critic_model: str = field(default_factory=_default_critic_model)
    embed_model: str = field(default_factory=lambda: os.getenv("AGENT_EMBED_MODEL", "nomic-embed-text:latest"))
    proxy: str = field(default_factory=lambda: os.getenv("AGENT_PROXY", "").strip())
    num_ctx: int | None = field(default_factory=_default_num_ctx)
    temperature: float = field(default_factory=lambda: float(os.getenv("AGENT_TEMPERATURE", "0.2")))
    max_steps: int = field(default_factory=lambda: int(os.getenv("AGENT_MAX_STEPS", "28")))
    cmd_timeout: int = field(default_factory=lambda: int(os.getenv("AGENT_CMD_TIMEOUT", "45")))
    task_timeout: float | None = field(default_factory=_default_task_timeout)
    max_output_chars: int = 12000
    auto_approve: bool = False
    runs_dir: Path = field(default_factory=lambda: Path(os.getenv("AGENT_RUNS_DIR", str(BASE_DIR / "runs"))))
    kb_index_path: Path = field(default_factory=lambda: Path(os.getenv("AGENT_KB_INDEX", str(BASE_DIR / "kb_index.json"))))
    kb_roots: list[Path] = field(default_factory=_default_kb_roots)
    workdir: Path = field(default_factory=Path.cwd)

    @property
    def active_critic_model(self) -> str:
        return self.critic_model.strip() or self.model
