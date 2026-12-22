"""Settings read from environment variables, with safe defaults for local use."""
import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    kb_dir: Path = Path(os.getenv("KB_DIR", ROOT / "data" / "kb"))
    orders_file: Path = Path(os.getenv("ORDERS_FILE", ROOT / "data" / "orders.json"))
    top_k: int = int(os.getenv("TOP_K", "3"))
    # Below this cosine score the assistant says it does not know instead of guessing.
    min_score: float = float(os.getenv("MIN_SCORE", "0.12"))
    anthropic_api_key: str | None = os.getenv("ANTHROPIC_API_KEY") or None
    claude_model: str = os.getenv("CLAUDE_MODEL", "claude-haiku-5-5")


settings = Settings()
