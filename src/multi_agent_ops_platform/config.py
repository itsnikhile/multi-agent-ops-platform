"""Configuration from environment variables, with offline defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Settings:
    # fake is the default and the only provider exercised in tests and CI.
    # claude, openai, and bedrock are config placeholders for a real
    # deployment. They are not tested here because they need API keys.
    model_provider: str = "fake"
    docs_dir: Path = REPO_ROOT / "data" / "docs"
    golden_path: Path = REPO_ROOT / "data" / "golden.jsonl"
    db_path: Path = REPO_ROOT / "data" / "ops.db"
    trace_dir: Path = REPO_ROOT / "traces"
    # Price assumption used only to estimate what a hosted model run would
    # cost. The fake model itself costs nothing.
    input_price_per_million: float = 3.0
    output_price_per_million: float = 15.0

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            model_provider=os.getenv("MODEL_PROVIDER", "fake"),
            docs_dir=Path(os.getenv("DOCS_DIR", str(REPO_ROOT / "data" / "docs"))),
            db_path=Path(os.getenv("DB_PATH", str(REPO_ROOT / "data" / "ops.db"))),
            trace_dir=Path(os.getenv("TRACE_DIR", str(REPO_ROOT / "traces"))),
        )
