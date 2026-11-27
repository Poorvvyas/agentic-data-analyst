"""Environment-driven settings. Every knob in .env.example is read here."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _str(name: str, default: str = "") -> str:
    return os.getenv(name, default)


def _int(name: str, default: int) -> int:
    return int(os.getenv(name, default))


def _float(name: str, default: float) -> float:
    return float(os.getenv(name, default))


def _bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


def _path(name: str, default: str) -> str:
    """Relative paths are resolved against the repo root."""
    p = Path(os.getenv(name, default))
    return str(p if p.is_absolute() else ROOT / p)


@dataclass(frozen=True)
class Settings:
    # LLM
    llm_provider: str = _str("LLM_PROVIDER", "anthropic")
    anthropic_api_key: str = _str("ANTHROPIC_API_KEY")
    anthropic_model: str = _str("ANTHROPIC_MODEL", "claude-sonnet-5-5")
    google_api_key: str = _str("GOOGLE_API_KEY")
    gemini_model: str = _str("GEMINI_MODEL", "gemini-2.0-flash")
    ollama_base_url: str = _str("OLLAMA_BASE_URL", "http://localhost:11434")
    ollama_model: str = _str("OLLAMA_MODEL", "llama3.1")

    # AWS
    aws_region: str = _str("AWS_REGION", "ap-south-1")
    s3_bucket: str = _str("S3_BUCKET")
    athena_database: str = _str("ATHENA_DATABASE", "default")
    athena_workgroup: str = _str("ATHENA_WORKGROUP", "primary")
    athena_output: str = _str("ATHENA_OUTPUT_LOCATION")

    # Storage
    database_url: str = _str("DATABASE_URL", f"sqlite:///{ROOT / 'data' / 'app.db'}")
    chroma_dir: str = _path("CHROMA_DIR", "data/chroma")
    checkpoint_path: str = _path("CHECKPOINT_PATH", "data/checkpoints.sqlite")
    data_dir: str = str(ROOT / "data")

    # Safeguards
    max_steps: int = _int("MAX_STEPS", 8)
    max_retries: int = _int("MAX_RETRIES", 3)
    max_rows: int = _int("MAX_RESULT_ROWS", 500)
    code_timeout: int = _int("CODE_TIMEOUT_SECONDS", 120)
    spend_limit_usd: float = _float("SPEND_LIMIT_USD", 2.0)
    price_in_per_mtok: float = _float("PRICE_INPUT_PER_MTOK", 3.0)
    price_out_per_mtok: float = _float("PRICE_OUTPUT_PER_MTOK", 15.0)
    auto_approve: bool = _bool("AUTO_APPROVE", False)

    # Monitoring
    langfuse_public_key: str = _str("LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: str = _str("LANGFUSE_SECRET_KEY")
    langfuse_host: str = _str("LANGFUSE_HOST", "https://cloud.langfuse.com")


settings = Settings()
