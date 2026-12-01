"""Central configuration. Every setting comes from the environment or the .env file."""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def configure_logging(results_dir: Path) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=results_dir / "agent.log",
        encoding="utf-8",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(process)d] %(name)s: %(message)s",
    )


def _str(name: str, default: str) -> str:
    value = os.getenv(name)
    return value.strip() if value and value.strip() else default


def _opt_str(name: str) -> Optional[str]:
    value = os.getenv(name)
    return value.strip() if value and value.strip() else None


def _int(name: str, default: int) -> int:
    return int(_str(name, str(default)))


def _float(name: str, default: float) -> float:
    return float(_str(name, str(default)))


def _opt_int(name: str) -> Optional[int]:
    value = _opt_str(name)
    return int(value) if value is not None else None


def _opt_float(name: str) -> Optional[float]:
    value = _opt_str(name)
    return float(value) if value is not None else None


def _path(name: str, default: str) -> Path:
    path = Path(_str(name, default))
    return path if path.is_absolute() else BASE_DIR / path


@dataclass(frozen=True)
class Settings:
    # model
    ollama_host: str
    model_name: str
    temperature: float
    num_ctx: int
    seed: Optional[int]
    model_timeout_s: float
    # loop
    max_steps: int
    max_retries: int
    # data
    notices_path: Path
    tasks_path: Path
    results_dir: Path
    # clock
    timezone: str
    fixed_now: Optional[str]
    # evaluation
    trials: int
    input_price_per_mtok: Optional[float]
    output_price_per_mtok: Optional[float]


def load_settings() -> Settings:
    return Settings(
        ollama_host=_str("OLLAMA_HOST", "http://localhost:11434"),
        model_name=_str("MODEL_NAME", "qwen2.5:3b"),
        temperature=_float("TEMPERATURE", 0.3),
        num_ctx=_int("NUM_CTX", 8192),
        seed=_opt_int("SEED"),
        model_timeout_s=_float("MODEL_TIMEOUT_S", 120),
        max_steps=_int("MAX_STEPS", 8),
        max_retries=_int("MAX_RETRIES", 2),
        notices_path=_path("NOTICES_PATH", "data/notices.json"),
        tasks_path=_path("TASKS_PATH", "data/tasks.json"),
        results_dir=_path("RESULTS_DIR", "results"),
        timezone=_str("TIMEZONE", "Asia/Dhaka"),
        fixed_now=_opt_str("FIXED_NOW"),
        trials=_int("TRIALS", 3),
        input_price_per_mtok=_opt_float("INPUT_PRICE_PER_MTOK"),
        output_price_per_mtok=_opt_float("OUTPUT_PRICE_PER_MTOK"),
    )
