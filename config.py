"""Application configuration and constants."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent
DATA_DIR: Path = BASE_DIR / "data"
DATABASE_PATH: Path = DATA_DIR / "recruitment.db"
DATABASE_URL: str = f"sqlite:///{DATABASE_PATH.as_posix()}"

DATA_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Ollama (fully local — no paid APIs)
# ---------------------------------------------------------------------------
OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "llama3")
OLLAMA_HOST: str = os.getenv("OLLAMA_HOST", "http://localhost:11434")
RESUME_TEXT_MAX_CHARS: int = int(os.getenv("RESUME_TEXT_MAX_CHARS", "10000"))

# ---------------------------------------------------------------------------
# File upload limits
# ---------------------------------------------------------------------------
MAX_FILES: int = 20
MAX_FILE_SIZE_MB: int = 10
MAX_FILE_SIZE_BYTES: int = MAX_FILE_SIZE_MB * 1024 * 1024
ALLOWED_EXTENSIONS: frozenset[str] = frozenset({".pdf"})

# ---------------------------------------------------------------------------
# Score thresholds (UI badges)
# ---------------------------------------------------------------------------
SCORE_HIGH: int = 80
SCORE_MEDIUM: int = 60

# ---------------------------------------------------------------------------
# ATS formula weights (must sum to 1.0)
# ---------------------------------------------------------------------------
ATS_WEIGHT_SKILL: float = 0.4
ATS_WEIGHT_EXPERIENCE: float = 0.3
ATS_WEIGHT_KEYWORD: float = 0.2
ATS_WEIGHT_FORMAT: float = 0.1

# ---------------------------------------------------------------------------
# UI theme
# ---------------------------------------------------------------------------
COLOR_PRIMARY: str = "#2563eb"
COLOR_SUCCESS: str = "#10b981"
COLOR_WARNING: str = "#f59e0b"
COLOR_DANGER: str = "#ef4444"

# ---------------------------------------------------------------------------
# Pagination / limits
# ---------------------------------------------------------------------------
SIDEBAR_SCREENINGS_LIMIT: int = 10
TOP_SKILLS_LIMIT: int = 15
