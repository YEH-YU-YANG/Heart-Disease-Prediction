from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TMP_DIR = PROJECT_ROOT / "tmp"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"


def configure_runtime_environment() -> None:
    for cache_dir in [TMP_DIR / "matplotlib", TMP_DIR / "cache"]:
        cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(TMP_DIR / "matplotlib"))
    os.environ.setdefault("XDG_CACHE_HOME", str(TMP_DIR / "cache"))


def ensure_directories() -> None:
    configure_runtime_environment()
    for path in [RAW_DIR, PROCESSED_DIR, REPORTS_DIR, FIGURES_DIR, TMP_DIR]:
        path.mkdir(parents=True, exist_ok=True)
