"""Price-data cache on local disk, keyed by (ticker, start, end)."""
from __future__ import annotations

from pathlib import Path


CACHE_DIR = Path("data_cache")


def cache_path(ticker: str, start: str, end: str) -> Path:
    safe = ticker.replace("/", "_").replace("\\", "_")
    return CACHE_DIR / f"{safe}__{start}__{end}.csv"
