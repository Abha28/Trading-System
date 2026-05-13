"""Minimal .env auto-loader (stdlib only, no dependency on python-dotenv).

Supports `KEY=value` lines, `#` comments, blank lines, and surrounding
single/double quotes on values. Existing environment variables are NOT
overwritten, so explicit shell exports always win.
"""
from __future__ import annotations

import os
from pathlib import Path


def load_dotenv(path: str | Path = ".env", *, override: bool = False) -> int:
    """Load KEY=value pairs from `path` into os.environ. Returns count loaded.

    Silently returns 0 if the file doesn't exist.
    """
    p = Path(path)
    if not p.exists():
        return 0
    loaded = 0
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        key, _, val = line.partition("=")
        key = key.strip()
        val = val.strip()
        # Strip matched surrounding quotes
        if len(val) >= 2 and ((val[0] == val[-1] == '"') or (val[0] == val[-1] == "'")):
            val = val[1:-1]
        if not key:
            continue
        if (not override) and key in os.environ:
            continue
        os.environ[key] = val
        loaded += 1
    return loaded
