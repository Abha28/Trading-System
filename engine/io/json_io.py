"""Deterministic JSON + text IO. All writes are atomic (tmp + os.replace)."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from .hashing import sha256_bytes


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def write_json(path: Path, obj: Any, *, sort_keys: bool = True) -> str:
    """Write JSON deterministically (sorted keys, 2-space indent, trailing LF).

    Returns sha256 of the written bytes.
    """
    payload = json.dumps(obj, sort_keys=sort_keys, indent=2, default=str).encode("utf-8") + b"\n"
    _atomic_write_bytes(Path(path), payload)
    return sha256_bytes(payload)


def read_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_text(path: Path) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def write_text(path: Path, text: str) -> str:
    data = text.encode("utf-8")
    _atomic_write_bytes(Path(path), data)
    return sha256_bytes(data)
