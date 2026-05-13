"""Stage 1 — STRATEGIES_LOADED.

Canonicalises the `strategies/` directory (or a pre-existing
`strategies.json` in artifacts/) into `artifacts/strategies.json`.

An evaluator may drop in a custom `artifacts/strategies.json`; if present
and valid, it is used as-is (after schema check). Otherwise we derive it
from `strategies/*.txt`.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from engine.io import read_text, sha256_text, write_json
from engine.validation import validate

from ..paths import Paths


def _slugify(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "_", name.strip().lower()).strip("_")
    return s or "strategy"


def run(paths: Paths) -> dict[str, Any]:
    # 1) If artifacts/strategies.json already exists and is schema-valid, use it.
    existing = paths.strategies_json
    if existing.exists():
        try:
            from engine.io import read_json
            doc = read_json(existing)
            validate(doc, "strategies")
            # Still rewrite deterministically to normalise formatting.
            write_json(existing, doc)
            return doc
        except Exception:
            pass

    # 2) Otherwise build from strategies/*.txt
    src_dir = paths.strategies_input
    if not src_dir.exists():
        raise FileNotFoundError(f"strategies directory missing: {src_dir}")
    files = sorted(src_dir.glob("*.txt"))
    if not files:
        raise FileNotFoundError(f"no .txt strategies under {src_dir}")

    entries = []
    for p in files:
        text = read_text(p)
        entries.append({
            "id": _slugify(p.stem),
            "source_path": str(p.relative_to(paths.root)).replace("\\", "/"),
            "source_sha256": sha256_text(text),
            "text": text,
        })
    doc = {"schema_version": "1.0.0", "strategies": entries}
    validate(doc, "strategies")
    write_json(existing, doc)
    return doc
