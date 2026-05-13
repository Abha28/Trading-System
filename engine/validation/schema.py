"""Schema loading + validation. Wraps jsonschema with caching and an
engine-specific SchemaError that stages catch for loud, named failures.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import jsonschema

# Repo root is two levels up from this file: engine/validation/schema.py
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCHEMA_DIR = _REPO_ROOT / "schemas"

# Per-rule-type structural rules not expressible in plain JSON Schema.
_RULE_REQUIRED_FIELDS: dict[str, list[str]] = {
    "sma_crossover":  ["fast", "slow", "direction"],
    "ema_crossover":  ["fast", "slow", "direction"],
    "rsi_threshold":  ["period", "threshold", "direction"],
    "price_breakout": ["lookback", "direction"],
    "stop_loss":      ["pct"],
    "take_profit":    ["pct"],
    "trailing_stop":  ["pct"],
    "time_exit":      ["bars"],
}


class SchemaError(ValueError):
    """Raised when an artifact fails schema or rule validation."""


@lru_cache(maxsize=None)
def load_schema(name: str) -> dict[str, Any]:
    """Load a schema by basename (without `.schema.json`).

    Example: `load_schema('strategy_spec')`.
    """
    path = _SCHEMA_DIR / f"{name}.schema.json"
    if not path.exists():
        raise SchemaError(f"schema file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def validate(obj: Any, schema_name: str) -> None:
    """Validate `obj` against the named schema. Raises SchemaError on failure."""
    schema = load_schema(schema_name)
    try:
        jsonschema.validate(obj, schema)
    except jsonschema.ValidationError as e:
        raise SchemaError(f"{schema_name}: {e.message} (path={list(e.absolute_path)})") from e


def validate_spec_extra(spec: dict[str, Any]) -> None:
    """Additional per-rule invariants that JSON Schema alone can't express.

    Call AFTER `validate(spec, 'strategy_spec')`.
    """
    for bucket in ("entry_rules", "exit_rules"):
        for i, rule in enumerate(spec[bucket]):
            required = _RULE_REQUIRED_FIELDS.get(rule["type"], [])
            for field in required:
                if field not in rule:
                    raise SchemaError(
                        f"{bucket}[{i}] ({rule['type']}) missing required field: {field}"
                    )
            if rule["type"] in ("sma_crossover", "ema_crossover"):
                if rule["fast"] >= rule["slow"]:
                    raise SchemaError(
                        f"{bucket}[{i}] fast ({rule['fast']}) must be < slow ({rule['slow']})"
                    )
    if spec["start_date"] >= spec["end_date"]:
        raise SchemaError("start_date must be < end_date")
