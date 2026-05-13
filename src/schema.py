"""Strategy JSON schema and validation.

The schema is intentionally restrictive: only rule types listed in RULE_TYPES
are supported. The backtest engine maps each type to a deterministic indicator
implementation. Anything the LLM produces outside the schema is rejected.
"""
from __future__ import annotations

from typing import Any

import jsonschema

# Supported rule types. Each type is implemented in backtest.py.
RULE_TYPES = {
    "sma_crossover": {
        "required": ["fast", "slow", "direction"],
        "directions": ["above", "below"],
    },
    "ema_crossover": {
        "required": ["fast", "slow", "direction"],
        "directions": ["above", "below"],
    },
    "rsi_threshold": {
        "required": ["period", "threshold", "direction"],
        "directions": ["above", "below"],
    },
    "price_breakout": {
        "required": ["lookback", "direction"],
        "directions": ["above", "below"],
    },
    "stop_loss": {"required": ["pct"], "directions": []},
    "take_profit": {"required": ["pct"], "directions": []},
    "trailing_stop": {"required": ["pct"], "directions": []},
    "time_exit": {"required": ["bars"], "directions": []},
}


STRATEGY_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "StrategySpec",
    "type": "object",
    "additionalProperties": False,
    "required": [
        "name",
        "universe",
        "timeframe",
        "start_date",
        "end_date",
        "entry_rules",
        "exit_rules",
        "entry_logic",
        "exit_logic",
        "position_sizing",
        "costs",
        "initial_capital",
    ],
    "properties": {
        "name": {"type": "string", "minLength": 1},
        "description": {"type": "string"},
        "universe": {
            "type": "array",
            "items": {"type": "string", "pattern": r"^[A-Z0-9\.\-\^]{1,12}$"},
            "minItems": 1,
            "maxItems": 1,  # single-asset for v1
        },
        "timeframe": {"type": "string", "enum": ["1d"]},
        "start_date": {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$"},
        "end_date": {"type": "string", "pattern": r"^\d{4}-\d{2}-\d{2}$"},
        "entry_rules": {"type": "array", "items": {"$ref": "#/$defs/rule"}, "minItems": 1},
        "exit_rules": {"type": "array", "items": {"$ref": "#/$defs/rule"}, "minItems": 1},
        "entry_logic": {"type": "string", "enum": ["all", "any"]},
        "exit_logic": {"type": "string", "enum": ["all", "any"]},
        "position_sizing": {
            "type": "object",
            "additionalProperties": False,
            "required": ["type", "value"],
            "properties": {
                "type": {"type": "string", "enum": ["fixed_fraction"]},
                "value": {"type": "number", "exclusiveMinimum": 0, "maximum": 1.0},
            },
        },
        "costs": {
            "type": "object",
            "additionalProperties": False,
            "required": ["commission_bps", "slippage_bps"],
            "properties": {
                "commission_bps": {"type": "number", "minimum": 0},
                "slippage_bps": {"type": "number", "minimum": 0},
            },
        },
        "initial_capital": {"type": "number", "exclusiveMinimum": 0},
        "benchmark": {"type": ["string", "null"]},
        "direction": {"type": "string", "enum": ["long"]},
    },
    "$defs": {
        "rule": {
            "type": "object",
            "required": ["type"],
            "properties": {
                "type": {"type": "string", "enum": sorted(RULE_TYPES.keys())},
                "fast": {"type": "integer", "minimum": 2},
                "slow": {"type": "integer", "minimum": 3},
                "period": {"type": "integer", "minimum": 2},
                "threshold": {"type": "number"},
                "direction": {"type": "string", "enum": ["above", "below"]},
                "lookback": {"type": "integer", "minimum": 2},
                "pct": {"type": "number", "exclusiveMinimum": 0, "maximum": 1.0},
                "bars": {"type": "integer", "minimum": 1},
            },
            "additionalProperties": False,
        }
    },
}


AMBIGUITY_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "AmbiguityList",
    "type": "object",
    "additionalProperties": False,
    "required": ["source_text_sha256", "ambiguities"],
    "properties": {
        "source_text_sha256": {"type": "string", "pattern": r"^[0-9a-f]{64}$"},
        "ambiguities": {
            "type": "array",
            "minItems": 3,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["id", "quote", "issue", "assumption"],
                "properties": {
                    "id": {"type": "string"},
                    "quote": {"type": "string", "minLength": 1},
                    "issue": {"type": "string", "minLength": 1},
                    "assumption": {"type": "string", "minLength": 1},
                },
            },
        },
    },
}


def validate_spec(spec: dict[str, Any]) -> None:
    """Raise jsonschema.ValidationError on mismatch. Also checks per-rule fields."""
    jsonschema.validate(spec, STRATEGY_SCHEMA)
    for bucket in ("entry_rules", "exit_rules"):
        for i, rule in enumerate(spec[bucket]):
            meta = RULE_TYPES[rule["type"]]
            for field in meta["required"]:
                if field not in rule:
                    raise jsonschema.ValidationError(
                        f"{bucket}[{i}] ({rule['type']}) missing required field: {field}"
                    )
            if "direction" in rule and meta["directions"]:
                if rule["direction"] not in meta["directions"]:
                    raise jsonschema.ValidationError(
                        f"{bucket}[{i}] bad direction {rule['direction']}"
                    )
            if rule["type"] in ("sma_crossover", "ema_crossover"):
                if rule["fast"] >= rule["slow"]:
                    raise jsonschema.ValidationError(
                        f"{bucket}[{i}] fast ({rule['fast']}) must be < slow ({rule['slow']})"
                    )
    if spec["start_date"] >= spec["end_date"]:
        raise jsonschema.ValidationError("start_date must be < end_date")


def validate_ambiguities(obj: dict[str, Any]) -> None:
    jsonschema.validate(obj, AMBIGUITY_SCHEMA)
