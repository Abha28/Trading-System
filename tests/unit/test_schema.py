"""Schema loading and validation."""
from __future__ import annotations

import pytest

from engine.validation import SchemaError, validate, validate_spec_extra


_GOOD_SPEC = {
    "schema_version": "1.0.0",
    "name": "x",
    "description": "x",
    "universe": ["SPY"],
    "timeframe": "1d",
    "start_date": "2020-01-01",
    "end_date": "2021-01-01",
    "entry_rules": [{"type": "sma_crossover", "fast": 5, "slow": 10, "direction": "above"}],
    "exit_rules":  [{"type": "sma_crossover", "fast": 5, "slow": 10, "direction": "below"}],
    "entry_logic": "all",
    "exit_logic": "any",
    "position_sizing": {"type": "fixed_fraction", "value": 1.0},
    "costs": {"commission_bps": 1.0, "slippage_bps": 2.0},
    "initial_capital": 100000.0,
}


def test_good_spec_passes():
    validate(_GOOD_SPEC, "strategy_spec")
    validate_spec_extra(_GOOD_SPEC)


def test_fast_ge_slow_rejected():
    bad = dict(_GOOD_SPEC)
    bad["entry_rules"] = [{"type": "sma_crossover", "fast": 10, "slow": 10, "direction": "above"}]
    validate(bad, "strategy_spec")  # jsonschema alone passes (slow>=3 OK)
    with pytest.raises(SchemaError):
        validate_spec_extra(bad)


def test_start_date_must_be_before_end_date():
    bad = dict(_GOOD_SPEC)
    bad["start_date"] = "2022-01-01"
    bad["end_date"] = "2021-01-01"
    with pytest.raises(SchemaError):
        validate_spec_extra(bad)


def test_min_three_ambiguities():
    good = {
        "schema_version": "1.0.0",
        "source_text_sha256": "a" * 64,
        "ambiguities": [
            {"id": "1", "quote": "x", "issue": "x", "assumption": "x"},
            {"id": "2", "quote": "x", "issue": "x", "assumption": "x"},
            {"id": "3", "quote": "x", "issue": "x", "assumption": "x"},
        ],
    }
    validate(good, "ambiguities")

    bad = {**good, "ambiguities": good["ambiguities"][:2]}
    with pytest.raises(SchemaError):
        validate(bad, "ambiguities")
