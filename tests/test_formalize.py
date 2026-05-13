"""Stage 1 (formalize) with heuristic client: end-to-end offline test."""
from __future__ import annotations

from pathlib import Path

from src.formalize import formalize
from src.io_utils import read_json
from src.llm import HeuristicClient
from src.schema import validate_ambiguities, validate_spec


def test_formalize_sma(tmp_path: Path):
    text = (
        "Buy SPY when the 50-day SMA crosses above the 200-day SMA. "
        "Sell on the death cross."
    )
    formalize(text, HeuristicClient(), tmp_path)
    spec = read_json(tmp_path / "spec.json")
    amb = read_json(tmp_path / "ambiguities.json")
    validate_spec(spec)
    validate_ambiguities(amb)
    assert spec["description"] == text
    assert spec["universe"] == ["SPY"]
    assert any(r["type"] == "sma_crossover" for r in spec["entry_rules"])
    assert len(amb["ambiguities"]) >= 3


def test_formalize_rsi(tmp_path: Path):
    text = "Long AAPL on RSI(14) below 30; exit when RSI above 70."
    formalize(text, HeuristicClient(), tmp_path)
    spec = read_json(tmp_path / "spec.json")
    assert spec["universe"] == ["AAPL"]
    entry = spec["entry_rules"][0]
    assert entry["type"] == "rsi_threshold"
    assert entry["period"] == 14
    assert entry["threshold"] == 30
    assert entry["direction"] == "below"


def test_formalize_breakout(tmp_path: Path):
    text = "Trade QQQ on a 20-day breakout with a 5% trailing stop."
    formalize(text, HeuristicClient(), tmp_path)
    spec = read_json(tmp_path / "spec.json")
    assert spec["universe"] == ["QQQ"]
    assert any(r["type"] == "price_breakout" and r["lookback"] == 20 for r in spec["entry_rules"])
    assert any(r["type"] == "trailing_stop" and abs(r["pct"] - 0.05) < 1e-9 for r in spec["exit_rules"])
