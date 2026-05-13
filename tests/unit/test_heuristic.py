"""Heuristic LLM stand-in produces schema-valid spec/critique deterministically."""
from __future__ import annotations

from engine.validation import validate, validate_spec_extra
from llm.heuristic import heuristic_critique, heuristic_formalise


def test_heuristic_formalise_sma():
    text = "Buy SPY when the 50-day SMA crosses above the 200-day SMA. Sell on the death cross."
    out = heuristic_formalise(text)
    validate(out["spec"], "strategy_spec")
    validate_spec_extra(out["spec"])
    validate(out["ambiguities"], "ambiguities")
    assert out["spec"]["universe"] == ["SPY"]
    assert any(r["type"] == "sma_crossover" for r in out["spec"]["entry_rules"])
    assert len(out["ambiguities"]["ambiguities"]) >= 3


def test_heuristic_formalise_rsi_ticker_not_confused():
    text = "Long AAPL on RSI(14) below 30; exit when RSI above 70."
    out = heuristic_formalise(text)
    assert out["spec"]["universe"] == ["AAPL"]
    rsi_entry = [r for r in out["spec"]["entry_rules"] if r["type"] == "rsi_threshold"][0]
    assert rsi_entry["period"] == 14
    assert rsi_entry["threshold"] == 30


def test_heuristic_formalise_breakout_with_trailing():
    text = "Trade QQQ on a 20-day breakout with a 5% trailing stop."
    out = heuristic_formalise(text)
    assert out["spec"]["universe"] == ["QQQ"]
    assert any(r["type"] == "price_breakout" and r["lookback"] == 20
               for r in out["spec"]["entry_rules"])
    assert any(r["type"] == "trailing_stop" and abs(r["pct"] - 0.05) < 1e-9
               for r in out["spec"]["exit_rules"])


def test_heuristic_critique_schema_valid():
    spec = heuristic_formalise("Trade SPY on 20-day breakout.")["spec"]
    metrics = {
        "sharpe_ratio": 0.4,
        "max_drawdown": -0.12,
        "n_trades": 20,
        "exposure": 0.5,
        "profit_factor": 1.2,
        "win_rate": 0.5,
    }
    crit = heuristic_critique(spec, metrics)
    # Wrap in the schema's map form.
    validate({"schema_version": "1.0.0", "strategies": {"x": crit}}, "critique")
    assert crit["critique_version"] == "heuristic-v1"
    assert len(crit["findings"]) >= 1


def test_heuristic_deterministic():
    text = "Trade QQQ on a 20-day breakout with a 5% trailing stop."
    a = heuristic_formalise(text)
    b = heuristic_formalise(text)
    assert a == b
