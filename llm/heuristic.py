"""Deterministic rule-based stand-ins for formalise + critique.

Labelled `heuristic-v1` in artifact metadata so evaluators can distinguish
these outputs from real LLM output.
"""
from __future__ import annotations

import hashlib
import math
import re
from typing import Any


# ---------------------------------------------------------------------------
#  formalise
# ---------------------------------------------------------------------------

_TICKER_RE = re.compile(r"\b([A-Z]{1,5}(?:\.[A-Z]{1,3})?)\b")
_INT_RE = re.compile(r"\b(\d{1,4})\b")
_PCT_RE = re.compile(r"(\d{1,3}(?:\.\d+)?)\s*%")

_NOT_A_TICKER = {
    "RSI", "SMA", "EMA", "MA", "ATR", "ADX", "MACD", "VWAP", "OBV", "CCI",
    "USD", "EUR", "GBP", "JPY", "ETF", "IPO", "PE", "PNL",
    "BUY", "SELL", "LONG", "SHORT", "EXIT", "ENTER", "GO", "ON", "IN",
    "AND", "OR", "THE", "A", "AN", "IS", "TO", "OF", "AT", "FOR",
}


def _find_ticker(text: str) -> str | None:
    for m in re.finditer(r"(?:on|trade|for|in|ticker|symbol)\s+([A-Z\.\-\^]{1,6})\b", text):
        tok = m.group(1)
        if tok not in _NOT_A_TICKER:
            return tok
    for m in _TICKER_RE.finditer(text):
        tok = m.group(1)
        if tok in _NOT_A_TICKER or len(tok) < 2:
            continue
        return tok
    return None


def _ints(text: str) -> list[int]:
    return [int(m.group(1)) for m in _INT_RE.finditer(text)]


def _pcts(text: str) -> list[float]:
    return [float(m.group(1)) / 100.0 for m in _PCT_RE.finditer(text)]


def _detect_patterns(text: str) -> dict[str, Any]:
    t = text.lower()
    patterns: dict[str, Any] = {}

    if re.search(r"\b(sma|simple moving average|moving average)\b", t) and re.search(r"cross|above|golden|death", t):
        nums = [n for n in _ints(text) if 2 <= n <= 400]
        fast, slow = (50, 200)
        if len(nums) >= 2:
            a, b = sorted(nums[:2]); fast, slow = a, b
        patterns["sma_crossover"] = {"fast": fast, "slow": slow}

    if re.search(r"\bema\b", t) and re.search(r"cross|above", t):
        nums = [n for n in _ints(text) if 2 <= n <= 400]
        fast, slow = (12, 26)
        if len(nums) >= 2:
            a, b = sorted(nums[:2]); fast, slow = a, b
        patterns["ema_crossover"] = {"fast": fast, "slow": slow}

    if re.search(r"\brsi\b", t):
        period = 14
        m = re.search(r"rsi\s*\(?\s*(\d{1,3})\s*\)?", t)
        if m:
            period = int(m.group(1))
        thresholds = sorted({n for n in _ints(text) if 5 <= n <= 95 and n != period})
        below, above = 30, 70
        if thresholds:
            low_cs = [n for n in thresholds if n <= 40]
            high_cs = [n for n in thresholds if n >= 60]
            if low_cs:  below = low_cs[0]
            if high_cs: above = high_cs[-1]
        patterns["rsi"] = {"period": period, "below": below, "above": above}

    if re.search(
        r"break(?:s|ing)?\s+(?:out|above|through)|\bbreakout\b|(\d+)\s*[- ]?day\s+(?:high|breakout)|highest high",
        t,
    ):
        lookback = 20
        m = re.search(r"(\d{1,3})\s*[- ]?day", t)
        if m:
            lookback = int(m.group(1))
        patterns["breakout"] = {"lookback": lookback}

    pcts = _pcts(text)
    if re.search(r"stop[- ]?loss", t):
        patterns["stop_loss_pct"] = pcts[0] if pcts else 0.05
    if re.search(r"take[- ]?profit|profit target", t):
        patterns["take_profit_pct"] = max(pcts) if pcts else 0.10
    if re.search(r"trailing\s+stop", t):
        patterns["trailing_stop_pct"] = pcts[0] if pcts else 0.05

    return patterns


def _build_entry_exit(patterns: dict[str, Any]) -> tuple[list[dict], list[dict], str, str]:
    entries: list[dict] = []
    exits: list[dict] = []

    if "sma_crossover" in patterns:
        p = patterns["sma_crossover"]
        entries.append({"type": "sma_crossover", "fast": p["fast"], "slow": p["slow"], "direction": "above"})
        exits.append({"type": "sma_crossover", "fast": p["fast"], "slow": p["slow"], "direction": "below"})

    if "ema_crossover" in patterns:
        p = patterns["ema_crossover"]
        entries.append({"type": "ema_crossover", "fast": p["fast"], "slow": p["slow"], "direction": "above"})
        exits.append({"type": "ema_crossover", "fast": p["fast"], "slow": p["slow"], "direction": "below"})

    if "rsi" in patterns:
        p = patterns["rsi"]
        entries.append({"type": "rsi_threshold", "period": p["period"], "threshold": p["below"], "direction": "below"})
        exits.append({"type": "rsi_threshold", "period": p["period"], "threshold": p["above"], "direction": "above"})

    if "breakout" in patterns:
        p = patterns["breakout"]
        entries.append({"type": "price_breakout", "lookback": p["lookback"], "direction": "above"})
        exits.append({"type": "price_breakout", "lookback": p["lookback"], "direction": "below"})

    if "stop_loss_pct" in patterns:
        exits.append({"type": "stop_loss", "pct": patterns["stop_loss_pct"]})
    if "take_profit_pct" in patterns:
        exits.append({"type": "take_profit", "pct": patterns["take_profit_pct"]})
    if "trailing_stop_pct" in patterns:
        exits.append({"type": "trailing_stop", "pct": patterns["trailing_stop_pct"]})

    if not entries:
        entries.append({"type": "sma_crossover", "fast": 50, "slow": 200, "direction": "above"})
        exits.append({"type": "sma_crossover", "fast": 50, "slow": 200, "direction": "below"})

    return entries, exits, "all", "any"


def _ambiguities(text: str, patterns: dict[str, Any]) -> list[dict[str, str]]:
    amb: list[dict[str, str]] = []
    low = text.lower()

    sent = re.split(r"(?<=[.!?])\s+", text.strip(), maxsplit=1)[0]
    ref_quote = sent[:200] if sent else text[: min(80, len(text))]
    if not ref_quote or ref_quote not in text:
        ref_quote = text[: min(80, len(text))]

    def add(id_: str, issue: str, assumption: str, quote: str | None = None) -> None:
        q = quote if (quote is not None and quote in text) else ref_quote
        amb.append({"id": id_, "quote": q, "issue": issue, "assumption": assumption})

    if not re.search(r"size|allocate|risk\s+\d|% of (?:capital|portfolio|account)", low):
        add("position_sizing", "Position sizing is not specified.",
            "Assume fixed_fraction=1.0 of available capital per entry.")
    if not re.search(r"commission|slippage|fee|cost", low):
        add("transaction_costs", "No commission or slippage mentioned.",
            "Assume 1 bp commission and 2 bps slippage per side.")
    if not re.search(r"\b(19|20)\d{2}\b", text):
        add("date_range", "No backtest date range provided.",
            "Assume 2015-01-01 to 2024-12-31.")
    if not re.search(r"\b(short|long only|go long)\b", low):
        add("direction", "Trade direction (long vs short) not specified.", "Assume long-only.")
    if "rsi" in patterns and patterns["rsi"]["above"] == 70 and not re.search(
        r"\b(70|sell when|exit when)\b", low
    ):
        add("rsi_exit_level", "RSI overbought exit threshold not explicitly stated.",
            "Assume exit when RSI > 70.")
    add("execution_timing", "Execution timing (same close vs next open) is unspecified.",
        "Assume signals at bar t execute at bar t+1 open.")
    return amb


def heuristic_formalise(text: str) -> dict[str, Any]:
    """Return {'spec': StrategySpec, 'ambiguities': {...}} with schema_version."""
    patterns = _detect_patterns(text)
    entries, exits, entry_logic, exit_logic = _build_entry_exit(patterns)

    ticker = _find_ticker(text) or "SPY"
    name_base = text.strip().splitlines()[0][:60] if text.strip() else "strategy"
    name = re.sub(r"[^A-Za-z0-9 _-]+", "", name_base).strip() or "strategy"

    spec: dict[str, Any] = {
        "schema_version": "1.0.0",
        "name": name,
        "description": text.strip(),
        "universe": [ticker],
        "timeframe": "1d",
        "start_date": "2015-01-01",
        "end_date": "2024-12-31",
        "entry_rules": entries,
        "exit_rules": exits,
        "entry_logic": entry_logic,
        "exit_logic": exit_logic,
        "position_sizing": {"type": "fixed_fraction", "value": 1.0},
        "costs": {"commission_bps": 1.0, "slippage_bps": 2.0},
        "initial_capital": 100000.0,
        "benchmark": "SPY",
        "direction": "long",
    }
    amb = _ambiguities(text, patterns)
    source_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return {
        "spec": spec,
        "ambiguities": {
            "schema_version": "1.0.0",
            "source_text_sha256": source_hash,
            "ambiguities": amb,
        },
    }


# ---------------------------------------------------------------------------
#  critique
# ---------------------------------------------------------------------------

def _finite(x: Any) -> bool:
    try:
        xf = float(x)
    except Exception:
        return False
    return math.isfinite(xf)


def heuristic_critique(spec: dict[str, Any], metrics: dict[str, Any]) -> dict[str, Any]:
    findings: list[dict[str, str]] = []

    sharpe = metrics.get("sharpe_ratio")
    max_dd = metrics.get("max_drawdown")
    n_trades = metrics.get("n_trades", 0)
    exposure = metrics.get("exposure")
    profit_factor = metrics.get("profit_factor")
    win_rate = metrics.get("win_rate")

    if _finite(n_trades) and n_trades < 30:
        findings.append({
            "severity": "high", "category": "statistical_significance",
            "finding": f"Only {n_trades} trades executed.",
            "implication": "Sample size is too small to draw conclusions about edge.",
            "suggested_action": "Extend backtest window or test across multiple assets.",
        })

    if _finite(sharpe):
        if sharpe < 0:
            findings.append({
                "severity": "high", "category": "risk_adjusted_return",
                "finding": f"Sharpe ratio is negative ({sharpe}).",
                "implication": "Strategy underperforms cash on a risk-adjusted basis.",
                "suggested_action": "Abandon or substantially rework before deploying capital.",
            })
        elif sharpe < 0.5:
            findings.append({
                "severity": "medium", "category": "risk_adjusted_return",
                "finding": f"Sharpe ratio is low ({sharpe}).",
                "implication": "Edge is weak; likely indistinguishable from noise after costs.",
                "suggested_action": "Validate on out-of-sample period; test parameter stability.",
            })

    if _finite(max_dd) and max_dd < -0.30:
        findings.append({
            "severity": "high", "category": "drawdown",
            "finding": f"Max drawdown is {max_dd:.2%}.",
            "implication": "Path unlikely tolerable psychologically or institutionally.",
            "suggested_action": "Add sizing or stop-loss to bound drawdown.",
        })

    if _finite(exposure) and exposure > 0.95:
        findings.append({
            "severity": "low", "category": "exposure",
            "finding": f"Exposure is {exposure:.2%}.",
            "implication": "Results dominated by buy-and-hold beta rather than timing edge.",
            "suggested_action": "Compare against buy-and-hold benchmark.",
        })

    n_params = 0
    for r in spec.get("entry_rules", []) + spec.get("exit_rules", []):
        for k in r:
            if k in ("fast", "slow", "period", "threshold", "lookback", "pct", "bars"):
                n_params += 1
    if n_params >= 4:
        findings.append({
            "severity": "medium", "category": "overfitting_risk",
            "finding": f"Strategy has {n_params} tunable parameters.",
            "implication": "Multiple free parameters increase overfitting risk.",
            "suggested_action": "Run a parameter sensitivity sweep and walk-forward validation.",
        })

    c = spec.get("costs", {})
    if float(c.get("commission_bps", 0)) + float(c.get("slippage_bps", 0)) <= 1.0:
        findings.append({
            "severity": "medium", "category": "transaction_costs",
            "finding": "Combined commission+slippage is <=1 bp per side.",
            "implication": "Realised retail costs are typically higher; profitability may vanish.",
            "suggested_action": "Stress-test with 5-10 bps/side to check robustness.",
        })

    findings.append({
        "severity": "low", "category": "execution_assumption",
        "finding": "Signals evaluated at close_t, executed at open_{t+1}.",
        "implication": "Assumes no intraday price spikes against the execution price.",
        "suggested_action": "Verify live slippage statistics match backtest assumption.",
    })

    if _finite(profit_factor) and _finite(win_rate) and profit_factor < 1.0:
        findings.append({
            "severity": "high", "category": "expectancy",
            "finding": f"Profit factor < 1 ({profit_factor}).",
            "implication": "Losses exceed profits gross of costs; negative expectancy.",
            "suggested_action": "Redesign exits; current rules do not preserve winners.",
        })

    recommendations = [
        "Run walk-forward validation with expanding windows.",
        "Stress-test transaction costs at 2x and 5x current assumption.",
        "Evaluate parameter sensitivity: +/-25% on each tunable.",
        "Compare to a passive buy-and-hold of the same asset and benchmark.",
        "Re-run on a different but comparable asset to check generalisation.",
    ]
    sev = {"high": 0, "medium": 0, "low": 0}
    for f in findings:
        sev[f["severity"]] = sev.get(f["severity"], 0) + 1
    summary = (
        f"{sev['high']} high, {sev['medium']} medium, {sev['low']} low severity findings. "
        "Numerical values were computed deterministically upstream; this critique "
        "inspects structure and metric thresholds only."
    )
    return {
        "critique_version": "heuristic-v1",
        "summary": summary,
        "findings": findings,
        "recommendations": recommendations,
    }
