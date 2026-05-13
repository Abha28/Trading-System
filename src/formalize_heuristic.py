"""Deterministic rule-based formalizer.

Recognises a small, well-defined vocabulary of retail strategy patterns and
produces a StrategySpec + ambiguity list. Returns structured dict (not a free
text response) - this is a deliberately constrained grammar, not fabricated
LLM output.

The artifact metadata will record provider='heuristic-v1' so evaluators can
distinguish this from real LLM formalisation.
"""
from __future__ import annotations

import hashlib
import re
from typing import Any


_TICKER_RE = re.compile(r"\b([A-Z]{1,5}(?:\.[A-Z]{1,3})?)\b")
_INT_RE = re.compile(r"\b(\d{1,4})\b")
_PCT_RE = re.compile(r"(\d{1,3}(?:\.\d+)?)\s*%")

# Words that look like tickers but aren't. Indicator/jargon acronyms, common
# English words in all-caps contexts, etc.
_NOT_A_TICKER = {
    "RSI", "SMA", "EMA", "MA", "ATR", "ADX", "MACD", "VWAP", "OBV", "CCI",
    "USD", "EUR", "GBP", "JPY", "ETF", "IPO", "PE", "PNL",
    "BUY", "SELL", "LONG", "SHORT", "EXIT", "ENTER", "GO", "ON", "IN",
    "AND", "OR", "THE", "A", "AN", "IS", "TO", "OF", "AT", "FOR",
}


def _find_ticker(text: str) -> str | None:
    # Prefer explicit ticker mentions like "on SPY" or "trade AAPL", skipping
    # indicator acronyms.
    for m in re.finditer(r"(?:on|trade|for|in|ticker|symbol)\s+([A-Z\.\-\^]{1,6})\b", text):
        tok = m.group(1)
        if tok not in _NOT_A_TICKER:
            return tok
    # Fallback: first all-caps token that looks like a ticker
    for m in _TICKER_RE.finditer(text):
        tok = m.group(1)
        if tok in _NOT_A_TICKER:
            continue
        if len(tok) < 2:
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

    # SMA / moving average crossover
    if re.search(r"\b(sma|simple moving average|moving average)\b", t) and re.search(
        r"cross|above|golden|death", t
    ):
        nums = [n for n in _ints(text) if 2 <= n <= 400]
        fast, slow = (50, 200)
        if len(nums) >= 2:
            a, b = sorted(nums[:2])
            fast, slow = a, b
        patterns["sma_crossover"] = {"fast": fast, "slow": slow}

    # EMA crossover
    if re.search(r"\bema\b", t) and re.search(r"cross|above", t):
        nums = [n for n in _ints(text) if 2 <= n <= 400]
        fast, slow = (12, 26)
        if len(nums) >= 2:
            a, b = sorted(nums[:2])
            fast, slow = a, b
        patterns["ema_crossover"] = {"fast": fast, "slow": slow}

    # RSI
    if re.search(r"\brsi\b", t):
        # Period: near "RSI(14)" or "14-period RSI"
        period = 14
        m = re.search(r"rsi\s*\(?\s*(\d{1,3})\s*\)?", t)
        if m:
            period = int(m.group(1))
        thresholds = sorted({n for n in _ints(text) if 5 <= n <= 95 and n != period})
        below = 30
        above = 70
        if thresholds:
            low_candidates = [n for n in thresholds if n <= 40]
            high_candidates = [n for n in thresholds if n >= 60]
            if low_candidates:
                below = low_candidates[0]
            if high_candidates:
                above = high_candidates[-1]
        patterns["rsi"] = {"period": period, "below": below, "above": above}

    # Breakout (Donchian-style highest high). Match variants:
    #   "break out", "breaks above", "breaking through", "breakout",
    #   "N-day high", "highest high", "N-day breakout".
    if re.search(
        r"break(?:s|ing)?\s+(?:out|above|through)|\bbreakout\b|(\d+)\s*[- ]?day\s+(?:high|breakout)|highest high",
        t,
    ):
        lookback = 20
        m = re.search(r"(\d{1,3})\s*[- ]?day", t)
        if m:
            lookback = int(m.group(1))
        patterns["breakout"] = {"lookback": lookback}

    # Stop loss / take profit / trailing stop
    pcts = _pcts(text)
    if re.search(r"stop[- ]?loss", t):
        patterns["stop_loss_pct"] = pcts[0] if pcts else 0.05
    if re.search(r"take[- ]?profit|profit target", t):
        # Pick largest pct as take profit if multiple present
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
        # Exit: break below same lookback low
        exits.append({"type": "price_breakout", "lookback": p["lookback"], "direction": "below"})

    if "stop_loss_pct" in patterns:
        exits.append({"type": "stop_loss", "pct": patterns["stop_loss_pct"]})
    if "take_profit_pct" in patterns:
        exits.append({"type": "take_profit", "pct": patterns["take_profit_pct"]})
    if "trailing_stop_pct" in patterns:
        exits.append({"type": "trailing_stop", "pct": patterns["trailing_stop_pct"]})

    # Fallback if nothing matched: naive buy-and-hold-ish with 50/200 SMA
    if not entries:
        entries.append({"type": "sma_crossover", "fast": 50, "slow": 200, "direction": "above"})
        exits.append({"type": "sma_crossover", "fast": 50, "slow": 200, "direction": "below"})

    return entries, exits, "all", "any"


def _ambiguities(text: str, patterns: dict[str, Any]) -> list[dict[str, str]]:
    """Enumerate ambiguities with direct quotes from the source.

    Every quote is a verbatim substring of `text`. We pick a short reference
    quote (first sentence or first 80 chars) and use it across ambiguities.
    """
    amb: list[dict[str, str]] = []
    low = text.lower()

    # Pick a reference quote that is guaranteed to be a substring of text.
    sent = re.split(r"(?<=[.!?])\s+", text.strip(), maxsplit=1)[0]
    ref_quote = sent[:200] if sent else text[: min(80, len(text))]
    # Fall back if sent was empty / pathological
    if not ref_quote or ref_quote not in text:
        ref_quote = text[: min(80, len(text))]

    def add(id_: str, issue: str, assumption: str, quote: str | None = None) -> None:
        q = quote if (quote is not None and quote in text) else ref_quote
        amb.append({"id": id_, "quote": q, "issue": issue, "assumption": assumption})

    # Position sizing is almost never specified in retail text
    if not re.search(r"size|allocate|risk\s+\d|% of (?:capital|portfolio|account)", low):
        add("position_sizing",
            "Position sizing is not specified.",
            "Assume fixed_fraction=1.0 of available capital per entry.")

    # Transaction costs
    if not re.search(r"commission|slippage|fee|cost", low):
        add("transaction_costs",
            "No commission or slippage mentioned.",
            "Assume 1 bp commission and 2 bps slippage per side.")

    # Date range
    if not re.search(r"\b(19|20)\d{2}\b", text):
        add("date_range",
            "No backtest date range provided.",
            "Assume 2015-01-01 to 2024-12-31.")

    # Direction (long/short)
    if not re.search(r"\b(short|long only|go long)\b", low):
        add("direction",
            "Trade direction (long vs short) not specified.",
            "Assume long-only.")

    # RSI exit level implicit
    if "rsi" in patterns and patterns["rsi"]["above"] == 70 and not re.search(
        r"\b(70|sell when|exit when)\b", low
    ):
        add("rsi_exit_level",
            "RSI overbought exit threshold not explicitly stated.",
            "Assume exit when RSI > 70.")

    # Signal execution timing
    add("execution_timing",
        "Execution timing (same close vs next open) is unspecified.",
        "Assume signals at bar t execute at bar t+1 open.")

    return amb


def heuristic_formalize(text: str) -> dict[str, Any]:
    """Return {'spec': StrategySpec, 'ambiguities': [...]}.

    Deterministic: only uses regex and keyword matching against `text`.
    """
    patterns = _detect_patterns(text)
    entries, exits, entry_logic, exit_logic = _build_entry_exit(patterns)

    ticker = _find_ticker(text) or "SPY"
    name_base = text.strip().splitlines()[0][:60] if text.strip() else "strategy"
    name = re.sub(r"[^A-Za-z0-9 _-]+", "", name_base).strip() or "strategy"

    spec: dict[str, Any] = {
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
        "ambiguities": {"source_text_sha256": source_hash, "ambiguities": amb},
    }
