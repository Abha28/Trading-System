"""Deterministic rule-based critique.

Generates robustness findings from structured metric thresholds + spec
inspection. Clearly labelled as heuristic-v1 in artifacts.
"""
from __future__ import annotations

import math
from typing import Any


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
    cagr = metrics.get("cagr")
    profit_factor = metrics.get("profit_factor")
    win_rate = metrics.get("win_rate")

    if _finite(n_trades) and n_trades < 30:
        findings.append({
            "severity": "high",
            "category": "statistical_significance",
            "finding": f"Only {n_trades} trades executed.",
            "implication": "Sample size is too small to draw conclusions about edge. "
                           "Confidence intervals on Sharpe and win rate are very wide.",
            "suggested_action": "Extend backtest window, test across multiple assets, "
                                "or lower the trigger bar so more trades occur.",
        })

    if _finite(sharpe):
        if sharpe < 0:
            findings.append({
                "severity": "high",
                "category": "risk_adjusted_return",
                "finding": f"Sharpe ratio is negative ({sharpe}).",
                "implication": "Strategy underperforms cash on a risk-adjusted basis.",
                "suggested_action": "Abandon or substantially rework before deploying capital.",
            })
        elif sharpe < 0.5:
            findings.append({
                "severity": "medium",
                "category": "risk_adjusted_return",
                "finding": f"Sharpe ratio is low ({sharpe}).",
                "implication": "Edge is weak; likely indistinguishable from noise after costs.",
                "suggested_action": "Validate on out-of-sample period; test parameter stability.",
            })

    if _finite(max_dd) and max_dd < -0.30:
        findings.append({
            "severity": "high",
            "category": "drawdown",
            "finding": f"Max drawdown is {max_dd:.2%}.",
            "implication": "Path is unlikely to be psychologically or institutionally tolerable.",
            "suggested_action": "Add position sizing or stop-loss to bound drawdown, "
                                "or reduce gross exposure.",
        })

    if _finite(exposure) and exposure > 0.95:
        findings.append({
            "severity": "low",
            "category": "exposure",
            "finding": f"Exposure is {exposure:.2%} (nearly always in the market).",
            "implication": "Results are dominated by buy-and-hold beta rather than timing edge.",
            "suggested_action": "Compare against buy-and-hold benchmark; isolate timing alpha.",
        })

    # Parameter-fitting / data-mining risk based on spec
    entries = spec.get("entry_rules", [])
    exits = spec.get("exit_rules", [])
    n_params = 0
    for r in entries + exits:
        for k, v in r.items():
            if k in ("fast", "slow", "period", "threshold", "lookback", "pct", "bars"):
                n_params += 1
    if n_params >= 4:
        findings.append({
            "severity": "medium",
            "category": "overfitting_risk",
            "finding": f"Strategy has {n_params} tunable parameters across entry/exit rules.",
            "implication": "Multiple free parameters increase overfitting risk, especially "
                           "if they were chosen with knowledge of the backtest window.",
            "suggested_action": "Run a parameter sensitivity sweep and walk-forward validation.",
        })

    # Transaction costs realism
    c = spec.get("costs", {})
    if float(c.get("commission_bps", 0)) + float(c.get("slippage_bps", 0)) <= 1.0:
        findings.append({
            "severity": "medium",
            "category": "transaction_costs",
            "finding": "Combined commission+slippage is <=1 bp per side.",
            "implication": "Realised retail costs are typically higher; profitability may vanish.",
            "suggested_action": "Stress-test with 5-10 bps/side to check robustness.",
        })

    # Position sizing
    ps = spec.get("position_sizing", {})
    if ps.get("type") == "fixed_fraction" and float(ps.get("value", 0)) >= 0.99:
        findings.append({
            "severity": "low",
            "category": "position_sizing",
            "finding": "Position sizing is 100% of equity per entry.",
            "implication": "No risk budgeting; all-in sizing amplifies drawdowns.",
            "suggested_action": "Consider volatility-targeted or fixed-risk sizing.",
        })

    # Lookahead/execution timing - always worth flagging
    findings.append({
        "severity": "low",
        "category": "execution_assumption",
        "finding": "Signals evaluated at close_t, executed at open_{t+1}.",
        "implication": "Assumes no intraday price spikes against the execution price; "
                       "actual slippage may differ, especially around news events.",
        "suggested_action": "Verify live slippage statistics match backtest assumption.",
    })

    if _finite(profit_factor) and _finite(win_rate):
        if profit_factor < 1.0:
            findings.append({
                "severity": "high",
                "category": "expectancy",
                "finding": f"Profit factor < 1 ({profit_factor}).",
                "implication": "Losses exceed profits gross of costs; negative expectancy.",
                "suggested_action": "Redesign exits; current rules do not preserve winners.",
            })

    # Always include at least one robustness recommendation
    recommendations = [
        "Run walk-forward validation with expanding windows.",
        "Stress-test transaction costs at 2x and 5x current assumption.",
        "Evaluate parameter sensitivity: +/-25% on each tunable.",
        "Compare to a passive buy-and-hold of the same asset and benchmark.",
        "Re-run on a different but comparable asset to check generalisation.",
    ]

    return {
        "critique_version": "heuristic-v1",
        "summary": _summarise(findings),
        "findings": findings,
        "recommendations": recommendations,
    }


def _summarise(findings: list[dict[str, str]]) -> str:
    sev = {"high": 0, "medium": 0, "low": 0}
    for f in findings:
        sev[f["severity"]] = sev.get(f["severity"], 0) + 1
    return (
        f"{sev['high']} high, {sev['medium']} medium, {sev['low']} low severity findings. "
        "Numerical values were computed deterministically upstream; this critique inspects "
        "structure and metric thresholds only."
    )
