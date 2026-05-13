"""Execution model (documented, canonical reference).

Assumptions enforced by `engine/backtest/engine.py`:

  - Signals are evaluated on the CLOSE of bar t.
  - New entries fill at the OPEN of bar t+1.
  - Exits (indicator- or path-based) fill at the OPEN of bar t+1.
  - Path-dependent exits (stop_loss, take_profit, trailing_stop, time_exit)
    are checked against the CLOSE of bar t (conservative, no intrabar assumption).
  - Costs: commission_bps + slippage_bps applied on each fill's notional.
    Round-trip cost on a flat trade is 2 * (commission + slippage) bps.
  - Position sizing: fixed_fraction of CURRENT equity allocated at entry;
    number of shares remains fixed until exit.
  - No look-ahead: signal_i uses only prices[0..i].
  - No RNG anywhere.
"""
from __future__ import annotations

# Intentionally left without code; this file exists as the canonical
# documentation anchor. Runtime logic lives in engine.backtest.engine.
