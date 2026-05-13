"""End-to-end offline pipeline smoke test.

Uses synthetic price data injected into data_cache/ so we don't hit the network.
Verifies the full pipeline runs and validation passes, twice, with identical
artifact hashes (determinism).
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.io_utils import read_json, sha256_file
from src.llm import HeuristicClient
from src.pipeline import run_pipeline


def _synth_prices(start: str, end: str, seed: int = 7) -> pd.DataFrame:
    idx = pd.bdate_range(start=start, end=end)
    rng = np.random.default_rng(seed)
    ret = rng.normal(0.0005, 0.01, size=len(idx))
    close = 100.0 * np.exp(np.cumsum(ret))
    open_ = np.concatenate([[close[0]], close[:-1]])
    high = np.maximum(open_, close) * 1.002
    low = np.minimum(open_, close) * 0.998
    return pd.DataFrame({
        "Open": open_, "High": high, "Low": low, "Close": close,
        "Adj Close": close, "Volume": 1e6 * np.ones(len(idx)),
    }, index=idx)


def _seed_cache(ticker: str, start: str, end: str):
    from src.data import _cache_path, CACHE_DIR
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    p = _cache_path(ticker, start, end)
    df = _synth_prices(start, end, seed=abs(hash(ticker)) % (2**31))
    df.index.name = "Date"
    df.to_csv(p, float_format="%.6f")


def _nuke_cache_for(ticker: str, start: str, end: str):
    from src.data import _cache_path
    p = _cache_path(ticker, start, end)
    if p.exists():
        p.unlink()


@pytest.fixture()
def prepared_cache():
    tickers = [("SPY", "2015-01-01", "2024-12-31")]
    for t, s, e in tickers:
        _seed_cache(t, s, e)
    yield
    # keep cache; other tests may reuse


def _all_artifact_hashes(out_dir: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for name in sorted([
        "spec.json", "ambiguities.json", "prices.csv",
        "signals.csv", "positions.csv", "equity.csv", "trades.csv",
        "metrics.json", "critique.json", "validation.json",
    ]):
        p = out_dir / name
        if p.exists():
            hashes[name] = sha256_file(p)
    return hashes


def test_pipeline_end_to_end(tmp_path: Path, prepared_cache):
    text = (
        "Buy SPY when the 50-day SMA crosses above the 200-day SMA. "
        "Sell on the death cross."
    )
    out = tmp_path / "artifacts"
    m1 = run_pipeline(text, out, strategy_id="e2e", client=HeuristicClient())
    assert m1["stages"]["stage6_validate"]["passed"] is True

    h1 = _all_artifact_hashes(out / "e2e")

    # Run again in a separate dir; hashes should match (deterministic).
    out2 = tmp_path / "artifacts2"
    run_pipeline(text, out2, strategy_id="e2e", client=HeuristicClient())
    h2 = _all_artifact_hashes(out2 / "e2e")

    # Everything except validation.json contains determinism-bearing data.
    # validation.json is also deterministic because it only depends on those inputs.
    mismatches = {k: (h1[k], h2[k]) for k in h1 if h2.get(k) != h1.get(k)}
    assert not mismatches, f"Non-deterministic artifacts: {mismatches}"


def test_pipeline_fails_loudly_on_bad_spec(tmp_path: Path, prepared_cache):
    """If ambiguities < 3, Stage 1 must raise."""
    from src.formalize import formalize

    class BadClient:
        provider = "bad"
        model = "bad"
        def complete_json(self, system: str, user: str) -> str:
            # Only one ambiguity - violates minItems
            import json
            return json.dumps({
                "spec": {
                    "name": "bad", "description": "x", "universe": ["SPY"],
                    "timeframe": "1d", "start_date": "2020-01-01", "end_date": "2021-01-01",
                    "entry_rules": [{"type": "sma_crossover", "fast": 5, "slow": 10, "direction": "above"}],
                    "exit_rules":  [{"type": "sma_crossover", "fast": 5, "slow": 10, "direction": "below"}],
                    "entry_logic": "all", "exit_logic": "any",
                    "position_sizing": {"type": "fixed_fraction", "value": 1.0},
                    "costs": {"commission_bps": 1.0, "slippage_bps": 2.0},
                    "initial_capital": 100000.0,
                },
                "ambiguities": {
                    "source_text_sha256": "0" * 64,
                    "ambiguities": [{"id": "x", "quote": "x", "issue": "x", "assumption": "x"}],
                },
            })

    with pytest.raises(Exception):
        formalize("hello world", BadClient(), tmp_path)
