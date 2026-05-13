"""Stage 6: validation. Cross-stage invariants. Fails loudly on mismatch."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .io_utils import read_json, sha256_file, write_json
from .metrics import compute_metrics
from .schema import validate_ambiguities, validate_spec


class ValidationError(Exception):
    pass


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ValidationError(msg)


def validate_run(out_dir: Path, *, risk_free_annual: float = 0.0) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def check(name: str, fn) -> None:
        try:
            fn()
            checks.append({"name": name, "status": "pass"})
        except Exception as e:
            checks.append({"name": name, "status": "fail", "error": str(e)})

    # --- spec ---
    spec = read_json(out_dir / "spec.json")
    check("spec_schema", lambda: validate_spec(spec))

    # --- ambiguities ---
    amb = read_json(out_dir / "ambiguities.json")
    check("ambiguities_schema", lambda: validate_ambiguities(amb))
    check("ambiguities_min_3", lambda: _require(len(amb["ambiguities"]) >= 3,
                                                 f"only {len(amb['ambiguities'])} ambiguities"))

    # --- source text ---
    informal = (out_dir / "informal.txt").read_bytes().decode("utf-8")
    want_hash = hashlib.sha256(informal.encode("utf-8")).hexdigest()
    check("ambiguities_source_hash_matches",
          lambda: _require(amb["source_text_sha256"] == want_hash, "source hash mismatch"))
    check("description_preserves_source",
          lambda: _require(spec["description"] == informal,
                           "spec.description does not equal informal.txt verbatim"))

    # --- ambiguity quotes are substrings of source ---
    def _verify_quotes() -> None:
        missing = [a["id"] for a in amb["ambiguities"]
                   if (a["quote"].rstrip(".") not in informal and a["quote"] not in informal)]
        _require(not missing, f"quotes not in source: {missing}")
    check("ambiguity_quotes_in_source", _verify_quotes)

    # --- prices / equity alignment ---
    prices = pd.read_csv(out_dir / "prices.csv", parse_dates=["Date"], index_col="Date")
    equity = pd.read_csv(out_dir / "equity.csv", parse_dates=["Date"], index_col="Date")
    positions = pd.read_csv(out_dir / "positions.csv", parse_dates=["Date"], index_col="Date")
    check("equity_length_matches_prices",
          lambda: _require(len(equity) == len(prices),
                           f"equity={len(equity)} prices={len(prices)}"))
    check("positions_length_matches_prices",
          lambda: _require(len(positions) == len(prices),
                           f"positions={len(positions)} prices={len(prices)}"))
    check("equity_no_nans",
          lambda: _require(not equity["equity"].isna().any(), "equity has NaNs"))
    check("equity_positive",
          lambda: _require(bool((equity["equity"] > 0).all()), "equity has non-positive values"))

    # --- metrics recomputability (deterministic audit) ---
    stored = read_json(out_dir / "metrics.json")
    trades = pd.read_csv(out_dir / "trades.csv") if (out_dir / "trades.csv").exists() else pd.DataFrame()
    bm = None
    bm_path = out_dir / "benchmark.csv"
    if bm_path.exists():
        bm = pd.read_csv(bm_path, parse_dates=["Date"], index_col="Date")["Close"]
    recomputed = compute_metrics(
        equity["equity"], trades, positions["position"], benchmark_close=bm,
        risk_free_annual=risk_free_annual,
    )

    def _compare_metrics() -> None:
        mismatches = []
        for k, v in recomputed.items():
            if k == "benchmark":
                continue
            if k not in stored:
                mismatches.append(f"missing:{k}")
                continue
            a = stored[k]
            b = v
            if isinstance(b, float) and isinstance(a, float):
                if not (np.isnan(a) and np.isnan(b)) and not np.isclose(a, b, rtol=0, atol=1e-8, equal_nan=True):
                    mismatches.append(f"{k}: stored={a} recomputed={b}")
            else:
                if a != b:
                    mismatches.append(f"{k}: stored={a} recomputed={b}")
        _require(not mismatches, "metrics mismatch: " + "; ".join(mismatches))
    check("metrics_recomputable_from_artifacts", _compare_metrics)

    # --- critique schema / references ---
    critique_path = out_dir / "critique.json"
    if critique_path.exists():
        crit = read_json(critique_path)
        check("critique_has_findings",
              lambda: _require(len(crit.get("findings", [])) >= 1, "no findings"))

    # --- manifests present ---
    for stage_file in ("stage1_manifest.json", "stage2_manifest.json",
                       "stage3_manifest.json", "stage4_manifest.json"):
        check(f"manifest_exists:{stage_file}",
              lambda f=stage_file: _require((out_dir / f).exists(), f"missing {f}"))

    n_fail = sum(1 for c in checks if c["status"] != "pass")
    result = {
        "stage": "validate",
        "stage_version": 1,
        "passed": n_fail == 0,
        "n_checks": len(checks),
        "n_failures": n_fail,
        "checks": checks,
    }
    write_json(out_dir / "validation.json", result)
    if n_fail > 0:
        raise ValidationError(
            f"Validation failed ({n_fail}/{len(checks)}). See validation.json"
        )
    return result
