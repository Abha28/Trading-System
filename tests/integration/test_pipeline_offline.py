"""End-to-end offline test: all 12 stages with synthetic data + heuristic LLM.

Seeds the `data_cache/` with synthetic CSVs so no network is hit, runs the
full pipeline into a throwaway root, and asserts:
  - every required artifact is produced,
  - validation.json reports passed=true,
  - two back-to-back runs produce identical artifact hashes (determinism).
"""
from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from engine.data.cache import CACHE_DIR, cache_path
from pipeline.config import load_config
from pipeline.runner import run_pipeline

REPO_ROOT = Path(__file__).resolve().parents[2]


REQUIRED_ARTIFACTS = [
    "strategies.json",
    "data_manifest.json",
    "metrics.json",
    "critiques.json",
    "walk_forward.json",
    "parameter_sensitivity.json",
    "adversarial_scenarios.json",
    "comparative_brief.md",
    "llm_calls.json",
    "validation.json",
    "run_manifest.json",
]


def _synth(start: str, end: str, seed: int) -> pd.DataFrame:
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


@pytest.fixture(scope="module")
def seeded_cache():
    """Ensure SPY/AAPL/QQQ synthetic CSVs exist so Stage 2 is offline."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for ticker in ("SPY", "AAPL", "QQQ"):
        p = cache_path(ticker, "2015-01-01", "2024-12-31")
        seed = abs(hash(ticker)) % (2**31)
        if not p.exists():
            df = _synth("2015-01-01", "2024-12-31", seed)
            df.index.name = "Date"
            df.to_csv(p, float_format="%.6f")
    yield


def _file_hash(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


# Artifacts that intentionally embed timestamps; excluded from byte-identity
# check but still asserted to exist. Their structural content is validated via
# schema and via the dedicated llm_calls assertions below.
_TIMESTAMPED = {"llm_calls.json", "run_manifest.json"}


def _collect_hashes(artifacts: Path, strategy_ids: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for name in REQUIRED_ARTIFACTS:
        if name in _TIMESTAMPED:
            continue
        p = artifacts / name
        if p.exists():
            out[name] = _file_hash(p)
    for sid in strategy_ids:
        for rel in [
            f"specs/{sid}.json", f"specs/{sid}.ambiguities.json",
            f"ledgers/{sid}/prices.csv", f"ledgers/{sid}/signals.csv",
            f"ledgers/{sid}/positions.csv", f"ledgers/{sid}/equity.csv",
            f"ledgers/{sid}/trades.csv", f"ledgers/{sid}/ledger_manifest.json",
            f"reports/{sid}.md",
        ]:
            p = artifacts / rel
            if p.exists():
                out[rel] = _file_hash(p)
    return out


def _run(tmp_root: Path) -> tuple[Path, list[str]]:
    # Copy strategies/ and configs/ into the tmp root so `python -m pipeline`
    # semantics work (runner reads strategies/ from root).
    shutil.copytree(REPO_ROOT / "strategies", tmp_root / "strategies")
    (tmp_root / "configs").mkdir()
    shutil.copyfile(REPO_ROOT / "configs" / "pipeline.json",
                    tmp_root / "configs" / "pipeline.json")
    cfg = load_config(tmp_root / "configs" / "pipeline.json")
    out = run_pipeline(root=tmp_root, config=cfg, provider="heuristic")
    sids = [s["id"] for s in out["stages"]["s01"]["strategies"]]
    return tmp_root / "artifacts", sids


def test_end_to_end_and_determinism(tmp_path: Path, seeded_cache):
    a_root = tmp_path / "A"
    b_root = tmp_path / "B"

    artifacts_a, sids_a = _run(a_root)
    artifacts_b, sids_b = _run(b_root)

    assert sids_a == sids_b and len(sids_a) >= 1

    # All mandatory artifacts exist.
    for name in REQUIRED_ARTIFACTS:
        assert (artifacts_a / name).exists(), f"missing artifact: {name}"

    # Validation passed.
    from engine.io import read_json
    v = read_json(artifacts_a / "validation.json")
    assert v["passed"] is True, v

    # Byte-identical across runs.
    hashes_a = _collect_hashes(artifacts_a, sids_a)
    hashes_b = _collect_hashes(artifacts_b, sids_b)
    mismatches = {k: (hashes_a.get(k), hashes_b.get(k))
                  for k in set(hashes_a) | set(hashes_b)
                  if hashes_a.get(k) != hashes_b.get(k)}
    assert not mismatches, f"non-deterministic artifacts: {mismatches}"


def test_only_formalise_and_critique_call_llm(tmp_path: Path, seeded_cache):
    artifacts, _ = _run(tmp_path / "L")
    from engine.io import read_json
    log = read_json(artifacts / "llm_calls.json")
    stages_hit = {c["stage"] for c in log["calls"]}
    # llm_calls.json is the audit trail; only these two stages are allowed.
    assert stages_hit.issubset({"s03_formalise", "s08_critique"})
    # And both were actually used.
    assert "s03_formalise" in stages_hit
    assert "s08_critique" in stages_hit
