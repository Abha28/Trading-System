"""Run the pipeline twice and compare every artifact hash.

Usage: python scripts/check_determinism.py [--provider heuristic|groq|auto]

Fails with non-zero exit code if any non-timestamp artifact differs.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline.config import load_config                       # noqa: E402
from pipeline.runner import run_pipeline                      # noqa: E402


TRACKED_TOP = [
    "strategies.json", "data_manifest.json", "metrics.json", "critiques.json",
    "walk_forward.json", "parameter_sensitivity.json",
    "adversarial_scenarios.json", "comparative_brief.md",
    "validation.json",
    # Excluded (carry intentional timestamps):
    #   run_manifest.json, llm_calls.json
]


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _collect(artifacts: Path, sids: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for name in TRACKED_TOP:
        p = artifacts / name
        if p.exists():
            out[name] = _sha256(p)
    for sid in sids:
        for rel in [
            f"specs/{sid}.json", f"specs/{sid}.ambiguities.json",
            f"ledgers/{sid}/prices.csv", f"ledgers/{sid}/signals.csv",
            f"ledgers/{sid}/positions.csv", f"ledgers/{sid}/equity.csv",
            f"ledgers/{sid}/trades.csv", f"ledgers/{sid}/ledger_manifest.json",
            f"reports/{sid}.md",
        ]:
            p = artifacts / rel
            if p.exists():
                out[rel] = _sha256(p)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="heuristic",
                    choices=["auto", "groq", "heuristic"])
    args = ap.parse_args()

    a_root = ROOT / "artifacts_det_a"
    b_root = ROOT / "artifacts_det_b"
    for p in (a_root, b_root):
        if p.exists():
            shutil.rmtree(p)

    # Use separate artifacts dirs but share strategies/ and configs/.
    # Run pipeline twice under different artifacts subdirs.
    cfg = load_config(ROOT / "configs" / "pipeline.json")

    from dataclasses import replace
    run_pipeline(root=ROOT, config=replace(cfg, artifacts_subdir="artifacts_det_a"),
                 provider=args.provider)
    run_pipeline(root=ROOT, config=replace(cfg, artifacts_subdir="artifacts_det_b"),
                 provider=args.provider)

    from engine.io import read_json
    sids = [s["id"] for s in read_json(a_root / "strategies.json")["strategies"]]

    ha = _collect(a_root, sids)
    hb = _collect(b_root, sids)
    diffs = {k: (ha.get(k), hb.get(k)) for k in set(ha) | set(hb) if ha.get(k) != hb.get(k)}

    if diffs:
        print("[FAIL] non-deterministic artifacts:")
        for k, (a, b) in diffs.items():
            print(f"    {k}:  A={a[:12] if a else None}  B={b[:12] if b else None}")
        rc = 1
    else:
        print(f"[ OK ] {len(ha)} artifacts byte-identical across two runs.")
        rc = 0

    shutil.rmtree(a_root)
    shutil.rmtree(b_root)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
