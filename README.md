# Staged AI + Deterministic Trading Strategy Evaluator

A 12-stage pipeline that turns informal retail trading descriptions into
formal JSON specs, deterministic backtests, metrics, LLM robustness
critiques, and evaluator-friendly reports — with a **hard mechanical
boundary** between LLM reasoning and numerical computation.

## How to evaluate

```powershell
pip install -r requirements.txt
copy .env.example .env       # paste GROQ_API_KEY if you want real LLM
python -m pipeline all       # runs stages 1..12
```

Then read:
- `artifacts/validation.json` — 0 failures expected.
- `artifacts/comparative_brief.md` — headline comparison across strategies.
- `artifacts/reports/<sid>.md` — per-strategy deep dive.
- `artifacts/run_manifest.json` — hash graph + provenance.

Offline, deterministic run (no network, no API key):

```powershell
python -m pipeline --provider heuristic all
```

## Architecture (12 stages)

| # | Stage | Module | Kind |
|---|---|---|---|
| 1 | STRATEGIES_LOADED             | `pipeline/stages/s01_load_strategies.py` | det |
| 2 | DATA_FETCHED_OR_SIMULATED     | `pipeline/stages/s02_fetch_data.py`      | det |
| 3 | STRATEGIES_FORMALISED         | `pipeline/stages/s03_formalise.py`       | **LLM** |
| 4 | SPECS_VALIDATED               | `pipeline/stages/s04_validate_specs.py`  | det |
| 5 | BACKTESTS_EXECUTED            | `pipeline/stages/s05_backtest.py`        | det |
| 6 | LEDGERS_WRITTEN               | `pipeline/stages/s06_write_ledgers.py`   | det |
| 7 | METRICS_COMPUTED              | `pipeline/stages/s07_metrics.py`         | det |
| 8 | STRATEGIES_CRITIQUED          | `pipeline/stages/s08_critique.py`        | **LLM** |
| 9 | OPTIONAL_ROBUSTNESS_TESTS_COMPLETE | `pipeline/stages/s09_robustness.py` | det |
| 10 | REPORT_GENERATED             | `pipeline/stages/s10_report.py`          | det |
| 11 | VALIDATION_COMPLETE          | `pipeline/stages/s11_validate.py`        | det |
| 12 | RESULTS_FINALISED            | `pipeline/stages/s12_finalise.py`        | det |

```
strategies/*.txt
      │
      ▼  [01]        -> artifacts/strategies.json
      ▼  [02]        -> artifacts/data_manifest.json + ledgers/<sid>/prices.csv
      ▼  [03 LLM]    -> artifacts/specs/<sid>.json + specs/<sid>.ambiguities.json
      ▼  [04]
      ▼  [05]
      ▼  [06]        -> artifacts/ledgers/<sid>/{signals,positions,equity,trades}.csv
      ▼  [07]        -> artifacts/metrics.json
      ▼  [08 LLM]    -> artifacts/critiques.json
      ▼  [09]        -> artifacts/walk_forward.json,
                           parameter_sensitivity.json,
                           adversarial_scenarios.json
      ▼  [10]        -> artifacts/comparative_brief.md + reports/<sid>.md
      ▼  [11]        -> artifacts/validation.json
      ▼  [12]        -> artifacts/run_manifest.json

 ambient:            artifacts/llm_calls.json (append-only audit)
                     artifacts/state/<sid>.json (FSM)
```

## Hard rules (enforced in tests/static)

- `engine/*` **may not** import from `llm.*`, `pipeline.*`, or `reporting.*`.
- `llm/*` **may not** import from `engine.backtest`, `engine.metrics`,
  `engine.robustness`, `engine.data`.
- `reporting/*` **may not** import from `llm.*`.
- Every LLM call is logged to `artifacts/llm_calls.json`. Only stages
  `s03_formalise` and `s08_critique` may appear there. This is asserted in
  `tests/integration/test_pipeline_offline.py`.
- Schema gates at both stage-write time and again in Stage 11 (cross-stage).
- Metrics are **recomputed** from `equity.csv` in Stage 11 and compared to
  `metrics.json` with `atol=1e-8` — any mismatch is a hard failure.

## Repository tree

```
engine/            # deterministic math (io, indicators, backtest, metrics, robustness, validation)
llm/               # LLM reasoning + call_log + prompts (no math)
pipeline/          # 12 stages + state FSM + CLI + runner
reporting/         # markdown generators (read-only over artifacts/)
schemas/           # JSON schemas (single source of truth)
configs/           # committed defaults
strategies/        # input .txt files (immutable)
artifacts/         # generated outputs (gitignored)
data_cache/        # price cache (gitignored)
tests/             # unit / integration / static
scripts/           # evaluator-facing helpers
```

## LLM providers

- `auto` (default): Groq if `GROQ_API_KEY` is set, else heuristic.
- `groq`: real LLM via Groq's OpenAI-compatible API
  (model: `llama-3.3-70b-versatile`, override via `GROQ_MODEL`).
- `heuristic`: deterministic rule-based stand-in (`heuristic-v1`).

Env vars (in `.env` or shell):

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY`     | —  | Required for Groq. |
| `GROQ_MODEL`       | `llama-3.3-70b-versatile` | Override model. |
| `GROQ_BASE_URL`    | `https://api.groq.com/openai/v1` | Endpoint. |
| `PIPELINE_PROVIDER`| —  | Overrides `configs/pipeline.json`. |
| `PIPELINE_RISK_FREE` | `0.0` | Annual risk-free for Sharpe/Sortino. |

## CLI

```powershell
python -m pipeline all                 # stages 1..12
python -m pipeline stage 7             # stages 1..7
python -m pipeline check               # stage 11 only
python -m pipeline show-graph          # stage -> artifact DAG
python -m pipeline clean               # remove artifacts/ and data_cache/
```

## Tests

```powershell
pytest -q
```

Covers:

- **static**: layer boundary AST scan (`engine/` cannot import `llm/`).
- **unit**: metrics correctness + determinism, backtest lookahead + stop-loss,
  indicators, schema validation, heuristic, robustness, state machine.
- **integration**: full 12-stage pipeline on synthetic data with heuristic
  LLM; asserts every required artifact exists, `validation.json.passed`,
  byte-identical artifacts across two runs, and that only `s03_formalise`
  and `s08_critique` appear in `llm_calls.json`.

## Determinism

```powershell
python scripts/check_determinism.py --provider heuristic
```

Runs the pipeline twice, hashes every artifact, and fails if any non-timestamp
artifact differs.
