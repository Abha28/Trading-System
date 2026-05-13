# Deterministic Trading Strategy Research Pipeline

Convert informal retail trading descriptions into formal JSON specs,
deterministic backtests, performance metrics, and LLM robustness critiques —
with strict separation between LLM reasoning and numerical computation.

## Architecture

```
informal.txt
     │
     ▼  Stage 1  ── LLM (formalize) ─────────────────────────────
 spec.json + ambiguities.json  (≥3 ambiguities, schema-validated)
     │
     ▼  Stage 2  ── deterministic (yfinance, cached) ────────────
 prices.csv  (+ benchmark.csv)
     │
     ▼  Stage 3  ── deterministic (pure numpy/pandas) ───────────
 signals.csv, positions.csv, equity.csv, trades.csv
     │
     ▼  Stage 4  ── deterministic (no LLM) ──────────────────────
 metrics.json
     │
     ▼  Stage 5  ── LLM (critique) ──────────────────────────────
 critique.json  (schema-validated; LLM never touches numbers)
     │
     ▼  Stage 6  ── deterministic (cross-stage invariants) ──────
 validation.json + run_manifest.json
```

**Hard rules enforced in code:**
- LLM output is always JSON, schema-validated, and rejected on mismatch.
- Numerical metrics are computed only in `src/metrics.py`; critique stage
  reads them but cannot modify them.
- `spec.description` is forcibly replaced with the verbatim source text at
  the end of Stage 1 (preserves original wording regardless of LLM).
- Every ambiguity quote must be a substring of the source text; ≥ 3 required.
- Validation stage recomputes metrics from `equity.csv` and compares against
  `metrics.json` to guarantee reproducibility.

## Install

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Configure the LLM (Groq)

Copy the template and paste your Groq API key:

```powershell
copy .env.example .env
notepad .env    # set GROQ_API_KEY=...
```

`.env` is gitignored and auto-loaded by `run_pipeline.py` (no `python-dotenv`
dependency required). Existing environment variables are NOT overwritten, so
exporting `GROQ_API_KEY` in your shell also works.

Get a key at <https://console.groq.com/keys>.

## Run

```powershell
# Single strategy, auto-select LLM provider (Groq if GROQ_API_KEY is set,
# otherwise deterministic heuristic):
python run_pipeline.py --input strategies/sma_crossover.txt

# All bundled strategies:
python run_pipeline.py --input strategies --all

# Force the real LLM (fails if GROQ_API_KEY missing):
python run_pipeline.py --input strategies/sma_crossover.txt --provider groq

# Force deterministic offline mode:
python run_pipeline.py --input strategies/rsi_mean_reversion.txt --provider heuristic
```

Artifacts are written to `artifacts/<strategy_id>/`.

## LLM providers

- `--provider auto` (default): Groq if `GROQ_API_KEY` is set, else heuristic.
- `--provider groq`: requires `GROQ_API_KEY`. Uses `llama-3.3-70b-versatile`
  by default (override via `GROQ_MODEL`). Called via Groq's OpenAI-compatible
  endpoint using the `openai` SDK with `base_url=https://api.groq.com/openai/v1`.
  `temperature=0`, `seed=0` (best-effort), `response_format=json_object`.
- `--provider heuristic`: deterministic rule-based formalizer/critic. Labelled
  `heuristic-v1` in all artifacts. No network, fully reproducible.

### Environment variables

| Variable | Required | Default | Purpose |
|---|---|---|---|
| `GROQ_API_KEY`  | yes (for `groq` / `auto` with key) | — | Your Groq API key. |
| `GROQ_MODEL`    | no  | `llama-3.3-70b-versatile` | Override the Groq model. |
| `GROQ_BASE_URL` | no  | `https://api.groq.com/openai/v1` | Override endpoint. |

## Tests

```powershell
pip install pytest
pytest -q
```

Test suite includes:
- Metrics correctness + determinism.
- Backtest correctness, lookahead check, stop-loss behaviour, determinism.
- Formalize schema + ambiguity quote checks.
- End-to-end pipeline smoke test with synthetic data (no network) that
  asserts two independent runs produce byte-identical artifacts.

## Supported rule types

| type              | fields                              |
|-------------------|-------------------------------------|
| sma_crossover     | fast, slow, direction               |
| ema_crossover     | fast, slow, direction               |
| rsi_threshold     | period, threshold, direction        |
| price_breakout    | lookback, direction                 |
| stop_loss         | pct                                 |
| take_profit       | pct                                 |
| trailing_stop     | pct                                 |
| time_exit         | bars                                |

Entries combine with `entry_logic` ∈ {all, any}; exits likewise. Stop/take/trailing/time are path-dependent and evaluated inside the simulation loop.

## Execution model (explicit)

- Signals evaluated on `close` of bar `t`.
- Entries/exits execute at `open` of bar `t+1`.
- Path-dependent exits use `close_t` (conservative; no intrabar assumption).
- Costs: `commission_bps + slippage_bps` applied per fill on notional.
- Sizing: `fixed_fraction` of current equity at entry; shares fixed until exit.

## Determinism

- yfinance data cached to `data_cache/` keyed on `(ticker, start, end)` and
  re-read from disk for a canonical representation before being written to
  `artifacts/.../prices.csv`.
- All JSON written sorted, 2-space indented, with a trailing newline.
- No RNG in backtest/metrics.
- Validation stage recomputes metrics and diffs against stored JSON.
- Running the pipeline twice must produce identical file hashes (excluding
  the timestamp field inside `run_manifest.json`).

## Repository layout

```
src/
  schema.py              # JSON schema + validators (strategy, ambiguity)
  io_utils.py            # safe JSON IO, hashing
  llm.py                 # LLMClient (OpenAI + Heuristic)
  formalize.py           # Stage 1
  formalize_heuristic.py # deterministic formalizer used by HeuristicClient
  data.py                # Stage 2 (yfinance cache)
  indicators.py          # SMA, EMA, RSI(Wilder), Donchian
  backtest.py            # Stage 3 (engine)
  metrics.py             # Stage 4 (pure numpy/pandas metrics)
  critique.py            # Stage 5 (LLM critique + schema)
  critique_heuristic.py  # deterministic critic
  validate.py            # Stage 6 (cross-stage invariants)
  pipeline.py            # orchestrator
run_pipeline.py          # CLI
strategies/              # sample informal .txt strategies
tests/                   # pytest suite
artifacts/               # generated (gitignored)
data_cache/              # generated (gitignored)
```
