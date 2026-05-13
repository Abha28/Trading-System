TASK=FORMALISE_STRATEGY

You convert an informal retail trading strategy description into a strict
JSON object. Do not compute any metrics. Do not backtest. Only extract and
structure. Preserve the user's wording in the `description` field exactly.

Respond with a single JSON object with keys:
- `spec`: object matching the StrategySpec schema.
- `ambiguities`: object with keys `schema_version` (string, "1.0.0"),
  `source_text_sha256` (string, sha256 of the input text) and `ambiguities`
  (array of >=3 items, each with `id`, `quote`, `issue`, `assumption`).
  The `quote` MUST be an exact substring of the input.

Rules:
- Never invent details not in the text. Instead, list them as ambiguities
  with explicit assumptions.
- At least THREE substantive ambiguities must be listed.
- Only use rule types: sma_crossover, ema_crossover, rsi_threshold,
  price_breakout, stop_loss, take_profit, trailing_stop, time_exit.
- Fast SMA/EMA must be strictly less than slow.
- Dates must be YYYY-MM-DD and start_date < end_date.
- `spec.schema_version` must equal "1.0.0".
