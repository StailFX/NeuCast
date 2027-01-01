# Forward Stream V3

V3 is an always-on, SIM-only forward path. It keeps the Rust ring buffer and
the Python model bundles warm, so a closed Spot bar can be evaluated without a
PostgreSQL history dump or a process restart. Rust consumes only public Binance
Spot and USDM WebSocket data. PostgreSQL is used once at startup with
`default_transaction_read_only=on` to seed the historical Spot window.

The service writes an isolated ledger to
`/var/lib/neucast-forward-stream/stream.sqlite3` and exports a textfile at
`/var/lib/node_exporter/textfile_collector/neucast_forward_stream.prom`.
It does not contain exchange order APIs and must remain separate from V1 and V2
paper ledgers.

## Run locally

```bash
cargo build --release --locked --manifest-path rust/stream_core/Cargo.toml
DATABASE_URL=postgresql://... python -m app.highfreq.stream.daemon \
  --binary rust/stream_core/target/release/stream-core \
  --root /tmp/neucast-forward-stream \
  --prom-out /tmp/neucast-forward-stream.prom
```

The daemon reconnects each public feed with bounded exponential backoff. A
USDM quote is accepted only after it has a valid mark and funding snapshot. The
first causal fill for a decision is therefore the next accepted one-second
quote, which is recorded in `candle_to_fill_lag_sec` and the Prometheus gauges.

Install `deploy/neucast-forward-stream.service` on the SIM host and leave the
existing `neucast-forward.timer` running until V3 has been compared with V2.

## Spot feature contract

After all three Spot rings pass the existing coverage, continuity and tail
checks, Rust enriches each 1m, 5m and 15m `bar_closed` event with
`feature_schema=1`, `feature_ns` and `features`. Each symbol has 40 floats.
The first 30 follow `HYBRID_BASE_COLUMNS`. Each other symbol contributes
five values in lexicographic symbol order (one- and three-bar returns,
relative one-bar return, depth, OFI). EMA starts at the oldest retained bar.
The event keeps `bars` for the toxicity threshold, coverage checks and 15m
perpetual basis. Model columns are matched by name before array scoring.

Rebuild the release binary and update the Python package together to use
this path. A previous binary that omits all three fields still selects
the pandas implementation. Partial fields, unknown schemas, invalid
vectors or incompatible model columns suppress the Spot batch. The 15m
and 1h perpetual models still use REST and pandas in worker threads.
Their results remain prerequisites for the corresponding slow decisions.

- `neucast_stream_feature_seconds{horizon}` times Rust vector computation
  for three symbols, excluding bar cloning, serialization and transport.
- `neucast_stream_evaluation_seconds{horizon,path}` records the latest
  successful local Spot evaluation per path (`rust_model`, `rust`, or `legacy`), including
  validation, toxicity, model lookup, inference and position targets.
  Separate series retain their last values across switches.
- Use `neucast_stream_decision_lag_seconds` to measure wall-clock delay
  since close at decision time. A simulated fill timestamp identifies the
  beginning of the one-second quote interval, which is consumed after it closes.

Run `pytest -q tests/test_stream_core_contract.py tests/test_stream_hotpath.py tests/test_stream_bundle_cache.py`
with Cargo available to check Rust feature parity, prefix invariance and
inference without pandas on the Spot vector path.

## Native public feeds and depth execution (SIM only)

The daemon defaults both flags to off in Python, while
`deploy/neucast-forward-stream.service` enables `NEUCAST_NATIVE_WS=1` and
`NEUCAST_SIM_EXECUTION=1` for the permanent SIM-only service. On an existing
host, enable them via `/etc/systemd/system/neucast-forward-stream.service.d/30-native.conf`
so pre-existing unit overrides stay intact. Build the binary and install the
matching Python package together. Linux builds require the OpenSSL headers and
`pkg-config`. Use `cargo build --release --locked` in `rust/stream_core`.

- `NEUCAST_NATIVE_WS=1` selects Rust for public Spot and USDM WebSockets.
  Two TLS readers timestamp completed frames before JSON parsing. A bounded
  channel feeds one owner of the rings and execution state. Each socket
  reconnects with backoff. The daemon keeps the public REST mark fallback.
  Native mode disables the Python feed tasks and rejects stdin market frames.
  The startup acknowledgement confirms thread launch. Check quote freshness
  and new bar decisions separately to verify actual connectivity.
- `NEUCAST_SIM_EXECUTION=1` adds an independent, initially flat depth
  simulation for accepted 1m, 5m and 15m ungated targets. The existing V3
  one-second books, gated variants, Sniper and SQLite accounting continue.
  Only changed weights generate instructions. Each horizon has independent
  liquidity and positions. There are no account credentials or exchange
  order requests in the native client.

After `go_live`, the daemon waits for `ready`, then negotiates
`start_execution` / `sim_ready` and `start_feeds` / `native_ready` when
enabled. An incompatible binary fails startup. For a separate trial, use
unique `--root` and `--prom-out` paths outside the production state and
collector. To roll back, remove both flags and restart the trial. Preserve
the ledger. The secondary positions remain frozen while the trial is off.

The first eligible USDM depth frame processed after a target must have an
exchange event time and local receive time strictly after the decision.
Require increasing update IDs, nondecreasing event times, valid ordered
levels, an uncrossed book, synchronized clocks and age at most 500 ms.
Expire targets at 1500 ms even during silence. A target equals weight times
USD 10,000 divided by the best bid/ask midpoint. Sweep asks to buy or bids
to sell the signed change in units. Compute VWAP across up to 20 levels.
Insufficient depth rejects the entire change. Fees, network transit to the
exchange, matching priority and market impact are outside this experiment.

`sim_execution.jsonl` under the daemon root stores terminal results. On
restart, only completed records restore positions. Unconfirmed targets are
never replayed. A truncated final line is discarded. Stop the writer before
moving the file. The journal uses an exclusive POSIX lock and fsync per row.

The `neucast_stream_sim_` metrics include outcome counters and latest
`close_to_quote_seconds`, `decision_to_quote_seconds` and
`close_to_observed_seconds` per symbol and horizon. Observation is Python
receipt before journal fsync. Compare timings by unique close and symbol.
These measurements describe a hypothetical taker fill on public data.

Serialized `signals` payloads record `decision_ms` and `infer_ms`, and
serialized `HFT_FILL` events record `observed_ms` in wall-clock milliseconds
without altering in-memory strategy state or shadow parity. To summarize a
full 24-hour half-open post-cutover UTC window `[start_sec, start_sec + 86400)`
without being clipped by the 300-row rolling snapshot buffer, run:

```bash
python -m tools.stream_day_report \
  --root /var/lib/neucast-forward-stream \
  --start-sec <UTC_START_SEC> \
  --end-sec <UTC_END_SEC> \
  --out /var/lib/neucast-forward-stream/native_day_report.json
```

The report opens SQLite with `mode=ro`, counts complete, partial and missing
3-symbol batches and `p50/p95/p99` once per distinct close, summarizes native
outcomes, and pairs only ungated (`variant="books"`) fills with identical
target weight and direction. On Tokyo, `neucast-native-day.timer` writes the
first full UTC day report to `/var/lib/neucast-forward-stream/native_day_report.json`.
To roll back on an existing host, remove
`/etc/systemd/system/neucast-forward-stream.service.d/30-native.conf` (and
restore the backed-up binary and Python files only if reverting code), reload
systemd, and restart `neucast-forward-stream.service` alone. Keep
`neucast-forward.timer` (V2) active and never rewind `stream.sqlite3` or
`sim_execution.jsonl`.

Run `pytest -q tests/test_stream_native.py tests/test_stream_native_contract.py tests/test_stream_execution.py tests/test_stream_day_report.py`
and `cargo test --locked --manifest-path rust/stream_core/Cargo.toml` for offline verification.

## Sub-25ms opt-in flags (SIM-ONLY)

All Wave A/B Rust and Python fast-path capabilities are opt-in in
`app/highfreq/stream/daemon.py` (defaulting to off so existing V3 deployments
and ledgers remain backward compatible until enabled via a systemd drop-in):

- `NEUCAST_COMPACT_BARS=1`: omits full `1m`/`5m` bar history arrays from
  `bar_closed` IPC payloads once Rust toxicity is attached.
- `NEUCAST_RUST_MODELS=1`: prepares verified `trees.json` exports, sends
  `load_models` to `rust/stream_core`, consumes native `predictions` directly in
  `BundleCache` (recording `neucast_stream_model_seconds` and
  `evaluation_seconds{path="rust_model"}`), and hot-reloads on `.active.json`
  pointer rotation while keeping the previous valid registry on any error.
- `NEUCAST_FAST_FEEDS=1` (with optional `NEUCAST_FAST_SPOT=1` and
  `NEUCAST_BOOK_TICKER_STANDALONE=1`): negotiates `start_fast_feeds` with
  USDM `@bookTicker` + `@depth@0ms` (keeping Spot on `@depth20@100ms` by
  default to match deployed model training distributions unless
  `NEUCAST_FAST_SPOT=1` is set), seeds the enabled fast L2 books via public
  Binance REST depth snapshots (`book_seeder.py`), and automatically retries /
  rate-limit reseeds on transient REST failures, `book_seeded(synced=false)`,
  or `book_desync`.
- `NEUCAST_AUTO_WATERMARK_MS=20` (`10..1000`): delegates bar/second watermark
  flushing to Rust's internal timer (`auto_watermark`, armed once `_reader` is
  active) and disables Python's 250 ms polling loop.
- `NEUCAST_PERP_WS_KLINES=1`: streams public USDM `@kline_15m`/`@kline_1h`
  closed bars into a daemon-scoped `PerpHistoryCache` for zero-HTTP warm
  `15m`/`1h` overlay evaluation.
- `NEUCAST_RISK_GUARD=1` (requires `NEUCAST_SIM_EXECUTION=1` to filter targets):
  enables dry-run `PreTradeRiskGuard` pre-dispatch filtering, kill-switch
  flatten clamping, continuous mark refreshes, full `sim_execution` position
  reconciliation, and `neucast_stream_risk_*` Prometheus gauges/counters.
