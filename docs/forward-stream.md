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
  successful local Spot evaluation per path (`rust` or `legacy`), including
  validation, toxicity, model lookup, inference and position targets.
  Separate series retain their last values across switches.
- Use `neucast_stream_decision_lag_seconds` to measure wall-clock delay
  since close at decision time. A simulated fill timestamp identifies the
  beginning of the one-second quote interval, which is consumed after it closes.

Run `pytest -q tests/test_stream_core_contract.py tests/test_stream_hotpath.py tests/test_stream_bundle_cache.py`
with Cargo available to check Rust feature parity, prefix invariance and
inference without pandas on the Spot vector path.
