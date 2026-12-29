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
