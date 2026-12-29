# Rust replay engine shadow mode

The Python simulator remains authoritative. `rust/replay_engine` is a deterministic JSONL replay binary for BTCUSDT, ETHUSDT and BNBUSDT. It accepts closed quote rows from stdin and emits target-change events on stdout. Invalid, non-finite, unknown and out-of-order rows are ignored without changing per-symbol state.

## Local verification

```sh
cargo test --manifest-path rust/replay_engine/Cargo.toml
cargo clippy --manifest-path rust/replay_engine/Cargo.toml --all-targets -- -D warnings
NEUCAST_RUST_SHADOW=1 PYTHONPATH=. python3 -B -c 'from app.highfreq.rust_shadow import run_shadow; print(run_shadow(...))'
```

`app/highfreq/rust_shadow.py` bounds each sample to 128 rows and 64 KiB, uses a subprocess without a shell, and has a two-second timeout. It normalizes the HFT book event contract and returns a non-fatal report for an unavailable binary, timeout, malformed output or mismatch. It never writes account state or event ledgers.

The hook is enabled only with `NEUCAST_RUST_SHADOW=1`. When disabled, the runner does not spawn a process. Shadow mismatch never changes the Python result. The forward runner records stage timestamps with `latency_trace.py`, keeps 300 samples per stage pair and exports the latest latency and shadow counters to Prometheus.

## File boundaries

New modules have one responsibility. Keep latency validation, Rust process management, Rust input types and replay stepping in separate files. Prefer files below roughly 100 lines. Existing Arena and forward-runner files remain compatibility boundaries until a parity-tested extraction is ready.

## VPS rollout gate

The Tokyo host currently has no Rust toolchain and no Linux replay binary. Keep `NEUCAST_RUST_SHADOW` unset there. Build a target-compatible binary in a reproducible Linux environment, copy only the binary and verify its SHA-256. Run the binary with a fixture and require `status=ok`, zero mismatches, bounded latency and no change in the forward SQLite snapshot. Then enable the environment flag in a separate SIM-ONLY change. Do not install a compiler or modify the existing Python service as part of normal paper-trading updates.

## Current limitations

The replay engine checks target changes and turnover parity. It does not model exchange queue priority, matching-engine fills, mark-price liquidation, network jitter or maker eligibility. It is an execution/replay parity tool, not a trading strategy or an order client.
