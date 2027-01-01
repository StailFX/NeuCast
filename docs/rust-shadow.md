# Rust replay engine shadow mode

The Python simulator remains authoritative. `rust/replay_engine` is a deterministic JSONL replay binary for `BTCUSDT`, `ETHUSDT` and `BNBUSDT`. It accepts closed quote rows from stdin and emits target-change events on stdout. Invalid, non-finite, unknown and out-of-order rows are ignored without changing book state.

Each input row may optionally include `horizon` (`"1m"`, `"5m"`, `"15m"`) to isolate multi-horizon HFT books at identical timestamps, and `seed: true` (`ts_sec = 0`) to hydrate pre-existing open book weights across stateless per-minute invocations without emitting synthetic fill events. When `horizon` and `seed` are omitted, single-book JSONL behavior and output keys remain unchanged.

## Local verification

```sh
cargo test --manifest-path rust/replay_engine/Cargo.toml --locked
cargo clippy --manifest-path rust/replay_engine/Cargo.toml --all-targets -- -D warnings
PYTHONPATH=. python3 -B -m pytest -p no:cacheprovider -q tests/test_latency_trace.py tests/test_rust_replay_contract.py tests/test_rust_shadow.py tests/test_forward_runner.py
```

`app/highfreq/rust_shadow.py` bounds each sample to 128 rows and 64 KiB, aligns truncated comparisons to non-seed rows, uses a subprocess without a shell, and enforces a two-second timeout. It normalizes the HFT book event contract (including optional `horizon`) and returns a non-fatal report for an unavailable binary, timeout, malformed output or mismatch. It never alters account balances or event ledgers.

The hook is enabled only with `NEUCAST_RUST_SHADOW=1`. When disabled, the runner does not spawn a process. The forward runner records stage timestamps with `latency_trace.py`, retains 300 samples per stage pair, and exports stage latency, per-tick shadow mismatch status (`neucast_forward_rust_shadow_mismatch`), and cumulative persisted mismatches (`neucast_forward_n_shadow_mismatches`) to Prometheus.

## File boundaries

New modules keep one responsibility per file (~100 lines where practical): latency validation (`latency_trace.py`), Rust subprocess parity (`rust_shadow.py`), Rust JSON types (`types.rs`), replay stepping (`step.rs`), and CLI runner (`main.rs`).

## VPS rollout gate

Build the binary with `--release --locked` (Cargo lockfile v3 compatible with Cargo 1.75 on Tokyo), install atomically via temporary file + `mv`, and verify SHA-256. Validate parity on multi-horizon open/close fixtures (`status=ok`, `mismatch_count=0`, `promtool check metrics` clean) while keeping all execution strictly `SIM-ONLY`.

## Current limitations

The replay engine checks target-weight transitions and fixed-capital turnover parity. It does not model exchange queue priority, matching-engine fills, mark-price liquidation, network jitter or maker rebate eligibility. It is an execution/replay parity check, not an order client.
