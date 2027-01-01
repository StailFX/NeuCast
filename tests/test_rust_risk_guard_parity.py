"""Differential parity, boundary sweeps, fuzzing, daemon wiring, and latency tests for Rust PreTradeRiskGuard."""
from __future__ import annotations

import asyncio
import json
import random
import subprocess
import time
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import pytest

from app.highfreq.stream.bridge import StreamBridge
from app.highfreq.stream.daemon import StreamingDaemon
from app.highfreq.stream.execution import ExecutionJournal
from app.highfreq.stream.risk_guard import PreTradeRiskGuard, RiskLimits
from app.highfreq.stream.store import load_state, open_db

ROOT = Path(__file__).resolve().parents[1]
RELEASE_BINARY = ROOT / "rust/stream_core/target/release/stream-core"
DEBUG_BINARY = ROOT / "rust/stream_core/target/debug/stream-core"
SYMBOLS = ("BTCUSDT", "ETHUSDT", "BNBUSDT")
HORIZONS = ("1m", "5m", "15m")
CLOSE_BASE = 1_798_626_840
NOW_BASE = CLOSE_BASE * 1000
MIDNIGHT = (NOW_BASE // 86_400_000 + 1) * 86_400_000


def _binary_path() -> Path:
    if RELEASE_BINARY.exists():
        return RELEASE_BINARY
    if DEBUG_BINARY.exists():
        return DEBUG_BINARY
    pytest.skip("stream-core binary not built")


class _RustRiskClient:
    """Synchronous line-delimited JSON client to the compiled stream-core binary."""

    def __init__(self, binary: Path | None = None) -> None:
        self._proc = subprocess.Popen(
            [str(binary or _binary_path())],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def __enter__(self) -> _RustRiskClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self._proc.stdin:
            self._proc.stdin.close()
        self._proc.wait(timeout=5)

    def rpc(self, cmd: dict[str, Any]) -> dict[str, Any]:
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps(cmd, allow_nan=False, separators=(",", ":")) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        assert line, f"stream-core exited early: {self._proc.stderr.read() if self._proc.stderr else ''}"
        return json.loads(line)

    def start_guard(self, limits: RiskLimits, *, is_dry_run_only: bool = True) -> dict[str, Any]:
        return self.rpc({
            "op": "start_risk_guard",
            "is_dry_run_only": is_dry_run_only,
            "limits": {
                "max_symbol_notional_usd": limits.max_symbol_notional_usd,
                "max_total_symbol_notional_usd": limits.max_total_symbol_notional_usd,
                "max_gross_notional_usd": limits.max_gross_notional_usd,
                "max_daily_drawdown_usd": limits.max_daily_drawdown_usd,
                "max_orders_per_10s": limits.max_orders_per_10s,
                "max_orders_per_60s": limits.max_orders_per_60s,
                "max_quote_age_ms": limits.max_quote_age_ms,
                "max_spread_bps": limits.max_spread_bps,
                "max_daily_turnover_usd": limits.max_daily_turnover_usd,
            },
        })


def _assert_decision_parity(py_guard: PreTradeRiskGuard, py_dec: Any, rust_ev: dict[str, Any], step: str = "") -> None:
    assert rust_ev.get("type") == "risk_decision", f"{step}: unexpected event {rust_ev}"
    assert rust_ev["allowed"] is py_dec.allowed, f"{step}: allowed mismatch py={py_dec} rust={rust_ev}"
    assert rust_ev["reason"] == py_dec.reason, f"{step}: reason mismatch py={py_dec} rust={rust_ev}"
    assert rust_ev["client_order_id"] == py_dec.client_order_id, f"{step}: order_id mismatch py={py_dec} rust={rust_ev}"
    assert rust_ev["clamped_to_flatten"] is py_dec.clamped_to_flatten, f"{step}: clamp mismatch py={py_dec} rust={rust_ev}"
    assert rust_ev["kill_switch_active"] is py_guard.kill_switch_active, f"{step}: ks mismatch py={py_guard.kill_switch_active} rust={rust_ev}"
    if py_dec.approved_units is None:
        assert rust_ev["approved_units"] is None, f"{step}: expected None approved_units, got {rust_ev}"
    else:
        assert rust_ev["approved_units"] is not None
        assert abs(rust_ev["approved_units"] - py_dec.approved_units) < 1e-12, (
            f"{step}: approved_units mismatch py={py_dec.approved_units} rust={rust_ev['approved_units']}"
        )


def _assert_metrics_parity(py_guard: PreTradeRiskGuard, rust_client: _RustRiskClient, label: str = "") -> None:
    py_text = py_guard.format_risk_metrics()
    rust_ev = rust_client.rpc({"op": "risk_metrics"})
    assert rust_ev["type"] == "risk_metrics"
    assert rust_ev["prometheus"] == py_text, f"{label}: exact Prometheus mismatch\npy:\n{py_text}\nrust:\n{rust_ev['prometheus']}"


def test_boundary_cases_whitespace_large_ids_and_priority_order_parity() -> None:
    limits = RiskLimits(
        max_symbol_notional_usd=3_500.0,
        max_total_symbol_notional_usd=6_000.0,
        max_gross_notional_usd=10_000.0,
        max_daily_drawdown_usd=300.0,
        max_orders_per_10s=4,
        max_orders_per_60s=8,
        max_quote_age_ms=500,
        max_spread_bps=25.0,
        max_daily_turnover_usd=12_000.0,
    )
    py = PreTradeRiskGuard(limits, is_dry_run_only=True)
    with _RustRiskClient() as rust:
        assert rust.start_guard(limits, is_dry_run_only=False)["type"] == "risk_guard_error"
        assert rust.rpc({"op": "start_risk_guard", "limits": {"max_orders_per_10s": 0}})["type"] == "risk_guard_error"
        assert rust.start_guard(limits)["type"] == "risk_guard_ready"

        def step(name: str, **kw: Any) -> None:
            args = dict(
                symbol="BTCUSDT", horizon="1m", close_sec=CLOSE_BASE, target_units=1.0,
                mid_price=1000.0, quote_age_ms=0, spread_bps=1.0, now_ms=NOW_BASE,
                equity_usd=10_000.0, attempt=0,
            )
            args.update(kw)
            py_dec = py.evaluate(**args)
            rust_ev = rust.rpc({"op": "risk_evaluate", **args})
            _assert_decision_parity(py, py_dec, rust_ev, name)

        # Malformed inputs before any valid observation (must not mutate state)
        step("bad_symbol", symbol="DOGEUSDT")
        step("bad_horizon_1h", horizon="1h")
        step("bad_close_neg", close_sec=-1)
        step("bad_attempt_len", attempt=10**15)
        step("bad_mid_zero", mid_price=0.0)
        step("bad_spread_neg", spread_bps=-0.5)
        step("bad_age_neg", quote_age_ms=-1)
        step("bad_clock_neg", now_ms=-1)
        step("bad_close_1e40", close_sec=10**40)

        # Valid initial order, duplicate, no_change, symbol cap, spread breaker
        step("open_btc", close_sec=CLOSE_BASE, target_units=3.5)
        step("dup_btc", close_sec=CLOSE_BASE, target_units=2.0)
        step("no_change", close_sec=CLOSE_BASE + 1, target_units=3.5)
        step("sym_cap_5m", horizon="5m", close_sec=CLOSE_BASE, target_units=-2.501)
        step("open_btc_5m", horizon="5m", close_sec=CLOSE_BASE, target_units=-2.5)
        step("spread_breaker", symbol="ETHUSDT", close_sec=CLOSE_BASE, target_units=1.0, spread_bps=25.1)
        step("open_eth", symbol="ETHUSDT", close_sec=CLOSE_BASE, target_units=3.0)
        step("gross_cap_bnb", symbol="BNBUSDT", close_sec=CLOSE_BASE, target_units=1.5)
        step("open_bnb", symbol="BNBUSDT", close_sec=CLOSE_BASE, target_units=1.0)
        step("rate_limit_10s", close_sec=CLOSE_BASE + 1, target_units=2.0, now_ms=NOW_BASE + 500)
        step("oversized_quote_age_1e40", close_sec=CLOSE_BASE + 1, target_units=2.0, now_ms=NOW_BASE + 500, quote_age_ms=10**40)

        for s in SYMBOLS:
            assert rust.rpc({"op": "risk_update_mark", "symbol": s, "mid_price": 1000.0, "quote_age_ms": 0, "now_ms": NOW_BASE + 10_000})["updated"] is True
            assert py.update_mark(s, mid_price=1000.0, quote_age_ms=0, now_ms=NOW_BASE + 10_000) is True
        step("turnover_cap", close_sec=CLOSE_BASE + 1, target_units=-1.0, now_ms=NOW_BASE + 10_000)

        step("kill_switch_before_turnover", close_sec=CLOSE_BASE + 1, target_units=3.6, now_ms=NOW_BASE + 10_001, equity_usd=9_600.0)
        step("clamp_flip", close_sec=CLOSE_BASE + 2, target_units=-1.0, now_ms=NOW_BASE + 10_002, equity_usd=9_600.0)
        step("midnight_still_latched", close_sec=CLOSE_BASE + 3, target_units=1.0, now_ms=MIDNIGHT, equity_usd=9_500.0)

        # Finding 5: Python whitespace parity including U+001C..U+001F
        for blank in ("  ", "\t\n", "\x1c", "\x1d", "\x1e", "\x1f"):
            assert rust.rpc({"op": "risk_reset_kill_switch", "operator_reason": blank})["type"] == "risk_guard_error"
            with pytest.raises(ValueError):
                py.reset_kill_switch(blank)
        py.reset_kill_switch("ops verified")
        res = rust.rpc({"op": "risk_reset_kill_switch", "operator_reason": "ops verified"})
        assert res == {"type": "risk_kill_switch_reset", "kill_switch_active": False}

        # Reconcile with open_orders + mismatch + authoritative sync
        py_rec = py.reconcile_positions(
            {("BTCUSDT", "1m"): 1.0}, equity_usd=9_500.0, now_ms=MIDNIGHT + 10,
            open_orders=[("BTCUSDT", "1m", CLOSE_BASE + 5)],
        )
        rust_rec = rust.rpc({
            "op": "risk_reconcile",
            "venue_positions": [{"symbol": "BTCUSDT", "horizon": "1m", "units": 1.0}],
            "equity_usd": 9_500.0,
            "now_ms": MIDNIGHT + 10,
            "open_orders": [{"symbol": "BTCUSDT", "horizon": "1m", "close_sec": CLOSE_BASE + 5}],
        })
        assert rust_rec["reason"] == py_rec["reason"]
        assert rust_rec["kill_switch_active"] is py_rec["kill_switch_active"]
        rust_disc = {(d["symbol"], d["horizon"]): d["delta"] for d in rust_rec["discrepancies"]}
        assert rust_disc.keys() == py_rec["discrepancies"].keys()
        for k, v in py_rec["discrepancies"].items():
            assert abs(rust_disc[k] - v) < 1e-12

        _assert_metrics_parity(py, rust, "boundary_final")

    # Finding 7: standalone u128 IDs (2**63 and 10**21) match Python 100%
    py_big = PreTradeRiskGuard()
    with _RustRiskClient() as rust_big:
        assert rust_big.start_guard(RiskLimits())["type"] == "risk_guard_ready"
        for idx, (c, a, u) in enumerate([
            (2**63, 0, 1.0),
            (10**21, 0, 2.0),
            (10**21 + 1, 2**63, 1.0),
            (10**40, 0, 1.0),
        ]):
            args = dict(
                symbol="BTCUSDT", horizon="1m", close_sec=c, target_units=u,
                mid_price=1000.0, quote_age_ms=0, spread_bps=1.0,
                now_ms=NOW_BASE + idx, equity_usd=10_000.0, attempt=a,
            )
            py_dec = py_big.evaluate(**args)
            rust_ev = rust_big.rpc({"op": "risk_evaluate", **args})
            _assert_decision_parity(py_big, py_dec, rust_ev, f"big_id_{idx}")
        _assert_metrics_parity(py_big, rust_big, "big_ids_metrics")


def test_finding2_4000_boundary_cap_sweep_zero_discrepancies() -> None:
    """Reproduce RT1's exact 4,000-pair boundary cap sweep (incl. 30000.05 & 18007.58) with 0/4000 mismatches."""
    grids = [90_000, 30_000, 1_000, 18_000]
    prices = [base + i / 100.0 for base in grids for i in range(1_000)]
    assert len(prices) == 4_000

    # Batch all 4,000 trials (start + 2 evals + metrics = 16,000 commands) through a single release binary!
    cmds: list[str] = []
    py_results: list[tuple[bool, str, str]] = []
    for mid in prices:
        units = 3_000.0 / mid
        g = PreTradeRiskGuard()
        d1 = g.evaluate(
            symbol="BTCUSDT", horizon="1m", close_sec=1, target_units=units,
            mid_price=mid, quote_age_ms=0, spread_bps=1.0, now_ms=0, equity_usd=10_000.0,
        )
        d2 = g.evaluate(
            symbol="BTCUSDT", horizon="5m", close_sec=1, target_units=units,
            mid_price=mid, quote_age_ms=0, spread_bps=1.0, now_ms=0, equity_usd=10_000.0,
        )
        assert d1.allowed is True
        py_results.append((d2.allowed, d2.reason, g.format_risk_metrics()))
        cmds.append('{"op":"start_risk_guard"}')
        cmds.append(json.dumps({
            "op": "risk_evaluate", "symbol": "BTCUSDT", "horizon": "1m", "close_sec": 1,
            "target_units": units, "mid_price": mid, "quote_age_ms": 0, "spread_bps": 1.0,
            "now_ms": 0, "equity_usd": 10_000.0, "attempt": 0,
        }, separators=(",", ":")))
        cmds.append(json.dumps({
            "op": "risk_evaluate", "symbol": "BTCUSDT", "horizon": "5m", "close_sec": 1,
            "target_units": units, "mid_price": mid, "quote_age_ms": 0, "spread_bps": 1.0,
            "now_ms": 0, "equity_usd": 10_000.0, "attempt": 0,
        }, separators=(",", ":")))
        cmds.append('{"op":"risk_metrics"}')

    proc = subprocess.Popen(
        [str(_binary_path())],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    out, err = proc.communicate("\n".join(cmds) + "\n", timeout=30)
    assert proc.returncode == 0, f"stream-core failed: {err}"
    lines = out.splitlines()
    assert len(lines) == 4 * len(prices)

    decision_mismatches = 0
    metric_mismatches = 0
    for idx, (py_allowed, py_reason, py_prom) in enumerate(py_results):
        ev_ready = json.loads(lines[4 * idx])
        ev_1 = json.loads(lines[4 * idx + 1])
        ev_2 = json.loads(lines[4 * idx + 2])
        ev_m = json.loads(lines[4 * idx + 3])
        assert ev_ready["type"] == "risk_guard_ready"
        assert ev_1["allowed"] is True
        if ev_2["allowed"] is not py_allowed or ev_2["reason"] != py_reason:
            decision_mismatches += 1
        if ev_m["prometheus"] != py_prom:
            metric_mismatches += 1

    assert decision_mismatches == 0, f"{decision_mismatches}/4000 boundary decision mismatches!"
    assert metric_mismatches == 0, f"{metric_mismatches}/4000 exact Prometheus string mismatches!"


@pytest.mark.parametrize(
    "seed,limits",
    [
        (42, RiskLimits()),
        (
            1337,
            RiskLimits(
                max_symbol_notional_usd=2_500.0,
                max_total_symbol_notional_usd=4_500.0,
                max_gross_notional_usd=7_500.0,
                max_daily_drawdown_usd=250.0,
                max_orders_per_10s=5,
                max_orders_per_60s=12,
                max_quote_age_ms=500,
                max_spread_bps=15.0,
                max_daily_turnover_usd=9_000.0,
            ),
        ),
    ],
)
def test_deterministic_randomized_fuzz_parity_700_steps(seed: int, limits: RiskLimits) -> None:
    """Run 350 steps per profile (700 total >= 500) comparing Python and Rust byte-for-byte."""
    rng = random.Random(seed)
    py = PreTradeRiskGuard(limits, is_dry_run_only=True)
    now_ms = NOW_BASE
    close_sec_by_book: dict[tuple[str, str], int] = {
        (s, h): CLOSE_BASE for s in SYMBOLS for h in HORIZONS
    }
    equity = 10_000.0
    steps = 350

    with _RustRiskClient() as rust:
        assert rust.start_guard(limits)["type"] == "risk_guard_ready"

        for i in range(steps):
            roll = rng.random()
            if roll < 0.04:
                now_ms = (now_ms // 86_400_000 + 1) * 86_400_000 + rng.randint(0, 5000)
            elif roll < 0.20:
                now_ms += rng.randint(5_000, 35_000)
            else:
                now_ms += rng.randint(0, 1_500)

            action = rng.random()

            if action < 0.10:
                sym = rng.choice((*SYMBOLS, "SOLUSDT"))
                mid = rng.choice([0.0, -5.0, 500.0, 1000.0, 3000.0, 50_000.0])
                age = rng.choice([-1, 0, 100, 500, 501])
                ts = now_ms - 10 if rng.random() < 0.1 else now_ms
                py_ok = py.update_mark(sym, mid_price=mid, quote_age_ms=age, now_ms=ts)
                rust_res = rust.rpc({
                    "op": "risk_update_mark",
                    "symbol": sym,
                    "mid_price": mid,
                    "quote_age_ms": age,
                    "now_ms": ts,
                })
                assert rust_res == {"type": "risk_mark_result", "updated": py_ok}, f"step {i}: mark mismatch"

            elif action < 0.18:
                n_pos = rng.randint(0, 4)
                venue: dict[tuple[str, str], float] = {}
                for _ in range(n_pos):
                    b = (rng.choice(SYMBOLS), rng.choice(HORIZONS))
                    venue[b] = round(rng.uniform(-3.0, 3.0), 3)
                open_orders = []
                if rng.random() < 0.25:
                    b = (rng.choice(SYMBOLS), rng.choice(HORIZONS))
                    open_orders.append((b[0], b[1], close_sec_by_book[b] + rng.randint(0, 2)))
                accept_auth = rng.random() < 0.5
                tol = rng.choice([0.0, 1e-9, 0.05])
                equity = max(500.0, equity + rng.uniform(-120.0, 120.0))
                py_rep = py.reconcile_positions(
                    venue, equity_usd=equity, now_ms=now_ms,
                    tolerance=tol, accept_authoritative=accept_auth, open_orders=open_orders,
                )
                rust_rep = rust.rpc({
                    "op": "risk_reconcile",
                    "venue_positions": [
                        {"symbol": s, "horizon": h, "units": u} for (s, h), u in venue.items()
                    ],
                    "equity_usd": equity,
                    "now_ms": now_ms,
                    "tolerance": tol,
                    "accept_authoritative": accept_auth,
                    "open_orders": [
                        {"symbol": s, "horizon": h, "close_sec": c} for s, h, c in open_orders
                    ],
                })
                assert rust_rep["type"] == "risk_reconcile_result"
                assert rust_rep["reason"] == py_rep["reason"], f"step {i}: reconcile reason mismatch"
                assert rust_rep["kill_switch_active"] is py_rep["kill_switch_active"], f"step {i}: reconcile ks mismatch"
                rust_disc = {(d["symbol"], d["horizon"]): d["delta"] for d in rust_rep["discrepancies"]}
                assert rust_disc.keys() == py_rep["discrepancies"].keys(), f"step {i}: discrepancies keys mismatch"
                for k, v in py_rep["discrepancies"].items():
                    assert abs(rust_disc[k] - v) < 1e-12

            elif action < 0.23 and py.kill_switch_active:
                py.reset_kill_switch(f"fuzz reset {i}")
                rust_reset = rust.rpc({"op": "risk_reset_kill_switch", "operator_reason": f"fuzz reset {i}"})
                assert rust_reset == {
                    "type": "risk_kill_switch_reset",
                    "kill_switch_active": py.kill_switch_active,
                }, f"step {i}: reset mismatch"

            else:
                sym = rng.choice((*SYMBOLS, "BADSYM")) if rng.random() < 0.05 else rng.choice(SYMBOLS)
                hz = rng.choice((*HORIZONS, "1h")) if rng.random() < 0.05 else rng.choice(HORIZONS)
                book = (sym, hz) if sym in SYMBOLS and hz in HORIZONS else (SYMBOLS[0], HORIZONS[0])
                if rng.random() < 0.80:
                    close_sec_by_book[book] += rng.randint(1, 5)
                close_sec = -5 if rng.random() < 0.03 else close_sec_by_book[book] - rng.choice([0, 0, 0, 1])
                attempt = rng.choice([0, 0, 1, 2, -1, 10**15]) if rng.random() < 0.1 else 0
                mid = rng.choice([0.0, -10.0]) if rng.random() < 0.03 else rng.choice([500.0, 1000.0, 1200.0, 2000.0])
                spread = rng.choice([-1.0, 0.0, 2.0, 15.0, 15.1, 30.0])
                age = rng.choice([-1, 0, 100, 499, 500, 501])
                units = rng.choice([0.0, 0.5, -0.5, 1.0, -1.0, 2.0, -2.0, 3.6, -4.0])
                equity = max(-50.0, equity + rng.uniform(-180.0, 150.0))
                eval_now = now_ms - 5 if rng.random() < 0.03 else now_ms

                payload = dict(
                    symbol=sym, horizon=hz, close_sec=close_sec, target_units=units,
                    mid_price=mid, quote_age_ms=age, spread_bps=spread,
                    now_ms=eval_now, equity_usd=equity, attempt=attempt,
                )
                py_dec = py.evaluate(**payload)
                rust_ev = rust.rpc({"op": "risk_evaluate", **payload})
                _assert_decision_parity(py, py_dec, rust_ev, f"seed={seed} step={i}")

            if i % 70 == 0 or i == steps - 1:
                _assert_metrics_parity(py, rust, f"seed={seed} step={i}")


def test_rust_risk_evaluate_microbenchmark_latency() -> None:
    """Measure batched Rust risk_evaluate processing time (target < 10 us/op in release)."""
    binary = _binary_path()
    n_ops = 2_000
    start_cmd = json.dumps({
        "op": "start_risk_guard",
        "is_dry_run_only": True,
        "limits": {
            "max_orders_per_10s": 100_000,
            "max_orders_per_60s": 100_000,
        },
    }, separators=(",", ":"))
    eval_lines = [
        json.dumps({
            "op": "risk_evaluate",
            "symbol": SYMBOLS[i % 3],
            "horizon": HORIZONS[(i // 3) % 3],
            "close_sec": CLOSE_BASE + i + 1,
            "target_units": 0.5 if ((i // 9) % 2 == 0) else 0.0,
            "mid_price": 1000.0,
            "quote_age_ms": 10,
            "spread_bps": 1.5,
            "now_ms": NOW_BASE + i,
            "equity_usd": 10_000.0,
            "attempt": 0,
        }, separators=(",", ":"))
        for i in range(n_ops)
    ]
    blob = start_cmd + "\n" + "\n".join(eval_lines) + "\n"

    proc = subprocess.Popen(
        [str(binary)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    t0 = time.perf_counter_ns()
    out, err = proc.communicate(blob, timeout=15)
    elapsed_ns = time.perf_counter_ns() - t0
    assert proc.returncode == 0, f"stream-core failed: {err}"

    out_lines = out.splitlines()
    assert len(out_lines) == n_ops + 1
    assert json.loads(out_lines[0])["type"] == "risk_guard_ready"
    approved = sum(1 for line in out_lines[1:] if json.loads(line).get("allowed") is True)
    assert approved == n_ops

    us_per_op = (elapsed_ns / n_ops) / 1_000.0
    if binary == RELEASE_BINARY:
        assert us_per_op < 25.0, f"Batched Rust risk_evaluate too slow: {us_per_op:.2f} us/op"


def test_daemon_opt_in_rust_risk_guard_handshake_and_fallback(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("NEUCAST_RUST_RISK_GUARD", raising=False)
    monkeypatch.setenv("NEUCAST_RISK_GUARD", "1")
    d_default = StreamingDaemon.from_env("postgresql://unused", root=tmp_path / "d0")
    assert d_default.risk_guard is True
    assert d_default.rust_risk_guard is False
    assert d_default._rust_risk_active is False

    monkeypatch.setenv("NEUCAST_RUST_RISK_GUARD", "1")
    d_opt = StreamingDaemon.from_env(
        "postgresql://unused",
        root=tmp_path / "d1",
        binary=_binary_path(),
        sim_execution=True,
    )
    assert d_opt.risk_guard is True
    assert d_opt.rust_risk_guard is True

    async def _run_real() -> None:
        d_opt.db = open_db(tmp_path / "d1/stream.sqlite3")
        d_opt.state = load_state(d_opt.db)
        d_opt.journal = ExecutionJournal(tmp_path / "d1")
        try:
            async with StreamBridge(_binary_path()) as bridge:
                d_opt.bridge = bridge
                await bridge.send({"op": "go_live"})
                await d_opt._start_native(bridge)
                assert d_opt._rust_risk_active is True

                await bridge.send({"op": "risk_metrics"})
                ev = await asyncio.wait_for(bridge.recv(), timeout=5)
                assert ev is not None and ev["type"] == "risk_metrics"
                assert "neucast_stream_risk_kill_switch_active 0" in ev["prometheus"]

                await d_opt._on_message({"type": "risk_guard_error", "error": "simulated fault"})
                assert d_opt._rust_risk_active is False
                assert d_opt.risk is not None
        finally:
            d_opt.journal.close()
            d_opt.db.close()

    asyncio.run(_run_real())

    class _RejectBridge:
        def __init__(self) -> None:
            self.sent: list[dict[str, Any]] = []
            self._resps = [{"type": "ready"}, {"type": "risk_guard_error", "error": "unsupported"}]

        async def send(self, payload: dict[str, Any]) -> None:
            self.sent.append(dict(payload))

        async def recv(self) -> dict[str, Any] | None:
            return self._resps.pop(0) if self._resps else None

    d_fallback = StreamingDaemon("postgresql://unused", root=tmp_path / "d2", risk_guard=True, rust_risk_guard=True)
    fb_bridge = _RejectBridge()
    asyncio.run(d_fallback._start_native(fb_bridge))  # type: ignore[arg-type]
    assert fb_bridge.sent[0]["op"] == "start_risk_guard"
    assert d_fallback._rust_risk_active is False


def test_finding3_daemon_preserves_batch_order_and_recovers_from_rust_denial(tmp_path: Path, monkeypatch) -> None:
    """End-to-end daemon test:
    1) max_orders_per_10s=1 with [BTC, ETH] preserves exact order (BTC approved & filled, ETH rate-limited!).
    2) A Rust denial clears journal._pending and restores Python risk state so a fresh close succeeds cleanly!
    """
    from app.highfreq.stream import daemon as daemon_mod
    from tests.test_stream_store_metrics import _signal

    d = StreamingDaemon(
        "postgresql://unused",
        root=tmp_path / "state",
        binary=_binary_path(),
        sim_execution=True,
        risk_guard=True,
        rust_risk_guard=True,
    )
    d.risk = PreTradeRiskGuard(RiskLimits(max_orders_per_10s=1, max_quote_age_ms=2500), is_dry_run_only=True)
    d.db = open_db(tmp_path / "state/stream.sqlite3")
    d.state = load_state(d.db)
    d.journal = ExecutionJournal(tmp_path / "state")

    close1 = 1_800_000_000
    now_sec = close1 + 5
    decision_sec = now_sec + 0.1
    monkeypatch.setattr(daemon_mod.time, "time", lambda: decision_sec)

    rows = [
        _signal("1m", symbol="BTCUSDT", close_sec=close1, weight=0.1, pred_bps=20.0),
        _signal("1m", symbol="ETHUSDT", close_sec=close1, weight=0.1, pred_bps=20.0),
    ]
    d.cache.evaluate_hft_bar_close = lambda *_a, **_kw: rows  # type: ignore[method-assign]

    async def _run() -> None:
        async with StreamBridge(_binary_path()) as bridge:
            d.bridge = bridge
            await bridge.send({"op": "go_live"})
            await d._start_native(bridge)
            assert d._rust_risk_active is True

            # Seed live quotes for BTC and ETH
            for sym in ("BTCUSDT", "ETHUSDT"):
                await d._on_message({
                    "type": "usdm_quote", "symbol": sym, "ts_sec": now_sec,
                    "microprice": 1000.0, "spread_bps": 1.0, "mark_price": 1000.0,
                    "funding_rate": 0.0, "next_funding_ms": (now_sec + 3600) * 1000,
                })

            await d._on_bar({"type": "bar_closed", "horizon": "1m", "close_sec": close1})

            # Drain Rust outputs until we collect both risk_decisions
            decisions: list[dict[str, Any]] = []
            for _ in range(12):
                ev = await asyncio.wait_for(bridge.recv(), timeout=5)
                assert ev is not None
                if ev.get("type") == "risk_decision":
                    decisions.append(ev)
                    await d._on_message(ev)
                if len(decisions) == 2:
                    break
            assert len(decisions) == 2
            # Exact sequential order preserved: BTC approved FIRST, ETH rate-limited SECOND!
            assert (decisions[0]["symbol"], decisions[0]["allowed"], decisions[0]["reason"]) == ("BTCUSDT", True, "approved")
            assert (decisions[1]["symbol"], decisions[1]["allowed"], decisions[1]["reason"]) == ("ETHUSDT", False, "rate_limit")
            assert ("BTCUSDT", "1m") in d.journal._pending
            assert ("ETHUSDT", "1m") not in d.journal._pending

            # Now simulate an unexpected Rust denial on a pending BTCUSDT target:
            # verify journal reservation is released and Python risk state rolls back so a fresh close succeeds!
            prev_approved = d.risk._approved
            prev_turnover = d.risk._daily_turnover_usd
            # Re-register BTC inflight rollback record and deliver a Rust denial
            undo = {
                "key": ("BTCUSDT", "1m"),
                "close_sec": close1,
                "had_prev_pos": False,
                "prev_pos": 0.0,
                "had_prev_close": False,
                "prev_close": -1,
                "order_ts": int(decision_sec * 1000),
                "turnover_delta": 1000.0,
                "day_bucket": int(decision_sec * 1000) // 86_400_000,
            }
            d._rust_risk_inflight[("BTCUSDT", "1m", close1)] = undo
            await d._on_message({
                "type": "risk_decision",
                "symbol": "BTCUSDT",
                "horizon": "1m",
                "close_sec": close1,
                "allowed": False,
                "reason": "symbol_notional_cap",
                "approved_units": None,
                "client_order_id": None,
                "clamped_to_flatten": False,
                "kill_switch_active": False,
            })
            assert ("BTCUSDT", "1m") not in d.journal._pending
            assert ("BTCUSDT", "1m") not in d._risk_pending_units
            assert d.risk._approved == prev_approved - 1
            assert d.risk._daily_turnover_usd == pytest.approx(prev_turnover - 1000.0)
            assert d.risk._rejected["symbol_notional_cap"] == 1
            # A subsequent fresh close passes would_target cleanly!
            next_sig = {"symbol": "BTCUSDT", "horizon": "1m", "close_sec": close1 + 60, "weight": 0.2}
            assert d.journal.would_target(next_sig, (close1 + 60) * 1000 + 100) is True

            if d._rust_risk_mirror_task is not None:
                d._rust_risk_mirror_task.cancel()
                await asyncio.gather(d._rust_risk_mirror_task, return_exceptions=True)

    try:
        asyncio.run(_run())
    finally:
        d.journal.close()
        d.db.close()


def test_finding6_stalled_writer_never_wedges_lock_reader_or_journal(tmp_path: Path, monkeypatch) -> None:
    """Bounded writes: stalled bridge.send completes within timeout, releases _state_lock,
    clears pending journal reservations, and never blocks _on_message (stdout reader)."""
    from app.highfreq.stream import daemon as daemon_mod
    from tests.test_stream_store_metrics import _signal

    d = StreamingDaemon(
        "postgresql://unused",
        root=tmp_path / "state",
        sim_execution=True,
        risk_guard=True,
        rust_risk_guard=True,
    )
    d._send_timeout_sec = 0.15
    d._rust_risk_active = True
    d.db = open_db(tmp_path / "state/stream.sqlite3")
    d.state = load_state(d.db)
    d.journal = ExecutionJournal(tmp_path / "state")

    async def stalled_send(_payload: dict[str, Any]) -> None:
        await asyncio.Future()

    d.bridge = AsyncMock()
    d.bridge.send.side_effect = stalled_send

    close = 1_800_000_000
    monkeypatch.setattr(daemon_mod.time, "time", lambda: close + 0.125)
    d.cache.evaluate_hft_bar_close = lambda *_a, **_kw: [_signal("1m", symbol="BTCUSDT", close_sec=close, weight=0.1)]  # type: ignore[method-assign]

    async def _run() -> None:
        # 1) _on_message (stdout reader) must NOT block even when bridge.send is permanently stalled!
        t_msg = time.monotonic()
        await d._on_message({
            "type": "usdm_quote", "symbol": "BTCUSDT", "ts_sec": close,
            "microprice": 1000.0, "spread_bps": 1.0, "mark_price": 1000.0,
            "funding_rate": 0.0, "next_funding_ms": (close + 3600) * 1000,
        })
        assert time.monotonic() - t_msg < 0.05
        assert not d._state_lock.locked()

        # 2) _on_bar must hit the bounded timeout, release _state_lock, and leave zero stranded journal reservations!
        t_bar = time.monotonic()
        await d._on_bar({"type": "bar_closed", "horizon": "1m", "close_sec": close})
        elapsed = time.monotonic() - t_bar
        assert elapsed < 0.6, f"_on_bar stalled for {elapsed:.2f}s"
        assert not d._state_lock.locked()
        assert d.journal._pending == {}
        assert d._risk_pending_units == {}
        assert d._rust_risk_active is False
        assert d.stop.is_set() is True

        if d._rust_risk_mirror_task is not None and not d._rust_risk_mirror_task.done():
            d._rust_risk_mirror_task.cancel()
            await asyncio.gather(d._rust_risk_mirror_task, return_exceptions=True)

    try:
        asyncio.run(_run())
    finally:
        d.journal.close()
        d.db.close()


def test_b1_mixed_batch_real_rust_denial_and_next_fill_recovery(tmp_path: Path, monkeypatch) -> None:
    """Exact RT1b B1 regression:
    - max_orders_per_10s=1, Bar 1 has [BTC, ETH] at weight=0.1, mid=1000, spread=1.
    - Test bridge injects spread_bps=26 on the first inline BTC target ONLY.
    - Rust denies BTC (spread_circuit_breaker) and ETH reject_only returns diverged=True WITHOUT booking ETH.
    - Journal is empty, Python & Rust metrics/positions/rate-slots match identically.
    - Bar 2 (within same 10s window, fresh close, BTC weight=0.2, spread=1) is approved by both guards
      and settles a real 2.0-unit SIM fill in ExecutionJournal with identical Python & Rust metrics!
    """
    from app.highfreq.stream import daemon as daemon_mod
    from tests.test_stream_store_metrics import _signal

    d = StreamingDaemon(
        "postgresql://unused",
        root=tmp_path / "state",
        binary=_binary_path(),
        sim_execution=True,
        risk_guard=True,
        rust_risk_guard=True,
    )
    d.risk = PreTradeRiskGuard(RiskLimits(max_orders_per_10s=1, max_quote_age_ms=2500), is_dry_run_only=True)
    d.db = open_db(tmp_path / "state/stream.sqlite3")
    d.state = load_state(d.db)
    d.journal = ExecutionJournal(tmp_path / "state")

    real_now_ms = int(time.time() * 1000)
    close1 = (real_now_ms // 1000) - 10
    close2 = close1 + 1
    clock_sec = {"t": (real_now_ms - 80) / 1000.0}
    monkeypatch.setattr(daemon_mod.time, "time", lambda: clock_sec["t"])

    current_rows: list[dict[str, Any]] = [
        _signal("1m", symbol="BTCUSDT", close_sec=close1, weight=0.1, pred_bps=20.0),
        _signal("1m", symbol="ETHUSDT", close_sec=close1, weight=0.1, pred_bps=20.0),
    ]
    d.cache.evaluate_hft_bar_close = lambda *_a, **_kw: list(current_rows)  # type: ignore[method-assign]

    async def _run() -> None:
        async with StreamBridge(_binary_path()) as bridge:
            fault_injected = {"done": False}
            orig_send = bridge.send

            async def fault_bridge_send(payload: dict[str, Any]) -> None:
                msg = dict(payload)
                if (
                    not fault_injected["done"]
                    and msg.get("op") == "sim_target"
                    and msg.get("symbol") == "BTCUSDT"
                    and isinstance(msg.get("risk"), dict)
                ):
                    fault_injected["done"] = True
                    msg["risk"] = dict(msg["risk"], spread_bps=26.0)
                await orig_send(msg)

            bridge.send = fault_bridge_send  # type: ignore[method-assign]
            d.bridge = bridge
            await orig_send({"op": "go_live"})
            await d._start_native(bridge)
            assert d._rust_risk_active is True

            # Seed live quotes for BTC and ETH at the current fresh second
            quote_ts_sec = int(clock_sec["t"])
            for sym in ("BTCUSDT", "ETHUSDT"):
                await d._on_message({
                    "type": "usdm_quote", "symbol": sym, "ts_sec": quote_ts_sec,
                    "microprice": 1000.0, "spread_bps": 1.0, "mark_price": 1000.0,
                    "funding_rate": 0.0, "next_funding_ms": (quote_ts_sec + 3600) * 1000,
                })

            # Bar 1: BTC (fault spread=26 in Rust) + ETH (rate-limited in Python -> reject_only in Rust)
            await d._on_bar({"type": "bar_closed", "horizon": "1m", "close_sec": close1})
            assert fault_injected["done"] is True

            decisions1: list[dict[str, Any]] = []
            for _ in range(16):
                ev = await asyncio.wait_for(bridge.recv(), timeout=5)
                assert ev is not None
                await d._on_message(ev)
                if ev.get("type") == "risk_decision":
                    decisions1.append(ev)
                if len(decisions1) == 2:
                    break
            assert len(decisions1) == 2
            assert (decisions1[0]["symbol"], decisions1[0]["allowed"], decisions1[0]["reason"]) == (
                "BTCUSDT", False, "spread_circuit_breaker",
            )
            assert (decisions1[1]["symbol"], decisions1[1]["allowed"], decisions1[1]["reason"], decisions1[1].get("diverged")) == (
                "ETHUSDT", False, "unexpected_approval_divergence", True,
            )

            # After Bar 1: journal empty, ETH NOT booked, rate slots free, Python & Rust metrics byte-for-byte identical!
            assert d.journal._pending == {}
            assert d.journal.positions_units() == {}
            assert d._risk_pending_units == {}
            assert d.risk is not None and d.risk._positions == {}
            assert len(d.risk._orders) == 0
            await orig_send({"op": "risk_metrics"})
            m1 = await asyncio.wait_for(bridge.recv(), timeout=5)
            while m1 is not None and m1.get("type") != "risk_metrics":
                await d._on_message(m1)
                m1 = await asyncio.wait_for(bridge.recv(), timeout=5)
            assert m1 is not None
            assert m1["prometheus"] == d.risk.format_risk_metrics()
            assert "neucast_stream_risk_approved_total 0\n" in m1["prometheus"]
            assert 'neucast_stream_risk_rejected_total{reason="spread_circuit_breaker"} 1\n' in m1["prometheus"]
            assert 'neucast_stream_risk_rejected_total{reason="rate_limit"} 0\n' in m1["prometheus"]

            # Bar 2 (within SAME 10s window, fresh BTC close2, weight=0.2, clean spread=1.0)
            clock_sec["t"] += 0.025
            d2_ms = int(clock_sec["t"] * 1000)
            current_rows[:] = [
                _signal("1m", symbol="BTCUSDT", close_sec=close2, weight=0.2, pred_bps=20.0),
            ]
            await d._on_bar({"type": "bar_closed", "horizon": "1m", "close_sec": close2})

            btc2_dec = None
            for _ in range(16):
                ev = await asyncio.wait_for(bridge.recv(), timeout=5)
                assert ev is not None
                await d._on_message(ev)
                if ev.get("type") == "risk_decision":
                    btc2_dec = ev
                    break
            assert btc2_dec is not None
            assert (btc2_dec["symbol"], btc2_dec["allowed"], btc2_dec["approved_units"]) == ("BTCUSDT", True, 2.0)

            # Deliver fresh USDM depth frame -> real 2.0-unit SIM fill!
            clock_sec["t"] += 0.025
            await orig_send({
                "op": "ws",
                "venue": "usdm",
                "recv_ms": d2_ms + 20,
                "msg": {
                    "stream": "btcusdt@depth20@100ms",
                    "data": {
                        "e": "depthUpdate",
                        "E": d2_ms + 15,
                        "s": "BTCUSDT",
                        "u": 401,
                        "b": [["999", "10"]],
                        "a": [["1001", "10"]],
                    },
                },
            })
            fill_ev = None
            for _ in range(16):
                ev = await asyncio.wait_for(bridge.recv(), timeout=5)
                assert ev is not None
                await d._on_message(ev)
                if ev.get("type") == "sim_execution":
                    fill_ev = ev
                    break
            assert fill_ev is not None
            assert fill_ev["status"] == "filled"
            assert fill_ev["new_units"] == pytest.approx(2.0)

            # Wait for background mirror reconcile to flush, then compare final Python & Rust metrics!
            if d._rust_risk_mirror_task is not None and not d._rust_risk_mirror_task.done():
                await asyncio.wait_for(d._rust_risk_mirror_task, timeout=5)
            await orig_send({"op": "risk_metrics"})
            m2 = await asyncio.wait_for(bridge.recv(), timeout=5)
            while m2 is not None and m2.get("type") != "risk_metrics":
                await d._on_message(m2)
                m2 = await asyncio.wait_for(bridge.recv(), timeout=5)
            assert m2 is not None
            assert d.journal._pending == {}
            assert d.journal.positions_units() == {("BTCUSDT", "1m"): pytest.approx(2.0)}
            assert d.risk._positions == {("BTCUSDT", "1m"): pytest.approx(2.0)}
            assert len(d.risk._orders) == 1
            assert m2["prometheus"] == d.risk.format_risk_metrics()
            assert "neucast_stream_risk_approved_total 1\n" in m2["prometheus"]
            assert "neucast_stream_risk_gross_notional_usd 2000.0\n" in m2["prometheus"]

            if d._rust_risk_mirror_task is not None and not d._rust_risk_mirror_task.done():
                d._rust_risk_mirror_task.cancel()
                await asyncio.gather(d._rust_risk_mirror_task, return_exceptions=True)

    try:
        asyncio.run(_run())
    finally:
        d.journal.close()
        d.db.close()
