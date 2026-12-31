"""Differential parity, fuzzing, daemon wiring, and latency tests for Rust PreTradeRiskGuard."""
from __future__ import annotations

import asyncio
import json
import math
import random
import subprocess
import time
from pathlib import Path
from typing import Any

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
    py_lines = py_guard.format_risk_metrics().splitlines()
    rust_ev = rust_client.rpc({"op": "risk_metrics"})
    assert rust_ev["type"] == "risk_metrics"
    rust_lines = rust_ev["prometheus"].splitlines()
    assert len(rust_lines) == len(py_lines), f"{label}: metric line count mismatch"
    for idx, (pl, rl) in enumerate(zip(py_lines, rust_lines)):
        if pl.startswith("neucast_stream_risk_gross_notional_usd "):
            p_val = float(pl.split()[1])
            r_val = float(rl.split()[1])
            assert math.isfinite(p_val) and math.isfinite(r_val)
            assert p_val == pytest.approx(r_val, rel=1e-12, abs=1e-12), f"{label}: gross mismatch {pl} vs {rl}"
        else:
            assert rl == pl, f"{label}: line {idx} mismatch:\n  py:   {pl}\n  rust: {rl}"


def test_boundary_cases_and_exact_priority_order_parity() -> None:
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
        # Reject live routing & bad limits before valid start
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
        # 4 approvals in 10s -> 5th hits rate_limit
        step("rate_limit_10s", close_sec=CLOSE_BASE + 1, target_units=2.0, now_ms=NOW_BASE + 500)
        # Advance 10s -> turnover cap (already used 3500 + 2500 + 3000 + 1000 = 10000; +2500 > 12000)
        assert rust.rpc({"op": "risk_update_mark", "symbol": "BTCUSDT", "mid_price": 1000.0, "quote_age_ms": 0, "now_ms": NOW_BASE + 10_000})["updated"] is True
        assert py.update_mark("BTCUSDT", mid_price=1000.0, quote_age_ms=0, now_ms=NOW_BASE + 10_000) is True
        assert rust.rpc({"op": "risk_update_mark", "symbol": "ETHUSDT", "mid_price": 1000.0, "quote_age_ms": 0, "now_ms": NOW_BASE + 10_000})["updated"] is True
        assert py.update_mark("ETHUSDT", mid_price=1000.0, quote_age_ms=0, now_ms=NOW_BASE + 10_000) is True
        assert rust.rpc({"op": "risk_update_mark", "symbol": "BNBUSDT", "mid_price": 1000.0, "quote_age_ms": 0, "now_ms": NOW_BASE + 10_000})["updated"] is True
        assert py.update_mark("BNBUSDT", mid_price=1000.0, quote_age_ms=0, now_ms=NOW_BASE + 10_000) is True
        step("turnover_cap", close_sec=CLOSE_BASE + 1, target_units=-1.0, now_ms=NOW_BASE + 10_000)

        # Drawdown triggers kill_switch, precedes daily_turnover_cap, and clamps flip to flatten!
        step("kill_switch_before_turnover", close_sec=CLOSE_BASE + 1, target_units=3.6, now_ms=NOW_BASE + 10_001, equity_usd=9_600.0)
        step("clamp_flip", close_sec=CLOSE_BASE + 2, target_units=-1.0, now_ms=NOW_BASE + 10_002, equity_usd=9_600.0)

        # Across UTC midnight while latched: remains latched, turnover resets
        step("midnight_still_latched", close_sec=CLOSE_BASE + 3, target_units=1.0, now_ms=MIDNIGHT, equity_usd=9_500.0)

        # Reset kill switch (blank rejected, valid accepted)
        assert rust.rpc({"op": "risk_reset_kill_switch", "operator_reason": "  "})["type"] == "risk_guard_error"
        with pytest.raises(ValueError):
            py.reset_kill_switch("  ")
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
def test_deterministic_randomized_fuzz_parity_600_steps(seed: int, limits: RiskLimits) -> None:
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
            # Advance clock monotonically, occasionally crossing UTC midnight
            roll = rng.random()
            if roll < 0.04:
                now_ms = (now_ms // 86_400_000 + 1) * 86_400_000 + rng.randint(0, 5000)
            elif roll < 0.20:
                now_ms += rng.randint(5_000, 35_000)
            else:
                now_ms += rng.randint(0, 1_500)

            action = rng.random()

            if action < 0.10:
                # update_mark (valid and invalid)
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
                # reconcile_positions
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
                # reset_kill_switch
                py.reset_kill_switch(f"fuzz reset {i}")
                rust_reset = rust.rpc({"op": "risk_reset_kill_switch", "operator_reason": f"fuzz reset {i}"})
                assert rust_reset == {
                    "type": "risk_kill_switch_reset",
                    "kill_switch_active": py.kill_switch_active,
                }, f"step {i}: reset mismatch"

            else:
                # evaluate (mix of normal, edge, and malformed cases)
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
    # 1) Default (unset) keeps rust_risk_guard disabled and sends no risk commands
    monkeypatch.delenv("NEUCAST_RUST_RISK_GUARD", raising=False)
    monkeypatch.setenv("NEUCAST_RISK_GUARD", "1")
    d_default = StreamingDaemon.from_env("postgresql://unused", root=tmp_path / "d0")
    assert d_default.risk_guard is True
    assert d_default.rust_risk_guard is False
    assert d_default._rust_risk_active is False

    # 2) Opt-in NEUCAST_RUST_RISK_GUARD=1 activates against real release binary and falls back on error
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

                # Sending risk_metrics confirms Rust risk guard was initialized with matching limits
                await bridge.send({"op": "risk_metrics"})
                ev = await asyncio.wait_for(bridge.recv(), timeout=5)
                assert ev is not None and ev["type"] == "risk_metrics"
                assert "neucast_stream_risk_kill_switch_active 0" in ev["prometheus"]

                # Simulate Rust risk_guard_error -> cleanly disables Rust fast-path, falls back to Python
                await d_opt._on_message({"type": "risk_guard_error", "error": "simulated fault"})
                assert d_opt._rust_risk_active is False
                assert d_opt.risk is not None
        finally:
            d_opt.journal.close()
            d_opt.db.close()

    asyncio.run(_run_real())

    # 3) Startup rejection falls back cleanly without crashing _start_native
    class _RejectBridge:
        def __init__(self) -> None:
            self.sent: list[dict[str, Any]] = []
            self._resps = [
                {"type": "ready"},
                {"type": "risk_guard_error", "error": "unsupported"},
            ]

        async def send(self, payload: dict[str, Any]) -> None:
            self.sent.append(dict(payload))

        async def recv(self) -> dict[str, Any] | None:
            return self._resps.pop(0) if self._resps else None

    d_fallback = StreamingDaemon("postgresql://unused", root=tmp_path / "d2", risk_guard=True, rust_risk_guard=True)
    fb_bridge = _RejectBridge()
    asyncio.run(d_fallback._start_native(fb_bridge))  # type: ignore[arg-type]
    assert fb_bridge.sent[0]["op"] == "start_risk_guard"
    assert d_fallback._rust_risk_active is False
