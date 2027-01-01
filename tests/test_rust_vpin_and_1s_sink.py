"""Differential Python<->Rust RollingVPIN parity and RustIngestSink tests."""
from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
from typing import Any

import pytest

from app.highfreq.aggregator import Aggregator
from app.highfreq.futures_aggregator import FuturesAggregator
from app.highfreq.futures_l2_consumer import MarkPriceUpdate
from app.highfreq.l2_consumer import L2Snapshot, Trade
from app.highfreq.rust_ingest_sink import (
    SPOT_UPSERT_SQL,
    USDM_UPSERT_SQL,
    RustIngestSink,
    parse_second_bar,
    parse_second_bar_line,
)
from app.highfreq.stream.bridge import StreamBridge

ROOT = Path(__file__).resolve().parents[1]
RELEASE_BIN = ROOT / "rust/stream_core/target/release/stream-core"
DEBUG_BIN = ROOT / "rust/stream_core/target/debug/stream-core"


def _stream_binary() -> Path:
    if RELEASE_BIN.exists():
        return RELEASE_BIN
    if DEBUG_BIN.exists():
        return DEBUG_BIN
    pytest.skip("stream-core binary not built")


class _FakeConn:
    def __init__(self, calls: list[tuple[str, list[tuple[Any, ...]]]], *, fail_once: bool = False) -> None:
        self._calls = calls
        self._fail_once = fail_once
        self.failed = False

    async def executemany(self, sql: str, records: list[tuple[Any, ...]]) -> None:
        if self._fail_once and not self.failed:
            self.failed = True
            raise RuntimeError("transient db error")
        self._calls.append((sql, list(records)))


class _FakeAcquireCtx:
    def __init__(self, conn: _FakeConn) -> None:
        self._conn = conn

    async def __aenter__(self) -> _FakeConn:
        return self._conn

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


class _FakePool:
    def __init__(self, *, fail_once: bool = False) -> None:
        self.calls: list[tuple[str, list[tuple[Any, ...]]]] = []
        self._conn = _FakeConn(self.calls, fail_once=fail_once)
        self.closed = False

    def acquire(self) -> _FakeAcquireCtx:
        return _FakeAcquireCtx(self._conn)

    async def close(self) -> None:
        self.closed = True


def _ws_depth_cmd(venue: str, symbol: str, ev_ms: int, bid: float, ask: float) -> dict[str, Any]:
    if venue == "spot":
        data: dict[str, Any] = {
            "E": ev_ms,
            "bids": [[f"{bid:.4f}", "2.0"]],
            "asks": [[f"{ask:.4f}", "2.0"]],
        }
    else:
        data = {
            "E": ev_ms,
            "b": [[f"{bid:.4f}", "2.0"]],
            "a": [[f"{ask:.4f}", "2.0"]],
        }
    return {
        "op": "ws",
        "venue": venue,
        "recv_ms": ev_ms + 5,
        "msg": {"stream": f"{symbol.lower()}@depth20@100ms", "data": data},
    }


def _ws_trade_cmd(
    venue: str, symbol: str, ev_ms: int, price: float, qty: float, is_buyer_maker: bool,
) -> dict[str, Any]:
    return {
        "op": "ws",
        "venue": venue,
        "recv_ms": ev_ms + 5,
        "msg": {
            "stream": f"{symbol.lower()}@trade",
            "data": {
                "e": "trade",
                "E": ev_ms,
                "s": symbol,
                "p": repr(price),
                "q": repr(qty),
                "m": is_buyer_maker,
            },
        },
    }


def _ws_mark_cmd(
    symbol: str, ev_ms: int, mark_price: float, funding_rate: float, next_funding_ms: int,
) -> dict[str, Any]:
    return {
        "op": "ws",
        "venue": "usdm",
        "recv_ms": ev_ms + 5,
        "msg": {
            "stream": f"{symbol.lower()}@markPrice@1s",
            "data": {
                "e": "markPriceUpdate",
                "E": ev_ms,
                "s": symbol,
                "p": repr(mark_price),
                "r": repr(funding_rate),
                "T": next_funding_ms,
            },
        },
    }


def test_python_rust_differential_vpin_parity_strict_1e12() -> None:
    """Identical multi-second Spot + USDM streams must match Python RollingVPIN < 1e-12."""
    binary = _stream_binary()
    t0_sec = 1_700_000_000

    # Build a rich, adversarial event schedule covering:
    # 1. Balanced 50/50 flow on BTCUSDT & ETHUSDT
    # 2. One-sided toxic sweep on BTCUSDT Spot
    # 3. 1e18 corrupt volume spike + subsequent balanced recovery
    # 4. Out-of-order future trade arriving before older second closes (causality barrier)
    # 5. Late trade in closed second (must be dropped identically)
    # 6. Independent USDM BTCUSDT + BNBUSDT flow with mark/funding
    events: list[tuple[str, str, dict[str, Any]]] = []

    def add_snap(venue: str, sym: str, offset_ms: int, mid: float) -> None:
        events.append(("snap", venue, {"sym": sym, "ms": t0_sec * 1000 + offset_ms, "mid": mid}))

    def add_trade(
        venue: str, sym: str, offset_ms: int, price: float, qty: float, maker: bool,
    ) -> None:
        events.append((
            "trade",
            venue,
            {"sym": sym, "ms": t0_sec * 1000 + offset_ms, "price": price, "qty": qty, "maker": maker},
        ))

    def add_mark(sym: str, offset_ms: int, mp: float, fr: float, nf: int) -> None:
        events.append((
            "mark",
            "usdm",
            {"sym": sym, "ms": t0_sec * 1000 + offset_ms, "mp": mp, "fr": fr, "nf": nf},
        ))

    # Seconds 0..19: balanced flow on Spot BTC & ETH, plus USDM BTC & BNB
    add_mark("BTCUSDT", 100, 50_002.5, 0.00015, (t0_sec + 3600) * 1000)
    add_mark("BNBUSDT", 100, 500.25, -0.00005, (t0_sec + 3600) * 1000)
    for sec in range(20):
        base = sec * 1000
        add_snap("spot", "BTCUSDT", base + 100, 50_000.0 + sec * 0.5)
        add_snap("spot", "ETHUSDT", base + 120, 3_000.0 + sec * 0.1)
        add_snap("usdm", "BTCUSDT", base + 110, 50_002.0 + sec * 0.5)
        add_snap("usdm", "BNBUSDT", base + 130, 500.0)
        # Balanced trades within same second (sub-second timestamps)
        add_trade("spot", "BTCUSDT", base + 200, 50_000.0, 2.5, False)
        add_trade("spot", "BTCUSDT", base + 450, 50_000.0, 2.5, True)
        add_trade("spot", "ETHUSDT", base + 300, 3_000.0, 40.0, False)
        add_trade("spot", "ETHUSDT", base + 700, 3_000.0, 40.0, True)
        add_trade("usdm", "BTCUSDT", base + 250, 50_000.0, 3.0, False)
        add_trade("usdm", "BTCUSDT", base + 650, 50_000.0, 1.0, True)
        add_trade("usdm", "BNBUSDT", base + 350, 500.0, 300.0, True)

    # Second 20 & 21: causality barrier test — future sweep in sec 21 arrives BEFORE sec 20 closes
    # and BEFORE the balancing trade in sec 20!
    add_snap("spot", "BTCUSDT", 20_100, 50_020.0)
    add_trade("spot", "BTCUSDT", 20_200, 50_000.0, 2.5, False)  # +125k in sec 20
    add_trade("spot", "BTCUSDT", 21_050, 50_000.0, 30.0, False)  # +1.5M future sweep in sec 21!
    add_trade("spot", "BTCUSDT", 20_900, 50_000.0, 2.5, True)  # -125k balances sec 20
    add_snap("spot", "BTCUSDT", 21_200, 50_025.0)
    # Late trade for already-closed sec 20 (must be dropped by both Python & Rust)
    add_trade("spot", "BTCUSDT", 20_950, 50_000.0, 999.0, True)

    # Second 22: toxic 1e18 corrupt volume spike on Spot BTCUSDT, while ETHUSDT stays balanced
    add_snap("spot", "BTCUSDT", 22_100, 50_030.0)
    add_trade("spot", "BTCUSDT", 22_200, 1.0, 1e18, False)
    add_snap("spot", "ETHUSDT", 22_100, 3_005.0)
    add_trade("spot", "ETHUSDT", 22_300, 3_000.0, 100.0, False)
    add_trade("spot", "ETHUSDT", 22_600, 3_000.0, 100.0, True)

    # Seconds 23..45: post-spike balanced recovery on Spot BTCUSDT + ongoing USDM sweeps
    for sec in range(23, 46):
        base = sec * 1000
        add_snap("spot", "BTCUSDT", base + 100, 50_030.0)
        add_trade("spot", "BTCUSDT", base + 200, 50_000.0, 2.0, False)
        add_trade("spot", "BTCUSDT", base + 700, 50_000.0, 2.0, True)
        add_snap("usdm", "BTCUSDT", base + 150, 50_031.0)
        add_trade("usdm", "BTCUSDT", base + 300, 50_000.0, 6.0, True)
        add_snap("usdm", "BNBUSDT", base + 150, 500.0)
        add_trade("usdm", "BNBUSDT", base + 400, 500.0, 100.0, False)
        add_trade("usdm", "BNBUSDT", base + 800, 500.0, 100.0, True)

    async def _run_both() -> tuple[dict[tuple[str, str, int], Any], dict[tuple[str, str, int], dict[str, Any]]]:
        py_spot = Aggregator("postgresql://unused", ["BTCUSDT", "ETHUSDT", "BNBUSDT"], flush_batch_size=3600)
        py_usdm = FuturesAggregator("postgresql://unused", ["BTCUSDT", "ETHUSDT", "BNBUSDT"], flush_batch_size=3600)

        rust_bars: dict[tuple[str, str, int], dict[str, Any]] = {}

        async with StreamBridge(binary) as bridge:
            await bridge.send({"op": "go_live"})
            ready = await asyncio.wait_for(bridge.recv(), timeout=5.0)
            assert ready and ready["type"] == "ready"

            await bridge.send({"op": "emit_1s_rows", "enabled": True})
            ack = await asyncio.wait_for(bridge.recv(), timeout=5.0)
            assert ack == {"type": "emit_1s_ready", "enabled": True}

            for kind, venue, payload in events:
                if kind == "snap":
                    sym, ms, mid = payload["sym"], payload["ms"], payload["mid"]
                    snap = L2Snapshot(ms, ms, sym, bids=((mid - 0.5, 2.0),), asks=((mid + 0.5, 2.0),))
                    if venue == "spot":
                        await py_spot.on_snapshot(snap)
                    else:
                        await py_usdm.on_snapshot(snap)
                    await bridge.send(_ws_depth_cmd(venue, sym, ms, mid - 0.5, mid + 0.5))
                elif kind == "trade":
                    sym, ms, px, qty, maker = (
                        payload["sym"],
                        payload["ms"],
                        payload["price"],
                        payload["qty"],
                        payload["maker"],
                    )
                    tr = Trade(ms, ms, sym, px, qty, maker)
                    if venue == "spot":
                        await py_spot.on_trade(tr)
                    else:
                        await py_usdm.on_trade(tr)
                    await bridge.send(_ws_trade_cmd(venue, sym, ms, px, qty, maker))
                elif kind == "mark":
                    mp_upd = MarkPriceUpdate(
                        event_time_ms=payload["ms"],
                        local_recv_ms=payload["ms"],
                        symbol=payload["sym"],
                        mark_price=payload["mp"],
                        index_price=payload["mp"],
                        funding_rate=payload["fr"],
                        next_funding_ms=payload["nf"],
                    )
                    await py_usdm.on_mark_price(mp_upd)
                    await bridge.send(
                        _ws_mark_cmd(
                            payload["sym"],
                            payload["ms"],
                            payload["mp"],
                            payload["fr"],
                            payload["nf"],
                        )
                    )

            # Flush all in-flight seconds on both Python & Rust
            await py_spot.flush(include_inflight=True)
            await py_usdm.flush(include_inflight=True)
            await bridge.send({"op": "watermark", "now_ms": (t0_sec + 50) * 1000})
            # Sentinel command so we know all prior stdout events have been drained
            await bridge.send({"op": "emit_1s_rows", "enabled": False})

            while True:
                ev = await asyncio.wait_for(bridge.recv(), timeout=5.0)
                assert ev is not None
                if ev.get("type") == "emit_1s_ready" and ev.get("enabled") is False:
                    break
                if ev.get("type") == "second_bar":
                    key = (ev["venue"], ev["symbol"], ev["ts_sec"])
                    rust_bars[key] = ev

        py_rows: dict[tuple[str, str, int], Any] = {}
        for r in py_spot._pending_writes:
            py_rows[("spot", r.symbol, r.second_ms // 1000)] = r
        for r in py_usdm._pending_writes:
            py_rows[("usdm", r.symbol, r.second_ms // 1000)] = r
        return py_rows, rust_bars

    py_rows, rust_bars = asyncio.run(_run_both())
    assert len(py_rows) > 100
    assert set(py_rows) == set(rust_bars)

    max_vpin_diff = 0.0
    for key, py_row in sorted(py_rows.items()):
        rust_row = rust_bars[key]
        diff = abs(py_row.vpin - rust_row["vpin"])
        max_vpin_diff = max(max_vpin_diff, diff)
        assert diff < 1e-12, f"VPIN mismatch at {key}: py={py_row.vpin} rust={rust_row['vpin']} diff={diff}"
        assert abs(py_row.microprice - rust_row["microprice"]) < 1e-9
        assert abs(py_row.trade_imb - rust_row["trade_imb"]) < 1e-6
        assert py_row.n_updates == rust_row["n_updates"]
        if key[0] == "usdm":
            assert rust_row["mark_price"] == pytest.approx(py_row.mark_price)
            assert rust_row["funding_rate"] == pytest.approx(py_row.funding_rate)
            assert rust_row["next_funding_ms"] == py_row.next_funding_ms
        else:
            assert "mark_price" not in rust_row
            assert "funding_rate" not in rust_row
            assert "next_funding_ms" not in rust_row

    # Verify non-trivial VPIN transitions actually occurred
    btc_spot_sec19 = rust_bars[("spot", "BTCUSDT", t0_sec + 19)]["vpin"]
    btc_spot_sec20 = rust_bars[("spot", "BTCUSDT", t0_sec + 20)]["vpin"]
    btc_spot_sec21 = rust_bars[("spot", "BTCUSDT", t0_sec + 21)]["vpin"]
    btc_spot_sec22 = rust_bars[("spot", "BTCUSDT", t0_sec + 22)]["vpin"]
    assert btc_spot_sec20 < 0.15  # Causality barrier: future sec 21 sweep did NOT leak into sec 20
    assert btc_spot_sec20 <= btc_spot_sec19 + 0.05
    assert btc_spot_sec21 > btc_spot_sec20 + 0.05  # Sec 21 sweep reflected on sec 21
    assert btc_spot_sec22 == 1.0  # 1e18 spike saturates VPIN to 1.0
    assert max_vpin_diff < 1e-12


def test_rust_ingest_sink_validation_rejects_malformed_events() -> None:
    valid_spot = {
        "type": "second_bar",
        "venue": "spot",
        "symbol": "BTCUSDT",
        "ts_sec": 1_700_000_001,
        "ofi": 1.25,
        "microprice": 50_000.5,
        "depth_imb": 0.12,
        "spread_bps": 0.2,
        "trade_imb": -0.5,
        "vpin": 0.35,
        "n_updates": 10,
    }
    row = parse_second_bar(valid_spot)
    assert row is not None
    assert row.to_spot_record() == (
        1_700_000_001.0, "BTCUSDT", 1.25, 50_000.5, 0.12, 0.2, -0.5, 0.35, 10, 0,
    )

    bad_cases = [
        {**valid_spot, "type": "usdm_quote"},
        {**valid_spot, "venue": "coinm"},
        {**valid_spot, "symbol": "DOGEUSDT"},
        {**valid_spot, "ts_sec": True},
        {**valid_spot, "ts_sec": -1},
        {**valid_spot, "microprice": 0.0},
        {**valid_spot, "microprice": float("nan")},
        {**valid_spot, "microprice": True},
        {**valid_spot, "ofi": float("inf")},
        {**valid_spot, "vpin": -0.01},
        {**valid_spot, "vpin": 1.01},
        {**valid_spot, "vpin": float("nan")},
        {**valid_spot, "vpin": False},
        {**valid_spot, "spread_bps": -0.1},
        {**valid_spot, "spread_bps": 10_000.0},
        {**valid_spot, "n_updates": 0},
        {**valid_spot, "n_updates": True},
        {**valid_spot, "venue": "usdm", "mark_price": float("nan")},
        {**valid_spot, "venue": "usdm", "mark_price": 0.0},
        {**valid_spot, "venue": "usdm", "funding_rate": True},
        {**valid_spot, "venue": "usdm", "next_funding_ms": True},
        {**valid_spot, "venue": "usdm", "next_funding_ms": -5},
    ]
    for bad in bad_cases:
        assert parse_second_bar(bad) is None, f"expected rejection for {bad!r}"

    assert parse_second_bar_line("not-json") is None
    assert parse_second_bar_line("") is None
    assert parse_second_bar_line(json.dumps(valid_spot)) == row


def test_rust_ingest_sink_batches_upserts_retries_and_flushes_on_shutdown() -> None:
    pool = _FakePool(fail_once=True)
    sink = RustIngestSink(pool=pool, flush_batch=2, flush_interval_sec=60.0)

    def _spot(ts: int, vpin: float) -> dict[str, Any]:
        return {
            "type": "second_bar",
            "venue": "spot",
            "symbol": "BTCUSDT",
            "ts_sec": ts,
            "ofi": 0.5,
            "microprice": 50_000.5,
            "depth_imb": 0.1,
            "spread_bps": 0.2,
            "trade_imb": 1.0,
            "vpin": vpin,
            "n_updates": 4,
        }

    def _usdm(ts: int, mp: float | None = 50_001.0) -> dict[str, Any]:
        ev: dict[str, Any] = {
            "type": "second_bar",
            "venue": "usdm",
            "symbol": "ETHUSDT",
            "ts_sec": ts,
            "ofi": -0.25,
            "microprice": 3_000.5,
            "depth_imb": -0.05,
            "spread_bps": 0.3,
            "trade_imb": -2.0,
            "vpin": 0.75,
            "n_updates": 6,
        }
        if mp is not None:
            ev["mark_price"] = mp
            ev["funding_rate"] = 0.0001
            ev["next_funding_ms"] = 1_700_028_800_000
        return ev

    async def _run() -> None:
        # Non-second_bar events ignored, malformed second_bar dropped
        assert await sink.handle_event({"type": "usdm_quote", "symbol": "BTCUSDT"}) is False
        assert await sink.handle_event({"type": "second_bar", "venue": "spot", "symbol": "BTCUSDT", "vpin": True}) is False
        assert await sink.handle_line("{bad-json") is False
        assert sink.events_ignored == 1
        assert sink.events_dropped_invalid == 2

        # 2 spot rows trigger batch flush -> first attempt fails transiently, rows retained!
        assert await sink.handle_event(_spot(1_700_000_001, 0.1)) is True
        assert sink.pending_spot == 1
        assert await sink.handle_event(_spot(1_700_000_002, 0.2)) is True
        assert sink.flush_failures == 1
        assert sink.pending_spot == 2
        assert sink.spot_rows_written == 0

        # Next spot row triggers flush -> succeeds with all 3 retained rows!
        assert await sink.handle_event(_spot(1_700_000_003, 0.3)) is True
        assert sink.pending_spot == 0
        assert sink.spot_rows_written == 3

        # 1 USDM row stays buffered until close() final flush
        assert await sink.handle_event(_usdm(1_700_000_001)) is True
        assert sink.pending_usdm == 1
        assert sink.usdm_rows_written == 0

        # Graceful shutdown flushes remaining USDM row (and does not close externally-owned pool)
        await sink.close()
        assert sink.pending_usdm == 0
        assert sink.usdm_rows_written == 1
        assert pool.closed is False

    asyncio.run(_run())

    assert len(pool.calls) == 2
    spot_sql, spot_recs = pool.calls[0]
    usdm_sql, usdm_recs = pool.calls[1]
    assert spot_sql == SPOT_UPSERT_SQL
    assert "INSERT INTO highfreq_ofi_1s" in spot_sql
    assert "ON CONFLICT (ts, symbol) DO UPDATE" in spot_sql
    assert len(spot_recs) == 3
    assert len(spot_recs[0]) == 10
    assert spot_recs[0] == (1_700_000_001.0, "BTCUSDT", 0.5, 50_000.5, 0.1, 0.2, 1.0, 0.1, 4, 0)

    assert usdm_sql == USDM_UPSERT_SQL
    assert "INSERT INTO highfreq_futures_ofi_1s" in usdm_sql
    assert "ON CONFLICT (ts, symbol) DO UPDATE" in usdm_sql
    assert len(usdm_recs) == 1
    assert len(usdm_recs[0]) == 13
    assert usdm_recs[0] == (
        1_700_000_001.0, "ETHUSDT", -0.25, 3_000.5, -0.05, 0.3, -2.0, 0.75, 6, 0,
        50_001.0, 0.0001, 1_700_028_800_000,
    )


def test_end_to_end_rust_binary_to_rust_ingest_sink() -> None:
    """Compiled stream-core emits Spot + USDM second_bar lines consumed end-to-end by RustIngestSink."""
    binary = _stream_binary()
    pool = _FakePool()
    sink = RustIngestSink(pool=pool, flush_batch=2, flush_interval_sec=60.0)
    t0 = 1_700_001_000

    async def _run() -> None:
        async with StreamBridge(binary) as bridge:
            await bridge.send({"op": "go_live"})
            assert (await asyncio.wait_for(bridge.recv(), timeout=5.0))["type"] == "ready"
            await bridge.send({"op": "emit_1s_rows", "enabled": True})
            assert await asyncio.wait_for(bridge.recv(), timeout=5.0) == {
                "type": "emit_1s_ready", "enabled": True,
            }

            await bridge.send(_ws_mark_cmd("BTCUSDT", t0 * 1000 + 50, 50_005.0, 0.0001, (t0 + 3600) * 1000))
            for sec in range(3):
                ms = (t0 + sec) * 1000 + 100
                await bridge.send(_ws_depth_cmd("spot", "BTCUSDT", ms, 49_999.5, 50_000.5))
                await bridge.send(_ws_trade_cmd("spot", "BTCUSDT", ms + 50, 50_000.0, 10.0, False))
                await bridge.send(_ws_depth_cmd("usdm", "BTCUSDT", ms, 50_004.5, 50_005.5))
                await bridge.send(_ws_trade_cmd("usdm", "BTCUSDT", ms + 50, 50_005.0, 5.0, True))
            await bridge.send({"op": "watermark", "now_ms": (t0 + 5) * 1000})
            await bridge.send({"op": "emit_1s_rows", "enabled": False})

            while True:
                ev = await asyncio.wait_for(bridge.recv(), timeout=5.0)
                assert ev is not None
                if ev.get("type") == "emit_1s_ready" and ev.get("enabled") is False:
                    break
                await sink.handle_event(ev)

        await sink.close()

    asyncio.run(_run())
    assert sink.spot_rows_written == 3
    assert sink.usdm_rows_written == 3
    assert sink.events_dropped_invalid == 0
    spot_recs = [r for sql, recs in pool.calls if sql == SPOT_UPSERT_SQL for r in recs]
    usdm_recs = [r for sql, recs in pool.calls if sql == USDM_UPSERT_SQL for r in recs]
    assert [r[0] for r in spot_recs] == [float(t0), float(t0 + 1), float(t0 + 2)]
    assert [r[0] for r in usdm_recs] == [float(t0), float(t0 + 1), float(t0 + 2)]
    assert all(0.0 <= r[7] <= 1.0 and math.isfinite(r[7]) for r in spot_recs + usdm_recs)
    # 10 BTC * $50k = $500k/s one-sided buys: adaptive target grows across secs 0..2 -> 4/5 = 0.8
    assert spot_recs[-1][7] == pytest.approx(0.8)
    assert usdm_recs[-1][10] == pytest.approx(50_005.0)


def test_rust_ingest_sink_adversarial_nested_json_and_huge_ints() -> None:
    """B1/B2 regressions: deeply nested JSON, 10**400 ints, and PG int8/timestamptz bounds."""
    nested = "[" * 5000 + "]" * 5000
    assert parse_second_bar_line(nested) is None

    # Huge integer JSON literal (>4300 digits triggers ValueError on Python 3.11+ and OverflowError in float())
    huge_literal = '{"type":"second_bar","venue":"spot","symbol":"BTCUSDT","ts_sec":' + ("1" + "0" * 5000) + "}"
    assert parse_second_bar_line(huge_literal) is None

    valid_spot = {
        "type": "second_bar",
        "venue": "spot",
        "symbol": "BTCUSDT",
        "ts_sec": 1_700_000_001,
        "ofi": 1.0,
        "microprice": 50_000.0,
        "depth_imb": 0.1,
        "spread_bps": 0.2,
        "trade_imb": 0.5,
        "vpin": 0.25,
        "n_updates": 4,
    }
    valid_usdm = {
        **valid_spot,
        "venue": "usdm",
        "mark_price": 50_001.0,
        "funding_rate": 0.0001,
        "next_funding_ms": 1_700_028_800_000,
    }

    # 10**400 in every float field and integer field must cleanly return None (never OverflowError)
    for field in ("ofi", "microprice", "depth_imb", "spread_bps", "trade_imb", "vpin", "ts_sec"):
        assert parse_second_bar({**valid_spot, field: 10**400}) is None
    for field in ("mark_price", "funding_rate", "next_funding_ms"):
        assert parse_second_bar({**valid_usdm, field: 10**400}) is None

    # Out-of-range Postgres TIMESTAMPTZ (ts_sec) and BIGINT (next_funding_ms)
    assert parse_second_bar({**valid_spot, "ts_sec": 1 << 63}) is None
    assert parse_second_bar({**valid_spot, "ts_sec": 253_402_300_800}) is None
    assert parse_second_bar({**valid_usdm, "next_funding_ms": 1 << 63}) is None

    # Exact upper boundaries are accepted and convertible without error
    at_max_ts = parse_second_bar({**valid_spot, "ts_sec": 253_402_300_799})
    assert at_max_ts is not None
    assert math.isfinite(at_max_ts.to_spot_record()[0])
    at_max_nf = parse_second_bar({**valid_usdm, "next_funding_ms": (1 << 63) - 1})
    assert at_max_nf is not None
    assert at_max_nf.to_usdm_record()[12] == (1 << 63) - 1

    # Sink handle_line must survive deeply nested JSON and huge-int lines without raising
    pool = _FakePool()
    sink = RustIngestSink(pool=pool, flush_batch=2)

    async def _run() -> None:
        assert await sink.handle_line(nested) is False
        assert await sink.handle_line(huge_literal) is False
        assert await sink.handle_event({**valid_spot, "ofi": 10**400}) is False
        assert await sink.handle_event({**valid_usdm, "next_funding_ms": 1 << 63}) is False
        assert sink.events_dropped_invalid == 4
        # Subsequent valid row still flushes cleanly
        assert await sink.handle_event(valid_spot) is True
        await sink.close()

    asyncio.run(_run())
    assert sink.spot_rows_written == 1


def test_python_rust_vpin_parity_after_multisecond_gap_and_1e18_spike() -> None:
    """B3 regression: elapsed=100 multi-second gap + 1e18 spike must keep exact 0.0 VPIN diff."""
    binary = _stream_binary()
    t0_sec = 1_750_000_000

    async def _run() -> tuple[dict[int, float], dict[int, float]]:
        py_spot = Aggregator("postgresql://unused", ["BTCUSDT", "ETHUSDT", "BNBUSDT"], flush_batch_size=3600)
        rust_vpin: dict[int, float] = {}

        async with StreamBridge(binary) as bridge:
            await bridge.send({"op": "go_live"})
            assert (await asyncio.wait_for(bridge.recv(), timeout=5.0))["type"] == "ready"
            await bridge.send({"op": "emit_1s_rows", "enabled": True})
            assert await asyncio.wait_for(bridge.recv(), timeout=5.0) == {
                "type": "emit_1s_ready", "enabled": True,
            }

            async def step(sec_off: int, trades: list[tuple[float, float, bool]]) -> None:
                ms = (t0_sec + sec_off) * 1000 + 100
                snap = L2Snapshot(ms, ms, "BTCUSDT", bids=((49_999.5, 2.0),), asks=((50_000.5, 2.0),))
                await py_spot.on_snapshot(snap)
                await bridge.send(_ws_depth_cmd("spot", "BTCUSDT", ms, 49_999.5, 50_000.5))
                for idx, (px, qty, maker) in enumerate(trades):
                    tms = ms + 50 + idx * 10
                    await py_spot.on_trade(Trade(tms, tms, "BTCUSDT", px, qty, maker))
                    await bridge.send(_ws_trade_cmd("spot", "BTCUSDT", tms, px, qty, maker))

            # Initial flow at t=0
            await step(0, [(50_000.0, 4.0, False), (50_000.0, 2.0, True)])
            # Exact elapsed = 100 second gap -> triggers decay ** 99 -> followed by 1e18 spike!
            await step(100, [(1.0, 1e18, False)])
            # Follow-up balanced trades across several seconds (reveals any remainder/capacity drift!)
            for sec_off in range(101, 115):
                await step(sec_off, [(50_000.0, 2.0, True), (50_000.0, 2.0, False)])
            # Second multi-second gap (elapsed = 257) + another 1e18 sweep + recovery
            await step(371, [(1.0, 1e18, True)])
            for sec_off in range(372, 382):
                await step(sec_off, [(50_000.0, 1.5, False), (50_000.0, 1.5, True)])

            await py_spot.flush(include_inflight=True)
            await bridge.send({"op": "watermark", "now_ms": (t0_sec + 390) * 1000})
            await bridge.send({"op": "emit_1s_rows", "enabled": False})

            while True:
                ev = await asyncio.wait_for(bridge.recv(), timeout=5.0)
                assert ev is not None
                if ev.get("type") == "emit_1s_ready" and ev.get("enabled") is False:
                    break
                if ev.get("type") == "second_bar" and ev["venue"] == "spot" and ev["symbol"] == "BTCUSDT":
                    rust_vpin[ev["ts_sec"]] = ev["vpin"]

        py_vpin = {r.second_ms // 1000: r.vpin for r in py_spot._pending_writes}
        return py_vpin, rust_vpin

    py_vpin, rust_vpin = asyncio.run(_run())
    assert len(py_vpin) == 27
    assert set(py_vpin) == set(rust_vpin)
    max_diff = max(abs(py_vpin[ts] - rust_vpin[ts]) for ts in py_vpin)
    assert max_diff == 0.0
