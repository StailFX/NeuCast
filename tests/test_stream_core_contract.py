from __future__ import annotations

import asyncio
import functools
import json
import os
import queue
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from app.highfreq.aggregator import Aggregator
from app.highfreq.feature_pipeline_hybrid import build_hybrid_microstructure_features
from app.highfreq.futures_aggregator import FuturesAggregator
from app.highfreq.futures_l2_consumer import FuturesL2Consumer
from app.highfreq.l2_consumer import L2Consumer
from app.highfreq.portable_ml_bundle import aggregate_seconds_to_closed_bars
from app.highfreq.stream.toxicity import _scores, live_toxicity

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "rust" / "stream_core" / "Cargo.toml"

CLOSED_BAR_FIELDS = (
    "bucket_sec",
    "n_sec",
    "microprice_open",
    "microprice_high",
    "microprice_low",
    "microprice_close",
    "ofi_sum",
    "ofi_mean",
    "depth_imb_last",
    "depth_imb_mean",
    "trade_imb_sum",
    "trade_imb_abs_sum",
    "spread_bps_mean",
    "n_updates_sum",
)


@functools.lru_cache(maxsize=1)
def _binary() -> Path:
    cargo = shutil.which("cargo")
    if cargo is None:
        pytest.skip("cargo is not installed")
    subprocess.run(
        [cargo, "build", "--locked", "--manifest-path", str(MANIFEST)],
        cwd=ROOT,
        check=True,
    )
    target = ROOT / "rust" / "stream_core" / "target" / "debug" / "stream-core"
    if os.name == "nt":
        target = target.with_suffix(".exe")
    return target


def _run_jsonl(lines: list[str]) -> list[dict[str, Any]]:
    proc = subprocess.run(
        [str(_binary())],
        input="".join(line if line.endswith("\n") else line + "\n" for line in lines),
        text=True,
        capture_output=True,
        cwd=ROOT,
        check=True,
    )
    return [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]


def _run_ops(ops: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return _run_jsonl([json.dumps(op, separators=(",", ":")) for op in ops])


def _make_20_levels(best_bid: float, best_ask: float, rng: np.random.Generator) -> tuple[list[list[str]], list[list[str]]]:
    bids = [
        [f"{best_bid - i * 0.5:.2f}", f"{float(rng.uniform(0.2, 5.0)):.4f}"]
        for i in range(20)
    ]
    asks = [
        [f"{best_ask + i * 0.5:.2f}", f"{float(rng.uniform(0.2, 5.0)):.4f}"]
        for i in range(20)
    ]
    return bids, asks


def test_frame_and_1s_bucket_parity_against_ofi_features_and_futures_aggregator() -> None:
    rng = np.random.default_rng(20261229)
    agg = FuturesAggregator(
        database_url="postgres://stub",
        symbols=["BTCUSDT", "ETHUSDT", "BNBUSDT"],
        flush_batch_size=10_000,
        max_pending_rows=20_000,
    )

    ops: list[dict[str, Any]] = [{"op": "go_live"}]

    async def feed_usdm(recv_ms: int, msg: dict[str, Any]) -> None:
        ops.append({"op": "ws", "venue": "usdm", "recv_ms": recv_ms, "msg": msg})
        stream = msg.get("stream", "")
        data = msg.get("data") or msg
        if "@markPrice" in stream or data.get("e") == "markPriceUpdate":
            mp = FuturesL2Consumer._parse_mark_price(data, recv_ms)
            if mp is not None:
                await agg.on_mark_price(mp)
        elif "@depth" in stream or ("b" in data and "a" in data) or ("bids" in data and "asks" in data):
            snap = FuturesL2Consumer._parse_snapshot(data, stream, recv_ms)
            if snap is not None:
                await agg.on_snapshot(snap)
        elif "@trade" in stream or data.get("e") == "trade":
            tr = FuturesL2Consumer._parse_trade(data, recv_ms)
            if tr is not None:
                await agg.on_trade(tr)

    async def scenario() -> None:
        base_ms = 1_700_000_000_000
        # 1) Second 0: trade-only bucket (must be dropped by both!)
        await feed_usdm(
            base_ms + 200,
            {
                "stream": "btcusdt@trade",
                "data": {"e": "trade", "E": base_ms + 150, "s": "BTCUSDT", "p": "50000.00", "q": "1.25", "m": False},
            },
        )
        # 2) Second 1: unmarked 20-level USDM depth frames + trades
        for sub_ms in (100, 350, 700):
            bids, asks = _make_20_levels(50_000.0 + sub_ms * 0.01, 50_000.5 + sub_ms * 0.01, rng)
            await feed_usdm(
                base_ms + 1000 + sub_ms + 5,
                {
                    "stream": "btcusdt@depth20@100ms",
                    "data": {"e": "depthUpdate", "E": base_ms + 1000 + sub_ms, "s": "BTCUSDT", "b": bids, "a": asks},
                },
            )
        await feed_usdm(
            base_ms + 1500,
            {
                "stream": "btcusdt@trade",
                "data": {"e": "trade", "E": base_ms + 1450, "s": "BTCUSDT", "p": "50001.00", "q": "0.75", "m": True},
            },
        )

        # 3) Mark price update arrives before second 1 is flushed by second 2!
        #Wait: feed second 2 frame BEFORE mark so second 1 has None mark, then send mark!
        bids2, asks2 = _make_20_levels(50_005.0, 50_006.0, rng)
        await feed_usdm(
            base_ms + 2105,
            {
                "stream": "btcusdt@depth20@100ms",
                "data": {"e": "depthUpdate", "E": base_ms + 2100, "s": "BTCUSDT", "b": bids2, "a": asks2},
            },
        )
        # Late frame in second 0 (must be dropped by both)
        bids_late, asks_late = _make_20_levels(49_900.0, 49_901.0, rng)
        await feed_usdm(
            base_ms + 2200,
            {
                "stream": "btcusdt@depth20@100ms",
                "data": {"e": "depthUpdate", "E": base_ms + 900, "s": "BTCUSDT", "b": bids_late, "a": asks_late},
            },
        )
        # Mark frame via WS @markPrice@1s with negative funding
        await feed_usdm(
            base_ms + 2300,
            {
                "stream": "btcusdt@markPrice@1s",
                "data": {
                    "e": "markPriceUpdate",
                    "E": base_ms + 2250,
                    "s": "BTCUSDT",
                    "p": "50005.75",
                    "i": "50004.00",
                    "r": "-0.00012500",
                    "T": base_ms + 28_800_000,
                },
            },
        )
        # Second depth frame in second 2
        bids2b, asks2b = _make_20_levels(50_005.5, 50_006.0, rng)
        await feed_usdm(
            base_ms + 2605,
            {
                "stream": "btcusdt@depth20@100ms",
                "data": {"e": "depthUpdate", "E": base_ms + 2600, "s": "BTCUSDT", "b": bids2b, "a": asks2b},
            },
        )
        # 4) Gap > 5000ms (at +8000ms, gap = 5400ms > 5000ms -> resets OFI prev_snap!)
        bids8, asks8 = _make_20_levels(50_020.0, 50_021.5, rng)
        await feed_usdm(
            base_ms + 8010,
            {
                "stream": "btcusdt@depth20@100ms",
                "data": {"e": "depthUpdate", "E": base_ms + 8000, "s": "BTCUSDT", "b": bids8, "a": asks8},
            },
        )

    asyncio.run(scenario())
    # Flush final in-flight second (+8000ms) in both Python and Rust
    for key in sorted(list(agg._buckets.keys())):
        agg._queue_bucket_if_valid(agg._buckets.pop(key), agg._jitter.pop(key, (0, 0)))
    ops.append({"op": "watermark", "now_ms": 1_700_000_009_250})

    events = _run_ops(ops)
    assert events[0] == {"type": "ready", "bars_1m": 0, "bars_5m": 0, "bars_15m": 0}
    quotes = [e for e in events if e["type"] == "usdm_quote"]
    py_rows = list(agg._pending_writes)

    assert len(quotes) == len(py_rows) == 3
    assert quotes[0]["mark_price"] is None
    assert quotes[1]["mark_price"] == pytest.approx(50_005.75, abs=1e-12)
    assert quotes[1]["funding_rate"] == pytest.approx(-0.000125, abs=1e-12)
    for q, r in zip(quotes, py_rows):
        assert q["symbol"] == r.symbol
        assert q["ts_sec"] == r.second_ms // 1000
        assert q["n_updates"] == r.n_updates
        assert abs(q["microprice"] - r.microprice) < 1e-12
        assert abs(q["spread_bps"] - r.spread_bps) < 1e-12
        assert q["mark_price"] == r.mark_price
        assert q["funding_rate"] == r.funding_rate
        assert q["next_funding_ms"] == r.next_funding_ms


def _check_vectors(event):
    assert event["feature_schema"] == 1
    assert type(event["feature_ns"]) is int and event["feature_ns"] >= 0
    frames = {sym: pd.DataFrame(bars) for sym, bars in event["bars"].items()}
    assert set(event["features"]) == set(frames)
    assert set(event["toxicity"]) == set(frames)
    for sym, rows in event["bars"].items():
        assert event["toxicity"][sym] is live_toxicity(rows, event["bucket_sec"], event["bar_minutes"] * 60)
    for frame in frames.values():
        frame["minute"] = pd.to_datetime(frame["bucket_sec"], unit="s", utc=True)
    for sym, frame in frames.items():
        peers = {s: f for s, f in frames.items() if s != sym}
        expected = build_hybrid_microstructure_features(frame, peer_bars=peers).iloc[-1]
        assert len(expected) == 40
        np.testing.assert_allclose(event["features"][sym], expected.to_numpy(),
                                   atol=1e-9, rtol=0, err_msg=f"{sym} {event['horizon']}")


def test_native_toxicity_randomized_rolling_rings_and_near_ties() -> None:
    rng = np.random.default_rng(20261230)
    lines = ['{"op":"go_live"}']
    # Two randomized books, including a long flat run. Quadratic bid size
    # on the third book gives a linear OFI ramp whose scores nearly tie.
    for minute in range(220):
        size = 1 + minute * (minute + 1) * 0.0025
        for offset in range(60):
            ts = (minute * 60 + offset) * 1000
            for sym in ("BTCUSDT", "ETHUSDT", "BNBUSDT"):
                if sym == "BNBUSDT":
                    mid, width, qty = 100, 1, size
                elif sym == "ETHUSDT" and 70 <= minute < 150:
                    mid, width, qty = 100, 1, 2
                else:
                    mid, width, qty = rng.uniform([98, 0.0001, 1], [102, 0.1, 10])
                msg = {"s": sym, "bids": [[mid - width, qty]], "asks": [[mid + width, 2]]}
                lines.append(json.dumps(dict(op="ws", venue="spot", recv_ms=ts, msg=msg)))
    lines.append(json.dumps(dict(op="watermark", now_ms=220 * 60_000 + 250)))
    checked = near_ties = 0
    flags = set()
    for event in _run_jsonl(lines):
        if event.get("horizon") != "1m" or len(event["bars"]["BTCUSDT"]) < 120:
            continue
        for sym, rows in event["bars"].items():
            assert len(rows) == 120
            expected = live_toxicity(rows, event["bucket_sec"], 60)
            assert event["toxicity"][sym] is expected, (sym, event["bucket_sec"])
            flags.add(expected)
            if sym == "BNBUSDT":
                scores = _scores(np.abs([row["ofi_sum"] for row in rows]))
                gap = abs(scores[-1] - np.quantile(scores[:-1], 0.82))
                near_ties += int(0 < gap < 1e-10)
            else:
                checked += 1
    assert checked == 202
    assert flags == {True, False}
    assert near_ties > 0


def test_65m_3symbol_seed_to_live_ws_bar_aggregation_parity() -> None:
    rng = np.random.default_rng(42)
    t0 = 1_700_001_000  # aligned to 900s (15m)
    symbols = (("BTCUSDT", 50_000.0), ("ETHUSDT", 3_000.0), ("BNBUSDT", 500.0))

    ops: list[dict[str, Any]] = []
    sec_rows: list[tuple[int, str, float, float, float, float, float, int]] = []

    # 1) Seed 64m30s (offsets 0..=3870 => 3,871 seconds * 3 symbols)
    for off in range(3871):
        ts_sec = t0 + off
        for sym, base_px in symbols:
            ofi = float(rng.normal(0.0, 2.5))
            mp = float(base_px + rng.normal(0.0, base_px * 0.001))
            dimb = float(np.clip(rng.normal(0.0, 0.3), -0.99, 0.99))
            sp = float(rng.uniform(0.05, 1.5))
            timb = float(rng.normal(0.0, 1.8))  # both positive and negative values
            n_upd = int(rng.integers(5, 15))
            ops.append(
                {
                    "op": "seed_spot_1s",
                    "symbol": sym,
                    "ts_sec": ts_sec,
                    "ofi": ofi,
                    "microprice": mp,
                    "depth_imb": dimb,
                    "spread_bps": sp,
                    "trade_imb": timb,
                    "n_updates": n_upd,
                }
            )
            sec_rows.append((ts_sec, sym, ofi, mp, dimb, sp, timb, n_upd))

    # 2) Transition to live mode at 64m30s
    ops.append({"op": "go_live"})

    # 3) Feed remaining 29 seconds (3871..=3899) via raw Spot WS depth20 + trade frames
    spot_agg = Aggregator(
        database_url="postgres://stub",
        symbols=[s for s, _ in symbols],
        flush_batch_size=100_000,
        max_pending_rows=200_000,
    )

    async def feed_live_spot() -> None:
        for off in range(3871, 3900):
            sec_ms = (t0 + off) * 1000
            for sym, base_px in symbols:
                lo = sym.lower()
                for sub_ms in (100, 450, 800):
                    recv_ms = sec_ms + sub_ms
                    mid = base_px + float(rng.normal(0.0, base_px * 0.0005))
                    bids, asks = _make_20_levels(mid - 0.25, mid + 0.25, rng)
                    # Spot partial-book frame (no "E", uses recv_ms!)
                    msg_depth = {
                        "stream": f"{lo}@depth20@100ms",
                        "data": {"lastUpdateId": off * 10 + sub_ms, "bids": bids, "asks": asks},
                    }
                    ops.append({"op": "ws", "venue": "spot", "recv_ms": recv_ms, "msg": msg_depth})
                    snap = L2Consumer._parse_snapshot(msg_depth["data"], msg_depth["stream"], recv_ms)
                    assert snap is not None
                    await spot_agg.on_snapshot(snap)

                for t_idx, is_maker in enumerate((False, True)):
                    ev_ms = sec_ms + 250 + t_idx * 300
                    msg_trade = {
                        "stream": f"{lo}@trade",
                        "data": {
                            "e": "trade",
                            "E": ev_ms,
                            "s": sym,
                            "p": f"{base_px:.2f}",
                            "q": f"{float(rng.uniform(0.05, 2.0)):.4f}",
                            "m": is_maker,
                        },
                    }
                    ops.append({"op": "ws", "venue": "spot", "recv_ms": ev_ms + 5, "msg": msg_trade})
                    tr = L2Consumer._parse_trade(msg_trade["data"], ev_ms + 5)
                    assert tr is not None
                    await spot_agg.on_trade(tr)

    asyncio.run(feed_live_spot())
    for key in sorted(list(spot_agg._buckets.keys())):
        spot_agg._queue_bucket_if_valid(spot_agg._buckets.pop(key), spot_agg._jitter.pop(key, (0, 0)))
    for r in spot_agg._pending_writes:
        sec_rows.append(
            (r.second_ms // 1000, r.symbol, r.ofi, r.microprice, r.depth_imb, r.spread_bps, r.trade_imb, r.n_updates)
        )

    # 4) Watermark closes minute 65 (t0 + 3900)
    close_sec = t0 + 65 * 60
    ops.append({"op": "watermark", "now_ms": close_sec * 1000 + 250})

    events = _run_ops(ops)
    assert events[0] == {"type": "ready", "bars_1m": 64, "bars_5m": 12, "bars_15m": 4}
    bar_events = [e for e in events if e["type"] == "bar_closed"]
    assert len(bar_events) == 1
    ev = bar_events[0]
    _check_vectors(ev)
    assert ev["horizon"] == "1m"
    assert ev["bar_minutes"] == 1
    assert ev["bucket_sec"] == t0 + 64 * 60
    assert ev["close_sec"] == close_sec

    df_sec = pd.DataFrame(
        sec_rows,
        columns=["ts_sec", "symbol", "ofi", "microprice", "depth_imb", "spread_bps", "trade_imb", "n_updates"],
    )
    expected = aggregate_seconds_to_closed_bars(df_sec, bar_minutes=1, max_closed_ts_sec=close_sec - 1)

    for sym, _ in symbols:
        rust_bars = ev["bars"][sym]
        py_df = expected[sym]
        assert len(rust_bars) == len(py_df) == 65
        for idx, r_bar in enumerate(rust_bars):
            assert set(r_bar.keys()) == set(CLOSED_BAR_FIELDS)
            p_row = py_df.iloc[idx]
            assert r_bar["bucket_sec"] == int(p_row["bucket_sec"])
            assert r_bar["n_sec"] == int(p_row["n_sec"])
            assert r_bar["n_updates_sum"] == int(p_row["n_updates_sum"])
            for col in CLOSED_BAR_FIELDS:
                if col in ("bucket_sec", "n_sec", "n_updates_sum"):
                    continue
                assert abs(float(r_bar[col]) - float(p_row[col])) < 1e-9, f"{sym} bar {idx} {col} mismatch"


def test_multi_horizon_5m_15m_capacities_and_parity() -> None:
    rng = np.random.default_rng(99)
    t0 = 1_700_001_000  # divisible by 900
    symbols = ("BTCUSDT", "ETHUSDT", "BNBUSDT")
    # 100 15m bars = 1500 minutes; sample 50 seconds per minute => 750 rows per 15m bar (>= 720),
    # 250 rows per 5m bar (>= 240), 50 rows per 1m bar (>= 48), including seconds 55..59 for tail_5s!
    n_minutes = 100 * 15
    sec_offsets_in_min = list(range(0, 55))[:45] + [55, 56, 57, 58, 59]  # 50 seconds/min

    lines: list[str] = []
    sec_rows: list[tuple[int, str, float, float, float, float, float, int]] = []

    # Seed first 1499 minutes + first 25 offsets of minute 1499, then go_live, then finish minute 1499 via WS!
    last_min = n_minutes - 1
    for m in range(last_min):
        m_base = t0 + m * 60
        for s_off in sec_offsets_in_min:
            ts = m_base + s_off
            for idx_s, sym in enumerate(symbols):
                px = (50_000.0 if idx_s == 0 else (3_000.0 if idx_s == 1 else 500.0)) + (m % 37) * 0.5
                ofi = float((s_off - 25) * 0.1 + idx_s * 0.05)
                dimb = float(((s_off % 9) - 4) * 0.1)
                sp = 0.25 + (idx_s * 0.05)
                timb = float((s_off - 30) * 0.07)
                lines.append(
                    f'{{"op":"seed_spot_1s","symbol":"{sym}","ts_sec":{ts},"ofi":{ofi},'
                    f'"microprice":{px},"depth_imb":{dimb},"spread_bps":{sp},"trade_imb":{timb},"n_updates":8}}'
                )
                sec_rows.append((ts, sym, ofi, px, dimb, sp, timb, 8))

    # Partial final minute before go_live (first 25 sampled seconds: 0..24)
    m_base = t0 + last_min * 60
    for s_off in sec_offsets_in_min[:25]:
        ts = m_base + s_off
        for idx_s, sym in enumerate(symbols):
            px = 50_010.0 if idx_s == 0 else (3_010.0 if idx_s == 1 else 505.0)
            lines.append(
                f'{{"op":"seed_spot_1s","symbol":"{sym}","ts_sec":{ts},"ofi":0.5,'
                f'"microprice":{px},"depth_imb":0.1,"spread_bps":0.2,"trade_imb":-0.3,"n_updates":6}}'
            )
            sec_rows.append((ts, sym, 0.5, px, 0.1, 0.2, -0.3, 6))

    lines.append('{"op":"go_live"}')

    # Finish remaining 25 sampled seconds (including 55..59) via live Spot WS
    spot_agg = Aggregator(
        database_url="postgres://stub",
        symbols=list(symbols),
        flush_batch_size=100_000,
        max_pending_rows=200_000,
    )

    async def finish_live() -> None:
        for s_off in sec_offsets_in_min[25:]:
            recv_ms = (m_base + s_off) * 1000 + 200
            for idx_s, sym in enumerate(symbols):
                px = (50_020.0 if idx_s == 0 else (3_020.0 if idx_s == 1 else 508.0)) + float(rng.uniform(-0.2, 0.2))
                lo = sym.lower()
                msg = {
                    "stream": f"{lo}@depth20@100ms",
                    "data": {"bids": [[f"{px - 0.1:.2f}", "2.0"]], "asks": [[f"{px + 0.1:.2f}", "1.5"]]},
                }
                lines.append(json.dumps({"op": "ws", "venue": "spot", "recv_ms": recv_ms, "msg": msg}, separators=(",", ":")))
                snap = L2Consumer._parse_snapshot(msg["data"], msg["stream"], recv_ms)
                assert snap is not None
                await spot_agg.on_snapshot(snap)

    asyncio.run(finish_live())
    for key in sorted(list(spot_agg._buckets.keys())):
        spot_agg._queue_bucket_if_valid(spot_agg._buckets.pop(key), spot_agg._jitter.pop(key, (0, 0)))
    for r in spot_agg._pending_writes:
        sec_rows.append((r.second_ms // 1000, r.symbol, r.ofi, r.microprice, r.depth_imb, r.spread_bps, r.trade_imb, r.n_updates))

    close_sec = t0 + n_minutes * 60
    lines.append(f'{{"op":"watermark","now_ms":{close_sec * 1000 + 250}}}')

    events = _run_jsonl(lines)
    # Before closing minute 1500: 1499 1m bars -> capped at 120; 299 5m bars -> capped at 96; 99 15m bars -> capped at 96!
    assert events[0] == {"type": "ready", "bars_1m": 120, "bars_5m": 96, "bars_15m": 96}
    by_h = {e["horizon"]: e for e in events[1:] if e["type"] == "bar_closed"}
    assert set(by_h.keys()) == {"1m", "5m", "15m"}

    compact = _run_jsonl(['{"op":"compact_bars"}', *lines])
    assert compact[0] == {"type": "compact_ready"}
    assert compact[1] == events[0]
    assert {e["horizon"] for e in compact[2:]} == set(by_h)
    for event in compact[2:]:
        full = by_h[event["horizon"]]
        assert ("bars" in event) == (event["horizon"] == "15m")
        assert type(event["feature_ns"]) is int and event["feature_ns"] >= 0
        expected = {k: v for k, v in full.items() if k != "bars" or event["horizon"] == "15m"}
        assert dict(event, feature_ns=full["feature_ns"]) == expected

    df_sec = pd.DataFrame(
        sec_rows,
        columns=["ts_sec", "symbol", "ofi", "microprice", "depth_imb", "spread_bps", "trade_imb", "n_updates"],
    )
    for h_key, bm, cap in (("1m", 1, 120), ("5m", 5, 96), ("15m", 15, 96)):
        ev = by_h[h_key]
        _check_vectors(ev)
        assert ev["close_sec"] == close_sec
        assert ev["bucket_sec"] == close_sec - bm * 60
        expected = aggregate_seconds_to_closed_bars(df_sec, bar_minutes=bm, max_closed_ts_sec=close_sec - 1)
        for sym in symbols:
            rust_bars = ev["bars"][sym]
            assert len(rust_bars) == cap
            py_tail = expected[sym].tail(cap).reset_index(drop=True)
            for idx, r_bar in enumerate(rust_bars):
                p_row = py_tail.iloc[idx]
                for col in CLOSED_BAR_FIELDS:
                    if col in ("bucket_sec", "n_sec", "n_updates_sum"):
                        assert r_bar[col] == int(p_row[col])
                    else:
                        assert abs(float(r_bar[col]) - float(p_row[col])) < 1e-9


def test_persistent_pipe_malformed_jsonl_unknown_symbol_and_late_frame_resilience() -> None:
    proc = subprocess.Popen(
        [str(_binary())],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        cwd=ROOT,
    )
    assert proc.stdin is not None and proc.stdout is not None
    out_q: queue.Queue[str] = queue.Queue()

    def _reader() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            out_q.put(line)

    t = threading.Thread(target=_reader, daemon=True)
    t.start()

    try:
        # 1) Malformed / unknown lines before go_live must not crash or block subsequent flush
        for noisy in (
            "{malformed json",
            "",
            "[]",
            '{"op":"unknown_op"}',
            '{"op":"seed_spot_1s","symbol":"SOLUSDT","ts_sec":100,"ofi":0,"microprice":20,"depth_imb":0,"spread_bps":1,"trade_imb":0,"n_updates":1}',
            '{"op":"mark","symbol":"BTCUSDT","recv_ms":100,"mark_price":50001.25,"funding_rate":0.0001,"next_funding_ms":1700028800000}',
            '{"op":"go_live"}',
        ):
            proc.stdin.write(noisy + "\n")
            proc.stdin.flush()

        ready_line = out_q.get(timeout=2.0)
        assert json.loads(ready_line) == {"type": "ready", "bars_1m": 0, "bars_5m": 0, "bars_15m": 0}

        # 2) Interactive live USDM frames mixed with corrupt frames, flushed without closing stdin!
        for line in (
            '{"op":"ws","venue":"usdm","recv_ms":1700000010100,"msg":{"stream":"solusdt@depth20@100ms","data":{"E":1700000010100,"b":[["20.0","1.0"]],"a":[["20.1","1.0"]]}}}',
            '{"op":"ws","venue":"usdm","recv_ms":1700000010150,"msg":{"stream":"btcusdt@depth20@100ms","data":{"E":1700000010150,"b":[[true,"1.0"]],"a":[["50001.0","1.0"]]}}}',
            '{"op":"ws","venue":"usdm","recv_ms":1700000010200,"msg":{"stream":"btcusdt@depth20@100ms","data":{"E":1700000010200,"b":[["50000.0","2.0"]],"a":[["50001.0","2.0"]]}}}',
            "garbage-in-the-middle",
            '{"op":"watermark","now_ms":1700000011250}',
        ):
            proc.stdin.write(line + "\n")
            proc.stdin.flush()

        quote_line = out_q.get(timeout=2.0)
        quote = json.loads(quote_line)
        assert quote["type"] == "usdm_quote"
        assert quote["symbol"] == "BTCUSDT"
        assert quote["ts_sec"] == 1_700_000_010
        assert quote["mark_price"] == pytest.approx(50_001.25)

        # 3) Late frame for already-flushed second 1700000010 must be dropped; next valid second still works
        for line in (
            '{"op":"ws","venue":"usdm","recv_ms":1700000011300,"msg":{"stream":"btcusdt@depth20@100ms","data":{"E":1700000010900,"b":[["40000.0","1.0"]],"a":[["40001.0","1.0"]]}}}',
            '{"op":"ws","venue":"usdm","recv_ms":1700000012100,"msg":{"stream":"btcusdt@depth20@100ms","data":{"E":1700000012100,"b":[["50002.0","1.0"]],"a":[["50003.0","1.0"]]}}}',
            '{"op":"watermark","now_ms":1700000013250}',
        ):
            proc.stdin.write(line + "\n")
            proc.stdin.flush()

        quote2 = json.loads(out_q.get(timeout=2.0))
        assert quote2["ts_sec"] == 1_700_000_012
        assert quote2["microprice"] == pytest.approx(50_002.5)
    finally:
        proc.stdin.close()
        rc = proc.wait(timeout=3.0)
    assert rc == 0
