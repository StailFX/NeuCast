from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from app.highfreq.stream.store import SCHEMA
from tools.stream_day_report import build_day_report, main

_SAMPLE_FALLBACK: dict[str, Any] = {
    "signal": {
        "symbol": "BTCUSDT",
        "horizon": "1m",
        "close_sec": 3600,
        "decision_ms": 3600120,
        "infer_ms": 4.25,
    },
    "proxy": {
        "event": "HFT_FILL",
        "variant": "books",
        "symbol": "BTCUSDT",
        "horizon": "1m",
        "close_sec": 3600,
        "observed_ms": 3602050,
        "weight": 0.1,
        "delta_units": 1.0,
        "fill_price": 1000,
    },
    "native": {
        "status": "filled",
        "type": "sim_execution",
        "symbol": "BTCUSDT",
        "horizon": "1m",
        "close_sec": 3600,
        "decision_ms": 3600120,
        "recv_ms": 3600151,
        "observed_ms": 3600153,
        "weight": 0.1,
        "delta_units": 1.0,
        "fill_price": 999,
    },
    "expected": {"native_ms": 153, "proxy_ms": 2050, "improvement_bps": 10},
}


def _load_native_day_sample() -> dict[str, Any]:
    for ancestor in Path(__file__).resolve().parents:
        candidate = ancestor / ".tasks" / "fixtures" / "native_day_sample.json"
        if candidate.is_file():
            loaded = json.loads(candidate.read_text(encoding="utf-8"))
            assert loaded == _SAMPLE_FALLBACK
            return loaded
    return json.loads(json.dumps(_SAMPLE_FALLBACK))


def _make_ledger(
    db_path: Path,
    *,
    snapshot: dict[str, Any] | None = None,
    signals: list[dict[str, Any]] = (),
    events: list[dict[str, Any]] = (),
) -> Path:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    snap = {"schema": SCHEMA, "is_paper_only": True} if snapshot is None else snapshot
    conn = sqlite3.connect(db_path)
    try:
        conn.execute("CREATE TABLE snapshot (id INTEGER PRIMARY KEY, payload TEXT NOT NULL)")
        conn.execute(
            "CREATE TABLE signals ("
            "symbol TEXT, hz TEXT, close_sec INTEGER, payload TEXT NOT NULL, "
            "PRIMARY KEY(symbol,hz,close_sec))"
        )
        conn.execute("CREATE TABLE events (id INTEGER PRIMARY KEY, payload TEXT NOT NULL)")
        conn.execute("INSERT INTO snapshot VALUES (1, ?)", (json.dumps(snap),))
        for sig in signals:
            conn.execute(
                "INSERT INTO signals VALUES (?, ?, ?, ?)",
                (sig["symbol"], sig["horizon"], sig["close_sec"], json.dumps(sig)),
            )
        for ev in events:
            conn.execute("INSERT INTO events(payload) VALUES (?)", (json.dumps(ev),))
        conn.commit()
    finally:
        conn.close()
    return db_path


def _write_sim_jsonl(path: Path, rows: list[dict[str, Any]], *, raw_tail: bytes = b"") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    body = b"".join((json.dumps(r, separators=(",", ":")) + "\n").encode("utf-8") for r in rows)
    path.write_bytes(body + raw_tail)
    return path


def test_native_day_sample_fixture(tmp_path: Path) -> None:
    sample = _load_native_day_sample()
    _make_ledger(
        tmp_path / "stream.sqlite3",
        signals=[sample["signal"]],
        events=[sample["proxy"]],
    )
    _write_sim_jsonl(tmp_path / "sim_execution.jsonl", [sample["native"]])

    report = build_day_report(tmp_path, start_sec=3600, end_sec=3660)

    assert report["is_paper_only"] is True
    assert report["window"] == {"start_sec": 3600, "end_sec": 3660, "duration_sec": 60}

    pred_1m = report["predictions"]["1m"]
    assert pred_1m["expected_batches"] == 1
    assert pred_1m["partial_batches"] == 1
    assert pred_1m["complete_batches"] == 0
    assert pred_1m["missing_batches"] == 0
    assert pred_1m["decision_lag_ms"]["p50"] == pytest.approx(120.0)
    assert pred_1m["infer_ms"]["p50"] == pytest.approx(4.25)

    native = report["native_outcomes"]
    assert native["counts"] == {"filled": 1, "expired": 0, "insufficient_depth": 0, "noop": 0}
    assert native["close_to_quote_ms"]["p50"] == pytest.approx(151.0)
    assert native["decision_to_quote_ms"]["p50"] == pytest.approx(31.0)
    assert native["close_to_observed_ms"]["p50"] == pytest.approx(153.0)

    paired = report["paired_comparison"]
    assert paired["paired_count"] == 1
    assert paired["unpaired_native_fills"] == 0
    assert paired["native_ms"]["p50"] == pytest.approx(sample["expected"]["native_ms"])
    assert paired["proxy_ms"]["p50"] == pytest.approx(sample["expected"]["proxy_ms"])
    assert paired["speedup_ms"]["p50"] == pytest.approx(1897.0)
    assert paired["improvement_bps"]["p50"] == pytest.approx(sample["expected"]["improvement_bps"])
    assert paired["by_horizon"]["1m"]["paired_count"] == 1
    assert paired["by_horizon"]["1m"]["improvement_bps"]["p50"] == pytest.approx(10.0)
    assert paired["by_horizon"]["5m"]["paired_count"] == 0
    assert paired["by_horizon"]["5m"]["improvement_bps"] == {
        "count": 0,
        "min": None,
        "p50": None,
        "p95": None,
        "p99": None,
        "max": None,
        "mean": None,
    }


def test_sell_side_and_negative_signed_improvement_bps_percentiles(tmp_path: Path) -> None:
    # 3 valid pairs:
    # 1) Sell @ 3600: native 1001.5 vs proxy 1000.0 -> +15.0 bps; native_ms=200, proxy_ms=1200 -> speedup +1000
    # 2) Sell @ 3660: native 998.0  vs proxy 1000.0 -> -20.0 bps; native_ms=1300, proxy_ms=1100 -> speedup -200
    # 3) Buy  @ 3720: native 1000.5 vs proxy 1000.0 ->  -5.0 bps; native_ms=150, proxy_ms=1150 -> speedup +1000
    proxy_events = [
        {
            "event": "HFT_FILL",
            "variant": "books",
            "symbol": "BTCUSDT",
            "horizon": "1m",
            "close_sec": 3600,
            "observed_ms": 3601200,
            "new_weight": -0.2,
            "delta_units": -2.0,
            "fill_price": 1000.0,
        },
        {
            "event": "HFT_FILL",
            "variant": "books",
            "symbol": "ETHUSDT",
            "horizon": "1m",
            "close_sec": 3660,
            "observed_ms": 3661100,
            "new_weight": -0.1,
            "delta_units": -1.5,
            "fill_price": 1000.0,
        },
        {
            "event": "HFT_FILL",
            "variant": "books",
            "symbol": "BNBUSDT",
            "horizon": "5m",
            "close_sec": 3900,
            "observed_ms": 3901150,
            "new_weight": 0.1,
            "delta_units": 1.0,
            "fill_price": 1000.0,
        },
    ]
    native_rows = [
        {
            "type": "sim_execution",
            "status": "filled",
            "symbol": "BTCUSDT",
            "horizon": "1m",
            "close_sec": 3600,
            "decision_ms": 3600100,
            "recv_ms": 3600190,
            "observed_ms": 3600200,
            "weight": -0.2,
            "delta_units": -2.0,
            "fill_price": 1001.5,
        },
        {
            "type": "sim_execution",
            "status": "filled",
            "symbol": "ETHUSDT",
            "horizon": "1m",
            "close_sec": 3660,
            "decision_ms": 3660100,
            "recv_ms": 3661280,
            "observed_ms": 3661300,
            "weight": -0.1,
            "delta_units": -1.5,
            "fill_price": 998.0,
        },
        {
            "type": "sim_execution",
            "status": "filled",
            "symbol": "BNBUSDT",
            "horizon": "5m",
            "close_sec": 3900,
            "decision_ms": 3900100,
            "recv_ms": 3900140,
            "observed_ms": 3900150,
            "weight": 0.1,
            "delta_units": 1.0,
            "fill_price": 1000.5,
        },
    ]
    _make_ledger(tmp_path / "stream.sqlite3", events=proxy_events)
    _write_sim_jsonl(tmp_path / "sim_execution.jsonl", native_rows)

    report = build_day_report(tmp_path, start_sec=3600, end_sec=4200)
    paired = report["paired_comparison"]
    assert paired["paired_count"] == 3

    bps = paired["improvement_bps"]
    # Sorted bps: [-20.0, -5.0, 15.0]
    assert bps["count"] == 3
    assert bps["min"] == pytest.approx(-20.0)
    assert bps["p50"] == pytest.approx(-5.0)
    # pos = 2 * 0.95 = 1.9 -> -5.0 + (15.0 - (-5.0)) * 0.9 = 13.0
    assert bps["p95"] == pytest.approx(13.0)
    # pos = 2 * 0.99 = 1.98 -> -5.0 + 20.0 * 0.98 = 14.6
    assert bps["p99"] == pytest.approx(14.6)
    assert bps["max"] == pytest.approx(15.0)
    assert bps["mean"] == pytest.approx(-10.0 / 3.0)

    speedup = paired["speedup_ms"]
    # Sorted speedup: [-200.0, 1000.0, 1000.0]
    assert speedup["min"] == pytest.approx(-200.0)
    assert speedup["p50"] == pytest.approx(1000.0)
    assert speedup["max"] == pytest.approx(1000.0)

    bps_1m = paired["by_horizon"]["1m"]["improvement_bps"]
    # Sorted 1m sell bps: [-20.0, 15.0] -> p50 = -2.5
    assert bps_1m["count"] == 2
    assert bps_1m["min"] == pytest.approx(-20.0)
    assert bps_1m["p50"] == pytest.approx(-2.5)
    assert bps_1m["max"] == pytest.approx(15.0)


def test_half_open_interval_filtering_and_validation(tmp_path: Path) -> None:
    sample = _load_native_day_sample()
    closes = (3540, 3600, 3660, 3720, 3780)
    signals = [
        dict(sample["signal"], close_sec=c, decision_ms=c * 1000 + 100) for c in closes
    ]
    events = [
        dict(sample["proxy"], close_sec=c, observed_ms=c * 1000 + 2000) for c in closes
    ]
    natives = [
        dict(
            sample["native"],
            close_sec=c,
            decision_ms=c * 1000 + 100,
            recv_ms=c * 1000 + 140,
            observed_ms=c * 1000 + 150,
        )
        for c in closes
    ]
    _make_ledger(tmp_path / "stream.sqlite3", signals=signals, events=events)
    _write_sim_jsonl(tmp_path / "sim_execution.jsonl", natives)

    # Half-open [3600, 3720): includes 3600 and 3660, excludes 3540 (< start) and 3720 (== end).
    report = build_day_report(tmp_path, start_sec=3600, end_sec=3720)
    assert report["predictions"]["1m"]["expected_batches"] == 2
    assert report["predictions"]["1m"]["partial_batches"] == 2
    assert report["predictions"]["1m"]["decision_lag_ms"]["count"] == 2
    assert report["native_outcomes"]["total"] == 2
    assert report["native_outcomes"]["counts"]["filled"] == 2
    assert report["paired_comparison"]["paired_count"] == 2

    for bad_start, bad_end in (
        (-1, 3600),
        (3600, 3600),
        (3720, 3600),
        (True, 3600),
        (0, True),
        (3600.0, 3720),  # type: ignore[arg-type]
    ):
        with pytest.raises(ValueError):
            build_day_report(tmp_path, start_sec=bad_start, end_sec=bad_end)  # type: ignore[arg-type]


def test_prediction_batches_per_close_percentiles_and_legacy_signals(tmp_path: Path) -> None:
    symbols = ("BTCUSDT", "ETHUSDT", "BNBUSDT")
    signals: list[dict[str, Any]] = []

    # 1m @ 3600: complete (3 symbols), lags [100, 110, 120] -> max 120; infers [3.0, 4.5, 4.0] -> max 4.5
    for idx, sym in enumerate(symbols):
        signals.append(
            {
                "symbol": sym,
                "horizon": "1m",
                "close_sec": 3600,
                "decision_ms": 3600100 + idx * 10,
                "infer_ms": [3.0, 4.5, 4.0][idx],
            }
        )
    # 1m @ 3660: partial (1 symbol), lag 300, infer 8.5
    signals.append(
        {
            "symbol": "BTCUSDT",
            "horizon": "1m",
            "close_sec": 3660,
            "decision_ms": 3660300,
            "infer_ms": 8.5,
        }
    )
    # 1m @ 3720: partial (2 symbols) legacy rows without decision_ms or infer_ms
    for sym in ("BTCUSDT", "ETHUSDT"):
        signals.append({"symbol": sym, "horizon": "1m", "close_sec": 3720})
    # 1m @ 3780: complete (3 symbols) legacy rows without decision_ms or infer_ms
    for sym in symbols:
        signals.append({"symbol": sym, "horizon": "1m", "close_sec": 3780})
    # 1m @ 3615: off-grid close (2 symbols), lag 200, infer 6.5
    for sym in ("BTCUSDT", "BNBUSDT"):
        signals.append(
            {
                "symbol": sym,
                "horizon": "1m",
                "close_sec": 3615,
                "decision_ms": 3615200,
                "infer_ms": 6.5,
            }
        )

    # 5m in [3600, 7200): 12 expected. 3600 complete (3 sym), 3900 partial (2 sym), 10 missing.
    for sym in symbols:
        signals.append(
            {"symbol": sym, "horizon": "5m", "close_sec": 3600, "decision_ms": 3600080, "infer_ms": 5.0}
        )
    for sym in ("BTCUSDT", "ETHUSDT"):
        signals.append(
            {"symbol": sym, "horizon": "5m", "close_sec": 3900, "decision_ms": 3900180, "infer_ms": 7.0}
        )

    # 15m in [3600, 7200): 4 expected. 3600 complete, 3 missing.
    for sym in symbols:
        signals.append(
            {"symbol": sym, "horizon": "15m", "close_sec": 3600, "decision_ms": 3600250, "infer_ms": 12.0}
        )

    # 1h in [3600, 7200): 1 expected. 3600 partial (2 sym).
    for sym in ("BTCUSDT", "BNBUSDT"):
        signals.append(
            {"symbol": sym, "horizon": "1h", "close_sec": 3600, "decision_ms": 3600400, "infer_ms": 18.0}
        )

    _make_ledger(tmp_path / "stream.sqlite3", signals=signals)

    report = build_day_report(tmp_path, start_sec=3600, end_sec=7200)
    preds = report["predictions"]

    p1m = preds["1m"]
    assert p1m["expected_batches"] == 60
    assert p1m["complete_batches"] == 2
    assert p1m["partial_batches"] == 2
    assert p1m["missing_batches"] == 56
    assert p1m["off_grid_closes"] == 1
    # Distinct timed closes for 1m: 3600 (120.0), 3615 (200.0), 3660 (300.0) -> count == 3 (NOT 6!)
    assert p1m["decision_lag_ms"]["count"] == 3
    assert p1m["decision_lag_ms"]["min"] == pytest.approx(120.0)
    assert p1m["decision_lag_ms"]["p50"] == pytest.approx(200.0)
    assert p1m["decision_lag_ms"]["max"] == pytest.approx(300.0)
    assert p1m["infer_ms"]["count"] == 3
    assert p1m["infer_ms"]["p50"] == pytest.approx(6.5)

    p5m = preds["5m"]
    assert (p5m["expected_batches"], p5m["complete_batches"], p5m["partial_batches"], p5m["missing_batches"]) == (
        12,
        1,
        1,
        10,
    )
    assert p5m["decision_lag_ms"]["count"] == 2
    assert p5m["decision_lag_ms"]["p50"] == pytest.approx(130.0)

    p15m = preds["15m"]
    assert (
        p15m["expected_batches"],
        p15m["complete_batches"],
        p15m["partial_batches"],
        p15m["missing_batches"],
    ) == (4, 1, 0, 3)

    p1h = preds["1h"]
    assert (p1h["expected_batches"], p1h["complete_batches"], p1h["partial_batches"], p1h["missing_batches"]) == (
        1,
        0,
        1,
        0,
    )


def test_unpaired_edge_cases_and_native_nonfill_outcomes(tmp_path: Path) -> None:
    def _native_fill(sym: str, hz: str, close_sec: int, *, weight: float = 0.1, delta: float = 1.0) -> dict[str, Any]:
        return {
            "type": "sim_execution",
            "status": "filled",
            "symbol": sym,
            "horizon": hz,
            "close_sec": close_sec,
            "decision_ms": close_sec * 1000 + 100,
            "recv_ms": close_sec * 1000 + 140,
            "observed_ms": close_sec * 1000 + 150,
            "weight": weight,
            "delta_units": delta,
            "fill_price": 1000.0,
        }

    native_rows: list[dict[str, Any]] = [
        # 1) Opposite delta_units sign -> target_or_direction_mismatch
        _native_fill("BTCUSDT", "1m", 3600, weight=0.1, delta=1.0),
        # 2) Different target weight -> target_or_direction_mismatch
        _native_fill("ETHUSDT", "1m", 3600, weight=0.2, delta=1.0),
        # 3) Only gated HFT_FILL + Sniper OPEN exist -> no_proxy_fill
        _native_fill("BNBUSDT", "1m", 3600, weight=0.1, delta=1.0),
        # 4) Proxy fill missing observed_ms -> missing_proxy_timing
        _native_fill("BTCUSDT", "5m", 3600, weight=0.1, delta=1.0),
        # 5) Duplicate proxy books fill -> ambiguous_duplicate
        _native_fill("BTCUSDT", "15m", 3600, weight=0.1, delta=1.0),
        # 6) Duplicate native fills -> ambiguous_duplicate (counts both native fills)
        _native_fill("ETHUSDT", "15m", 3600, weight=0.1, delta=1.0),
        _native_fill("ETHUSDT", "15m", 3600, weight=0.1, delta=1.0),
        # Non-fill outcomes across horizons:
        {
            "type": "sim_execution",
            "status": "expired",
            "symbol": "BTCUSDT",
            "horizon": "1m",
            "close_sec": 3660,
            "decision_ms": 3660100,
            "observed_ms": 3661700,
            "weight": 0.1,
            "old_units": 0.0,
        },
        {
            "type": "sim_execution",
            "status": "insufficient_depth",
            "symbol": "ETHUSDT",
            "horizon": "5m",
            "close_sec": 3600,
            "decision_ms": 3600100,
            "recv_ms": 3600130,
            "event_ms": 3600125,
            "update_id": 10,
            "observed_ms": 3600135,
            "weight": 0.3,
            "old_units": 0.0,
        },
        {
            "type": "sim_execution",
            "status": "noop",
            "symbol": "BNBUSDT",
            "horizon": "15m",
            "close_sec": 3600,
            "decision_ms": 3600100,
            "recv_ms": 3600130,
            "event_ms": 3600125,
            "update_id": 11,
            "observed_ms": 3600135,
            "weight": 0.1,
            "old_units": 1.0,
        },
    ]

    proxy_events: list[dict[str, Any]] = [
        # 1) Opposite delta_units (-0.5 vs +1.0) despite same target weight=0.1
        {
            "event": "HFT_FILL",
            "variant": "books",
            "symbol": "BTCUSDT",
            "horizon": "1m",
            "close_sec": 3600,
            "observed_ms": 3601500,
            "new_weight": 0.1,
            "delta_units": -0.5,
            "fill_price": 1000.0,
        },
        # 2) Different target weight (0.1 vs 0.2) despite same positive delta_units
        {
            "event": "HFT_FILL",
            "variant": "books",
            "symbol": "ETHUSDT",
            "horizon": "1m",
            "close_sec": 3600,
            "observed_ms": 3601500,
            "new_weight": 0.1,
            "delta_units": 0.5,
            "fill_price": 1000.0,
        },
        # 3) Gated HFT_FILL and Sniper OPEN must NEVER pair!
        {
            "event": "HFT_FILL",
            "variant": "gated",
            "symbol": "BNBUSDT",
            "horizon": "1m",
            "close_sec": 3600,
            "observed_ms": 3601500,
            "new_weight": 0.1,
            "delta_units": 1.0,
            "fill_price": 1000.0,
        },
        {
            "event": "OPEN",
            "bot": "sniper_v2_20x",
            "symbol": "BNBUSDT",
            "horizon": "1m",
            "close_sec": 3600,
            "observed_ms": 3601500,
        },
        # 4) Legacy proxy fill missing observed_ms
        {
            "event": "HFT_FILL",
            "variant": "books",
            "symbol": "BTCUSDT",
            "horizon": "5m",
            "close_sec": 3600,
            "new_weight": 0.1,
            "delta_units": 1.0,
            "fill_price": 1000.0,
        },
        # 5) Duplicate proxy books fills for same (symbol, horizon, close_sec)
        {
            "event": "HFT_FILL",
            "variant": "books",
            "symbol": "BTCUSDT",
            "horizon": "15m",
            "close_sec": 3600,
            "observed_ms": 3601500,
            "new_weight": 0.1,
            "delta_units": 1.0,
            "fill_price": 1000.0,
        },
        {
            "event": "HFT_FILL",
            "variant": "books",
            "symbol": "BTCUSDT",
            "horizon": "15m",
            "close_sec": 3600,
            "observed_ms": 3601600,
            "new_weight": 0.1,
            "delta_units": 1.0,
            "fill_price": 1000.0,
        },
        # 6) Single proxy books fill facing 2 duplicate native fills
        {
            "event": "HFT_FILL",
            "variant": "books",
            "symbol": "ETHUSDT",
            "horizon": "15m",
            "close_sec": 3600,
            "observed_ms": 3601600,
            "new_weight": 0.1,
            "delta_units": 1.0,
            "fill_price": 1000.0,
        },
    ]

    _make_ledger(tmp_path / "stream.sqlite3", events=proxy_events)
    _write_sim_jsonl(tmp_path / "sim_execution.jsonl", native_rows)

    report = build_day_report(tmp_path, start_sec=3600, end_sec=4500)

    outcomes = report["native_outcomes"]
    assert outcomes["total"] == 10
    assert outcomes["counts"] == {"filled": 7, "expired": 1, "insufficient_depth": 1, "noop": 1}
    assert outcomes["by_horizon"]["1m"]["counts"] == {
        "filled": 3,
        "expired": 1,
        "insufficient_depth": 0,
        "noop": 0,
    }
    assert outcomes["by_horizon"]["5m"]["counts"] == {
        "filled": 1,
        "expired": 0,
        "insufficient_depth": 1,
        "noop": 0,
    }
    assert outcomes["by_horizon"]["15m"]["counts"] == {
        "filled": 3,
        "expired": 0,
        "insufficient_depth": 0,
        "noop": 1,
    }
    assert outcomes["close_to_quote_ms"]["count"] == 7

    paired = report["paired_comparison"]
    assert paired["paired_count"] == 0
    assert paired["unpaired_native_fills"] == 7
    assert paired["unpaired_reasons"] == {
        "no_proxy_fill": 1,
        "missing_proxy_timing": 1,
        "target_or_direction_mismatch": 2,
        "ambiguous_duplicate": 3,
    }
    assert paired["by_horizon"]["1m"]["unpaired_reasons"] == {
        "no_proxy_fill": 1,
        "missing_proxy_timing": 0,
        "target_or_direction_mismatch": 2,
        "ambiguous_duplicate": 0,
    }
    assert paired["by_horizon"]["5m"]["unpaired_reasons"]["missing_proxy_timing"] == 1
    assert paired["by_horizon"]["15m"]["unpaired_reasons"]["ambiguous_duplicate"] == 3


def test_truncated_sim_jsonl_readonly_files_and_bad_db_refusal(tmp_path: Path) -> None:
    sample = _load_native_day_sample()
    db_path = _make_ledger(
        tmp_path / "stream.sqlite3",
        signals=[sample["signal"]],
        events=[sample["proxy"]],
    )

    # 1) Missing sim_execution.jsonl is treated as empty without creating it.
    empty_report = build_day_report(tmp_path, start_sec=3600, end_sec=3660)
    assert empty_report["native_outcomes"]["total"] == 0
    assert not (tmp_path / "sim_execution.jsonl").exists()

    # 2) Truncated trailing line without '\n' is discarded without modifying the file.
    sim_path = _write_sim_jsonl(
        tmp_path / "sim_execution.jsonl",
        [{"type": "heartbeat"}, sample["native"]],
        raw_tail=b'{"type":"sim_execution","status":"filled","symbol":"ETHUSDT"',
    )
    before_db = db_path.read_bytes()
    before_sim = sim_path.read_bytes()
    db_path.chmod(0o444)
    sim_path.chmod(0o444)
    try:
        report = build_day_report(tmp_path, start_sec=3600, end_sec=3660)
        assert report["native_outcomes"]["counts"]["filled"] == 1
        assert report["paired_comparison"]["paired_count"] == 1
        assert db_path.read_bytes() == before_db
        assert sim_path.read_bytes() == before_sim
    finally:
        db_path.chmod(0o644)
        sim_path.chmod(0o644)

    # 3) Non-paper / wrong-schema / missing-snapshot databases are refused with ValueError.
    bad_schema_db = _make_ledger(
        tmp_path / "bad_schema.sqlite3",
        snapshot={"schema": "neucast.forward.v2", "is_paper_only": True},
    )
    with pytest.raises(ValueError):
        build_day_report(sqlite_path=bad_schema_db, sim_jsonl_path=sim_path, start_sec=3600, end_sec=3660)

    non_paper_db = _make_ledger(
        tmp_path / "non_paper.sqlite3",
        snapshot={"schema": SCHEMA, "is_paper_only": False},
    )
    with pytest.raises(ValueError):
        build_day_report(sqlite_path=non_paper_db, sim_jsonl_path=sim_path, start_sec=3600, end_sec=3660)

    int_truthy_db = _make_ledger(
        tmp_path / "int_truthy.sqlite3",
        snapshot={"schema": SCHEMA, "is_paper_only": 1},
    )
    with pytest.raises(ValueError):
        build_day_report(sqlite_path=int_truthy_db, sim_jsonl_path=sim_path, start_sec=3600, end_sec=3660)

    empty_db = tmp_path / "empty.sqlite3"
    sqlite3.connect(empty_db).close()
    with pytest.raises(ValueError):
        build_day_report(sqlite_path=empty_db, sim_jsonl_path=sim_path, start_sec=3600, end_sec=3660)


def test_cli_stdout_and_atomic_out_file(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    sample = _load_native_day_sample()
    db_path = _make_ledger(
        tmp_path / "stream.sqlite3",
        signals=[sample["signal"]],
        events=[sample["proxy"]],
    )
    sim_path = _write_sim_jsonl(tmp_path / "sim_execution.jsonl", [sample["native"]])

    rc_stdout = main(["--root", str(tmp_path), "--start-sec", "3600", "--end-sec", "3660"])
    assert rc_stdout == 0
    stdout_payload = json.loads(capsys.readouterr().out)
    assert stdout_payload["paired_comparison"]["improvement_bps"]["p50"] == pytest.approx(10.0)

    out_path = tmp_path / "nested" / "day_report.json"
    rc_file = main(
        [
            "--sqlite",
            str(db_path),
            "--sim-jsonl",
            str(sim_path),
            "--start-sec",
            "3600",
            "--end-sec",
            "3660",
            "--out",
            str(out_path),
        ]
    )
    assert rc_file == 0
    assert out_path.is_file()
    assert (out_path.stat().st_mode & 0o777) == 0o644
    assert list(out_path.parent.iterdir()) == [out_path]
    written = json.loads(out_path.read_text(encoding="utf-8"))
    assert written == stdout_payload


def test_live_concurrent_wal_writer_and_locked_execution_journal(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.highfreq.stream.execution import ExecutionJournal
    from app.highfreq.stream.store import load_state, open_db, record_decisions, record_quotes

    connect_calls: list[tuple[str, bool]] = []
    real_connect = sqlite3.connect

    def _spy_connect(database: Any, *args: Any, **kwargs: Any) -> sqlite3.Connection:
        connect_calls.append((str(database), bool(kwargs.get("uri"))))
        return real_connect(database, *args, **kwargs)

    db = open_db(tmp_path / "stream.sqlite3")
    journal = ExecutionJournal(tmp_path)
    try:
        state = load_state(db)
        signals = [
            {
                "symbol": "BTCUSDT",
                "horizon": "1m",
                "close_sec": 3600,
                "weight": 0.1,
                "gated_weight": 0.1,
                "pred_bps": 25.0,
                "prob_up": 0.62,
                "atr_pct": 0.004,
                "tox": False,
            }
        ]
        new_sigs = record_decisions(db, state, signals, [], decision_wall_ms=3600120, infer_ms=4.25)
        targets = journal.targets(new_sigs, 3600120)
        assert len(targets) == 1
        journal.record(
            {
                "type": "sim_execution",
                "status": "filled",
                "symbol": "BTCUSDT",
                "horizon": "1m",
                "close_sec": 3600,
                "decision_ms": 3600120,
                "recv_ms": 3600151,
                "event_ms": 3600145,
                "update_id": 7,
                "weight": 0.1,
                "old_units": 0.0,
                "new_units": 0.02,
                "delta_units": 0.02,
                "fill_price": 50000.0,
                "turnover_usd": 1000.0,
            },
            3600153,
        )
        record_quotes(
            db,
            state,
            [
                {
                    "symbol": "BTCUSDT",
                    "ts_sec": 3601,
                    "microprice": 50000.0,
                    "mark_price": 50000.0,
                    "spread_bps": 0.2,
                    "funding_rate": 0.0001,
                    "next_funding_ms": (3601 + 7200) * 1000,
                }
            ],
            now_sec=3601,
        )

        # Both the live WAL writer connection AND ExecutionJournal (holding flock LOCK_EX) remain open!
        monkeypatch.setattr(sqlite3, "connect", _spy_connect)
        report = build_day_report(tmp_path, start_sec=3600, end_sec=3660)
        assert connect_calls == [(f"file:{tmp_path / 'stream.sqlite3'}?mode=ro", True)]
        assert report["predictions"]["1m"]["partial_batches"] == 1
        assert report["native_outcomes"]["counts"]["filled"] == 1
    finally:
        journal.close()
        db.close()
