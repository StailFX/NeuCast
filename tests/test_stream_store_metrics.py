import asyncio
import json
import math
import sqlite3
import sys
from pathlib import Path

import pytest

from app.highfreq.stream import store
from app.highfreq.stream.bridge import DEFAULT_STREAM_BINARY, StreamBridge
from app.highfreq.stream.metrics import format_stream_metrics, write_prom_atomic
from app.highfreq.stream.store import (
    DEFAULT_ROOT,
    SCHEMA,
    load_state,
    open_db,
    record_decisions,
    record_quotes,
)


def _oi(ts_sec: int = 3590, status: str = "NORMAL") -> list[dict]:
    return [{"symbol": "BTCUSDT", "ts_sec": ts_sec, "squeeze_status": status}]


def _signal(
    horizon: str = "15m",
    *,
    symbol: str = "BTCUSDT",
    close_sec: int = 3600,
    weight: float = 0.3,
    pred_bps: float = 22.0,
    prob_up: float = 0.60,
    atr_pct: float = 0.004,
    tox: bool = False,
) -> dict:
    return {
        "symbol": symbol,
        "horizon": horizon,
        "close_sec": close_sec,
        "weight": weight,
        "gated_weight": weight,
        "pred_bps": pred_bps,
        "prob_up": prob_up,
        "atr_pct": atr_pct,
        "tox": tox,
    }


def _tick(ts_sec: int, *, symbol: str = "BTCUSDT", price: float = 50000.0) -> dict:
    return {
        "symbol": symbol,
        "ts_sec": ts_sec,
        "microprice": price,
        "mark_price": price,
        "spread_bps": 0.2,
        "funding_rate": 0.0001,
        "next_funding_ms": (ts_sec + 7200) * 1000,
    }


def test_subsecond_decision_and_1s_causal_fill_persisted(tmp_path: Path) -> None:
    assert SCHEMA == "neucast.forward.stream.v3"
    assert DEFAULT_ROOT == Path("/var/lib/neucast-forward-stream")

    db_path = tmp_path / "stream.sqlite3"
    db = open_db(db_path)
    try:
        mode = db.execute("PRAGMA journal_mode;").fetchone()[0].lower()
        assert mode == "wal"
        state = load_state(db)
        assert state["schema"] == SCHEMA
        assert state["is_paper_only"] is True
        assert set(state["hft"]["books"]) == {"1m", "5m", "15m"}
        assert set(state["sniper"]["bots"]) == {"sniper_v2_20x", "sniper_v2_50x"}

        accepted = record_decisions(
            db,
            state,
            [_signal("15m", close_sec=3600)],
            _oi(3590),
            decision_wall_ms=3600_120,
            infer_ms=4.25,
        )
        assert len(accepted) == 1
        assert accepted[0]["decision_sec"] == 3600
        assert state["decision_lag_ms"]["15m"] == [120.0]
        assert state["infer_latency_ms"]["15m"] == [4.25]

        # Duplicate decision call is idempotent.
        dup = record_decisions(
            db,
            state,
            [_signal("15m", close_sec=3600)],
            _oi(3590),
            decision_wall_ms=3600_250,
            infer_ms=3.1,
        )
        assert dup == []
        assert state["decision_lag_ms"]["15m"] == [120.0]

        reloaded = load_state(db)
        assert reloaded["decision_lag_ms"]["15m"] == [120.0]
        assert reloaded["n_signals"] == 1

        # Quote at ts_sec == decision_sec (3600) cannot fill causally.
        assert record_quotes(db, state, [_tick(3600)], now_sec=3600) == []
        assert state["hft"]["books"]["15m"]["n_fills"] == 0

        # Next causal USDM 1s quote at ts_sec = 3601 fills both HFT 15m and Sniper 20x/50x.
        events = record_quotes(db, state, [_tick(3601)], now_sec=3601)
        hft_fills = [e for e in events if e["event"] == "HFT_FILL"]
        sniper_opens = [e for e in events if e["event"] == "OPEN"]
        assert len(hft_fills) == 2
        assert len(sniper_opens) == 2
        assert all(e["fill_sec"] == 3601 for e in hft_fills)
        assert all(e["entry_sec"] == 3601 for e in sniper_opens)

        lags = state["candle_to_fill_lag_sec"]
        assert lags["books_15m"] == 1
        assert lags["gated_15m"] == 1
        assert lags["sniper_v2_20x"] == 1
        assert lags["sniper_v2_50x"] == 1

        persisted = load_state(db)
        assert persisted["n_events"] == 4
        assert persisted["candle_to_fill_lag_sec"] == lags
        assert persisted["cursor"] == 3601
    finally:
        db.close()


def test_cross_call_15m_to_1h_toxicity_cache_sharing(tmp_path: Path) -> None:
    db = open_db(tmp_path / "tox.sqlite3")
    try:
        state = load_state(db)

        # Separate call 1: 15m bar at close_sec=7200 is toxic.
        out_15m = record_decisions(
            db,
            state,
            [_signal("15m", close_sec=7200, tox=True)],
            _oi(7190),
            decision_wall_ms=7200_080,
            infer_ms=2.0,
        )
        assert len(out_15m) == 1
        assert out_15m[0]["tox"] is True
        assert state["tox_15m"]["BTCUSDT:7200"] is True

        # Separate call 2: 1h bar at close_sec=7200 arrives later with tox=False raw field.
        out_1h = record_decisions(
            db,
            state,
            [_signal("1h", close_sec=7200, tox=False)],
            _oi(7190),
            decision_wall_ms=7200_450,
            infer_ms=6.5,
        )
        assert len(out_1h) == 1
        assert out_1h[0]["tox"] is True
        assert state["sniper"]["bots"]["sniper_v2_20x"]["rejects"]["tox"] == 2

        row = db.execute(
            "SELECT payload FROM signals WHERE symbol='BTCUSDT' AND hz='1h' AND close_sec=7200"
        ).fetchone()
        assert row is not None
        assert json.loads(row[0])["tox"] is True

        # Uncached 1h close_sec defaults tox to False, and cache caps at 64 entries.
        out_uncached = record_decisions(
            db,
            state,
            [_signal("1h", symbol="ETHUSDT", close_sec=7200, tox=True)],
            _oi(7190),
            decision_wall_ms=7200_500,
            infer_ms=5.0,
        )
        assert len(out_uncached) == 1
        assert out_uncached[0]["tox"] is False

        for idx in range(70):
            ts = 10_800 + idx * 900
            record_decisions(
                db,
                state,
                [_signal("15m", close_sec=ts, tox=(idx % 2 == 0))],
                _oi(ts - 10),
                decision_wall_ms=ts * 1000 + 50,
                infer_ms=1.5,
            )
        assert len(state["tox_15m"]) == 64
    finally:
        db.close()


def test_foreign_schema_and_non_paper_refusal_with_rollback(tmp_path: Path) -> None:
    db = open_db(tmp_path / "guard.sqlite3")
    try:
        state = load_state(db)
        record_quotes(db, state, [_tick(3601)], now_sec=3601, flush_snapshot=True)
        assert load_state(db)["updated_sec"] == 3601

        state["is_paper_only"] = False
        with pytest.raises(ValueError):
            record_decisions(
                db, state, [_signal()], _oi(3590), decision_wall_ms=3600_100, infer_ms=1.0
            )
        with pytest.raises(ValueError):
            record_quotes(db, state, [_tick(3602)], now_sec=3602, flush_snapshot=True)
        assert load_state(db)["updated_sec"] == 3601

        bad_schema = load_state(db)
        bad_schema["schema"] = "neucast.forward.v2"
        with pytest.raises(ValueError):
            record_quotes(db, bad_schema, [_tick(3602)], now_sec=3602, flush_snapshot=True)
        assert load_state(db)["updated_sec"] == 3601

        # Persisted foreign schema or missing snapshot with existing ledger is refused on load.
        with sqlite3.connect(tmp_path / "foreign.sqlite3") as foreign_db:
            open_db(tmp_path / "foreign.sqlite3").close()
            foreign_db.execute(
                "INSERT INTO snapshot VALUES(1, ?)",
                (json.dumps({"schema": "neucast.forward.v2", "is_paper_only": True}),),
            )
            foreign_db.commit()
            with pytest.raises(ValueError):
                load_state(foreign_db)

            foreign_db.execute("DELETE FROM snapshot")
            foreign_db.execute(
                "INSERT INTO signals VALUES('BTCUSDT', '15m', 3600, '{}')"
            )
            foreign_db.commit()
            with pytest.raises(ValueError):
                load_state(foreign_db)
    finally:
        db.close()


def test_prometheus_exposition_units_headers_and_atomic_write(tmp_path: Path) -> None:
    db = open_db(tmp_path / "metrics.sqlite3")
    try:
        state = load_state(db)
        # Include BTC (fills) + ETH (low prob -> sniper confidence reject) so rejected family emits.
        record_decisions(
            db,
            state,
            [
                _signal("15m", symbol="BTCUSDT", close_sec=3600),
                _signal("15m", symbol="ETHUSDT", close_sec=3600, prob_up=0.52),
            ],
            _oi(3590),
            decision_wall_ms=3600_120,
            infer_ms=4.25,
        )
        record_quotes(
            db,
            state,
            [_tick(3601, symbol="BTCUSDT"), _tick(3601, symbol="ETHUSDT", price=3000.0)],
            now_sec=3601,
        )
        prom = format_stream_metrics(state)
    finally:
        db.close()

    assert prom.endswith("\n")
    lines = prom.splitlines()
    help_names: list[str] = []
    type_names: list[str] = []
    seen_families: set[str] = set()
    current_family: str | None = None

    for line in lines:
        assert line.strip() == line and line
        if line.startswith("# HELP "):
            parts = line.split(" ", 3)
            name = parts[2]
            assert name not in help_names, f"Duplicate # HELP for {name}"
            help_names.append(name)
        elif line.startswith("# TYPE "):
            parts = line.split(" ", 3)
            assert parts[3] == "gauge"
            name = parts[2]
            assert name not in type_names, f"Duplicate # TYPE for {name}"
            type_names.append(name)
        else:
            assert not line.startswith("#")
            metric = line.split("{", 1)[0].split(" ", 1)[0]
            assert metric.startswith("neucast_stream_")
            assert not metric.endswith(("_sec", "_ms"))
            assert "_sec_" not in metric and "_ms_" not in metric
            assert metric in help_names and metric in type_names
            if metric != current_family:
                assert metric not in seen_families, f"Interleaved family {metric}"
                seen_families.add(metric)
                current_family = metric
            val_str = line.rsplit(" ", 1)[1]
            val = float(val_str)
            assert math.isfinite(val)

    assert set(help_names) == seen_families
    assert set(type_names) == seen_families
    assert 'neucast_stream_decision_lag_seconds{horizon="15m"} 0.12' in lines
    assert 'neucast_stream_decision_lag_p50_seconds{horizon="15m"} 0.12' in lines
    assert 'neucast_stream_decision_lag_p95_seconds{horizon="15m"} 0.12' in lines
    assert 'neucast_stream_infer_latency_seconds{horizon="15m"} 0.00425' in lines
    assert 'neucast_stream_candle_to_fill_lag_seconds{bot="books_15m"} 1' in lines
    assert 'neucast_stream_candle_to_fill_lag_seconds{bot="sniper_v2_20x"} 1' in lines
    assert 'neucast_stream_last_lag_seconds{bot="books_15m"} 1' in lines
    assert 'neucast_stream_rejected{bot="sniper_v2_20x",reason="confidence"} 1' in lines
    assert 'neucast_stream_rust_shadow_mismatch{status="disabled"} 0' in lines

    prom_file = tmp_path / "prom" / "neucast_forward_stream.prom"
    write_prom_atomic(prom_file, prom)
    assert prom_file.read_text(encoding="utf-8") == prom
    assert (prom_file.stat().st_mode & 0o777) == 0o644
    assert list(prom_file.parent.iterdir()) == [prom_file]


def test_stream_bridge_async_subprocess_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert DEFAULT_STREAM_BINARY.name == "stream-core"
    assert DEFAULT_STREAM_BINARY.parts[-4:] == ("rust", "stream_core", "target", "debug", "stream-core")[-4:]

    script = tmp_path / "fake_stream_core.py"
    script.write_text(
        f"#!{sys.executable}\n"
        "import json, sys\n"
        "first = True\n"
        "for raw in sys.stdin:\n"
        "    if first:\n"
        "        sys.stdout.write('MALFORMED_STDOUT_LINE\\n\\n[1,2,3]\\n')\n"
        "        sys.stdout.flush()\n"
        "        first = False\n"
        "    obj = json.loads(raw)\n"
        "    if obj.get('op') == 'eof':\n"
        "        break\n"
        "    sys.stdout.write(json.dumps({'echo': obj}, separators=(',', ':')) + '\\n')\n"
        "    sys.stdout.flush()\n",
        encoding="utf-8",
    )
    script.chmod(0o755)
    monkeypatch.setenv("NEUCAST_STREAM_CORE_BIN", str(script))

    async def _exercise() -> None:
        async with StreamBridge() as bridge:
            assert bridge.binary == script
            with pytest.raises(ValueError):
                await bridge.send({"op": "bad", "x": float("nan")})

            await bridge.send({"op": "go_live"})
            msg1 = await bridge.recv()
            assert msg1 == {"echo": {"op": "go_live"}}

            with pytest.raises(ValueError):
                await bridge.send_raw_ws("coinm", 1700000000000, '{"e":"trade"}')

            # Empty and non-object payloads are skipped without sending anything.
            await bridge.send_raw_ws("spot", 1700000000100, "  \r\n  ")
            await bridge.send_raw_ws("usdm", 1700000000101, b"[1, 2, 3]\n")

            await bridge.send_raw_ws(
                "spot",
                1700000000120,
                b'{"e":"trade",\r\n"s":"BTCUSDT",\n"p":"50000.0"}\n',
            )
            msg2 = await bridge.recv()
            assert msg2 == {
                "echo": {
                    "op": "ws",
                    "venue": "spot",
                    "recv_ms": 1700000000120,
                    "msg": {"e": "trade", "s": "BTCUSDT", "p": "50000.0"},
                }
            }

            # Trigger real stdout EOF from child before bridge.close().
            await bridge.send({"op": "eof"})
            assert await bridge.recv() is None
            await bridge.close()
            assert await bridge.recv() is None

    asyncio.run(_exercise())


def test_rolling_300_cap_percentiles_and_shadow_propagation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.highfreq import forward_runner

    monkeypatch.setattr(
        forward_runner,
        "run_shadow",
        lambda *_a, **_kw: {
            "status": "mismatch",
            "enabled": True,
            "mismatch_count": 2,
            "sample_count": 1,
            "latency_ms": 1.5,
        },
    )
    db = open_db(tmp_path / "cap.sqlite3")
    try:
        state = load_state(db)
        for i in range(305):
            close = 3600 + i * 60
            record_decisions(
                db,
                state,
                [_signal("1m", close_sec=close)],
                _oi(close - 5),
                decision_wall_ms=close * 1000 + (100 + i),
                infer_ms=2.0 + (i % 5),
            )
        assert len(state["decision_lag_ms"]["1m"]) == 300
        assert len(state["infer_latency_ms"]["1m"]) == 300
        assert state["decision_lag_ms"]["1m"][0] == 105.0
        assert state["decision_lag_ms"]["1m"][-1] == 404.0

        last_close = 3600 + 304 * 60
        record_quotes(db, state, [_tick(last_close + 1)], now_sec=last_close + 1)
        assert state["n_shadow_mismatches"] == 2

        prom = format_stream_metrics(state)
        assert 'neucast_stream_rust_shadow_mismatch{status="mismatch"} 2' in prom
        assert "neucast_stream_rust_shadow_latency_seconds 0.0015" in prom
        assert 'neucast_stream_decision_lag_seconds{horizon="1m"} 0.404' in prom
        assert 'neucast_stream_decision_lag_p50_seconds{horizon="1m"} 0.2545' in prom
        assert 'neucast_stream_decision_lag_p95_seconds{horizon="1m"} 0.38905' in prom
    finally:
        db.close()


def test_serialized_signals_include_decision_and_infer_ms_without_memory_mutation(
    tmp_path: Path,
) -> None:
    db = open_db(tmp_path / "signals_timing.sqlite3")
    try:
        state = load_state(db)
        raw_15m = _signal("15m", symbol="BTCUSDT", close_sec=3600)
        accepted = record_decisions(
            db,
            state,
            [raw_15m],
            _oi(3590),
            decision_wall_ms=3600_120,
            infer_ms=4.25,
        )
        assert len(accepted) == 1
        assert "decision_ms" not in accepted[0]
        assert "infer_ms" not in accepted[0]
        assert "pending" not in state["hft"]["books"]["15m"]
        assert "decision_ms" not in state["hft"]["pending"]["BTCUSDT"][0]
        assert "infer_ms" not in state["hft"]["pending"]["BTCUSDT"][0]
        assert "decision_ms" not in state["sniper"]["pending"]["BTCUSDT:15m:3600"]
        assert "infer_ms" not in state["sniper"]["pending"]["BTCUSDT:15m:3600"]

        snapshot_raw = db.execute("SELECT payload FROM snapshot WHERE id=1").fetchone()[0]
        assert "decision_ms" not in snapshot_raw
        assert "infer_ms" not in snapshot_raw

        payload_raw = db.execute(
            "SELECT payload FROM signals WHERE symbol='BTCUSDT' AND hz='15m' AND close_sec=3600"
        ).fetchone()[0]
        stored = json.loads(payload_raw)
        assert stored["decision_ms"] == 3600_120
        assert type(stored["decision_ms"]) is int
        assert '"decision_ms":3600120' in payload_raw
        assert stored["infer_ms"] == 4.25
        assert {k: stored[k] for k in accepted[0]} == accepted[0]
        assert set(stored) == set(accepted[0]) | {"decision_ms", "infer_ms"}

        # Duplicate decision call does NOT overwrite first persisted timing in SQLite.
        dup = record_decisions(
            db,
            state,
            [raw_15m],
            _oi(3590),
            decision_wall_ms=3600_987,
            infer_ms=19.5,
        )
        assert dup == []
        stored_after_dup = json.loads(
            db.execute(
                "SELECT payload FROM signals WHERE symbol='BTCUSDT' AND hz='15m' AND close_sec=3600"
            ).fetchone()[0]
        )
        assert stored_after_dup == stored

        # Non-int finite decision_wall_ms rounds to 3 decimals and negative infer_ms clamps to 0.0.
        accepted_1m = record_decisions(
            db,
            state,
            [_signal("1m", symbol="ETHUSDT", close_sec=3600)],
            _oi(3590),
            decision_wall_ms=3600_120.4567,  # type: ignore[arg-type]
            infer_ms=-0.5,
        )
        assert len(accepted_1m) == 1
        assert "decision_ms" not in accepted_1m[0]
        assert "infer_ms" not in accepted_1m[0]
        stored_1m = json.loads(
            db.execute(
                "SELECT payload FROM signals WHERE symbol='ETHUSDT' AND hz='1m' AND close_sec=3600"
            ).fetchone()[0]
        )
        assert stored_1m["decision_ms"] == 3600_120.457
        assert stored_1m["infer_ms"] == 0.0
    finally:
        db.close()


def test_record_quotes_persists_entry_observed_ms_only_on_hft_fills(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.highfreq import forward_runner

    clock_sec = 3602.0509
    monkeypatch.setattr(store.time, "time", lambda: clock_sec)

    orig_record_shadow = forward_runner._record_shadow
    shadow_events_seen: list[dict] = []

    def _spy_shadow(state: dict, seed_quotes: list[dict], python_events: list[dict]) -> None:
        nonlocal clock_sec
        shadow_events_seen.extend(dict(e) for e in python_events)
        assert all("observed_ms" not in e for e in python_events)
        # Advance wall clock mid-call to verify observed_ms was captured at entry to record_quotes.
        clock_sec = 3609.999
        orig_record_shadow(state, seed_quotes, python_events)

    monkeypatch.setattr(forward_runner, "_record_shadow", _spy_shadow)

    db = open_db(tmp_path / "events_timing.sqlite3")
    try:
        state = load_state(db)
        record_decisions(
            db,
            state,
            [_signal("15m", symbol="BTCUSDT", close_sec=3600)],
            _oi(3590),
            decision_wall_ms=3600_120,
            infer_ms=4.25,
        )

        events = record_quotes(db, state, [_tick(3601)], now_sec=3601)
        assert len(events) == 4
        assert len(shadow_events_seen) == 4
        assert all("observed_ms" not in e for e in events)

        # Trigger Sniper CLOSE (DATA_GAP exit > 15s later) to confirm CLOSE also omits observed_ms.
        clock_sec = 3625.777
        close_events = record_quotes(db, state, [_tick(3625)], now_sec=3625)
        assert len(close_events) == 2
        assert all(e["event"] == "CLOSE" and "observed_ms" not in e for e in close_events)

        persisted_events = [
            json.loads(r[0]) for r in db.execute("SELECT payload FROM events ORDER BY id")
        ]
        assert len(persisted_events) == 6

        persisted_hft = [e for e in persisted_events if e["event"] == "HFT_FILL"]
        persisted_open = [e for e in persisted_events if e["event"] == "OPEN"]
        persisted_close = [e for e in persisted_events if e["event"] == "CLOSE"]
        assert {e["variant"] for e in persisted_hft} == {"books", "gated"}
        assert len(persisted_open) == 2
        assert len(persisted_close) == 2

        mem_hft = [e for e in events if e["event"] == "HFT_FILL"]
        for mem_e, db_e in zip(mem_hft, persisted_hft):
            assert db_e["observed_ms"] == 3602_050
            assert type(db_e["observed_ms"]) is int
            assert {k: db_e[k] for k in mem_e} == mem_e
            assert set(db_e) == set(mem_e) | {"observed_ms"}

        mem_open = [e for e in events if e["event"] == "OPEN"]
        assert persisted_open == mem_open
        assert all("observed_ms" not in e for e in persisted_open)
        assert persisted_close == close_events
        assert all("observed_ms" not in e for e in persisted_close)

        snapshot_raw = db.execute("SELECT payload FROM snapshot WHERE id=1").fetchone()[0]
        assert "observed_ms" not in snapshot_raw
    finally:
        db.close()


def test_backward_compatible_preexisting_signals_and_events_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "legacy_compat.sqlite3"
    db = open_db(db_path)
    try:
        state = load_state(db)
        legacy_signal = {
            "symbol": "BTCUSDT",
            "horizon": "15m",
            "close_sec": 3600,
            "decision_sec": 3600,
            "weight": 0.3,
            "gated_weight": 0.3,
            "pred_bps": 22.0,
            "prob_up": 0.60,
            "atr_pct": 0.004,
            "tox": False,
            "squeeze": "NORMAL",
        }
        legacy_fill = {
            "event": "HFT_FILL",
            "variant": "books",
            "symbol": "BTCUSDT",
            "horizon": "15m",
            "close_sec": 3600,
            "decision_sec": 3600,
            "fill_sec": 3601,
            "ts_sec": 3601,
            "fill_price": 50005.5,
            "old_weight": 0.0,
            "new_weight": 0.3,
            "weight": 0.3,
            "delta_units": 0.06,
            "turnover_usd": 3000.33,
            "spread_bps": 0.2,
        }
        state["n_signals"] = 1
        state["n_events"] = 1
        with db:
            db.execute(
                "INSERT INTO signals VALUES(?,?,?,?)",
                ("BTCUSDT", "15m", 3600, json.dumps(legacy_signal, separators=(",", ":"))),
            )
            db.execute(
                "INSERT INTO events(payload) VALUES (?)",
                (json.dumps(legacy_fill, separators=(",", ":")),),
            )
            db.execute(
                "INSERT OR REPLACE INTO snapshot VALUES(1, ?)",
                (json.dumps(state, separators=(",", ":")),),
            )
    finally:
        db.close()

    monkeypatch.setattr(store.time, "time", lambda: 4501.333)
    db2 = open_db(db_path)
    try:
        reloaded = load_state(db2)
        assert reloaded["n_signals"] == 1
        assert reloaded["n_events"] == 1

        # Re-submitting the legacy bar is ignored and preserves the legacy payload without timing keys.
        assert (
            record_decisions(
                db2,
                reloaded,
                [_signal("15m", symbol="BTCUSDT", close_sec=3600)],
                _oi(3590),
                decision_wall_ms=3600_500,
                infer_ms=5.0,
            )
            == []
        )

        # Appending a new bar and fill persists timing keys alongside legacy rows.
        accepted = record_decisions(
            db2,
            reloaded,
            [_signal("15m", symbol="BTCUSDT", close_sec=4500, weight=-0.2, prob_up=0.35, pred_bps=-25.0)],
            _oi(4490),
            decision_wall_ms=4500_210,
            infer_ms=3.75,
        )
        assert len(accepted) == 1
        record_quotes(db2, reloaded, [_tick(4501)], now_sec=4501)

        signals_rows = [
            (close_sec, json.loads(payload))
            for close_sec, payload in db2.execute(
                "SELECT close_sec, payload FROM signals ORDER BY close_sec"
            )
        ]
        assert len(signals_rows) == 2
        assert signals_rows[0] == (3600, legacy_signal)
        assert "decision_ms" not in signals_rows[0][1]
        assert "infer_ms" not in signals_rows[0][1]
        assert signals_rows[1][0] == 4500
        assert signals_rows[1][1]["decision_ms"] == 4500_210
        assert signals_rows[1][1]["infer_ms"] == 3.75

        events_rows = [
            json.loads(payload)
            for (payload,) in db2.execute("SELECT payload FROM events ORDER BY id")
        ]
        assert events_rows[0] == legacy_fill
        assert "observed_ms" not in events_rows[0]
        new_hft = [e for e in events_rows[1:] if e["event"] == "HFT_FILL"]
        new_open = [e for e in events_rows[1:] if e["event"] == "OPEN"]
        assert len(new_hft) == 2
        assert all(e["observed_ms"] == 4501_333 for e in new_hft)
        assert len(new_open) == 2
        assert all("observed_ms" not in e for e in new_open)
    finally:
        db2.close()
