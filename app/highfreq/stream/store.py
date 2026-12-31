"""Isolated SQLite WAL ledger and SIM-ONLY state store for Streaming Forward V3."""

import json
import math
import sqlite3
import time
from pathlib import Path

from app.highfreq import forward_runner
from app.highfreq.forward_hft import step_hft
from app.highfreq.sniper_v2 import step_sniper

SCHEMA = "neucast.forward.stream.v3"
DEFAULT_ROOT = Path("/var/lib/neucast-forward-stream")
_QUOTE_KEYS = {"symbol", "ts_sec", "microprice", "spread_bps", "mark_price", "funding_rate", "next_funding_ms"}
_MARK_INTERVAL_SEC = 300
_DDL = (
    "CREATE TABLE IF NOT EXISTS snapshot (id INTEGER PRIMARY KEY, payload TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS signals (symbol TEXT, hz TEXT, close_sec INTEGER, payload TEXT NOT NULL, PRIMARY KEY(symbol,hz,close_sec))",
    "CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, payload TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS funding_marks (symbol TEXT NOT NULL, ts_sec INTEGER NOT NULL, "
    "payload TEXT NOT NULL, PRIMARY KEY(symbol, ts_sec))",
)

def _check(state: dict) -> None:
    if not isinstance(state, dict) or state.get("schema") != SCHEMA or state.get("is_paper_only") is not True:
        raise ValueError("Refusing incompatible forward stream v3 state")

def _persist(db: sqlite3.Connection, state: dict, events: list[dict], *, observed_ms: int | None = None) -> None:
    if events:
        rows = [(forward_runner.encode(dict(e, observed_ms=observed_ms) if observed_ms is not None and e.get("event") == "HFT_FILL" else e),) for e in events]
        db.executemany("INSERT INTO events(payload) VALUES (?)", rows)
        state["n_events"] = int(state.get("n_events", 0)) + len(events)
    db.execute("INSERT OR REPLACE INTO snapshot VALUES(1, ?)", (forward_runner.encode(state),))


def open_db(path: Path) -> sqlite3.Connection:
    target = Path(path)
    if str(target) != ":memory:":
        target.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(target, timeout=5)
    for sql in ("PRAGMA journal_mode=WAL;", "PRAGMA synchronous=NORMAL;", *_DDL):
        db.execute(sql)
    return db


def load_state(db: sqlite3.Connection, hft_profile: str = "legacy") -> dict:
    for sql in _DDL:
        db.execute(sql)
    if row := db.execute("SELECT payload FROM snapshot WHERE id=1").fetchone():
        state = json.loads(row[0])
        _check(state)
    elif db.execute("SELECT 1 FROM signals UNION ALL SELECT 1 FROM events LIMIT 1").fetchone():
        raise ValueError("Missing snapshot with existing ledger")
    else:
        state = {"schema": SCHEMA, "is_paper_only": True, "hft": {}, "sniper": {}, "n_signals": 0, "n_events": 0, "n_shadow_mismatches": 0, "decision_lag_ms": {}, "infer_latency_ms": {}, "candle_to_fill_lag_sec": {}, "tox_15m": {}}
    step_hft(state.setdefault("hft", {}), [], [], profile=hft_profile)
    step_sniper(state.setdefault("sniper", {}), [], [])
    return state


def record_decisions(db: sqlite3.Connection, state: dict, raw_rows: list[dict], oi_radar: list[dict], *,
                     decision_wall_ms: int, infer_ms: float, hft_profile: str = "legacy") -> list[dict]:
    _check(state)
    if isinstance(decision_wall_ms, bool) or isinstance(infer_ms, bool) or not (math.isfinite(decision_wall_ms) and math.isfinite(infer_ms)):
        raise ValueError("Decision timing must be finite numbers")
    tox_cache = state.setdefault("tox_15m", {})
    for r in raw_rows:
        if r.get("horizon") == "15m" and {"symbol", "close_sec", "tox"} <= r.keys():
            tox_cache.pop(key := f"{r['symbol']}:{int(r['close_sec'])}", None)
            tox_cache[key] = bool(r["tox"])
    while len(tox_cache) > 64:
        tox_cache.pop(next(iter(tox_cache)))
    patched = [dict(r, tox=bool(tox_cache.get(f"{r['symbol']}:{int(r['close_sec'])}", False))) if r.get("horizon") == "1h" and {"symbol", "close_sec"} <= r.keys() else dict(r) for r in raw_rows]
    decision_sec = max(int(decision_wall_ms // 1000), max((int(r["close_sec"]) for r in raw_rows), default=0))
    signals = forward_runner.decisions(patched, oi_radar, decision_sec)
    for s in signals:
        if s["horizon"] == "1h":
            s["tox"] = bool(tox_cache.get(f"{s['symbol']}:{int(s['close_sec'])}", False))
    decision_ms = decision_wall_ms if type(decision_wall_ms) is int else round(float(decision_wall_ms), 3)
    infer_val = max(0.0, round(float(infer_ms), 3))
    with db:
        new = [r for r in signals if db.execute("INSERT OR IGNORE INTO signals VALUES(?,?,?,?)", (r["symbol"], r["horizon"], r["close_sec"], forward_runner.encode(dict(r, decision_ms=decision_ms, infer_ms=infer_val)))).rowcount]
        for r in new:
            hz, lag = r["horizon"], max(0.0, round(float(decision_wall_ms) - int(r["close_sec"]) * 1000.0, 3))
            state.setdefault("decision_lag_ms", {})[hz] = (state.get("decision_lag_ms", {}).get(hz, []) + [lag])[-300:]
            state.setdefault("infer_latency_ms", {})[hz] = (state.get("infer_latency_ms", {}).get(hz, []) + [infer_val])[-300:]
            state.setdefault("decisions", {})[hz] = r["decision_sec"]
        events = step_hft(state["hft"], new, [], profile=hft_profile) + step_sniper(state["sniper"], new, [])
        state["n_signals"], state["updated_sec"] = int(state.get("n_signals", 0)) + len(new), decision_sec
        if new:
            state["last_decision_sec"] = decision_sec
        _persist(db, state, events)
    return new


def record_quotes(db: sqlite3.Connection, state: dict, ticks: list[dict], *,
                  now_sec: int, flush_snapshot: bool = False, hft_profile: str = "legacy") -> list[dict]:
    observed_ms = int(time.time() * 1000)
    _check(state)
    valid_ticks = [dict(t) for t in ticks if isinstance(t, dict) and _QUOTE_KEYS <= t.keys() and forward_runner.valid_quote(t, int(now_sec) + 5)]
    forward_runner.flag_stale_marks(state, valid_ticks)
    seed_quotes = forward_runner._seed_quotes(state)
    events = step_hft(state["hft"], [], valid_ticks, profile=hft_profile) + step_sniper(state["sniper"], [], valid_ticks)
    lags = state.setdefault("candle_to_fill_lag_sec", {})
    for e in events:
        if e.get("event") == "HFT_FILL":
            lags[f"{e['variant']}_{e['horizon']}"] = int(e["fill_sec"] - e["close_sec"])
        elif e.get("event") == "OPEN":
            lags[e.get("bot") or e["bot_id"]] = int(e["entry_sec"] - e["close_sec"])
    if any(e.get("event") == "HFT_FILL" and e.get("variant") == "books" for e in events):
        forward_runner._record_shadow(state, seed_quotes, events)
    state["updated_sec"] = int(now_sec)
    if valid_ticks:
        state["cursor"] = valid_ticks[-1]["ts_sec"]
    last_marks = state.get("last_funding_marks", {}).copy()
    marks = []
    for tick in valid_ticks:
        sym, ts, due = tick["symbol"], tick["ts_sec"], tick["next_funding_ms"]
        if sym in last_marks:
            last_ts, last_due = last_marks[sym]
            if ts < last_ts or (due == last_due and ts - last_ts < _MARK_INTERVAL_SEC):
                continue
        marks.append((sym, ts, forward_runner.encode({key: tick[key] for key in _QUOTE_KEYS})))
        last_marks[sym] = [ts, due]
    if events or flush_snapshot or marks:
        # Publish the throttle cursor only after both SQLite writes commit.
        snapshot = dict(state, last_funding_marks=last_marks) if marks else state
        with db:
            if marks:
                db.executemany("INSERT OR REPLACE INTO funding_marks(symbol, ts_sec, payload) VALUES(?,?,?)", marks)
            _persist(db, snapshot, events, observed_ms=observed_ms)
        if marks:
            state.update(snapshot)
    return events
