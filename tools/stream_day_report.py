"""Read-only daily evaluation report for Streaming Forward V3 native feeds and SIM execution."""
from __future__ import annotations

import argparse
from contextlib import closing
import json
import math
import os
from pathlib import Path
import sqlite3
import sys
from typing import Any, Iterable

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.highfreq.stream.sim_accounting import compute_native_pnl

LEDGER_SCHEMA, REPORT_SCHEMA = "neucast.forward.stream.v3", "neucast.forward.stream.day_report.v1"
DEFAULT_ROOT = Path("/var/lib/neucast-forward-stream")
SYMBOLS, EXEC_HORIZONS = ("BTCUSDT", "ETHUSDT", "BNBUSDT"), ("1m", "5m", "15m")
PRED_HORIZONS = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600}
NATIVE_STATUSES = ("filled", "expired", "insufficient_depth", "noop")
UNPAIRED_REASONS = ("no_proxy_fill", "missing_proxy_timing", "target_or_direction_mismatch", "ambiguous_duplicate")
_EMPTY_DIST = {"count": 0, "min": None, "p50": None, "p95": None, "p99": None, "max": None, "mean": None}


def _is_int(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, int)


def _is_num(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(val)


def _dist(samples: list[float], *, signed: bool = False) -> dict[str, Any]:
    if not samples:
        return dict(_EMPTY_DIST)
    if any(not _is_num(s) or (not signed and float(s) < 0.0) for s in samples):
        raise ValueError("Invalid distribution sample")
    vals = sorted(float(s) for s in samples)

    def q(prob: float) -> float:
        pos = (len(vals) - 1) * prob
        lo, hi = math.floor(pos), math.ceil(pos)
        return vals[lo] if lo == hi else vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)

    return {"count": len(vals), "min": vals[0], "p50": q(0.50), "p95": q(0.95), "p99": q(0.99), "max": vals[-1], "mean": sum(vals) / len(vals)}


def _funding_marks(db: sqlite3.Connection, start_sec: int, end_sec: int) -> list[dict]:
    if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='funding_marks'").fetchone():
        return []  # Legacy V3 ledger, opened read-only.
    marks = []
    for symbol in SYMBOLS:
        # Carry in the last announced rate and mark for positions held across the window start.
        rows = db.execute(
            "SELECT payload FROM funding_marks WHERE symbol=? AND ts_sec < ? AND ts_sec >= COALESCE("
            "(SELECT MAX(ts_sec) FROM funding_marks WHERE symbol=? AND ts_sec < ?), ?)",
            (symbol, end_sec, symbol, start_sec, start_sec),
        )
        marks.extend(json.loads(payload) for (payload,) in rows)
    return marks


def _read_inputs(sqlite_path: Path, sim_path: Path, *, start_sec: int, end_sec: int) -> tuple[list[dict], list[dict], list[dict], list[dict], list[dict]]:
    escaped = str(sqlite_path).replace("%", "%25").replace("?", "%3f").replace("#", "%23")
    with closing(sqlite3.connect(f"file:{escaped}?mode=ro", timeout=5.0, uri=True)) as db:
        try:
            snap_row = db.execute("SELECT payload FROM snapshot WHERE id=1").fetchone()
            state = json.loads(snap_row[0]) if snap_row is not None else None
            if not isinstance(state, dict) or state.get("schema") != LEDGER_SCHEMA or state.get("is_paper_only") is not True:
                raise ValueError("Refusing incompatible forward stream v3 state")
            raw_signals = db.execute("SELECT symbol, hz, close_sec, payload FROM signals WHERE close_sec >= ? AND close_sec < ?", (start_sec, end_sec)).fetchall()
            raw_events = db.execute("SELECT payload FROM events ORDER BY id").fetchall()
            quotes = _funding_marks(db, start_sec, end_sec)
        except sqlite3.DatabaseError as exc:
            raise ValueError("Incompatible forward stream v3 SQLite ledger") from exc
    signals = [dict(item, symbol=sym or item.get("symbol"), horizon=hz or item.get("horizon"), close_sec=csec) for sym, hz, col_close, payload in raw_signals if isinstance(item := json.loads(payload), dict) and _is_int(csec := col_close if _is_int(col_close) else item.get("close_sec")) and start_sec <= csec < end_sec]
    events = []
    for (payload,) in raw_events:
        ev = json.loads(payload)
        if not isinstance(ev, dict):
            continue
        if _is_int(ev.get("close_sec")) and start_sec <= ev["close_sec"] < end_sec:
            events.append(ev)
        if ev.get("event") in ("HFT_FILL", "OPEN") and ev.get("symbol") in SYMBOLS:
            # Proxy fills include simulated impact. Only explicit quotes can mark inventory.
            sec = ev.get("ts_sec", ev.get("fill_sec", ev.get("entry_sec")))
            ms = ev.get("ts_ms", sec * 1000 if _is_num(sec) else ev.get("observed_ms"))
            if _is_num(ev.get("observed_ms")) and _is_num(ms):
                ms = max(ms, ev["observed_ms"])
            if _is_num(ms) and ms < end_sec * 1000:
                quotes.append(dict(ev, ts_ms=ms))
    for sym, quote in state.get("hft", {}).get("quotes", {}).items():
        if sym in SYMBOLS:
            quotes.append(dict(symbol=sym, ts_sec=quote.get("ts_sec"), microprice=quote.get("mid"),
                               next_funding_ms=quote.get("due_ms"), funding_rate=quote.get("rate")))
    sim_records, fills, carry = [], [], {}
    if sim_path.is_file():
        with sim_path.open("rb") as handle:
            for raw in handle:
                if not raw.endswith(b"\n"):
                    break
                if not raw.strip() or not isinstance(obj := json.loads(raw), dict):
                    continue
                if obj.get("type") != "sim_execution" or not _is_int(obj.get("close_sec")):
                    continue
                if start_sec <= obj["close_sec"] < end_sec:
                    sim_records.append(obj)
                if (obj.get("status") != "filled" or obj.get("symbol") not in SYMBOLS
                        or obj.get("horizon") not in EXEC_HORIZONS):
                    continue
                ms = obj.get("recv_ms")
                if not _is_num(ms):
                    ms = obj["close_sec"] * 1000
                if ms < start_sec * 1000:
                    carry[obj["symbol"], obj["horizon"]] = obj
                elif ms < end_sec * 1000:
                    fills.append(obj)
    return signals, events, sim_records, quotes, [*carry.values(), *fills]


def _summarize_predictions(signals: list[dict[str, Any]], *, start_sec: int, end_sec: int) -> dict[str, Any]:
    grouped: dict[str, dict[int, list[dict[str, Any]]]] = {hz: {} for hz in PRED_HORIZONS}
    for row in signals:
        if (hz := row.get("horizon")) in PRED_HORIZONS and row.get("symbol") in SYMBOLS and _is_int(csec := row.get("close_sec")) and start_sec <= csec < end_sec:
            grouped[hz].setdefault(csec, []).append(row)
    out: dict[str, Any] = {}
    for hz, step in PRED_HORIZONS.items():
        by_close, grid = grouped[hz], range(((start_sec + step - 1) // step) * step, end_sec, step)
        sizes = [len({r["symbol"] for r in by_close.get(c, ())}) for c in grid]
        lags = [max(v) for c in sorted(by_close) if (v := [float(r["decision_ms"]) - c * 1000.0 for r in by_close[c] if _is_num(r.get("decision_ms")) and float(r["decision_ms"]) >= c * 1000.0])]
        infers = [max(v) for c in sorted(by_close) if (v := [float(r["infer_ms"]) for r in by_close[c] if _is_num(r.get("infer_ms")) and float(r["infer_ms"]) >= 0.0])]
        out[hz] = {"expected_batches": len(grid), "complete_batches": sum(n == len(SYMBOLS) for n in sizes), "partial_batches": sum(0 < n < len(SYMBOLS) for n in sizes), "missing_batches": sum(n == 0 for n in sizes), "off_grid_closes": sum(c % step != 0 for c in by_close), "decision_lag_ms": _dist(lags), "infer_ms": _dist(infers)}
    return out


def _native_bucket(records: list[dict[str, Any]]) -> dict[str, Any]:
    counts, c2q, d2q, c2o = dict.fromkeys(NATIVE_STATUSES, 0), [], [], []
    for r in records:
        if (status := r.get("status")) in counts:
            counts[status] += 1
            if status == "filled":
                close_ms = int(r["close_sec"]) * 1000.0
                if _is_num(r.get("recv_ms")) and float(r["recv_ms"]) >= close_ms:
                    c2q.append(float(r["recv_ms"]) - close_ms)
                if _is_num(r.get("recv_ms")) and _is_num(r.get("decision_ms")) and float(r["recv_ms"]) >= float(r["decision_ms"]):
                    d2q.append(float(r["recv_ms"]) - float(r["decision_ms"]))
                if _is_num(r.get("observed_ms")) and float(r["observed_ms"]) >= close_ms:
                    c2o.append(float(r["observed_ms"]) - close_ms)
    return {"total": sum(counts.values()), "counts": counts, "close_to_quote_ms": _dist(c2q), "decision_to_quote_ms": _dist(d2q), "close_to_observed_ms": _dist(c2o)}


def _summarize_pairs(sim_records: list[dict[str, Any]], events: list[dict[str, Any]]) -> dict[str, Any]:
    native_by_key: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for r in sim_records:
        if r.get("status") == "filled" and r.get("symbol") in SYMBOLS and r.get("horizon") in EXEC_HORIZONS:
            native_by_key.setdefault((r["symbol"], r["horizon"], int(r["close_sec"])), []).append(r)
    proxy_by_key: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
    for ev in events:
        if ev.get("event") == "HFT_FILL" and ev.get("variant") == "books" and ev.get("symbol") in SYMBOLS and ev.get("horizon") in EXEC_HORIZONS:
            proxy_by_key.setdefault((ev["symbol"], ev["horizon"], int(ev["close_sec"])), []).append(ev)
    pairs_by_hz: dict[str, list[tuple[float, float, float, float]]] = {hz: [] for hz in EXEC_HORIZONS}
    reasons_by_hz: dict[str, dict[str, int]] = {hz: dict.fromkeys(UNPAIRED_REASONS, 0) for hz in EXEC_HORIZONS}
    for key in sorted(native_by_key):
        _, hz, csec = key
        n_list, p_list = native_by_key[key], proxy_by_key.get(key, [])
        if len(n_list) > 1 or len(p_list) > 1:
            reasons_by_hz[hz]["ambiguous_duplicate"] += len(n_list)
            continue
        if not p_list:
            reasons_by_hz[hz]["no_proxy_fill"] += 1
            continue
        native, proxy, close_ms = n_list[0], p_list[0], csec * 1000.0
        p_w = proxy.get("new_weight") if proxy.get("new_weight") is not None else proxy.get("weight")
        n_w, n_d, p_d = native.get("weight"), native.get("delta_units"), proxy.get("delta_units")
        if not (_is_num(n_w) and _is_num(p_w) and _is_num(n_d) and _is_num(p_d)) or float(n_d) == 0.0 or float(p_d) == 0.0 or not math.isclose(float(n_w), float(p_w), rel_tol=1e-9, abs_tol=1e-12) or float(n_d) * float(p_d) <= 0.0:
            reasons_by_hz[hz]["target_or_direction_mismatch"] += 1
            continue
        n_obs, p_obs, n_px, p_px = native.get("observed_ms"), proxy.get("observed_ms"), native.get("fill_price"), proxy.get("fill_price")
        if not (_is_num(n_obs) and _is_num(p_obs) and float(n_obs) >= close_ms and float(p_obs) >= close_ms and _is_num(n_px) and _is_num(p_px) and float(n_px) > 0.0 and float(p_px) > 0.0):
            reasons_by_hz[hz]["missing_proxy_timing"] += 1
            continue
        native_ms, proxy_ms, np_val, pp_val = float(n_obs) - close_ms, float(p_obs) - close_ms, float(n_px), float(p_px)
        pairs_by_hz[hz].append((native_ms, proxy_ms, proxy_ms - native_ms, ((pp_val - np_val) if float(n_d) > 0.0 else (np_val - pp_val)) / pp_val * 10_000.0))

    def render(pairs: list[tuple[float, float, float, float]], reasons: dict[str, int]) -> dict[str, Any]:
        return {"paired_count": len(pairs), "unpaired_native_fills": sum(reasons.values()), "unpaired_reasons": dict(reasons), "native_ms": _dist([p[0] for p in pairs]), "proxy_ms": _dist([p[1] for p in pairs]), "speedup_ms": _dist([p[2] for p in pairs], signed=True), "improvement_bps": _dist([p[3] for p in pairs], signed=True)}

    summary = render([m for hz in EXEC_HORIZONS for m in pairs_by_hz[hz]], {k: sum(reasons_by_hz[hz][k] for hz in EXEC_HORIZONS) for k in UNPAIRED_REASONS})
    summary["by_horizon"] = {hz: render(pairs_by_hz[hz], reasons_by_hz[hz]) for hz in EXEC_HORIZONS}
    return summary


def build_day_report(
    root: Path | None = None, *, start_sec: int, end_sec: int,
    sqlite_path: Path | None = None, sim_jsonl_path: Path | None = None,
    marks: Iterable[dict] = (),
) -> dict[str, Any]:
    if not (_is_int(start_sec) and _is_int(end_sec) and 0 <= start_sec < end_sec):
        raise ValueError("start_sec and end_sec must be integers with 0 <= start_sec < end_sec")
    base = Path(root) if root is not None else DEFAULT_ROOT
    signals, events, sim_rows, quotes, fills = _read_inputs(
        Path(sqlite_path) if sqlite_path is not None else base / "stream.sqlite3",
        Path(sim_jsonl_path) if sim_jsonl_path is not None else base / "sim_execution.jsonl",
        start_sec=start_sec, end_sec=end_sec,
    )
    scoped_sim = [r for r in sim_rows if r.get("horizon") in EXEC_HORIZONS and r.get("symbol") in SYMBOLS]
    native_outcomes = _native_bucket(scoped_sim)
    native_outcomes["by_horizon"] = {hz: _native_bucket([r for r in scoped_sim if r.get("horizon") == hz]) for hz in EXEC_HORIZONS}
    quotes.extend(marks)
    pnl = compute_native_pnl(fills, quotes, signals, start_ms=start_sec * 1000, end_ms=end_sec * 1000)
    return {
        "schema": REPORT_SCHEMA, "is_paper_only": True,
        "window": {"start_sec": start_sec, "end_sec": end_sec, "duration_sec": end_sec - start_sec},
        "predictions": _summarize_predictions(signals, start_sec=start_sec, end_sec=end_sec),
        "native_outcomes": native_outcomes,
        "paired_comparison": _summarize_pairs(scoped_sim, events),
        "native_pnl": pnl,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for flag, kw in (("--root", {"type": Path, "default": DEFAULT_ROOT}), ("--sqlite", {"type": Path}), ("--sim-jsonl", {"type": Path}), ("--start-sec", {"type": int, "required": True}), ("--end-sec", {"type": int, "required": True}), ("--out", {"type": Path})):
        parser.add_argument(flag, **kw)
    args = parser.parse_args(argv)
    rendered = json.dumps(build_day_report(args.root, start_sec=args.start_sec, end_sec=args.end_sec, sqlite_path=args.sqlite, sim_jsonl_path=args.sim_jsonl), allow_nan=False, indent=2) + "\n"
    if args.out is not None:
        target = Path(args.out)
        target.parent.mkdir(parents=True, exist_ok=True)
        temp = target.with_name(f"{target.name}.tmp")
        with temp.open("w", encoding="utf-8") as stream:
            stream.write(rendered)
            stream.flush()
            os.fsync(stream.fileno())
        temp.chmod(0o644)
        temp.replace(target)
    else:
        sys.stdout.write(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
