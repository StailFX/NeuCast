import json
import logging
import math
import os
import subprocess
import time
from pathlib import Path

LOG = logging.getLogger(__name__)
MAX_ROWS = 128
MAX_INPUT_BYTES = 64 * 1024
DEFAULT_BINARY = Path(__file__).resolve().parents[2] / "rust/replay_engine/target/debug/replay-engine"


def _num(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError("non-finite numeric field")
    return round(float(value), 9)


_DETAILS = {"variant", "fill_price", "delta_units", "units", "gross_pnl_usd", "funding_usd",
            "spread_usd", "slippage_usd", "n_blocked", "fees_usd", "equity_usd"}


def _normalise(events, fields=frozenset(), *, legacy=False):
    rows = []
    for event in events:
        if not isinstance(event, dict):
            raise TypeError("event must be an object")
        symbol, horizon, ts = event.get("symbol"), event.get("horizon"), event.get("ts_sec")
        if not isinstance(symbol, str) or not symbol or (horizon is not None and not isinstance(horizon, str)):
            raise ValueError("invalid event string field")
        if isinstance(ts, bool) or not isinstance(ts, int):
            raise ValueError("invalid ts_sec")
        old, new = _num(event.get("old_weight")), _num(event.get("new_weight"))
        turnover = _num(event.get("turnover_usd"))
        if legacy and _DETAILS.intersection(event):
            turnover = _num(abs(event["new_weight"] - event["old_weight"]) * 10_000.0)
        values = {"turnover_usd": turnover}
        for key in (fields & event.keys()) - {"variant"}:
            if key in ("fees_usd", "equity_usd"):
                for tier, value in event[key].items():
                    values[key, tier] = _num(value)
            else:
                values[key] = _num(event[key])
        variant = event.get("variant") if "variant" in fields else None
        rows.append(((horizon, symbol, ts, variant, old, new), values))
    return sorted(rows, key=lambda row: repr(row[0]))


def _matches(left, right):
    key, values = left
    other_key, other = right
    return (key == other_key and values.keys() == other.keys()
            and all(abs(value - other[k]) <= 1e-6 for k, value in values.items()))


def _event_key(row):
    return tuple(row.get(k) for k in ("symbol", "horizon", "ts_sec", "variant"))


def _bounded_jsonl(rows):
    items = list(rows)
    lines, size, non_seed = [], 0, 0
    for index, row in enumerate(items):
        if index >= MAX_ROWS:
            break
        line = json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n"
        encoded = len(line.encode())
        if size + encoded > MAX_INPUT_BYTES:
            break
        lines.append(line)
        size += encoded
        if not isinstance(row, dict) or not row.get("seed"):
            non_seed += 1
    return "".join(lines), items[:len(lines)], len(lines) < len(items), non_seed


def run_shadow(quotes, python_events, *, binary=None, timeout_seconds=2.0):
    """Run bounded Rust replay only with explicit opt-in; return a safe report."""
    if os.environ.get("NEUCAST_RUST_SHADOW") != "1":
        return {"status": "disabled", "enabled": False, "mismatch_count": 0,
                "sample_count": 0, "latency_ms": 0.0}
    started = time.perf_counter_ns()
    try:
        payload, sample, truncated, sample_count = _bounded_jsonl(quotes)
        expected_events = list(python_events)
        if truncated:
            # Holds and blocked entries consume input rows without producing events.
            included = {_event_key(q) for q in sample if not q.get("seed")}
            expected_events = [e for e in expected_events if _event_key(e) in included]
    except Exception as exc:
        LOG.warning("Rust shadow input serialization failed: %s", type(exc).__name__)
        return _failure("error", started, 0, type(exc).__name__)
    command = [str(binary or os.environ.get("NEUCAST_RUST_SHADOW_BIN") or DEFAULT_BINARY)]
    try:
        result = subprocess.run(command, input=payload, text=True, capture_output=True,
                                check=False, timeout=timeout_seconds)
    except (subprocess.TimeoutExpired, TimeoutError):
        LOG.warning("Rust shadow timed out")
        return _failure("timeout", started, sample_count, "timeout")
    except UnicodeError:
        LOG.warning("Rust shadow emitted non-UTF8 output")
        return {"status": "error", "enabled": True, "mismatch_count": 1,
                "sample_count": sample_count, "latency_ms": (time.perf_counter_ns() - started) / 1_000_000}
    except OSError as exc:
        LOG.warning("Rust shadow unavailable: %s", type(exc).__name__)
        return _failure("unavailable", started, sample_count, type(exc).__name__)
    except Exception as exc:
        LOG.warning("Rust shadow failed: %s", type(exc).__name__)
        return _failure("error", started, sample_count, type(exc).__name__)
    latency = (time.perf_counter_ns() - started) / 1_000_000
    if result.returncode:
        LOG.warning("Rust shadow exited %s", result.returncode)
        return {"status": "error", "enabled": True, "mismatch_count": 0,
                "sample_count": sample_count, "latency_ms": latency}
    try:
        rust_events = [json.loads(line) for line in result.stdout.splitlines() if line.strip()]
        supplied = _DETAILS.intersection(k for e in rust_events for k in e.keys())
        fields = supplied.intersection(k for e in expected_events for k in e.keys())
        if not supplied:
            # Old engines key by (horizon, symbol) and ignore the second row
            # at a timestamp. The runner always sends books before gated.
            books = {_event_key(q)[:3] for q in sample if q.get("variant") == "books"}
            expected_events = [e for e in expected_events
                               if e.get("variant") != "gated" or _event_key(e)[:3] not in books]
        left = _normalise(expected_events, fields, legacy=not supplied)
        right = _normalise(rust_events, fields)
    except (AttributeError, KeyError, TypeError, ValueError, OverflowError):
        LOG.warning("Rust shadow emitted an invalid event")
        return {"status": "error", "enabled": True, "mismatch_count": 1,
                "sample_count": sample_count, "latency_ms": latency}
    mismatches = sum(not _matches(a, b) for a, b in zip(left, right)) + abs(len(left) - len(right))
    status = "ok" if mismatches == 0 else "mismatch"
    if mismatches:
        LOG.warning("Rust shadow mismatch count=%s", mismatches)
    return {"status": status, "enabled": True, "mismatch_count": mismatches,
            "sample_count": sample_count, "latency_ms": latency}


def _failure(status, started, sample_count, error):
    return {"status": status, "enabled": True, "mismatch_count": 0,
            "sample_count": sample_count, "latency_ms": (time.perf_counter_ns() - started) / 1_000_000,
            "error": error}


run_rust_shadow = shadow_replay = run_shadow
