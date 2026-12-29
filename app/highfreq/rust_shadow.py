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


def _normalise(events):
    rows = []
    for event in events:
        if not isinstance(event, dict):
            raise TypeError("event must be an object")
        symbol, horizon, ts = event.get("symbol"), event.get("horizon"), event.get("ts_sec")
        if not isinstance(symbol, str) or not symbol or (horizon is not None and not isinstance(horizon, str)):
            raise ValueError("invalid event string field")
        if isinstance(ts, bool) or not isinstance(ts, int):
            raise ValueError("invalid ts_sec")
        rows.append((
            horizon, symbol, ts,
            _num(event.get("old_weight")),
            _num(event.get("new_weight")),
            _num(event.get("turnover_usd")),
        ))
    return sorted(rows, key=repr)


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
    return "".join(lines), len(lines) < len(items), non_seed


def run_shadow(quotes, python_events, *, binary=None, timeout_seconds=2.0):
    """Run bounded Rust replay only with explicit opt-in; return a safe report."""
    if os.environ.get("NEUCAST_RUST_SHADOW") != "1":
        return {"status": "disabled", "enabled": False, "mismatch_count": 0,
                "sample_count": 0, "latency_ms": 0.0}
    started = time.perf_counter_ns()
    try:
        payload, truncated, sample_count = _bounded_jsonl(quotes)
        expected_events = list(python_events)[:sample_count] if truncated else python_events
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
        left, right = _normalise(expected_events), _normalise(rust_events)
    except (AttributeError, TypeError, ValueError):
        LOG.warning("Rust shadow emitted an invalid event")
        return {"status": "error", "enabled": True, "mismatch_count": 1,
                "sample_count": sample_count, "latency_ms": latency}
    mismatches = sum(a != b for a, b in zip(left, right)) + abs(len(left) - len(right))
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
