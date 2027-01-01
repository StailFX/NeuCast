"""Single-writer journal for the independent Rust depth execution experiment."""

import fcntl
import json
import math
import os
from pathlib import Path

_HORIZONS = {"1m": 60, "5m": 300, "15m": 900}
_SYMBOLS = ("BTCUSDT", "ETHUSDT", "BNBUSDT")
_STATUSES = ("filled", "expired", "insufficient_depth", "noop")
_COMMON = {"type", "status", "symbol", "horizon", "close_sec", "decision_ms", "weight", "old_units", "observed_ms"}
_QUOTE = _COMMON | {"recv_ms", "event_ms", "update_id"}
_FILL = _QUOTE | {"new_units", "delta_units", "turnover_usd", "fill_price"}


def _number(value):
    return type(value) in (float, int) and abs(value) < 1e308


def _same(x, y):
    return _number(x) and _number(y) and math.isclose(x, y, rel_tol=1e-14)


def _valid(row):
    close, decision, weight = row.get("close_sec"), row.get("decision_ms"), row.get("weight")
    hz = row.get("horizon")
    return (row.get("symbol") in _SYMBOLS and isinstance(hz, str) and hz in _HORIZONS
            and type(close) is int and close >= 0 and type(decision) is int
            and 1000 * close <= decision < 1000 * (close + _HORIZONS[hz])
            and _number(weight) and abs(weight) <= 0.3334 and _number(row.get("old_units")))


def _validate(row):
    if (not isinstance(row, dict) or row.get("type") != "sim_execution" or not _valid(row)
            or row.get("status") not in _STATUSES or type(row.get("observed_ms")) is not int):
        raise ValueError("Invalid execution result")
    decision, observed = row["decision_ms"], row["observed_ms"]
    if row["status"] == "expired":
        if row.keys() != _COMMON or observed < decision + 1500:
            raise ValueError("Premature execution expiry")
        return
    if row.keys() != (_FILL if row["status"] == "filled" else _QUOTE):
        raise ValueError("Unexpected execution fields")
    if row["status"] == "noop" and row["weight"] * row["old_units"] <= 0:
        raise ValueError("Inconsistent execution noop")
    recv, event, update = row.get("recv_ms"), row.get("event_ms"), row.get("update_id")
    if not (type(update) is int and update > 0 and type(event) is int and type(recv) is int
            and decision < event <= recv <= observed and recv < decision + 1500 and recv - event <= 500):
        raise ValueError("Invalid execution quote")
    if row["status"] == "filled":
        units, delta, price = row.get("new_units"), row.get("delta_units"), row.get("fill_price")
        if not (_number(price) and price > 0 and _number(units)
                and ((units == row["weight"] == 0) or units * row["weight"] > 0)
                and _same(delta, units - row["old_units"]) and delta != 0
                and _same(row.get("turnover_usd"), abs(delta) * price)):
            raise ValueError("Invalid execution amounts")


class ExecutionJournal:
    """Only durably recorded outcomes advance positions. Never replay pending intents."""

    def __init__(self, root: Path, filename: str = "sim_execution.jsonl"):
        root.mkdir(parents=True, exist_ok=True)
        self._positions = {}
        self._seen = {}
        self._pending = {}
        self._counts = dict.fromkeys(_STATUSES, 0)
        self._lags = {}
        self._file = (root / filename).open("a+b")
        try:
            fcntl.flock(self._file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self._file.seek(0)
            for line in self._file:
                if not line.endswith(b"\n"):
                    self._file.truncate(self._file.tell() - len(line))
                    break
                row = json.loads(line)
                _validate(row)
                key = row["symbol"], row["horizon"]
                if (row["close_sec"] <= self._seen.get(key, -1)
                        or not _same(row["old_units"], self._positions.get(key, (0, 0))[1])):
                    raise ValueError("Inconsistent execution history")
                self._apply(key, row)
        except BaseException:
            self.close()
            raise

    def close(self):
        self._file.close()

    def positions_units(self) -> dict[tuple[str, str], float]:
        """Return durable SIM positions as {(symbol, horizon): units}."""
        return {key: float(units) for key, (_, units) in self._positions.items() if units != 0.0}

    def position_weight(self, symbol: str, horizon: str) -> float:
        """Return the last durable weight, excluding pending targets."""
        return self._positions.get((symbol, horizon), (0.0, 0.0))[0]

    def would_target(self, signal: dict, decision_ms: int) -> bool:
        """Return True if signal would produce a new sim_target without mutating pending state."""
        row = {k: signal.get(k) for k in ("symbol", "horizon", "close_sec", "weight")}
        row.update(decision_ms=decision_ms, old_units=0.0)
        if not _valid(row):
            return False
        key = row["symbol"], row["horizon"]
        weight, _ = self._positions.get(key, (0.0, 0.0))
        return not (key in self._pending or row["close_sec"] <= self._seen.get(key, -1) or _same(row["weight"], weight))

    def targets(self, new_signals: list[dict], decision_ms: int) -> list[dict]:
        targets = []
        for signal in new_signals:
            row = {k: signal.get(k) for k in ("symbol", "horizon", "close_sec", "weight")}
            row.update(decision_ms=decision_ms, old_units=0.0)
            if not _valid(row):
                continue
            key = row["symbol"], row["horizon"]
            weight, row["old_units"] = self._positions.get(key, (0.0, 0.0))
            if key in self._pending or row["close_sec"] <= self._seen.get(key, -1) or _same(row["weight"], weight):
                continue
            self._pending[key] = row
            targets.append(dict(row, op="sim_target"))
        return targets

    def record(self, event: dict, observed_ms: int) -> None:
        row = dict(event, observed_ms=observed_ms)
        _validate(row)
        key = row["symbol"], row["horizon"]
        pending = self._pending.get(key)
        if not pending or any(row[k] != pending[k] for k in ("decision_ms", "close_sec")) or any(
                not _same(row[k], pending[k]) for k in ("weight", "old_units")):
            raise ValueError("Unmatched execution result")
        self._file.write((json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n").encode())
        self._file.flush()
        os.fsync(self._file.fileno())
        self._apply(key, row)
        del self._pending[key]

    def _apply(self, key, row):
        status = row["status"]
        self._counts[status] += 1
        self._seen[key] = row["close_sec"]
        if status in ("filled", "noop"):
            self._positions[key] = row["weight"], row.get("new_units", row["old_units"])
        if status == "filled":
            close = 1000 * row["close_sec"]
            self._lags[key] = (row["recv_ms"] - close, row["recv_ms"] - row["decision_ms"],
                               row["observed_ms"] - close)

    def metrics(self) -> str:
        lines = []
        for status, value in self._counts.items():
            name = f"neucast_stream_sim_{status}_total"
            lines.extend((f"# HELP {name} Rust SIM {status} outcomes.", f"# TYPE {name} counter", f"{name} {value}"))
        for i, stage in enumerate(("close_to_quote", "decision_to_quote", "close_to_observed")):
            name = f"neucast_stream_sim_{stage}_seconds"
            lines.extend((f"# HELP {name} Latest SIM fill lag ({stage}).", f"# TYPE {name} gauge"))
            for (sym, hz), values in sorted(self._lags.items()):
                lines.append(f'{name}{{symbol="{sym}",horizon="{hz}"}} {values[i] / 1000}')
        return "\n".join(lines) + "\n"
