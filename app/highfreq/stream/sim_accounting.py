"""SIM-only native VWAP replay. Fee tiers change costs, never fill assumptions."""

import math
from typing import Iterable

from app.highfreq.forward_hft import CAPITAL, FEES, SLIP_BPS

HORIZONS = ("1m", "5m", "15m")


def _book():
    return dict(n_fills=0, n_blocked=0, turnover_usd=0., gross_pnl_usd=0., funding_usd=0.,
                fees_usd={}, equity_usd={}, net_pnl_usd={}, peak_usd=dict.fromkeys(FEES, CAPITAL),
                max_dd_pct=dict.fromkeys(FEES, 0.), open_units={})


def _equity(book):
    for tier, bps in FEES.items():
        fee = book["fees_usd"][tier] = book["turnover_usd"] * bps / 1e4
        net = book["net_pnl_usd"][tier] = book["gross_pnl_usd"] + book["funding_usd"] - fee
        equity = book["equity_usd"][tier] = CAPITAL + net
        peak = book["peak_usd"][tier] = max(book["peak_usd"][tier], equity)
        book["max_dd_pct"][tier] = min(book["max_dd_pct"][tier], 100 * (equity / peak - 1))


def _number(value):
    return type(value) in (float, int) and math.isfinite(value)


def _key(row):
    return row["symbol"], row["horizon"], row.get("close_sec")


def _target(row, old, target, signal, spread, book):
    """Apply the forward round-trip gate only to new risk, never debit estimated impact."""
    weight = row.get("weight")
    if weight and _number(signal.get("gated_weight")):
        target *= signal["gated_weight"] / weight
    if old * target < 0 or abs(target) > abs(old):
        pred = signal.get("pred_bps")
        spread = signal.get("spread_bps", row.get("spread_bps", spread))
        if _number(pred) and _number(spread) and spread >= 0:
            cost = spread + 2 * (SLIP_BPS + FEES["maker"])
            if pred * (1 if target > 0 else -1) <= cost:
                book["n_blocked"] += 1
                return 0. if old * target < 0 else old
    return target


def _replay(events, signals, start_ms, initial):
    books = {hz: _book() for hz in HORIZONS}
    for (hz, sym), qty in initial.items():
        books[hz]["open_units"][sym] = qty
    total = _book()
    prices, spreads, pending, frozen, native = {}, {}, {}, {}, {}
    for ts, is_fill, row in events:
        sym = row["symbol"]
        if not is_fill and _number(row.get("spread_bps")):
            spreads[sym] = row["spread_bps"]
        price = row.get("fill_price" if is_fill else "mark_price")
        if not is_fill and not (_number(price) and price > 0):
            price = row.get("microprice")
        if not (_number(price) and price > 0):
            continue
        change = price - prices.get(sym, price)
        prices[sym] = price
        # Freeze pre-settlement inventory even when a native fill precedes the next quote.
        due, rate = pending.get(sym, (math.inf, 0.))
        if due <= ts and sym not in frozen:
            frozen[sym] = {h: b["open_units"].get(sym, 0.) for h, b in books.items()}
        for hz, book in books.items():
            units = book["open_units"]
            if ts >= start_ms:
                book["gross_pnl_usd"] += units.get(sym, 0.) * change
                if not is_fill and due <= ts and due >= start_ms:
                    book["funding_usd"] -= frozen[sym][hz] * price * rate
            if is_fill and hz == row["horizon"]:
                delta = row["delta_units"]
                old = units.get(sym, 0.)
                target = row.get("new_units", native.get((hz, sym), old) + delta)
                native[hz, sym] = target
                turnover = row.get("turnover_usd", abs(delta) * price)
                if signals is not None and ts >= start_ms:
                    signal = signals.get(_key(row), {})
                    decision = signal.get("decision_ms", ts)
                    if _number(decision) and decision <= ts:
                        target = _target(row, old, target, signal, spreads.get(sym), book)
                    if target - old != delta:
                        delta = target - old
                        turnover = abs(delta) * price
                if ts >= start_ms and delta:
                    book["n_fills"] += 1
                    book["turnover_usd"] += turnover
                units[sym] = target
        if not is_fill:
            if due <= ts:
                del pending[sym], frozen[sym]
            upcoming, announced = row.get("next_funding_ms"), row.get("funding_rate")
            if _number(upcoming) and upcoming > ts and _number(announced):
                pending[sym] = upcoming, announced
        if ts >= start_ms:
            for book in books.values():
                _equity(book)
            for field in ("gross_pnl_usd", "funding_usd", "turnover_usd", "n_blocked", "n_fills"):
                total[field] = sum(b[field] for b in books.values())
            _equity(total)
    for book in books.values():
        for sym, qty in book["open_units"].items():
            total["open_units"][sym] = total["open_units"].get(sym, 0.) + qty
    for book in (*books.values(), total):
        _equity(book)
        book["open_units"] = {s: q for s, q in book["open_units"].items() if q}
    return total | dict(by_horizon=books, fee_tier_sensitivity_only=True)


def compute_native_pnl(fills: Iterable[dict], marks: Iterable[dict] = (),
                       signals: Iterable[dict] | None = None, *,
                       start_ms: int = 0, end_ms: int | None = None) -> dict:
    """Mark existing inventory before each execution. Pre-window events seed inventory
    and reference prices only. Missing predictions/spreads leave the native target
    unchanged. The optional gated replay reuses observed VWAP for resized orders.
    """
    events = []
    initial = {}
    for row in fills:
        if row.get("status") != "filled" or row.get("horizon") not in HORIZONS:
            continue
        ts = row.get("recv_ms")
        if ts is None:
            ts = row["close_sec"] * 1000
        if end_ms is not None and ts >= end_ms:
            continue
        key = row["horizon"], row["symbol"]
        # Inherited inventory is first valued at the earliest available quote.
        initial.setdefault(key, row.get("old_units", 0.))
        events.append((ts, True, row))
    quotes = {}
    for mark in marks:
        ts = mark.get("ts_ms")
        if ts is None and _number(mark.get("ts_sec")):
            ts = 1000 * mark["ts_sec"]
        if _number(ts) and (end_ms is None or ts < end_ms):
            # Combine simultaneous sources before settlement (explicit mark beats mid).
            quote = quotes.setdefault((ts, mark["symbol"]), {})
            quote.update((k, v) for k, v in mark.items() if v is not None)
    events.extend((ts, False, row) for (ts, _), row in quotes.items())
    events.sort(key=lambda event: event[:2])  # Settle before same-timestamp fills.
    result = _replay(events, None, start_ms, initial)
    if signals is not None:
        result["gated"] = _replay(events, {_key(s): s for s in signals}, start_ms, initial)
    return result
