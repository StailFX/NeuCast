"""SIM-only post-only FIFO replay for one symbol, with no queue credit for cancels."""

import math
from heapq import merge
from typing import Iterable


def _levels(book, side):
    if side in book:
        return book[side]
    key = "best_bid" if side == "bids" else "best_ask"
    return [(book[key], book[key + "_qty"])]


def _positive(value):
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Expected finite positive price or quantity")
    return value


def _sweep(book, side, remaining):
    cost = taken = 0.0
    for price, qty in _levels(book, "asks" if side > 0 else "bids"):
        size = min(remaining - taken, _positive(qty))
        cost += size * _positive(price)
        taken += size
        if taken >= remaining:
            break
    return taken, cost / taken if taken else None


def simulate_maker_order(
    *, delta_units: float, decision_ms: int, placement_latency_ms: int, ttl_ms: int,
    books: Iterable[dict], trades: Iterable[dict], queue_fraction: float = 1.0,
    trade_through_full_fill: bool = True, taker_fallback: bool = False,
    maker_fee_bps: float = 0.0, markout_mid: float | None = None,
    horizon_ms: int | None = None,
) -> dict:
    """Replay chronological books and @trades. Sizes are unsigned, prices best first.

    Books have event_ms and bids/asks pairs or best_bid, best_bid_qty and ask
    equivalents. Trades have trade_ms, price, qty and boolean is_buyer_maker.
    Equal-time prints at placement are ambiguous and excluded. Status, filled_qty
    and fill_ms describe the maker leg (last execution). The optional fallback
    consumes visible depth once after expiry. Supply the mid at fill_ms + horizon_ms
    or pass horizon_ms to sample the first book at or after that time.
    """
    size = _positive(abs(delta_units))
    if not 0 < queue_fraction <= 1 or not math.isfinite(maker_fee_bps):
        raise ValueError("Invalid queue fraction or maker fee")
    if min(placement_latency_ms, ttl_ms, horizon_ms or 0) < 0:
        raise ValueError("Negative duration")
    side = 1 if delta_units > 0 else -1
    eligible = decision_ms + placement_latency_ms
    expiry = eligible + ttl_ms
    snapshots = iter(books)
    first = next((b for b in snapshots if b["event_ms"] >= eligible), None)
    result = dict(status="expired_unfilled", limit_price=None, queue_ahead=0.0,
                  filled_qty=0.0, remaining_qty=size, fill_ms=None, maker_fee_usd=0.0,
                  adverse_selection_bps=None, taker_filled_qty=0.0, taker_fill_price=None)
    if first is None or first["event_ms"] > expiry:
        return result

    placed = first["event_ms"]
    bid, ask = _levels(first, "bids")[0], _levels(first, "asks")[0]
    limit, depth = bid if side > 0 else ask
    result.update(limit_price=limit, placed_ms=placed)
    if _positive(bid[0]) >= _positive(ask[0]):
        return result | {"status": "post_only_rejected"}
    queue = _positive(depth) * queue_fraction
    result["initial_queue_ahead"] = queue
    filled = 0.0
    fill_ms = None
    sampled_mid = None
    sample_markout = markout_mid is None and horizon_ms is not None

    # Merge only by clock. Keep post-expiry depth for the optional taker leg.
    def subsequent_books():
        for book in snapshots:
            if book["event_ms"] > placed:
                yield book["event_ms"], True, book

    def subsequent_trades():
        for trade in trades:
            if trade["trade_ms"] > expiry:
                break
            if trade["trade_ms"] > placed:
                yield trade["trade_ms"], False, trade

    events = merge(subsequent_books(), subsequent_trades(), key=lambda event: event[0])
    for ms, is_book, row in events:
        if (sample_markout and sampled_mid is None and is_book
                and fill_ms is not None and ms >= fill_ms + horizon_ms):
            sampled_mid = sum(_levels(row, s)[0][0] for s in ("bids", "asks")) / 2
        if ms > expiry or filled == size:
            if is_book and ms > expiry and filled < size and taker_fallback:
                taken, vwap = _sweep(row, side, size - filled)
                result.update(taker_filled_qty=taken, taker_fill_price=vwap, taker_fill_ms=ms)
                taker_fallback = False
            if sample_markout and filled and sampled_mid is None:
                continue
            break

        if is_book:
            opposite = _levels(row, "asks" if side > 0 else "bids")[0][0]
            if side * (_positive(opposite) - limit) > 0:
                continue
            queue, available = 0.0, size
        else:
            distance = side * (_positive(row["price"]) - limit)
            qty = _positive(row["qty"])
            if distance < 0:
                queue, available = 0.0, size if trade_through_full_fill else qty
            elif distance == 0 and row["is_buyer_maker"] is (side > 0):
                if math.isclose(queue, qty, rel_tol=1e-12):
                    queue = 0.0
                    continue
                consumed = min(queue, qty)
                queue -= consumed
                available = qty - consumed
            else:
                continue
        if available > 0:
            filled = min(size, filled + available)
            if math.isclose(filled, size, rel_tol=1e-12):
                filled = size
            fill_ms, sampled_mid = ms, None
            if filled == size and not sample_markout:
                break

    if filled:
        result["status"] = "filled" if filled == size else "partial_fill"
        if sample_markout:
            markout_mid = sampled_mid
        if markout_mid is not None:
            result["adverse_selection_bps"] = side * (_positive(markout_mid) - limit) / limit * 1e4
    result.update(queue_ahead=queue, filled_qty=filled, fill_ms=fill_ms,
                  remaining_qty=size - filled - result["taker_filled_qty"],
                  maker_fee_usd=filled * limit * maker_fee_bps / 1e4)
    return result
