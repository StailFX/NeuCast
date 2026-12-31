"""SIM-only USDM L2 experiment. No external I/O.

Size at fixed $10k to isolate fee sensitivity. A weight is an exposure
instruction, not a request to rebalance on each tick. Use microprice as a
mid proxy, pay half the spread plus profile slippage. Fee scenarios assume
identical execution and do not claim maker queue priority or actual rebates.
"""

import math
from dataclasses import dataclass
from itertools import groupby

CAPITAL = 10_000.0
HORIZONS = {"1m": 60, "5m": 300, "15m": 900}
FEES = {"rebate": -0.5, "zero": 0.0, "maker": 2.0, "retail": 5.0}
SLIP_BPS = 1.0
SYMBOLS = {"BTCUSDT", "ETHUSDT", "BNBUSDT"}


@dataclass(frozen=True)
class HFTConstraintProfile:
    cost_k: float = 1.0
    fee_ref_bps: float = FEES["maker"]
    slip_bps: float = SLIP_BPS
    max_spread_bps: float | None = None
    max_daily_turnover_x: float | None = None
    daily_dd_kill_pct: float | None = None
    post_loss_cooldown_bars: int = 0
    fee_tier: str = "maker"

    def cost_bps(self, spread):
        return self.cost_k * (spread + 2 * (self.fee_ref_bps + self.slip_bps))


HFT_PROFILES = {
    "legacy": HFTConstraintProfile(),
    "retail": HFTConstraintProfile(cost_k=1.5, max_spread_bps=3.0, max_daily_turnover_x=6.0,
                                    daily_dd_kill_pct=0.50, post_loss_cooldown_bars=1),
    "fund_mm": HFTConstraintProfile(fee_ref_bps=0.0, slip_bps=0.5, max_spread_bps=3.0,
                                    max_daily_turnover_x=25.0, daily_dd_kill_pct=0.75,
                                    post_loss_cooldown_bars=1, fee_tier="rebate"),
}


def hft_constraints(name: str) -> HFTConstraintProfile:
    if not isinstance(name, str) or name not in HFT_PROFILES:
        raise ValueError(f"Invalid hft_profile: {name!r}")
    return HFT_PROFILES[name]


def _book():
    return {
        "positions": {}, "units": {}, "n_fills": 0, "n_expired": 0,
        "n_blocked": 0, "last_lag_sec": None, "turnover_usd": 0.0,
        "gross_pnl_usd": 0.0, "spread_usd": 0.0, "slippage_usd": 0.0,
        "funding_usd": 0.0, "fees_usd": dict.fromkeys(FEES, 0.0),
        "equity_usd": dict.fromkeys(FEES, CAPITAL),
        "peak_usd": dict.fromkeys(FEES, CAPITAL), "max_dd_pct": dict.fromkeys(FEES, 0.0),
    }


def _base_equity(book):
    return (CAPITAL + book["gross_pnl_usd"] + book["funding_usd"]
            - book["spread_usd"] - book["slippage_usd"])


def _update_equity(book):
    base = _base_equity(book)
    for tier in FEES:
        eq = base - book["fees_usd"][tier]
        peak = max(eq, book["peak_usd"][tier])
        book["equity_usd"][tier] = eq
        book["peak_usd"][tier] = peak
        book["max_dd_pct"][tier] = min(book["max_dd_pct"][tier], 100 * (eq / peak - 1))


def _roll_day(book, ts, profile):
    day = ts // 86400
    if day > book.get("day_utc", -1):
        book.update(day_utc=day, day_turnover_usd=0.0,
                    day_start_equity_usd=book["equity_usd"][profile.fee_tier])
        book.setdefault("cooldown_until_sec", {})
        book.setdefault("block_reasons", {})
        book.setdefault("entry_price", {})


def _block_reason(book, s, tick, variant, profile, target, turnover):
    spread = tick["spread_bps"]
    if profile.max_spread_bps is not None and spread > profile.max_spread_bps:
        return "spread"
    if profile.daily_dd_kill_pct is not None:
        # Include the current mark and earlier fills even within this second.
        equity = _base_equity(book) - book["fees_usd"][profile.fee_tier]
        start = book["day_start_equity_usd"]
        if start <= 0 or equity <= start * (1 - profile.daily_dd_kill_pct / 100):
            return "daily_dd"
    if (profile.max_daily_turnover_x is not None
            and book["day_turnover_usd"] + turnover > profile.max_daily_turnover_x * CAPITAL):
        return "daily_turnover"
    if profile.post_loss_cooldown_bars and tick["ts_sec"] < book["cooldown_until_sec"].get(s["symbol"], 0):
        return "cooldown"
    if variant == "gated" and s["pred_bps"] * (1 if target > 0 else -1) <= profile.cost_bps(spread):
        return "cost"
    return None


def _track_leg(book, s, ts, previous, units, price, profile):
    """Average fee-inclusive entry basis across adds, retaining it across reductions."""
    symbol = s["symbol"]
    entries = book["entry_price"]
    fee = FEES[profile.fee_tier] / 1e4
    if previous and previous * units <= 0:
        basis = entries.pop(symbol, None)
        exit_price = price * (1 - fee if previous > 0 else 1 + fee)
        if basis is not None and previous * (exit_price - basis) < 0:
            book["cooldown_until_sec"][symbol] = ts + profile.post_loss_cooldown_bars * HORIZONS[s["horizon"]]
        previous = 0
    if abs(units) > abs(previous):
        entry = price * (1 + fee if units > 0 else 1 - fee)
        entries[symbol] = (entries.get(symbol, entry) * previous + entry * (units - previous)) / units


def _fill(book, s, tick, variant, profile):
    symbol = s["symbol"]
    mid, spread = tick["microprice"], tick["spread_bps"]
    old = book["positions"].get(symbol, 0.0)
    target = s.get("gated_weight", s["weight"]) if variant == "gated" else s["weight"]
    if old == target:
        return None

    previous = book["units"].get(symbol, 0.0)
    units = target * CAPITAL / mid
    delta = units - previous
    price = mid * (1 + math.copysign((spread / 2 + profile.slip_bps) / 1e4, delta))
    turnover = abs(delta) * price
    if old * target < 0 or abs(target) > abs(old):
        reason = _block_reason(book, s, tick, variant, profile, target, turnover)
        if reason:
            book["n_blocked"] += 1
            counts = book["block_reasons"]
            counts[reason] = counts.get(reason, 0) + 1
            if old * target >= 0:
                return None
            # Closing the old leg of a flip has the same execution side.
            target = units = 0.0
            delta = -previous
            turnover = abs(delta) * price
    if profile.post_loss_cooldown_bars:
        _track_leg(book, s, tick["ts_sec"], previous, units, price, profile)
    book["day_turnover_usd"] += turnover
    book["spread_usd"] += abs(delta) * mid * spread / 2e4
    book["slippage_usd"] += abs(delta) * mid * profile.slip_bps / 1e4
    book["turnover_usd"] += turnover
    for tier, fee in FEES.items():
        book["fees_usd"][tier] += turnover * fee / 1e4
    if target:
        book["positions"][symbol] = target
        book["units"][symbol] = units
    else:
        book["positions"].pop(symbol)
        book["units"].pop(symbol)
    book["n_fills"] += 1
    book["last_lag_sec"] = tick["ts_sec"] - s["decision_sec"]
    return {
        "event": "HFT_FILL", "variant": variant, "symbol": symbol, "horizon": s["horizon"],
        "close_sec": s["close_sec"], "decision_sec": s["decision_sec"],
        "fill_sec": tick["ts_sec"], "ts_sec": tick["ts_sec"], "fill_price": price,
        "old_weight": old, "new_weight": target, "weight": target,
        "delta_units": delta, "turnover_usd": turnover, "spread_bps": spread,
    }


def _queue(state, signals):
    for s in signals:
        hz, symbol = s["horizon"], s["symbol"]
        if hz not in HORIZONS or symbol not in SYMBOLS:
            continue
        close, decision = s["close_sec"], s["decision_sec"]
        gated_weight = s.get("gated_weight", s["weight"])
        if not (close <= decision < close + HORIZONS[hz] and math.isfinite(s["pred_bps"])
                and abs(s["weight"]) <= 0.3334 and math.isfinite(gated_weight)
                and abs(gated_weight) <= 0.3334):
            continue
        key = hz + "/" + symbol
        if close <= state["seen"].get(key, -1):
            continue
        state["seen"][key] = close
        pending = state["pending"].setdefault(symbol, [])
        pending.append({
            "symbol": symbol, "horizon": hz, "close_sec": close, "decision_sec": decision,
            "weight": s["weight"], "gated_weight": gated_weight, "pred_bps": s["pred_bps"],
        })


def _advance(state, t, events, profile=HFT_PROFILES["legacy"]):
    symbol, ts = t["symbol"], t["ts_sec"]
    price, spread = t["microprice"], t["spread_bps"]
    if not (symbol in SYMBOLS and math.isfinite(price) and price > 0 and 0 <= spread < 1e4):
        return False
    last = state["quotes"].setdefault(symbol, {})
    if ts <= last.get("ts_sec", -1):
        return False
    # Charge existing inventory once at the last announced settlement.
    # This is an estimate based on the most recent reported rate.
    mark = t.get("mark_price")
    if not mark or not math.isfinite(mark) or mark <= 0:
        mark = price
    funding = 0.0
    if last.get("due_ms", math.inf) <= ts * 1000:
        funding = mark * last.pop("rate")
        last.pop("due_ms")
    due, rate = t.get("next_funding_ms"), t.get("funding_rate")
    if due and due > ts * 1000 and rate is not None and math.isfinite(rate):
        last.update(due_ms=due, rate=rate)
    change = price - last.get("mid", price)
    last.update(ts_sec=ts, mid=price)
    for variant in ("books", "gated"):
        for book in state[variant].values():
            _roll_day(book, ts, profile)
            units = book["units"].get(symbol, 0.0)
            book["gross_pnl_usd"] += change * units
            book["funding_usd"] -= funding * units

    for s in list(state["pending"].get(symbol, ())):
        if ts <= s["decision_sec"]:
            continue
        hz = s["horizon"]
        state["pending"][symbol].remove(s)
        for variant in ("books", "gated"):
            book = state[variant][hz]
            if ts - s["decision_sec"] > 15 or ts >= s["close_sec"] + HORIZONS[hz]:
                book["n_expired"] += 1
            else:
                fill = _fill(book, s, t, variant, profile)
                if fill:
                    events.append(fill)
    return True


def step_hft(state, signals, ticks, *, profile: str | HFTConstraintProfile | None = None):
    """Process sorted one-second snapshots. Return only newly simulated fills."""
    if not isinstance(profile, HFTConstraintProfile):
        profile = hft_constraints("legacy" if profile is None else profile)
    if not state:
        state.update(is_paper_only=True, pending={}, seen={}, quotes={},
                     books={h: _book() for h in HORIZONS}, gated={h: _book() for h in HORIZONS})
    _queue(state, signals)
    events = []
    for _, batch in groupby(ticks, key=lambda t: t["ts_sec"]):
        changed = False
        for tick in batch:
            changed |= _advance(state, tick, events, profile)
        if changed:
            for variant in ("books", "gated"):
                for book in state[variant].values():
                    _update_equity(book)
    # Preserve pending signals while consuming any on-time quotes in the
    # next batch. Only then discard superseded decisions on missing feeds.
    for symbol, queue in state["pending"].items():
        for s in list(queue):
            hz = s["horizon"]
            if state["seen"][hz + "/" + symbol] > s["close_sec"]:
                queue.remove(s)
                for variant in ("books", "gated"):
                    state[variant][hz]["n_expired"] += 1
    return events
