"""SIM-only isolated accounts driven by post-decision USDM one-second proxies.

The three majors share a single risk slot in each independent experiment.
Stop budget targets orderly execution. Gaps may consume the isolated margin.
"""

from __future__ import annotations

import math
import os
from dataclasses import replace
from itertools import groupby

from app.highfreq.high_leverage_futures import (
    SNIPER_20X_CONFIG,
    SNIPER_50X_CONFIG,
    open_isolated_position,
)

_SYMBOLS = {"BTCUSDT", "ETHUSDT", "BNBUSDT"}
_HORIZONS = {"15m": 900, "1h": 3600}
_FEE_BPS = 5.0
_SLIP_BPS = 1.0
_CONFIGS = (
    replace(SNIPER_20X_CONFIG, bot_id="sniper_v2_20x", min_prob_edge=0.068, entry_fee_bps=_FEE_BPS),
    replace(SNIPER_50X_CONFIG, bot_id="sniper_v2_50x", min_prob_edge=0.075, entry_fee_bps=_FEE_BPS),
)


def _account():
    return dict(
        equity_usd=10000.0,
        mtm_usd=10000.0,
        peak_usd=10000.0,
        max_dd_pct=0.0,
        n_trades=0,
        n_liquidations=0,
        open_positions={},
        rejects={},
        cooldown_until=0,
    )


def _reject(bot, reason):
    counts = bot["rejects"]
    counts[reason] = counts.get(reason, 0) + 1


def _finite(x):
    return type(x) in (float, int) and math.isfinite(x)


def _gate(cfg, s):
    if s["horizon"] == "1h" and not cfg.allow_1h:
        return "horizon"
    if not 0 <= s["decision_sec"] - s["close_sec"] <= 60:
        return "stale"
    if not all(_finite(s.get(k)) for k in ("prob_up", "pred_bps", "atr_pct")) or not 0 <= s["prob_up"] <= 1:
        return "invalid"
    edge = s["prob_up"] - 0.5
    threshold = 0.058 if s["horizon"] == "1h" else cfg.min_prob_edge
    if abs(edge) + 1e-12 < threshold:
        return "confidence"
    if s.get("tox") is not False:
        return "tox"
    supportive = "SHORT_SQUEEZE_RISK" if edge > 0 else "LONG_SQUEEZE_RISK"
    if s.get("squeeze") not in ("NORMAL", "OI_SURGE", "BULL_FLOW", "BEAR_FLOW", supportive):
        return "squeeze"
    # Avoid regimes where the intended ATR stop would be clipped by the liquidation ceiling.
    limit = (1 / cfg.leverage - cfg.mmr - cfg.clearance_fee) * cfg.sl_max_frac_of_liq
    if not 0.0005 <= s["atr_pct"] <= limit / cfg.sl_atr_mult:
        return "volatility"
    return None


def _valid_tick(t):
    return (
        t.get("symbol") in _SYMBOLS
        and _finite(t.get("microprice"))
        and t["microprice"] > 0
        and _finite(t.get("spread_bps"))
        and 0 < t["spread_bps"] < 10000
    )


def _entry_ready(t):
    return (
        not t.get("stale_mark", False)
        and _finite(t.get("funding_rate"))
        and _finite(t.get("next_funding_ms"))
        and t["next_funding_ms"] > t["ts_sec"] * 1000
    )


def _adjust_liquidation(pos):
    """Deduct booked costs from the initial isolated buffer once, including legacy positions."""
    initial = pos.setdefault("initial_liq_price", pos["liq_price"])
    consumed = pos["entry_fee_usd"] + max(0.0, -pos["cum_funding_usd"])
    pos["liq_price"] = initial + pos["side"] * pos["entry_price"] * consumed / pos["notional_usd"]


def _impact(t):
    return (_SLIP_BPS + 0.5 * t["spread_bps"]) / 10000


def _funding(t, pos):
    """Use last observed rate before the scheduled boundary and charge it once."""
    due = pos.get("next_funding_ms", 0)
    if due and pos["last_eval_sec"] * 1000 < due <= t["ts_sec"] * 1000:
        mark = t.get("mark_price")
        value = pos["notional_usd"]
        if _finite(mark) and mark > 0:
            value *= mark / pos["entry_price"]
        pos["cum_funding_usd"] -= pos["side"] * value * pos["funding_rate"]
    next_ms, rate = t.get("next_funding_ms"), t.get("funding_rate")
    if _finite(next_ms) and next_ms > t["ts_sec"] * 1000 and _finite(rate):
        pos.update(next_funding_ms=next_ms, funding_rate=rate)


def effective_horizon_pred_bps(s: dict, cfg) -> float:
    """Scale single-bar directional expectation to the multi-bar holding horizon, capped by TP EV."""
    prob_up = float(s["prob_up"])
    pred_bps = float(s["pred_bps"])
    side = 1 if prob_up > 0.5 else -1
    raw_dir_bps = pred_bps * side
    if raw_dir_bps <= 0:
        return pred_bps
    scaled_bps = raw_dir_bps * math.sqrt(max(1, int(cfg.max_hold_bars)))
    win_prob = prob_up if side > 0 else (1.0 - prob_up)
    tp_mult = getattr(cfg, "tp_atr_mult", None)
    if tp_mult is None:
        tp_mult = float(cfg.tp_rr_ratio) * float(cfg.sl_atr_mult)
    else:
        tp_mult = float(tp_mult)
    tp_ev_cap_bps = tp_mult * float(s["atr_pct"]) * 10_000.0 * win_prob
    eff_dir_bps = min(scaled_bps, tp_ev_cap_bps)
    return side * eff_dir_bps


horizon_effective_pred_bps = effective_horizon_pred_bps


def _enter(bot, cfg, s, t, *, horizon_cost_gate: bool = False):
    ts = t["ts_sec"]
    side = 1 if s["prob_up"] > 0.5 else -1
    costs = 2 * (_FEE_BPS + _SLIP_BPS) + t["spread_bps"]
    hold = cfg.max_hold_bars * _HORIZONS[s["horizon"]]
    if t["next_funding_ms"] <= (ts + hold) * 1000:
        costs += max(0.0, side * t["funding_rate"]) * 10000
    eff_pred_bps = effective_horizon_pred_bps(s, cfg) if horizon_cost_gate else s["pred_bps"]
    if eff_pred_bps * side <= costs:
        return "cost"
    if bot["open_positions"]:
        return "cluster"
    if ts < bot["cooldown_until"]:
        return "cooldown"

    stop = max(cfg.sl_min_pct, cfg.sl_atr_mult * s["atr_pct"])
    risk_rate = stop + costs / 10000
    equity = bot["equity_usd"]
    cfg = replace(cfg, margin_fraction=min(cfg.margin_fraction, 0.0025 / risk_rate / cfg.leverage))
    pos = open_isolated_position(
        symbol=s["symbol"],
        horizon=s["horizon"],
        side=side,
        entry_price=t["microprice"] * (1 + side * _impact(t)),
        entry_sec=ts,
        equity_usd=equity,
        atr_pct=s["atr_pct"],
        prob_up=s["prob_up"],
        cfg=cfg,
    )
    pos.update(
        close_sec=s["close_sec"],
        decision_sec=s["decision_sec"],
        pred_bps=s["pred_bps"],
        risk_usd=pos["notional_usd"] * risk_rate,
        deadline_sec=ts + hold,
        cost_bps=costs,
    )
    if horizon_cost_gate:
        pos["eff_pred_bps"] = eff_pred_bps
    _adjust_liquidation(pos)
    bot["open_positions"][s["symbol"]] = pos
    return None


def _mark(bot, pos, t):
    ts, side = t["ts_sec"], pos["side"]
    gap = ts - pos["last_eval_sec"] > 15
    _funding(t, pos)
    _adjust_liquidation(pos)
    px, mark = t["microprice"], t.get("mark_price")
    if not _finite(mark) or mark <= 0:
        mark = px
    if t.get("stale_mark"):
        px = mark = min(px, mark) if side > 0 else max(px, mark)
    pos.update(last_eval_sec=ts, mark_price=mark, bars_held=(ts - pos["entry_sec"]) // pos["bar_seconds"])
    reason = None
    if side * (mark - pos["liq_price"]) <= 0:
        reason = "LIQUIDATED"
    elif gap:
        # The missing path cannot justify a profitable exit.
        reason = "DATA_GAP"
        if side * (px - pos["entry_price"]) > 0:
            px = pos["entry_price"]
    elif side * (px - pos["sl_price"]) <= 0:
        reason = "STOP_LOSS"
    elif side * (px - pos["tp_price"]) >= 0:
        reason = "TAKE_PROFIT"
    elif ts >= pos["deadline_sec"]:
        reason = "TIME_EXIT"

    exit_price = px * (1 - side * _impact(t))
    ratio = exit_price / pos["entry_price"]
    fee = pos["notional_usd"] * ratio * _FEE_BPS / 10000
    pnl = side * (ratio - 1) * pos["notional_usd"] + pos["cum_funding_usd"] - pos["entry_fee_usd"] - fee
    if reason == "LIQUIDATED" or pnl <= -pos["margin_usd"]:
        reason, pnl = "LIQUIDATED", -pos["margin_usd"]
        bot["n_liquidations"] += 1
    pos["unrealized_pnl_usd"] = 0.0 if reason else pnl
    bot["mtm_usd"] = bot["equity_usd"] + pnl
    bot["peak_usd"] = max(bot["peak_usd"], bot["mtm_usd"])
    bot["max_dd_pct"] = min(bot["max_dd_pct"], (bot["mtm_usd"] / bot["peak_usd"] - 1) * 100)
    if reason:
        bot["equity_usd"] = bot["mtm_usd"]
        bot["n_trades"] += 1
        del bot["open_positions"][pos["symbol"]]
        if pnl < 0:
            bot["cooldown_until"] = ts + 1800
        return dict(
            pos,
            event="CLOSE",
            exit_reason=reason,
            exit_sec=ts,
            exit_price=exit_price,
            exit_fee_usd=fee,
            funding_usd=pos["cum_funding_usd"],
            net_pnl_usd=pnl,
        )


def sniper_entries_enabled() -> bool:
    mode = os.getenv("NEUCAST_SNIPER_MODE", "legacy").strip().lower()
    if mode == "legacy":
        return True
    if mode in ("disabled", "shadow_only"):
        return False
    raise ValueError(f"Unknown NEUCAST_SNIPER_MODE: {mode!r}")


def step_sniper(
    state: dict, signals: list[dict], ticks: list[dict], *,
    horizon_cost_gate: bool = False, allow_new_entries: bool = True,
) -> list[dict]:
    """Advance a dedicated JSON substate using chronological proxy quotes only."""
    env_enabled = sniper_entries_enabled()
    allow_new_entries = bool(allow_new_entries) and env_enabled
    bots = state.setdefault("bots", {c.bot_id: _account() for c in _CONFIGS})
    seen = state.setdefault("seen", {})
    pending = state.setdefault("pending", {})
    if not allow_new_entries:
        # Cancel queued fills even if the disable arrives between ticks.
        for decision in pending.values():
            for bot_id in decision["eligible"]:
                _reject(bots[bot_id], "disabled")
        pending.clear()
    events = []
    timed = (s for s in signals if all(type(s.get(k)) is int for k in ("close_sec", "decision_sec")))
    for s in sorted(timed, key=lambda row: row["close_sec"]):
        if s.get("symbol") not in _SYMBOLS or s.get("horizon") not in _HORIZONS:
            continue
        key = s["symbol"] + ":" + s["horizon"]
        if seen.get(key, -1) >= s["close_sec"]:
            continue
        seen[key] = s["close_sec"]
        eligible = []
        for cfg in _CONFIGS:
            if not allow_new_entries:
                _reject(bots[cfg.bot_id], "disabled")
                continue
            reason = _gate(cfg, s)
            if s["decision_sec"] < state.get("last_sec", 0):
                reason = "stale"
            if reason:
                _reject(bots[cfg.bot_id], reason)
            else:
                eligible.append(cfg.bot_id)
        if eligible:
            # New signals may arrive in the same batch as the previous fill's ticks.
            # Only consume or expire older decisions when that clock advances.
            key = f"{key}:{s['close_sec']}"
            pending[key] = {
                k: s[k]
                for k in ("symbol", "horizon", "decision_sec", "close_sec", "pred_bps", "prob_up", "atr_pct")
            }
            pending[key]["eligible"] = eligible

    rows = (t for t in ticks if type(t.get("ts_sec")) is int and t["ts_sec"] > state.get("last_sec", 0))
    for ts, group in groupby(rows, key=lambda t: t["ts_sec"]):
        quotes = {}
        for t in group:
            if _valid_tick(t):
                quotes.setdefault(t["symbol"], t)
        state["last_sec"] = ts
        for bot in bots.values():
            for sym, pos in list(bot["open_positions"].items()):
                if sym in quotes:
                    event = _mark(bot, pos, quotes[sym])
                    if event:
                        events.append(event)
        for key in sorted(
            pending, key=lambda k: (pending[k]["decision_sec"], -abs(pending[k]["prob_up"] - 0.5), k)
        ):
            s = pending[key]
            age = ts - s["decision_sec"]
            quote = quotes.get(s["symbol"])
            if age <= 0 or (age <= 15 and (quote is None or not _entry_ready(quote))):
                continue
            del pending[key]
            for cfg in _CONFIGS:
                if cfg.bot_id not in s["eligible"]:
                    continue
                bot = bots[cfg.bot_id]
                if age > 15:
                    _reject(bot, "expired")
                    continue
                reason = _enter(bot, cfg, s, quote, horizon_cost_gate=horizon_cost_gate)
                if reason:
                    _reject(bot, reason)
                    continue
                pos = bot["open_positions"][s["symbol"]]
                events.append(dict(pos, event="OPEN"))
                event = _mark(bot, pos, quote)
                if event:
                    events.append(event)
    return events
