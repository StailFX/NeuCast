"""Binance USDM High-Leverage Perpetual Futures League (10x Cross V5 & 20x/50x Isolated Sniper).

Models realistic exchange margin and execution physics (strictly SIM-ONLY):
  Guarded V5.2 accounts scale the perp book independently of spot-backed carry.
  1. Deprecated ``v5_cross_10x`` — 10x Half-Kelly Cross-Margin scaling of the 47-pair 4h V5
     portfolio with causal CPPI drawdown de-leveraging and Cross MMR checks.
  2. ``sniper_20x``   — 20x Isolated-Margin Sniper (4.0% equity per shot, max 3
     concurrent positions) on high-conviction 15m & 1h Perpetual ML + L2/OI gates,
     with protective ATR Stop-Loss / Take-Profit (1 : 2.2) inside Binance's
     isolated liquidation price (MMR 0.4% + 0.5% insurance clearance fee).
  3. ``sniper_50x``   — 50x Isolated-Margin Ultra-Sniper (2.5% equity per shot,
     max 2 concurrent positions on 15m BTC/ETH/BNB) with tight ATR brackets.

Intrabar resolution is strictly conservative (worst-case-first): whenever both
Stop-Loss/Liquidation and Take-Profit fall inside ``[bar.low, bar.high]`` on the
same candle, adverse Stop-Loss/Liquidation ALWAYS executes first.
"""
from __future__ import annotations

import html as html_lib
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.highfreq.meta_allocator import _is_real_number
from app.highfreq.portfolio_live_runner import _atomic_write_text, load_paper_state

INITIAL_HL_CAPITAL_USD = 10_000.0
MAX_HL_TRADES_HISTORY = 3000


@dataclass(frozen=True)
class SniperBotConfig:
    bot_id: str
    label: str
    leverage: float
    margin_fraction: float
    max_concurrent: int
    min_prob_edge: float
    sl_atr_mult: float
    sl_min_pct: float
    sl_max_frac_of_liq: float
    tp_rr_ratio: float
    max_hold_bars: int
    allow_1h: bool = True
    use_stop_loss: bool = True
    mmr: float = 0.004
    clearance_fee: float = 0.005
    entry_fee_bps: float = 2.0
    tp_fee_bps: float = 2.0
    sl_fee_bps: float = 5.0
    sl_slip_bps: float = 1.5


SNIPER_20X_CONFIG = SniperBotConfig(
    bot_id="sniper_20x",
    label="20x Isolated-Margin ATR Sniper (15m+1h Perp ML)",
    leverage=20.0,
    margin_fraction=0.04,
    max_concurrent=3,
    min_prob_edge=0.042,
    sl_atr_mult=1.15,
    sl_min_pct=0.0045,
    sl_max_frac_of_liq=0.72,
    tp_rr_ratio=2.20,
    max_hold_bars=6,
    allow_1h=True,
    use_stop_loss=True,
)

SNIPER_50X_CONFIG = SniperBotConfig(
    bot_id="sniper_50x",
    label="50x Isolated-Margin Ultra-Sniper (15m Majors ML)",
    leverage=50.0,
    margin_fraction=0.025,
    max_concurrent=2,
    min_prob_edge=0.048,
    sl_atr_mult=0.85,
    sl_min_pct=0.0030,
    sl_max_frac_of_liq=0.72,
    tp_rr_ratio=2.20,
    max_hold_bars=4,
    allow_1h=False,
    use_stop_loss=True,
)

GAMBLER_50X_NO_SL_CONFIG = SniperBotConfig(
    bot_id="gambler_50x_no_sl",
    label="50x Unprotected Retail Benchmark (No SL, 20% Margin/Trade)",
    leverage=50.0,
    margin_fraction=0.20,
    max_concurrent=2,
    min_prob_edge=0.030,
    sl_atr_mult=1.0,
    sl_min_pct=0.01,
    sl_max_frac_of_liq=0.99,
    tp_rr_ratio=1.50,
    max_hold_bars=8,
    allow_1h=True,
    use_stop_loss=False,
    entry_fee_bps=5.0,
    tp_fee_bps=5.0,
)


def compute_isolated_liquidation_price(
    entry_price: float,
    side: int,
    leverage: float,
    mmr: float = 0.004,
    clearance_fee: float = 0.005,
) -> float:
    """Compute Binance USDM isolated liquidation price including MMR & insurance clearance."""
    liq_dist = max(0.001, (1.0 / float(leverage)) - float(mmr) - float(clearance_fee))
    if side > 0:
        return float(entry_price) * (1.0 - liq_dist)
    return float(entry_price) * (1.0 + liq_dist)


def open_isolated_position(
    *,
    symbol: str,
    horizon: str,
    side: int,
    entry_price: float,
    entry_sec: int,
    equity_usd: float,
    atr_pct: float,
    prob_up: float,
    cfg: SniperBotConfig,
    bar_seconds: int | None = None,
) -> dict[str, Any]:
    """Create an isolated-margin leveraged position with protective ATR SL/TP brackets."""
    bsec = int(bar_seconds) if bar_seconds is not None else (900 if horizon == "15m" else 3600)
    margin_usd = float(equity_usd) * float(cfg.margin_fraction)
    notional_usd = margin_usd * float(cfg.leverage)
    liq_dist = max(0.001, (1.0 / float(cfg.leverage)) - float(cfg.mmr) - float(cfg.clearance_fee))
    liq_price = compute_isolated_liquidation_price(entry_price, side, cfg.leverage, cfg.mmr, cfg.clearance_fee)

    atr_clean = float(atr_pct) if (math.isfinite(atr_pct) and atr_pct > 0) else 0.006
    sl_dist = min(float(cfg.sl_max_frac_of_liq) * liq_dist, max(float(cfg.sl_min_pct), float(cfg.sl_atr_mult) * atr_clean))
    tp_dist = float(cfg.tp_rr_ratio) * sl_dist

    sl_price = entry_price * (1.0 - sl_dist) if side > 0 else entry_price * (1.0 + sl_dist)
    tp_price = entry_price * (1.0 + tp_dist) if side > 0 else entry_price * (1.0 - tp_dist)
    entry_fee_usd = notional_usd * (float(cfg.entry_fee_bps) / 1e4)

    return {
        "bot_id": cfg.bot_id,
        "symbol": symbol,
        "horizon": horizon,
        "bar_seconds": bsec,
        "side": int(side),
        "side_label": "LONG" if side > 0 else "SHORT",
        "leverage": float(cfg.leverage),
        "entry_sec": int(entry_sec),
        "last_eval_sec": int(entry_sec),
        "entry_ts_utc": datetime.fromtimestamp(int(entry_sec), tz=timezone.utc).isoformat(),
        "entry_price": float(entry_price),
        "mark_price": float(entry_price),
        "sl_price": float(sl_price),
        "tp_price": float(tp_price),
        "liq_price": float(liq_price),
        "margin_usd": float(margin_usd),
        "notional_usd": float(notional_usd),
        "entry_fee_usd": float(entry_fee_usd),
        "cum_funding_usd": 0.0,
        "unrealized_pnl_usd": round(-entry_fee_usd, 2),
        "prob_up": round(float(prob_up), 4),
        "bars_held": 0,
    }


def resolve_isolated_position_bar(
    pos: dict[str, Any],
    *,
    bar_open: float,
    bar_high: float,
    bar_low: float,
    bar_close: float,
    bar_sec: int,
    funding_rate: float = 0.0,
    cfg: SniperBotConfig,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Evaluate one closed candle against an open isolated position (worst-case-first OHLC)."""
    vals = (bar_open, bar_high, bar_low, bar_close)
    if not all(math.isfinite(float(v)) and float(v) > 0.0 for v in vals) or float(bar_high) < float(bar_low):
        return dict(pos), None

    last_eval = int(pos.get("last_eval_sec", pos["entry_sec"]))
    if int(bar_sec) <= last_eval:
        return dict(pos), None

    side = int(pos["side"])
    entry_px = float(pos["entry_price"])
    sl_px = float(pos["sl_price"])
    tp_px = float(pos["tp_price"])
    liq_px = float(pos["liq_price"])
    margin_usd = float(pos["margin_usd"])
    notional_usd = float(pos["notional_usd"])
    entry_fee = float(pos["entry_fee_usd"])
    bsec = int(pos.get("bar_seconds", 900 if pos.get("horizon") == "15m" else 3600))
    close_sec = int(bar_sec) + bsec

    updated = dict(pos)
    updated["last_eval_sec"] = int(bar_sec)
    updated["bars_held"] = int(pos.get("bars_held", 0)) + 1

    f_clean = float(funding_rate) if math.isfinite(float(funding_rate)) else 0.0
    if close_sec % 28_800 == 0 and abs(f_clean) > 0.0:
        updated["cum_funding_usd"] = float(pos.get("cum_funding_usd", 0.0)) - side * f_clean * notional_usd
    cum_fund = float(updated["cum_funding_usd"])

    def _close_event(reason: str, exit_px: float, net_pnl: float) -> dict[str, Any]:
        capped_pnl = max(-margin_usd, float(net_pnl))
        return {
            "event": "CLOSE",
            "bot_id": cfg.bot_id,
            "symbol": pos["symbol"],
            "horizon": pos["horizon"],
            "side_label": pos["side_label"],
            "leverage": float(pos["leverage"]),
            "entry_sec": int(pos["entry_sec"]),
            "exit_sec": int(bar_sec),
            "exit_ts_utc": datetime.fromtimestamp(close_sec, tz=timezone.utc).isoformat(),
            "entry_price": round(entry_px, 5),
            "exit_price": round(float(exit_px), 5),
            "sl_price": round(sl_px, 5),
            "tp_price": round(tp_px, 5),
            "liq_price": round(liq_px, 5),
            "margin_usd": round(margin_usd, 2),
            "notional_usd": round(notional_usd, 2),
            "funding_usd": round(cum_fund, 3),
            "net_pnl_usd": round(capped_pnl, 2),
            "roi_on_margin_pct": round((capped_pnl / max(margin_usd, 1e-9)) * 100.0, 2),
            "bars_held": int(updated["bars_held"]),
            "exit_reason": reason,
        }

    # 1) Gap-open past liquidation OR unprotected wick past liquidation
    gap_liq = (side > 0 and bar_open <= liq_px) or (side < 0 and bar_open >= liq_px)
    unprot_liq = (not cfg.use_stop_loss) and ((side > 0 and bar_low <= liq_px) or (side < 0 and bar_high >= liq_px))
    if gap_liq or unprot_liq:
        return None, _close_event("LIQUIDATED", liq_px, -margin_usd)

    # 2) Protective Stop-Loss checked BEFORE Take-Profit (zero optimistic intrabar bias!)
    if cfg.use_stop_loss:
        hit_sl = (side > 0 and bar_low <= sl_px) or (side < 0 and bar_high >= sl_px)
        if hit_sl:
            raw_sl = min(bar_open, sl_px) if side > 0 else max(bar_open, sl_px)
            slip_mult = (1.0 - float(cfg.sl_slip_bps) / 1e4) if side > 0 else (1.0 + float(cfg.sl_slip_bps) / 1e4)
            exec_px = raw_sl * slip_mult
            gross = side * ((exec_px / entry_px) - 1.0) * notional_usd
            exit_fee = notional_usd * (float(cfg.sl_fee_bps) / 1e4)
            net_pnl = gross + cum_fund - entry_fee - exit_fee
            if net_pnl <= -margin_usd:
                return None, _close_event("LIQUIDATED", liq_px, -margin_usd)
            return None, _close_event("STOP_LOSS", exec_px, net_pnl)

    # 3) Take-Profit
    hit_tp = (side > 0 and bar_high >= tp_px) or (side < 0 and bar_low <= tp_px)
    if hit_tp:
        exec_px = max(bar_open, tp_px) if side > 0 else min(bar_open, tp_px)
        gross = side * ((exec_px / entry_px) - 1.0) * notional_usd
        exit_fee = notional_usd * (float(cfg.tp_fee_bps) / 1e4)
        return None, _close_event("TAKE_PROFIT", exec_px, gross + cum_fund - entry_fee - exit_fee)

    # 4) Check if accumulated funding + mark-to-market breached maintenance margin at bar close
    mtm_gross = side * ((bar_close / entry_px) - 1.0) * notional_usd
    if mtm_gross + cum_fund - entry_fee <= -(margin_usd * (1.0 - cfg.mmr)):
        return None, _close_event("LIQUIDATED", liq_px, -margin_usd)

    # 5) Time-Stop
    if int(updated["bars_held"]) >= int(cfg.max_hold_bars):
        exit_fee = notional_usd * (float(cfg.tp_fee_bps) / 1e4)
        return None, _close_event("TIME_EXIT", bar_close, mtm_gross + cum_fund - entry_fee - exit_fee)

    updated["mark_price"] = round(float(bar_close), 5)
    updated["unrealized_pnl_usd"] = round(mtm_gross + cum_fund - entry_fee, 2)
    return updated, None


@dataclass(frozen=True)
class GuardedCrossConfig:
    profile_id: str
    base_leverage: float
    carry_leverage_cap: float
    cppi_dd_start_pct: float
    cppi_dd_end_pct: float
    lev_floor: float
    vol_target_ann: float
    max_gross_notional: float
    hard_kill_dd_pct: float
    use_tiered_mmr: bool = True

    def __post_init__(self) -> None:
        if not all(_is_real_number(x) for x in (
            self.base_leverage, self.carry_leverage_cap, self.cppi_dd_start_pct, self.cppi_dd_end_pct,
            self.lev_floor, self.vol_target_ann, self.max_gross_notional, self.hard_kill_dd_pct,
        )):
            raise ValueError("guarded cross parameters must be finite numbers")
        if not 0 <= self.carry_leverage_cap <= 1:
            raise ValueError("carry_leverage_cap must be in [0, 1]")
        if not (0 <= self.cppi_dd_start_pct < self.cppi_dd_end_pct <= 100 and 0 < self.hard_kill_dd_pct <= 100):
            raise ValueError("invalid drawdown thresholds")
        if not 0 <= self.lev_floor <= self.base_leverage or not all(
            x > 0 for x in (self.base_leverage, self.vol_target_ann, self.max_gross_notional)
        ):
            raise ValueError("invalid leverage or volatility parameters")


V52_CONSERVATIVE_RETAIL_2X = GuardedCrossConfig(
    "v52_perp_2x_retail", base_leverage=2.0, carry_leverage_cap=0.0, cppi_dd_start_pct=10.0,
    cppi_dd_end_pct=15.0, lev_floor=0.75, vol_target_ann=0.28, max_gross_notional=2.8, hard_kill_dd_pct=15.0,
)
V52_AGGRESSIVE_FUND_3X = GuardedCrossConfig(
    "v52_cross_3x_fund", base_leverage=3.0, carry_leverage_cap=1.0, cppi_dd_start_pct=11.0,
    cppi_dd_end_pct=18.0, lev_floor=1.0, vol_target_ann=0.42, max_gross_notional=4.0, hard_kill_dd_pct=20.0,
)


def _replay_guarded_account(
    rows: list[dict[str, Any]], cfg: GuardedCrossConfig, capital: float,
    perp_fee: float, carry_fee: float, rv14: np.ndarray,
) -> dict[str, Any]:
    """Close-based CPPI. Wicks test solvency, but never set tomorrow's CPPI."""
    equity = peak = capital
    killed = liquidated = False
    close_dd = sync_dd = real_dd = lev = carry_lev = 0.0
    returns = np.zeros(len(rows))
    for i, row in enumerate(rows):
        dd = (1 - equity / peak) * 100
        span = cfg.cppi_dd_end_pct - cfg.cppi_dd_start_pct
        fraction = min(1.0, max(0.0, (dd - cfg.cppi_dd_start_pct) / span))
        cppi = cfg.base_leverage - fraction * (cfg.base_leverage - cfg.lev_floor)
        gross = float(row["gross_perp_leverage"])
        carry = float(row.get("gross_carry_leverage", 0.0))
        vol = float(row.get("rv14_ann", rv14[i]))
        lev = min(cppi, cfg.vol_target_ann / max(vol, 1e-12), cfg.max_gross_notional / max(gross, 1e-12))
        carry_lev = cfg.carry_leverage_cap / max(1.0, carry)
        perp_cost = perp_fee * float(row.get("turnover_perp", 0.0))
        carry_cost = carry_fee * float(row.get("turnover_carry", 0.0))
        fees = perp_cost * lev + carry_cost * carry_lev
        pnl = lev * row["perp_gross_bps"] + carry_lev * row.get("carry_gross_bps", 0.0) - fees
        mmr = 0.01 * (lev * gross + carry_lev * carry)
        if cfg.use_tiered_mmr:
            mmr = lev * row.get("tiered_mmr_req", 0.01 * gross) + carry_lev * row.get("carry_mmr_req", 0.01 * carry)

        # The aggregate 1x scenarios include the carry basis shock exactly once.
        basis = row.get("carry_stress_loss_bps", 0.0)
        sync = row.get("sync_stress_loss_bps", 0.0)
        real = max(sync, row.get("real_stress_loss_bps", 0.0))
        close_factor = 1.0 + pnl / 1e4
        fixed_loss = basis * carry_lev + max(0.0, fees)
        sync_factor = min(close_factor, 1.0 - (max(0.0, sync - basis) * lev + fixed_loss) / 1e4)
        real_factor = min(close_factor, 1.0 - (max(0.0, real - basis) * lev + fixed_loss) / 1e4)
        sync_dd = min(sync_dd, (equity * sync_factor / peak - 1) * 100)
        real_dd = min(real_dd, (equity * real_factor / peak - 1) * 100)
        liquidated = real_factor <= mmr
        returns[i] = -1.0 if liquidated else pnl / 1e4
        equity *= 1 + returns[i]
        peak = max(peak, equity)
        close_dd = min(close_dd, (equity / peak - 1) * 100)
        if liquidated or -close_dd >= cfg.hard_kill_dd_pct - 1e-12:
            killed = True
            lev = carry_lev = 0.0
            break

    std = float(returns.std(ddof=1)) if len(rows) > 1 else 0.0
    return {
        "equity_usd": equity, "effective_leverage": lev, "carry_leverage": carry_lev,
        "max_dd_pct": close_dd, "sync_stress_dd": sync_dd, "real_stress_dd": real_dd,
        "kill_switch_active": killed, "n_liquidations": int(liquidated),
        "sharpe": float(returns.mean()) / std * math.sqrt(365 * 6) if std else 0.0,
    }


def compute_guarded_v52_cross_from_ledger(
    rows: list[dict[str, Any]], cfg: GuardedCrossConfig, *, initial_capital_usd: float = 10_000.0,
    extra_slip_bps: float = 0.0,
) -> dict[str, Any]:
    """SIM-only replay of separate active and carry books. Drawdowns are percentages.

    Each account owns its peak, leverage and liquidation state. Only settled
    returns enter the trailing volatility estimate. No intra-bar rebalancing.
    """
    if (
        not _is_real_number(initial_capital_usd) or initial_capital_usd <= 0
        or not _is_real_number(extra_slip_bps) or extra_slip_bps < 0
    ):
        raise ValueError("invalid capital or slippage")
    rows = list(rows)
    for row in rows:
        for key in ("perp_gross_bps", "gross_perp_leverage"):
            if not _is_real_number(row.get(key)):
                raise ValueError(f"invalid {key}")
        for key in ("gross_perp_leverage", "gross_carry_leverage", "rv14_ann", "tiered_mmr_req",
                    "carry_mmr_req", "turnover_perp", "turnover_carry", "carry_stress_loss_bps",
                    "sync_stress_loss_bps", "real_stress_loss_bps"):
            if key in row and (not _is_real_number(row[key]) or row[key] < 0):
                raise ValueError(f"invalid or missing {key}")
        if not _is_real_number(row.get("carry_gross_bps", 0.0)):
            raise ValueError("invalid carry_gross_bps")
    raw = pd.Series([r["perp_gross_bps"] for r in rows], dtype=float) / 1e4
    rv14 = (raw.shift(1).rolling(14 * 6, min_periods=18).std().fillna(0) * math.sqrt(365 * 6)).to_numpy()
    accounts = {
        name: _replay_guarded_account(rows, cfg, initial_capital_usd, p + extra_slip_bps, c + 2 * extra_slip_bps, rv14)
        for name, p, c in (("retail", 5.0, 15.0), ("maker", 2.0, 6.0), ("fund", -0.5, 0.0))
    }
    primary = "retail" if cfg.carry_leverage_cap == 0 else "fund"
    return {
        "profile_id": cfg.profile_id, "is_paper_only": True, "n_bars_processed": len(rows),
        "accounts": accounts, **accounts[primary],
        **{f"equity_{name}_usd": account["equity_usd"] for name, account in accounts.items()},
    }


def compute_v5_cross_10x_from_ledger(
    paper_root: Path,
    *,
    base_leverage: float = 10.0,
    mmr_cross: float = 0.005,
) -> dict[str, Any]:
    """Deprecated stress benchmark. Causally replay the 47-pair 4h V5 ledger at 10x Half-Kelly Cross-Margin + CPPI throttle."""
    p4 = load_paper_state(paper_root / "portfolio_paper_state.json")
    led_fp = paper_root / "portfolio_paper_ledger.jsonl"

    eq_maker = INITIAL_HL_CAPITAL_USD
    eq_retail = INITIAL_HL_CAPITAL_USD
    peak_maker = INITIAL_HL_CAPITAL_USD
    peak_retail = INITIAL_HL_CAPITAL_USD
    max_dd_maker = 0.0
    max_dd_retail = 0.0
    eff_lev_now = float(base_leverage)
    n_bars = 0
    stress_covered = stress_unknown = 0
    stress_max_dd = 0.0
    stress_liquidated = False

    if led_fp.exists():
        for ln in led_fp.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
            except Exception:
                continue
            dd_before = ((eq_maker / max(peak_maker, 1e-9)) - 1.0) * 100.0
            if dd_before >= -15.0:
                eff_lev = float(base_leverage)
            elif dd_before >= -30.0:
                frac = (dd_before + 30.0) / 15.0  # 1 at -15%, 0 at -30%
                eff_lev = 4.0 + (float(base_leverage) - 4.0) * frac
            else:
                eff_lev = 2.5
            eff_lev_now = eff_lev

            nm = float(r.get("net_maker_bps", 0.0)) / 1e4
            nr = float(r.get("net_retail_bps", 0.0)) / 1e4
            # Keep the close-based control. Stress is a parallel maker path
            # with identical sizing until its first breach, then terminal $0.
            loss = r.get("cross_stress_loss_bps")
            gross = r.get("cross_stress_gross")
            if all(isinstance(v, (int, float)) and math.isfinite(v) and v >= 0 for v in (loss, gross)):
                stress_covered += 1
                trough = 1.0 - eff_lev * loss / 1e4
                stress_max_dd = min(stress_max_dd, (eq_maker * trough / peak_maker - 1.0) * 100.0)
                if trough <= mmr_cross * eff_lev * gross:
                    stress_liquidated = True
            else:
                # Legacy rows lack the prior holdings' intrabar ranges.
                stress_unknown += 1

            close_mmr = mmr_cross * eff_lev * abs(float(r.get("gross_perp_leverage", 1.0)))
            maker_factor = 1.0 + eff_lev * nm
            retail_factor = 1.0 + eff_lev * nr
            eq_maker *= maker_factor if maker_factor > close_mmr else 0.0
            eq_retail *= retail_factor if retail_factor > close_mmr else 0.0
            stress_liquidated |= eq_maker == 0.0

            peak_maker = max(peak_maker, eq_maker)
            peak_retail = max(peak_retail, eq_retail)
            max_dd_maker = min(max_dd_maker, ((eq_maker / peak_maker) - 1.0) * 100.0)
            max_dd_retail = min(max_dd_retail, ((eq_retail / peak_retail) - 1.0) * 100.0)
            n_bars += 1

    return {
        "bot_id": "v5_cross_10x",
        "label": f"4h V5 Cross-Margin Pro ({base_leverage:.0f}x Half-Kelly + CPPI, {len(p4.symbols) or 47} Perps)",
        "mode": "CROSS_CPPI",
        "base_leverage": round(float(base_leverage), 2),
        "effective_leverage": round(float(eff_lev_now), 2) if eq_maker else 0.0,
        "equity_usd": round(eq_maker, 2),
        "equity_maker_usd": round(eq_maker, 2),
        "equity_retail_usd": round(eq_retail, 2),
        "return_pct": round(((eq_maker / INITIAL_HL_CAPITAL_USD) - 1.0) * 100.0, 3),
        "return_retail_pct": round(((eq_retail / INITIAL_HL_CAPITAL_USD) - 1.0) * 100.0, 3),
        "max_dd_pct": round(max_dd_maker, 3),
        "max_dd_retail_pct": round(max_dd_retail, 3),
        "n_bars_processed": n_bars,
        "n_trades_closed": 0,  # the aggregate ledger has bars, no trade fills
        "n_active_positions": sum(1 for v in p4.w_perp.values() if abs(v) > 1e-4) if eq_maker else 0,
        "n_liquidations": int(eq_maker == 0.0),
        "stress_equity_usd": 0.0 if stress_liquidated else round(eq_maker, 2),
        "stress_max_dd_pct": -100.0 if stress_liquidated else round(min(stress_max_dd, max_dd_maker), 3),
        "stress_liquidated": stress_liquidated,
        "stress_covered_bars": stress_covered,
        "stress_unknown_bars": stress_unknown,
        "win_rate_pct": None,
        "profit_factor": None,
        "updated_at_utc": p4.last_updated_utc,
    }


def _compute_trailing_atr_pct(df: pd.DataFrame) -> np.ndarray:
    h = pd.to_numeric(df["high"], errors="coerce").to_numpy(dtype=float)
    lo = pd.to_numeric(df["low"], errors="coerce").to_numpy(dtype=float)
    c = pd.to_numeric(df["close"], errors="coerce").to_numpy(dtype=float)
    prev_c = np.roll(c, 1)
    if len(prev_c) > 0:
        prev_c[0] = c[0]
    tr = np.maximum(h - lo, np.maximum(np.abs(h - prev_c), np.abs(lo - prev_c)))
    tr_pct = np.where(np.isfinite(tr) & np.isfinite(c) & (c > 0), tr / np.maximum(c, 1e-9), np.nan)
    atr_s = pd.Series(tr_pct).rolling(14, min_periods=3).mean().fillna(0.006)
    return atr_s.clip(lower=0.0015, upper=0.08).to_numpy(dtype=float)


def simulate_sniper_on_historical_bars(
    bars_by_symbol: dict[str, pd.DataFrame],
    probs_by_symbol: dict[str, np.ndarray],
    *,
    bar_seconds: int,
    cfg: SniperBotConfig,
    tox_veto_by_symbol: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Run causal synchronized multi-symbol isolated sniper simulation over historical OHLCV."""
    horizon = "15m" if int(bar_seconds) == 900 else "1h"
    prepared: dict[str, dict[str, Any]] = {}
    all_secs_set: set[int] = set()

    for sym, raw_df in sorted(bars_by_symbol.items()):
        if sym not in probs_by_symbol or raw_df.empty:
            continue
        d = raw_df.drop_duplicates("open_sec").sort_values("open_sec").reset_index(drop=True)
        probs = np.asarray(probs_by_symbol[sym], dtype=float)
        if len(probs) != len(d):
            continue
        atr_arr = _compute_trailing_atr_pct(d)
        osecs = d["open_sec"].to_numpy(dtype="int64")
        fnd = d["funding_obs"].to_numpy(dtype=float) if "funding_obs" in d.columns else np.zeros(len(d))
        tox = (
            np.asarray(tox_veto_by_symbol[sym], dtype=bool)
            if (tox_veto_by_symbol and sym in tox_veto_by_symbol and len(tox_veto_by_symbol[sym]) == len(d))
            else np.zeros(len(d), dtype=bool)
        )
        idx_map = {int(s): i for i, s in enumerate(osecs)}
        prepared[sym] = {
            "df": d,
            "idx_map": idx_map,
            "open": pd.to_numeric(d["open"], errors="coerce").to_numpy(dtype=float),
            "high": pd.to_numeric(d["high"], errors="coerce").to_numpy(dtype=float),
            "low": pd.to_numeric(d["low"], errors="coerce").to_numpy(dtype=float),
            "close": pd.to_numeric(d["close"], errors="coerce").to_numpy(dtype=float),
            "atr": atr_arr,
            "probs": probs,
            "fnd": fnd,
            "tox": tox,
        }
        all_secs_set.update(idx_map.keys())

    equity = INITIAL_HL_CAPITAL_USD
    peak = INITIAL_HL_CAPITAL_USD
    max_dd = 0.0
    open_positions: dict[str, dict[str, Any]] = {}
    closed_trades: list[dict[str, Any]] = []

    for t_sec in sorted(all_secs_set):
        # 1) Resolve existing open positions on candle t_sec
        for sym in list(open_positions.keys()):
            sp = prepared.get(sym)
            if sp is None or t_sec not in sp["idx_map"]:
                continue
            i = sp["idx_map"][t_sec]
            rem, ev = resolve_isolated_position_bar(
                open_positions[sym],
                bar_open=float(sp["open"][i]),
                bar_high=float(sp["high"][i]),
                bar_low=float(sp["low"][i]),
                bar_close=float(sp["close"][i]),
                bar_sec=t_sec,
                funding_rate=float(sp["fnd"][i]),
                cfg=cfg,
            )
            if ev is not None:
                equity = max(0.0, equity + float(ev["net_pnl_usd"]))
                peak = max(peak, equity)
                if peak > 0:
                    max_dd = min(max_dd, ((equity / peak) - 1.0) * 100.0)
                closed_trades.append(ev)
                del open_positions[sym]
            elif rem is not None:
                open_positions[sym] = rem

        if equity < 50.0 or len(open_positions) >= cfg.max_concurrent:
            continue

        # 2) Rank new entry candidates at close of t_sec by |prob_up - 0.5|
        candidates: list[tuple[float, str, int, float, float, float]] = []
        for sym, sp in prepared.items():
            if sym in open_positions or t_sec not in sp["idx_map"]:
                continue
            i = sp["idx_map"][t_sec]
            if bool(sp["tox"][i]):
                continue
            c_px = float(sp["close"][i])
            hi_px = float(sp["high"][i])
            lo_px = float(sp["low"][i])
            p_up = float(sp["probs"][i])
            if not (math.isfinite(c_px) and c_px > 0 and math.isfinite(hi_px) and math.isfinite(lo_px) and hi_px >= lo_px and math.isfinite(p_up)):
                continue
            edge = p_up - 0.5
            if abs(edge) >= cfg.min_prob_edge:
                candidates.append((abs(edge), sym, (1 if edge > 0 else -1), c_px, float(sp["atr"][i]), p_up))

        candidates.sort(key=lambda x: -x[0])
        for _ed, sym, side, c_px, atr_v, p_up in candidates:
            if len(open_positions) >= cfg.max_concurrent:
                break
            open_positions[sym] = open_isolated_position(
                symbol=sym,
                horizon=horizon,
                side=side,
                entry_price=c_px,
                entry_sec=t_sec,
                equity_usd=equity,
                atr_pct=atr_v,
                prob_up=p_up,
                cfg=cfg,
                bar_seconds=bar_seconds,
            )

    wins = [t["net_pnl_usd"] for t in closed_trades if t["net_pnl_usd"] > 0]
    losses = [abs(t["net_pnl_usd"]) for t in closed_trades if t["net_pnl_usd"] < 0]
    n_tr = len(closed_trades)
    pf = (sum(wins) / max(sum(losses), 1e-9)) if losses else (99.0 if wins else 1.0)
    by_reason: dict[str, int] = {}
    for t in closed_trades:
        by_reason[t["exit_reason"]] = by_reason.get(t["exit_reason"], 0) + 1
    margin_cap_violations = [
        t for t in closed_trades
        if float(t.get("net_pnl_usd", 0.0)) < -float(t.get("margin_usd", 0.0)) - 1e-7
    ]

    return {
        "bot_id": cfg.bot_id,
        "label": cfg.label,
        "leverage": cfg.leverage,
        "margin_fraction": cfg.margin_fraction,
        "max_concurrent": cfg.max_concurrent,
        "initial_capital_usd": INITIAL_HL_CAPITAL_USD,
        "final_equity_usd": round(equity, 2),
        "total_return_pct": round(((equity / INITIAL_HL_CAPITAL_USD) - 1.0) * 100.0, 2),
        "max_dd_pct": round(max_dd, 2),
        "n_trades": n_tr,
        "win_rate_pct": round((len(wins) / n_tr) * 100.0, 2) if n_tr > 0 else 0.0,
        "profit_factor": round(min(pf, 99.0), 3),
        "n_take_profit": by_reason.get("TAKE_PROFIT", 0),
        "n_stop_loss": by_reason.get("STOP_LOSS", 0),
        "n_time_exit": by_reason.get("TIME_EXIT", 0),
        "n_liquidations": by_reason.get("LIQUIDATED", 0),
        "isolated_margin_loss_cap_ok": not margin_cap_violations,
        "isolated_margin_cap_violations": len(margin_cap_violations),
    }


def _new_sniper_bot_state(cfg: SniperBotConfig) -> dict[str, Any]:
    now_iso = datetime.now(timezone.utc).isoformat()
    return {
        "bot_id": cfg.bot_id,
        "label": cfg.label,
        "mode": "ISOLATED_SNIPER",
        "leverage": cfg.leverage,
        "margin_fraction": cfg.margin_fraction,
        "initial_capital_usd": INITIAL_HL_CAPITAL_USD,
        "equity_usd": INITIAL_HL_CAPITAL_USD,
        "peak_usd": INITIAL_HL_CAPITAL_USD,
        "max_dd_pct": 0.0,
        "n_trades_closed": 0,
        "n_wins": 0,
        "gross_wins_usd": 0.0,
        "gross_losses_usd": 0.0,
        "n_take_profit": 0,
        "n_stop_loss": 0,
        "n_time_exit": 0,
        "n_liquidations": 0,
        "last_bar_sec_15m": None,
        "last_bar_sec_1h": None,
        "open_positions": {},
        "recent_closed": [],
        "updated_at_utc": now_iso,
    }


def load_high_leverage_state(arena_dir: Path) -> dict[str, Any]:
    fp = arena_dir / "high_leverage_state.json"
    if fp.exists():
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "bots" in data:
                data["bots"].setdefault("sniper_20x", _new_sniper_bot_state(SNIPER_20X_CONFIG))
                data["bots"].setdefault("sniper_50x", _new_sniper_bot_state(SNIPER_50X_CONFIG))
                return data
        except Exception:
            pass
    return {
        "schema": "neucast.high_leverage_futures_league.v1",
        "is_paper_only": True,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "bots": {
            "sniper_20x": _new_sniper_bot_state(SNIPER_20X_CONFIG),
            "sniper_50x": _new_sniper_bot_state(SNIPER_50X_CONFIG),
        },
        "v5_cross_10x": {},
    }


def _advance_live_sniper_bot(
    bot_state: dict[str, Any],
    cfg: SniperBotConfig,
    *,
    horizon: str,
    bar_seconds: int,
    klines_map: dict[str, pd.DataFrame],
    probs_map: dict[str, dict[int, float]],
    tox_map: dict[str, dict[int, bool]],
    oi_map: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    if not klines_map:
        return []
    last_key_field = f"last_bar_sec_{horizon}"
    prev_sec = bot_state.get(last_key_field)

    atr_by_sym: dict[str, dict[int, float]] = {}
    row_by_sym: dict[str, dict[int, Any]] = {}
    all_secs: set[int] = set()
    for sym, df in klines_map.items():
        if df.empty:
            continue
        d = df.drop_duplicates("open_sec").sort_values("open_sec").reset_index(drop=True)
        atr_arr = _compute_trailing_atr_pct(d)
        osecs = d["open_sec"].to_numpy(dtype="int64")
        atr_by_sym[sym] = {int(s): float(a) for s, a in zip(osecs, atr_arr)}
        row_by_sym[sym] = {int(r.open_sec): r for r in d.itertuples()}
        all_secs.update(int(s) for s in osecs)

    if not all_secs:
        return []
    sorted_secs = sorted(all_secs)
    if prev_sec is None:
        # Cold start: evaluate only the latest closed bar so live sniper starts cleanly now
        target_secs = [sorted_secs[-1]]
    else:
        target_secs = [s for s in sorted_secs if s > int(prev_sec)][-16:]

    if not target_secs:
        return []

    events: list[dict[str, Any]] = []
    open_pos: dict[str, dict[str, Any]] = dict(bot_state.get("open_positions") or {})

    for t_sec in target_secs:
        # 1) Resolve open positions belonging to this horizon
        for pos_key in list(open_pos.keys()):
            pos = open_pos[pos_key]
            if pos.get("horizon") != horizon:
                continue
            sym = str(pos["symbol"])
            r_map = row_by_sym.get(sym)
            if not r_map or t_sec not in r_map:
                continue
            row = r_map[t_sec]
            f_val = float(getattr(row, "funding_obs", 0.0) or 0.0)
            rem, ev = resolve_isolated_position_bar(
                pos,
                bar_open=float(row.open),
                bar_high=float(row.high),
                bar_low=float(row.low),
                bar_close=float(row.close),
                bar_sec=t_sec,
                funding_rate=f_val,
                cfg=cfg,
            )
            if ev is not None:
                pnl = float(ev["net_pnl_usd"])
                bot_state["equity_usd"] = round(max(0.0, float(bot_state["equity_usd"]) + pnl), 2)
                bot_state["peak_usd"] = round(max(float(bot_state["peak_usd"]), float(bot_state["equity_usd"])), 2)
                if float(bot_state["peak_usd"]) > 0:
                    dd = ((float(bot_state["equity_usd"]) / float(bot_state["peak_usd"])) - 1.0) * 100.0
                    bot_state["max_dd_pct"] = round(min(float(bot_state["max_dd_pct"]), dd), 3)
                bot_state["n_trades_closed"] = int(bot_state["n_trades_closed"]) + 1
                if pnl > 0:
                    bot_state["n_wins"] = int(bot_state["n_wins"]) + 1
                    bot_state["gross_wins_usd"] = round(float(bot_state["gross_wins_usd"]) + pnl, 3)
                elif pnl < 0:
                    bot_state["gross_losses_usd"] = round(float(bot_state["gross_losses_usd"]) + abs(pnl), 3)
                rsn = str(ev["exit_reason"])
                if rsn == "TAKE_PROFIT":
                    bot_state["n_take_profit"] = int(bot_state["n_take_profit"]) + 1
                elif rsn == "STOP_LOSS":
                    bot_state["n_stop_loss"] = int(bot_state["n_stop_loss"]) + 1
                elif rsn == "LIQUIDATED":
                    bot_state["n_liquidations"] = int(bot_state["n_liquidations"]) + 1
                else:
                    bot_state["n_time_exit"] = int(bot_state["n_time_exit"]) + 1
                rec = list(bot_state.get("recent_closed") or [])
                rec.append(ev)
                bot_state["recent_closed"] = rec[-20:]
                events.append(ev)
                del open_pos[pos_key]
            elif rem is not None:
                open_pos[pos_key] = rem

        # 2) Check for high-conviction new sniper entries at t_sec
        if float(bot_state["equity_usd"]) >= 100.0 and len(open_pos) < cfg.max_concurrent:
            active_syms = {str(p["symbol"]) for p in open_pos.values()}
            cands: list[tuple[float, str, int, float, float, float]] = []
            for sym, r_map in sorted(row_by_sym.items()):
                if sym in active_syms or t_sec not in r_map:
                    continue
                if bool((tox_map.get(sym) or {}).get(t_sec, False)):
                    continue
                p_up = (probs_map.get(sym) or {}).get(t_sec)
                if p_up is None or not math.isfinite(float(p_up)):
                    continue
                row = r_map[t_sec]
                c_px = float(row.close)
                hi_px = float(row.high)
                lo_px = float(row.low)
                if not (math.isfinite(c_px) and c_px > 0 and math.isfinite(hi_px) and math.isfinite(lo_px) and hi_px >= lo_px):
                    continue
                edge = float(p_up) - 0.5
                if abs(edge) < cfg.min_prob_edge:
                    continue
                side = 1 if edge > 0 else -1
                sq = str((oi_map.get(sym) or {}).get("squeeze_status", "NORMAL"))
                if (sq == "LONG_SQUEEZE_RISK" and side > 0) or (sq == "SHORT_SQUEEZE_RISK" and side < 0):
                    continue
                cands.append((abs(edge), sym, side, c_px, atr_by_sym[sym][t_sec], float(p_up)))

            cands.sort(key=lambda x: -x[0])
            for _ed, sym, side, c_px, atr_v, p_up in cands:
                if len(open_pos) >= cfg.max_concurrent:
                    break
                pos_key = f"{horizon}:{sym}"
                new_p = open_isolated_position(
                    symbol=sym,
                    horizon=horizon,
                    side=side,
                    entry_price=c_px,
                    entry_sec=t_sec,
                    equity_usd=float(bot_state["equity_usd"]),
                    atr_pct=atr_v,
                    prob_up=p_up,
                    cfg=cfg,
                    bar_seconds=bar_seconds,
                )
                open_pos[pos_key] = new_p
                events.append({
                    "event": "OPEN",
                    "bot_id": cfg.bot_id,
                    "symbol": sym,
                    "horizon": horizon,
                    "side_label": new_p["side_label"],
                    "leverage": cfg.leverage,
                    "entry_price": round(c_px, 5),
                    "sl_price": round(float(new_p["sl_price"]), 5),
                    "tp_price": round(float(new_p["tp_price"]), 5),
                    "liq_price": round(float(new_p["liq_price"]), 5),
                    "margin_usd": round(float(new_p["margin_usd"]), 2),
                    "prob_up": new_p["prob_up"],
                    "ts_utc": datetime.fromtimestamp(t_sec + bar_seconds, tz=timezone.utc).isoformat(),
                })

        bot_state[last_key_field] = int(t_sec)

    bot_state["open_positions"] = open_pos
    bot_state["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    return events


def _summarize_sniper_bot(b: dict[str, Any]) -> dict[str, Any]:
    eq = float(b["equity_usd"])
    ntr = int(b["n_trades_closed"])
    wins = int(b["n_wins"])
    gw = float(b.get("gross_wins_usd", 0.0))
    gl = float(b.get("gross_losses_usd", 0.0))
    pf = round(min(gw / max(gl, 1e-9), 99.0), 3) if gl > 0 else (99.0 if gw > 0 else None)
    return {
        "bot_id": b["bot_id"],
        "label": b["label"],
        "mode": "ISOLATED_SNIPER",
        "base_leverage": float(b["leverage"]),
        "effective_leverage": float(b["leverage"]),
        "margin_fraction": float(b["margin_fraction"]),
        "equity_usd": round(eq, 2),
        "return_pct": round(((eq / INITIAL_HL_CAPITAL_USD) - 1.0) * 100.0, 3),
        "max_dd_pct": round(float(b["max_dd_pct"]), 3),
        "n_trades_closed": ntr,
        "n_active_positions": len(b.get("open_positions") or {}),
        "n_take_profit": int(b.get("n_take_profit", 0)),
        "n_stop_loss": int(b.get("n_stop_loss", 0)),
        "n_liquidations": int(b.get("n_liquidations", 0)),
        "win_rate_pct": round((wins / ntr) * 100.0, 2) if ntr > 0 else None,
        "profit_factor": pf,
        "open_positions": list((b.get("open_positions") or {}).values()),
        "recent_closed": list(b.get("recent_closed") or [])[-8:],
        "updated_at_utc": b.get("updated_at_utc"),
    }


def step_high_leverage_live_league(
    arena_dir: Path,
    *,
    paper_root: Path,
    klines_15m: dict[str, pd.DataFrame],
    probs_15m: dict[str, dict[int, float]],
    tox_15m: dict[str, dict[int, bool]],
    klines_1h: dict[str, pd.DataFrame],
    probs_1h: dict[str, dict[int, float]],
    oi_map: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Advance the 3-bot High-Leverage Futures League causally & persist state/trades."""
    arena_dir.mkdir(parents=True, exist_ok=True)
    hl_state = load_high_leverage_state(arena_dir)
    all_events: list[dict[str, Any]] = []

    for cfg in (SNIPER_20X_CONFIG, SNIPER_50X_CONFIG):
        b_st = hl_state["bots"][cfg.bot_id]
        all_events.extend(
            _advance_live_sniper_bot(
                b_st,
                cfg,
                horizon="15m",
                bar_seconds=900,
                klines_map=klines_15m,
                probs_map=probs_15m,
                tox_map=tox_15m,
                oi_map=oi_map,
            )
        )
        if cfg.allow_1h and klines_1h:
            all_events.extend(
                _advance_live_sniper_bot(
                    b_st,
                    cfg,
                    horizon="1h",
                    bar_seconds=3600,
                    klines_map=klines_1h,
                    probs_map=probs_1h,
                    tox_map={},
                    oi_map=oi_map,
                )
            )

    v5_10x = compute_v5_cross_10x_from_ledger(paper_root, base_leverage=10.0)
    hl_state["v5_cross_10x"] = v5_10x
    hl_state["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    hl_state["league_summary"] = [
        v5_10x,
        _summarize_sniper_bot(hl_state["bots"]["sniper_20x"]),
        _summarize_sniper_bot(hl_state["bots"]["sniper_50x"]),
    ]

    _atomic_write_text(arena_dir / "high_leverage_state.json", json.dumps(hl_state, indent=2, ensure_ascii=False) + "\n")
    closed_evs = [e for e in all_events if e.get("event") == "CLOSE"]
    if closed_evs:
        tr_fp = arena_dir / "high_leverage_trades.jsonl"
        existing: list[dict[str, Any]] = []
        if tr_fp.exists():
            try:
                existing = [json.loads(ln) for ln in tr_fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
            except Exception:
                existing = []
        existing.extend(closed_evs)
        existing = existing[-MAX_HL_TRADES_HISTORY:]
        _atomic_write_text(tr_fp, "\n".join(json.dumps(r, ensure_ascii=False) for r in existing) + "\n")

    return hl_state, all_events


def build_high_leverage_summary(arena_dir: Path, paper_root: Path) -> list[dict[str, Any]]:
    """Read current High-Leverage League summary without mutating state (for Web/Telegram/Snapshot)."""
    hl_state = load_high_leverage_state(arena_dir)
    v5_10x = compute_v5_cross_10x_from_ledger(paper_root, base_leverage=10.0)
    return [
        v5_10x,
        _summarize_sniper_bot(hl_state["bots"]["sniper_20x"]),
        _summarize_sniper_bot(hl_state["bots"]["sniper_50x"]),
    ]


def format_high_leverage_prometheus_metrics(league_summary: list[dict[str, Any]]) -> str:
    """Render Prometheus metrics for the 10x / 20x / 50x High-Leverage Futures League."""
    if not league_summary:
        return ""
    lines = [
        "# HELP neucast_hl_equity_usd Simulated $10,000 high-leverage futures equity in USD",
        "# TYPE neucast_hl_equity_usd gauge",
    ]
    for b in league_summary:
        bid = b["bot_id"]
        lines.append(f'neucast_hl_equity_usd{{bot="{bid}"}} {float(b["equity_usd"]):.4f}')

    lines += [
        "# HELP neucast_hl_return_pct High-leverage futures cumulative return percentage",
        "# TYPE neucast_hl_return_pct gauge",
    ]
    for b in league_summary:
        lines.append(f'neucast_hl_return_pct{{bot="{b["bot_id"]}"}} {float(b["return_pct"]):.4f}')

    lines += [
        "# HELP neucast_hl_max_dd_pct High-leverage futures maximum realized drawdown percentage",
        "# TYPE neucast_hl_max_dd_pct gauge",
    ]
    for b in league_summary:
        lines.append(f'neucast_hl_max_dd_pct{{bot="{b["bot_id"]}"}} {float(b["max_dd_pct"]):.4f}')

    lines += [
        "# HELP neucast_hl_trades_total Closed simulated trades (cross only records bars)",
        "# TYPE neucast_hl_trades_total gauge",
    ]
    for b in league_summary:
        lines.append(f'neucast_hl_trades_total{{bot="{b["bot_id"]}"}} {int(b["n_trades_closed"])}')

    lines += [
        "# HELP neucast_hl_active_positions Active open high-leverage futures positions",
        "# TYPE neucast_hl_active_positions gauge",
    ]
    for b in league_summary:
        lines.append(f'neucast_hl_active_positions{{bot="{b["bot_id"]}"}} {int(b["n_active_positions"])}')

    lines += [
        "# HELP neucast_hl_liquidations_total Simulated liquidations (cross control at bar close)",
        "# TYPE neucast_hl_liquidations_total gauge",
    ]
    for b in league_summary:
        lines.append(f'neucast_hl_liquidations_total{{bot="{b["bot_id"]}"}} {int(b["n_liquidations"])}')

    for b in league_summary:
        if b.get("bot_id") == "v5_cross_10x" and "stress_equity_usd" in b:
            lines += [
                f'neucast_hl_cross_stress_equity_usd {b["stress_equity_usd"]:.2f}',
                f'neucast_hl_cross_stress_max_dd_pct {b["stress_max_dd_pct"]:.3f}',
                f'neucast_hl_cross_stress_liquidated {int(b["stress_liquidated"])}',
                f'neucast_hl_cross_stress_covered_bars {b["stress_covered_bars"]}',
                f'neucast_hl_cross_stress_unknown_bars {b["stress_unknown_bars"]}',
            ]

    lines += [
        "# HELP neucast_hl_win_rate_pct Closed sniper trade win-rate percentage",
        "# TYPE neucast_hl_win_rate_pct gauge",
    ]
    for b in league_summary:
        if b.get("win_rate_pct") is not None:
            lines.append(f'neucast_hl_win_rate_pct{{bot="{b["bot_id"]}"}} {float(b["win_rate_pct"]):.2f}')
    return "\n".join(lines) + "\n"


def format_high_leverage_telegram_report(league_summary: list[dict[str, Any]]) -> str:
    """Render human-friendly Russian HTML Telegram status for /futures (/leverage)."""
    bot_names = {
        "v5_cross_10x": "Портфель 4ч (10× кросс-маржа)",
        "v52_perp_2x_retail": "Портфель 4ч V5.2 (2× защита)",
        "v52_cross_3x_fund": "Портфель 4ч V5.2 (3× фонд)",
        "sniper_20x": "Снайпер 20×",
        "sniper_50x": "Снайпер 50×",
    }
    exit_names = {
        "TAKE_PROFIT": "Тейк-профит",
        "STOP_LOSS": "Стоп-лосс",
        "TIME_EXIT": "Выход по времени",
        "LIQUIDATED": "Ликвидация",
        "DATA_GAP": "Разрыв данных",
    }
    side_names = {"LONG": "Лонг", "SHORT": "Шорт"}

    lines = [
        "⚡ <b>Фьючерсы с плечом NeuCast (симуляция)</b>",
        "<i>Старт $10,000 на каждого бота · реальные ордера не отправляются</i>",
    ]
    for b in league_summary:
        bid = str(b.get("bot_id", ""))
        title = bot_names.get(bid, html_lib.escape(bid))
        eq = float(b["equity_usd"])
        ret_pct = float(b["return_pct"])
        diff_usd = eq - INITIAL_HL_CAPITAL_USD
        dot = "🟢" if diff_usd > 0.5 else ("🔴" if diff_usd < -0.5 else "⚪️")
        diff_str = f"+${diff_usd:,.2f}" if diff_usd > 0.005 else (f"−${abs(diff_usd):,.2f}" if diff_usd < -0.005 else "$0.00")
        pct_str = f"+{ret_pct:.2f}%" if ret_pct > 0 else (f"−{abs(ret_pct):.2f}%" if ret_pct < 0 else "0.00%")
        dd_val = float(b["max_dd_pct"])
        dd_str = f"−{abs(dd_val):.2f}%" if dd_val < 0 else "0.00%"
        wr = f" · прибыльных {float(b['win_rate_pct']):.1f}%" if b.get("win_rate_pct") is not None else ""
        if bid == "v5_cross_10x":
            activity = f"свечей: {int(b['n_bars_processed'])}"
        else:
            activity = f"сделок: {int(b['n_trades_closed'])}"
        lines.append(
            f"\n{dot} <b>{title}</b> ({float(b['effective_leverage']):.1f}×)\n"
            f"Баланс: <b>${eq:,.2f}</b> ({diff_str} / {pct_str})\n"
            f"<i>Макс. просадка {dd_str} · {activity} · открыто: {int(b['n_active_positions'])} · ликвидаций: {int(b['n_liquidations'])}{wr}</i>"
        )
        if "stress_equity_usd" in b:
            s_dd = float(b["stress_max_dd_pct"])
            s_dd_str = f"−{abs(s_dd):.2f}%" if s_dd < 0 else "0.00%"
            unk = int(b.get("stress_unknown_bars", 0))
            unk_str = f" · свечей без теней: {unk}" if unk > 0 else ""
            lines.append(
                f"   ⚠️ Стресс по теням свечей: <b>${float(b['stress_equity_usd']):,.2f}</b> (просадка {s_dd_str}{unk_str})"
            )
        for p in b.get("open_positions") or []:
            sym = html_lib.escape(str(p["symbol"]).replace("USDT", ""))
            side = side_names.get(str(p.get("side_label", "")), str(p.get("side_label", "")))
            upnl = float(p.get("unrealized_pnl_usd", 0.0))
            upnl_str = f"+${upnl:.2f}" if upnl >= 0 else f"−${abs(upnl):.2f}"
            lines.append(
                f"   • Открыта: <b>{sym}</b> {side} {float(p['leverage']):.0f}× ({html_lib.escape(str(p['horizon']))}) · "
                f"вход {float(p['entry_price']):.4g}, стоп {float(p['sl_price']):.4g}, цель {float(p['tp_price']):.4g}, "
                f"ликв. {float(p['liq_price']):.4g} · маржа ${float(p['margin_usd']):.0f} · сейчас <b>{upnl_str}</b>"
            )
        for cl in (b.get("recent_closed") or [])[-2:]:
            sym = html_lib.escape(str(cl["symbol"]).replace("USDT", ""))
            side = side_names.get(str(cl.get("side_label", "")), str(cl.get("side_label", "")))
            reason = exit_names.get(str(cl.get("exit_reason", "")), html_lib.escape(str(cl.get("exit_reason", ""))))
            pnl = float(cl["net_pnl_usd"])
            pnl_str = f"+${pnl:.2f}" if pnl >= 0 else f"−${abs(pnl):.2f}"
            mark = "✅" if pnl >= 0 else "❌"
            lines.append(
                f"   {mark} Закрыта: {sym} {side} {float(cl['leverage']):.0f}× → {reason}: "
                f"<b>{pnl_str}</b> ({float(cl['roi_on_margin_pct']):+.1f}% к марже)"
            )
    return "\n".join(lines)
