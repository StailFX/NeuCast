"""Tactical Execution Alpha Controller (Cartea–Jaimungal), Multi-Level Ridge OFI,
Cross-Venue Spot–Perp Microstructure v3, and Conservative Back-of-Queue L2 Simulator.

Bridges the 1s/1m HFT microstructure predictor (`0.5-0.8 bps` calibrated edge)
with the 4h Portfolio Engine V4/V5:
  1. **Multi-Level OFI (`MLOFI`, Xu, Gould & Howison 2018)**:
     Computes 20-level Cont–Kukanov–Stoikov order-flow imbalance from raw L2
     arrays and compresses collinear levels via training-only Ridge integration.
  2. **Spot–Perp Cross-Venue Microstructure (`microstructure_v3`)**:
     Synchronized 1s Spot vs USDM Perpetual OFI divergence, 10s exponential
     lead-lag state, micro-basis velocity/z-score, and causal Toxicity score `TOX_t`.
  3. **Conservative L2 Back-of-Queue Passive Fill Simulator (`chi = 1.0`)**:
     Joins back of full displayed depth after submission latency, depletes queue
     STRICTLY via opposite-side aggressive traded volume (never cancellations!),
     and records 1s/5s/30s/60s adverse-selection markouts.
  4. **Cartea–Jaimungal 15-Minute Rebalance Execution Controller**:
     Uses calibrated 1m `P(Y|X)` + `TOX_t` veto to schedule passive post-only
     maker slices vs urgent crosses, reducing arrival-price Implementation Shortfall.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ExecutionAlphaConfig:
    """Preregistered execution-layer parameters for 15-minute 4h rebalance windows."""

    exec_minutes: int = 15
    hard_complete_last_minutes: int = 2
    max_slice_frac: float = 0.25
    maker_fee_bps: float = 2.0
    taker_fee_bps: float = 5.0
    queue_ahead_chi: float = 1.0         # 1.0 = strictly back of full displayed queue
    submit_latency_sec: int = 1          # 1-second conservative reaction/network delay
    tox_quantile_veto: float = 0.80      # veto passive resting orders in top-20% toxicity
    alpha_deadzone_half_spread_mult: float = 0.25
    k_alpha: float = 0.12


def compute_multilevel_ofi_from_l2(
    l2_df: pd.DataFrame,
    *,
    n_levels: int = 20,
) -> pd.DataFrame:
    """Aggregate raw L2 array snapshots (`bids_price, bids_qty, asks_price, asks_qty`)
    into 1-second Multi-Level OFI (`mlofi_1 .. mlofi_M`) and total top-M depth."""
    if l2_df.empty:
        cols = ["ts_sec", "midprice", "spread_bps", "top_depth_coins"] + [f"mlofi_{k+1}" for k in range(n_levels)]
        return pd.DataFrame(columns=cols)

    d = l2_df.sort_values("ts_epoch_ms" if "ts_epoch_ms" in l2_df.columns else "ts").reset_index(drop=True)
    if "ts_epoch_ms" in d.columns:
        ts_sec = (d["ts_epoch_ms"].to_numpy(dtype="int64") // 1000).astype("int64")
    else:
        ts_sec = (pd.to_datetime(d["ts"], utc=True).astype("int64") // 10**9).to_numpy(dtype="int64")

    n = len(d)
    m = max(1, int(n_levels))
    bp = np.zeros((n, m), dtype=float)
    bq = np.zeros((n, m), dtype=float)
    ap = np.zeros((n, m), dtype=float)
    aq = np.zeros((n, m), dtype=float)

    bp_col = d["bids_price"].tolist()
    bq_col = d["bids_qty"].tolist()
    ap_col = d["asks_price"].tolist()
    aq_col = d["asks_qty"].tolist()

    for i in range(n):
        bpi, bqi = bp_col[i] or [], bq_col[i] or []
        api, aqi = ap_col[i] or [], aq_col[i] or []
        kb = min(m, len(bpi), len(bqi))
        ka = min(m, len(api), len(aqi))
        if kb > 0:
            bp[i, :kb] = bpi[:kb]
            bq[i, :kb] = bqi[:kb]
        if ka > 0:
            ap[i, :ka] = api[:ka]
            aq[i, :ka] = aqi[:ka]

    # Cont-Kukanov-Stoikov / Xu-Gould-Howison level-k OFI increments
    eb = np.zeros((n, m), dtype=float)
    ea = np.zeros((n, m), dtype=float)
    if n > 1:
        valid_b = (bp[1:] > 0.0) & (bp[:-1] > 0.0)
        eb[1:] = np.where(
            valid_b,
            np.where(bp[1:] >= bp[:-1], bq[1:], 0.0) - np.where(bp[1:] <= bp[:-1], bq[:-1], 0.0),
            0.0,
        )
        valid_a = (ap[1:] > 0.0) & (ap[:-1] > 0.0)
        ea[1:] = np.where(
            valid_a,
            np.where(ap[1:] <= ap[:-1], aq[1:], 0.0) - np.where(ap[1:] >= ap[:-1], aq[:-1], 0.0),
            0.0,
        )
    ofi_lvl = eb - ea

    mid = np.where((bp[:, 0] > 0) & (ap[:, 0] > 0), 0.5 * (bp[:, 0] + ap[:, 0]), 0.0)
    spr = np.where(mid > 0, ((ap[:, 0] - bp[:, 0]) / np.maximum(mid, 1e-9)) * 1e4, 0.0)
    depth_tot = np.sum(bq + aq, axis=1)

    frame_df = pd.DataFrame({
        "ts_sec": ts_sec,
        "midprice": mid,
        "spread_bps": spr,
        "top_depth_coins": depth_tot,
    })
    for k in range(m):
        frame_df[f"mlofi_{k+1}"] = ofi_lvl[:, k]

    agg_spec: dict[str, str] = {
        "midprice": "last",
        "spread_bps": "mean",
        "top_depth_coins": "mean",
    }
    for k in range(m):
        agg_spec[f"mlofi_{k+1}"] = "sum"

    out = frame_df[frame_df["midprice"] > 0.0].groupby("ts_sec", sort=True).agg(agg_spec).reset_index()
    return out


def fit_ridge_integrated_ofi(
    mlofi_train: np.ndarray,
    next_mid_return_bps_train: np.ndarray,
    *,
    ridge_lambda: float = 100.0,
) -> dict[str, Any]:
    """Fit frozen 1-feature Ridge-integrated MLOFI weights strictly on training rows."""
    x = np.nan_to_num(np.asarray(mlofi_train, dtype=float), nan=0.0)
    y = np.nan_to_num(np.asarray(next_mid_return_bps_train, dtype=float), nan=0.0)
    mu = np.mean(x, axis=0)
    sd = np.maximum(np.std(x, axis=0), 1e-6)
    xz = np.clip((x - mu) / sd, -6.0, 6.0)
    m = xz.shape[1]
    beta = np.linalg.solve(xz.T @ xz + float(ridge_lambda) * np.eye(m), xz.T @ y)
    return {"mean": mu, "std": sd, "beta": beta}


def apply_ridge_integrated_ofi(mlofi_mat: np.ndarray, model: dict[str, Any]) -> np.ndarray:
    x = np.nan_to_num(np.asarray(mlofi_mat, dtype=float), nan=0.0)
    xz = np.clip((x - model["mean"]) / np.maximum(model["std"], 1e-6), -6.0, 6.0)
    return xz @ model["beta"]


def compute_spot_perp_v3_microstructure(
    spot_1s: pd.DataFrame,
    perp_1s: pd.DataFrame,
) -> pd.DataFrame:
    """Compute synchronized 1s Spot-vs-Perp OFI divergence, 10s lead-lag,
    micro-basis velocity/z-score, and causal order-book Toxicity score `TOX_t`."""
    s = spot_1s.copy()
    p = perp_1s.copy()
    for d in (s, p):
        if "ts_sec" not in d.columns:
            d["ts_sec"] = (pd.to_datetime(d["ts"], utc=True).astype("int64") // 10**9).astype("int64")

    s = s.drop_duplicates("ts_sec").sort_values("ts_sec").set_index("ts_sec")
    p = p.drop_duplicates("ts_sec").sort_values("ts_sec").set_index("ts_sec")

    common = s.index.intersection(p.index).sort_values()
    if len(common) == 0:
        return pd.DataFrame(
            columns=["ts_sec", "spot_mid", "perp_mid", "ofi_div", "lead_lag_10s", "basis_bps", "basis_vel_5s", "basis_z300", "toxicity_score"]
        )

    s = s.reindex(common)
    p = p.reindex(common)

    spot_ofi = s["ofi"].astype(float)
    perp_ofi = p["ofi"].astype(float)
    spot_scale = spot_ofi.abs().ewm(span=300, adjust=False).mean().clip(lower=1e-6)
    perp_scale = perp_ofi.abs().ewm(span=300, adjust=False).mean().clip(lower=1e-6)

    o_spot_norm = (spot_ofi / spot_scale).clip(-8.0, 8.0)
    o_perp_norm = (perp_ofi / perp_scale).clip(-8.0, 8.0)
    ofi_div = o_perp_norm - o_spot_norm

    # 10s exponential lead-lag kernel (tau = 3s)
    lags = np.arange(0, 11, dtype=float)
    weights = np.exp(-lags / 3.0)
    weights = weights / np.sum(weights)
    ll = np.zeros(len(common), dtype=float)
    div_np = ofi_div.to_numpy(dtype=float)
    for ell, w_l in enumerate(weights):
        if ell == 0:
            ll += w_l * div_np
        else:
            ll[ell:] += w_l * div_np[:-ell]

    spot_mid = s["microprice"].astype(float).clip(lower=1e-8)
    perp_mid = p["microprice"].astype(float).clip(lower=1e-8)
    basis_bps = 1e4 * np.log(perp_mid / spot_mid)
    basis_vel_5s = (basis_bps - basis_bps.shift(5)).fillna(0.0)
    b_mu = basis_bps.ewm(span=300, adjust=False).mean()
    b_sd = basis_bps.ewm(span=300, adjust=False).std().clip(lower=1e-4)
    basis_z300 = ((basis_bps - b_mu) / b_sd).fillna(0.0).clip(-6.0, 6.0)

    # Causal Toxicity score TOX_t = z(|OFI|)+z(spread)+z(|ofi_div|)+z(rv_60s)
    ret_1s = np.log(perp_mid / perp_mid.shift(1)).fillna(0.0)
    rv_60s = ret_1s.rolling(60, min_periods=5).std().fillna(0.0)
    spr_p = p["spread_bps"].astype(float).clip(lower=0.0)

    def _cz(ser: pd.Series) -> np.ndarray:
        mu = ser.rolling(300, min_periods=15).mean()
        sd = ser.rolling(300, min_periods=15).std().clip(lower=1e-6)
        return ((ser - mu) / sd).fillna(0.0).clip(-4.0, 6.0).to_numpy(dtype=float)

    tox = (
        _cz(o_perp_norm.abs())
        + _cz(spr_p)
        + _cz(ofi_div.abs())
        + _cz(rv_60s)
    )

    return pd.DataFrame({
        "ts_sec": common.to_numpy(dtype="int64"),
        "spot_mid": spot_mid.to_numpy(dtype=float),
        "perp_mid": perp_mid.to_numpy(dtype=float),
        "ofi_div": div_np,
        "lead_lag_10s": ll,
        "basis_bps": basis_bps.to_numpy(dtype=float),
        "basis_vel_5s": basis_vel_5s.to_numpy(dtype=float),
        "basis_z300": basis_z300.to_numpy(dtype=float),
        "toxicity_score": tox,
    })


def simulate_conservative_passive_l2_order(
    *,
    side: int,
    order_qty: float,
    submit_idx: int,
    max_wait_steps: int,
    best_bid: np.ndarray,
    best_bid_qty: np.ndarray,
    best_ask: np.ndarray,
    best_ask_qty: np.ndarray,
    agg_sell_vol: np.ndarray,
    agg_buy_vol: np.ndarray,
    latency_steps: int = 1,
    chi_queue_ahead: float = 1.0,
) -> dict[str, Any]:
    """Simulate ONE passive post-only limit order with zero cancellation-fill bias.

    - ``side = +1`` (BUY at best bid) or ``-1`` (SELL at best ask).
    - Joins back of ``chi * displayed_qty`` at ``t_live = submit_idx + latency_steps``.
    - Queue depletes ONLY via opposite-side aggressive traded volume at ``<= limit_px``
      (for BUY) or ``>= limit_px`` (for SELL). Depth decreases from cancellations
      receive ZERO queue-depletion credit!
    """
    n = len(best_bid)
    live_i = submit_idx + max(0, int(latency_steps))
    if order_qty <= 0.0 or live_i >= n - 1:
        return {"filled_qty": 0.0, "fill_price": 0.0, "fill_idx": -1, "markout_60_bps": 0.0}

    if side > 0:
        limit_px = float(best_bid[live_i])
        q_ahead = float(chi_queue_ahead) * max(0.0, float(best_bid_qty[live_i]))
    else:
        limit_px = float(best_ask[live_i])
        q_ahead = float(chi_queue_ahead) * max(0.0, float(best_ask_qty[live_i]))

    end_i = min(n, live_i + max(1, int(max_wait_steps)) + 1)
    cum_depleted = 0.0
    filled = 0.0
    first_fill_i = -1

    for tau in range(live_i + 1, end_i):
        if side > 0:
            # Aggressive sellers hitting our bid price level (or trading through it)
            if best_bid[tau] <= limit_px + 1e-9:
                cum_depleted += max(0.0, float(agg_sell_vol[tau]))
        else:
            # Aggressive buyers lifting our ask price level (or trading through it)
            if best_ask[tau] >= limit_px - 1e-9:
                cum_depleted += max(0.0, float(agg_buy_vol[tau]))

        excess = cum_depleted - q_ahead
        if excess > 0.0:
            new_fill = min(float(order_qty), excess)
            if new_fill > filled and first_fill_i < 0:
                first_fill_i = tau
            filled = new_fill
            if filled >= order_qty - 1e-12:
                break

    markouts: dict[str, float] = {}
    for h_step, tag in ((1, "markout_1_bps"), (5, "markout_5_bps"), (30, "markout_30_bps"), (60, "markout_60_bps")):
        if filled > 0.0 and first_fill_i >= 0:
            m_idx = min(n - 1, first_fill_i + h_step)
            mid_future = 0.5 * (float(best_bid[m_idx]) + float(best_ask[m_idx]))
            markouts[tag] = round(float(side) * ((mid_future - limit_px) / max(limit_px, 1e-9)) * 1e4, 4)
        else:
            markouts[tag] = 0.0

    return {
        "filled_qty": float(filled),
        "fill_price": limit_px if filled > 0.0 else 0.0,
        "fill_idx": first_fill_i,
        **markouts,
    }


def simulate_rebalance_execution_window(
    *,
    side: int,
    parent_qty: float,
    minute_mid: np.ndarray,
    minute_spread_bps: np.ndarray,
    minute_disp_depth: np.ndarray,
    minute_opp_agg_vol: np.ndarray,
    minute_alpha_bps: np.ndarray,
    minute_toxicity: np.ndarray,
    tox_veto_threshold: float,
    config: ExecutionAlphaConfig | None = None,
) -> dict[str, dict[str, float]]:
    """Compare Immediate Taker vs Blind Passive TWAP vs Cartea–Jaimungal Alpha Execution
    over one 15-minute 4h rebalance window (strictly identical arrival price & fees)."""
    cfg = config or ExecutionAlphaConfig()
    k_steps = len(minute_mid)
    if k_steps < 3 or parent_qty <= 0.0:
        raise ValueError("Need >= 3 execution slices and positive parent_qty")

    d = 1.0 if side > 0 else -1.0
    p_arrival = float(minute_mid[0])
    half_spr_0 = 0.5 * float(minute_spread_bps[0]) * 1e-4 * p_arrival

    # 1) Baseline A: Immediate Taker at t=0 (pays half-spread + taker_fee_bps)
    px_imm = p_arrival + d * half_spr_0
    is_imm_gross = d * ((px_imm - p_arrival) / p_arrival) * 1e4
    is_imm_net = is_imm_gross + cfg.taker_fee_bps

    def _run_schedule(alpha_aware: bool) -> dict[str, float]:
        rem = float(parent_qty)
        notional_paid = 0.0
        fee_bps_weighted = 0.0
        maker_filled_tot = 0.0
        markout_acc = 0.0

        for k in range(k_steps):
            if rem <= 1e-12:
                break
            mid_k = float(minute_mid[k])
            hs_bps = 0.5 * max(0.1, float(minute_spread_bps[k]))
            hs_px = hs_bps * 1e-4 * mid_k
            in_final_deadline = k >= (k_steps - cfg.hard_complete_last_minutes)

            if in_final_deadline:
                # Hard deadline completion via aggressive taker fill
                slices_left = max(1, k_steps - k)
                q_take = rem / float(slices_left)
                fill_px = mid_k + d * hs_px
                notional_paid += q_take * fill_px
                fee_bps_weighted += (q_take / parent_qty) * cfg.taker_fee_bps
                rem -= q_take
                continue

            if not alpha_aware:
                # Blind uniform passive slice
                q_slice = min(rem, parent_qty / float(k_steps))
                can_passive = True
                take_now = False
            else:
                a_fav = d * float(minute_alpha_bps[k])
                dz = cfg.alpha_deadzone_half_spread_mult * hs_bps
                tox_high = float(minute_toxicity[k]) >= tox_veto_threshold

                # Cartea-Jaimungal urgency: favorable alpha means price is about to move
                # AWAY from our order (e.g. upward during a buy), increasing urgency!
                base_u = 1.0 / float(max(1, k_steps - k))
                urgency = min(cfg.max_slice_frac, max(0.0, base_u + cfg.k_alpha * (a_fav / max(hs_bps, 0.25))))
                q_slice = min(rem, parent_qty * urgency)

                if a_fav > max(dz, cfg.taker_fee_bps - cfg.maker_fee_bps) and tox_high:
                    # Strong runaway drift + toxic book -> cross immediately before price escapes!
                    take_now = True
                    can_passive = False
                elif tox_high or a_fav < -dz:
                    # Either adverse-selection toxicity is high OR price is drifting toward us
                    # (cheaper price coming next minute!) -> defer / rest smaller passive slice
                    take_now = False
                    can_passive = not tox_high
                    if a_fav < -dz:
                        q_slice *= 0.5
                else:
                    take_now = False
                    can_passive = True

            if take_now and q_slice > 0.0:
                fill_px = mid_k + d * hs_px
                notional_paid += q_slice * fill_px
                fee_bps_weighted += (q_slice / parent_qty) * cfg.taker_fee_bps
                rem -= q_slice
            elif can_passive and q_slice > 0.0:
                # Conservative back-of-queue depletion: opposite aggressive flow must exceed chi * displayed depth!
                q_ahead = cfg.queue_ahead_chi * max(0.0, float(minute_disp_depth[k]))
                avail_fill = max(0.0, float(minute_opp_agg_vol[k]) - q_ahead)
                q_filled = min(q_slice, avail_fill)
                if q_filled > 0.0:
                    limit_px = mid_k - d * hs_px  # passive bid (mid - hs) for buy; ask (mid + hs) for sell
                    notional_paid += q_filled * limit_px
                    fee_bps_weighted += (q_filled / parent_qty) * cfg.maker_fee_bps
                    maker_filled_tot += q_filled
                    rem -= q_filled
                    next_mid = float(minute_mid[min(k_steps - 1, k + 1)])
                    markout_acc += q_filled * (d * ((next_mid - limit_px) / max(limit_px, 1e-9)) * 1e4)

        if rem > 1e-9:
            mid_end = float(minute_mid[-1])
            hs_end = 0.5 * max(0.1, float(minute_spread_bps[-1])) * 1e-4 * mid_end
            notional_paid += rem * (mid_end + d * hs_end)
            fee_bps_weighted += (rem / parent_qty) * cfg.taker_fee_bps

        vwap_fill = notional_paid / parent_qty
        is_gross = d * ((vwap_fill - p_arrival) / p_arrival) * 1e4
        is_net = is_gross + fee_bps_weighted
        maker_share = (maker_filled_tot / parent_qty) * 100.0
        avg_markout = (markout_acc / maker_filled_tot) if maker_filled_tot > 0.0 else 0.0
        return {
            "is_gross_bps": round(is_gross, 4),
            "fee_bps": round(fee_bps_weighted, 4),
            "is_net_bps": round(is_net, 4),
            "maker_fill_share_pct": round(maker_share, 2),
            "passive_1m_markout_bps": round(avg_markout, 4),
        }

    blind_res = _run_schedule(alpha_aware=False)
    alpha_res = _run_schedule(alpha_aware=True)
    return {
        "immediate_taker": {
            "is_gross_bps": round(is_imm_gross, 4),
            "fee_bps": round(cfg.taker_fee_bps, 4),
            "is_net_bps": round(is_imm_net, 4),
            "maker_fill_share_pct": 0.0,
            "passive_1m_markout_bps": 0.0,
        },
        "blind_passive_twap": blind_res,
        "cartea_jaimungal_alpha": alpha_res,
        "savings_vs_immediate_taker_bps": round(is_imm_net - alpha_res["is_net_bps"], 4),
        "savings_vs_blind_twap_bps": round(blind_res["is_net_bps"] - alpha_res["is_net_bps"], 4),
    }
