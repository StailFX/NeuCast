"""Comprehensive MacBook Out-of-Sample Benchmark & Econometric Audit for NeuCast V5.

Evaluates ALL three Deep Research workstreams strictly on real historical and
live Tokyo production datasets (zero synthetic data, strict prefix invariance):
  1. **Workstream 1 — Portfolio Engine V4 vs V5 (47 Pairs, 3 Years + 48.6k 15m OI):**
     * Head-to-head comparison of V4 Baseline vs V5 Eigenfactor (Ledoit-Wolf NLS +
       Marchenko-Pastur PC1=0 & PC2-4 caps) vs V5 Matrix Garleanu-Pedersen vs
       V5 4h Crowding Gate across Dev, Frozen 12m Bear Holdout, and Full 3y OOS.
     * Deflated Sharpe Ratio (DSR), CSCV / PBO (S=10 => 252 splits), White's
       Reality Check & Romano-Wolf StepM, Tail Expected Shortfall (ES_95), and
       PC2 alt-spread variance share.
     * Live 30-day 47-pair 15m Open Interest & Positioning Gate (`Q_{i,t}`) audit.
  2. **Workstream 2 — Execution Alpha, 20-Level Ridge MLOFI & Spot-Perp v3:**
     * Evaluates Cartea-Jaimungal 15-minute execution controller vs Immediate Taker
       and Blind Passive TWAP across real OOS 4h rebalance boundaries in the
       23-day 5.87M-row Tokyo 1s dataset (`BTCUSDT`, `ETHUSDT`, `BNBUSDT`),
       calibrated to real top-20 L2 displayed depth from `highfreq_l2_snapshots`.
     * Evaluates 20-level Ridge MLOFI vs best-level OFI on real top-20 L2 snapshots
       and synchronized 1s Spot-vs-Perp lead-lag / basis / mark_price telemetry.
  3. **Workstream 3 — Adaptive Conformal (Vol-Norm NexCP + ACI) & Econometric Tests:**
     * Evaluates Static Split Conformal vs Vol-Normalized NexCP + Gibbs-Candès ACI
       across all 27 Global Multi-Asset Daily models (6y Yahoo OHLCV, untouched 20%
       holdout) + Kupiec POF, Christoffersen Conditional Coverage (`LR_cc`),
       Giacomini-White Winkler-score CPA, and Pesaran-Timmermann directional tests.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.highfreq.adaptive_conformal import (
    AdaptiveConformalConfig,
    run_online_conformal,
    verify_conformal_prefix_invariance,
)
from app.highfreq.crowding_risk_gate import (
    CrowdingGateConfig,
    compute_15m_crowding_state,
)
from app.highfreq.econometric_tests import (
    christoffersen_cc_test,
    cscv_probability_of_backtest_overfitting,
    deflated_sharpe_ratio,
    giacomini_white_cpa_test,
    pesaran_timmermann_test,
    whites_reality_check_and_romano_wolf,
)
from app.highfreq.execution_alpha import (
    ExecutionAlphaConfig,
    apply_ridge_integrated_ofi,
    compute_multilevel_ofi_from_l2,
    compute_spot_perp_v3_microstructure,
    fit_ridge_integrated_ofi,
    simulate_rebalance_execution_window,
)
from app.highfreq.portable_daily_bundle import (
    DAILY_27_ASSETS,
    PortableDailyBundle,
    _safe_ticker_dir,
    build_daily_portable_features,
    fetch_yahoo_daily_ohlcv,
)
from app.highfreq.portable_ml_bundle import (
    PortableHFTBundle,
    aggregate_seconds_to_closed_bars,
    build_symbol_features_and_targets,
)
from app.highfreq.portfolio_engine import (
    BARS_PER_DAY_4H,
    BARS_PER_YEAR_4H,
    PortfolioEngineConfig,
    compute_portfolio_metrics,
    load_universe_from_json_gz,
    run_multi_sleeve_portfolio,
    verify_portfolio_prefix_invariance,
)

ARTIFACTS_DIR = Path("/Users/stailfx/Desktop/unik/Диплом/artifacts")
UNIVERSE_GZ = ARTIFACTS_DIR / "exports/neucast_50_universe.json.gz"
HFT_23D_GZ = ARTIFACTS_DIR / "exports/tokyo_ofi_1s_23d_20261225.csv.gz"
TOKYO_SLICES_GZ = ARTIFACTS_DIR / "exports/tokyo_v5_live_slices_20261226.json.gz"
DAILY_WEIGHTS_DIR = ARTIFACTS_DIR / "weights/daily_live"
HFT_WEIGHTS_DIR = ARTIFACTS_DIR / "weights/highfreq_live"
REPORT_OUT = Path("docs/diploma/experiments/neucast_v5_deep_research_suite_20261226.json")


def _expected_shortfall_95_pct(rets: np.ndarray) -> float:
    if len(rets) < 10:
        return 0.0
    q05 = float(np.quantile(rets, 0.05))
    tail = rets[rets <= q05]
    return round(float(np.mean(tail) * 100.0) if len(tail) else q05 * 100.0, 4)


def _winkler_interval_score(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float = 0.10) -> np.ndarray:
    width = np.maximum(hi - lo, 0.0)
    under = np.where(y < lo, (2.0 / alpha) * (lo - y), 0.0)
    over = np.where(y > hi, (2.0 / alpha) * (y - hi), 0.0)
    return width + under + over


def evaluate_workstream_1_portfolio_v5() -> dict[str, Any]:
    print("[WS1] Evaluating Portfolio V4 vs V5 variants on 3-year 47-pair universe...", flush=True)
    aligned, idx, sha = load_universe_from_json_gz(UNIVERSE_GZ)
    n_t = len(idx)
    warmup = 65 * BARS_PER_DAY_4H
    holdout_n = 365 * BARS_PER_DAY_4H
    i_ho = n_t - holdout_n

    variants: dict[str, PortfolioEngineConfig] = {
        "V4_Baseline": PortfolioEngineConfig(
            futures_fee_bps_per_side=2.0,
            carry_two_leg_fee_bps_per_side=4.0,
        ),
        "V5_Eigenfactor_NLS": PortfolioEngineConfig(
            futures_fee_bps_per_side=2.0,
            carry_two_leg_fee_bps_per_side=4.0,
            use_eigenfactor_mn=True,
            secondary_pc_cap=0.22,
            cov_reestimate_bars=6,
        ),
        "V5_MatrixGP": PortfolioEngineConfig(
            futures_fee_bps_per_side=2.0,
            carry_two_leg_fee_bps_per_side=4.0,
            use_matrix_gp=True,
            matrix_gp_target_trace_phi=0.12,
            matrix_gp_illiq_weight=0.25,
            cov_reestimate_bars=6,
        ),
        "V5_Crowding4hGate": PortfolioEngineConfig(
            futures_fee_bps_per_side=2.0,
            carry_two_leg_fee_bps_per_side=4.0,
            use_4h_crowding_gate=True,
            crowding_gate_q0=2.2,
            crowding_gate_q1=4.2,
            crowding_gate_gmin=0.45,
        ),
        "V5_Full_Maker2bp": PortfolioEngineConfig(
            futures_fee_bps_per_side=2.0,
            carry_two_leg_fee_bps_per_side=4.0,
            use_eigenfactor_mn=True,
            secondary_pc_cap=0.22,
            use_matrix_gp=True,
            matrix_gp_target_trace_phi=0.12,
            matrix_gp_illiq_weight=0.25,
            use_4h_crowding_gate=True,
            crowding_gate_q0=2.2,
            crowding_gate_q1=4.2,
            crowding_gate_gmin=0.45,
            cov_reestimate_bars=6,
        ),
        "V5_Full_Retail5bp": PortfolioEngineConfig(
            futures_fee_bps_per_side=5.0,
            carry_two_leg_fee_bps_per_side=12.5,
            use_eigenfactor_mn=True,
            secondary_pc_cap=0.22,
            use_matrix_gp=True,
            matrix_gp_target_trace_phi=0.12,
            matrix_gp_illiq_weight=0.25,
            use_4h_crowding_gate=True,
            crowding_gate_q0=2.2,
            crowding_gate_q1=4.2,
            crowding_gate_gmin=0.45,
            cov_reestimate_bars=6,
        ),
    }

    variant_results: dict[str, Any] = {}
    oos_ret_cols: list[np.ndarray] = []
    maker_keys = [k for k in variants if "Retail" not in k]

    for name, cfg in variants.items():
        sim = run_multi_sleeve_portfolio(aligned, idx, config=cfg)
        r = sim["net_returns"]
        g = sim["gross_returns"]
        tu = sim["turnover"]

        m_dev = compute_portfolio_metrics(r[warmup:i_ho], tu[warmup:i_ho], gross_rets=g[warmup:i_ho], idx=idx[warmup:i_ho])
        m_ho = compute_portfolio_metrics(r[i_ho:-1], tu[i_ho:-1], gross_rets=g[i_ho:-1], idx=idx[i_ho:-1])
        m_full = compute_portfolio_metrics(r[warmup:-1], tu[warmup:-1], gross_rets=g[warmup:-1], idx=idx[warmup:-1])

        m_full["es_95_bar_pct"] = _expected_shortfall_95_pct(r[warmup:-1])
        m_ho["es_95_bar_pct"] = _expected_shortfall_95_pct(r[i_ho:-1])
        variant_results[name] = {
            "dev": {k: round(float(v), 4) for k, v in m_dev.items()},
            "frozen_holdout_12m": {k: round(float(v), 4) for k, v in m_ho.items()},
            "full_oos": {k: round(float(v), 4) for k, v in m_full.items()},
        }
        if name in maker_keys:
            oos_ret_cols.append(r[warmup:-1])
        print(
            f"  {name:20s} | Full Sh={m_full['sharpe']:.3f} CAGR={m_full['cagr_pct']:.2f}% "
            f"DD={m_full['max_drawdown_pct']:.2f}% ES95={m_full['es_95_bar_pct']:.3f}% "
            f"TO={m_full['ann_turnover']:.1f}x | Hold12m Sh={m_ho['sharpe']:.3f} DD={m_ho['max_drawdown_pct']:.2f}%",
            flush=True,
        )

    # Strict prefix invariance check on V5_Full on a 12-symbol subset of the real data (fast & exact!)
    sub_syms = sorted(aligned.keys())[:12]
    sub_aligned = {s: aligned[s].iloc[-600:] for s in sub_syms}
    inv_v5 = verify_portfolio_prefix_invariance(
        sub_aligned, idx[-600:], config=variants["V5_Full_Maker2bp"],
    )
    assert inv_v5["passed"], f"V5 prefix invariance failed: {inv_v5}"

    # Econometric battery on V4..V5 family
    ret_mat = np.column_stack(oos_ret_cols)
    sr_trials = [variant_results[k]["full_oos"]["sharpe"] for k in maker_keys]
    sr_var_ann = max(float(np.var(sr_trials, ddof=1)), 0.15)

    best_v5_rets = oos_ret_cols[maker_keys.index("V5_Full_Maker2bp")]
    v4_rets = oos_ret_cols[maker_keys.index("V4_Baseline")]
    btc_rets = aligned["BTCUSDT"]["fut_ret_next"].fillna(0.0).to_numpy(dtype=float)[warmup:-1]

    dsr_v5 = deflated_sharpe_ratio(
        best_v5_rets, n_trials=12, sr_variance_across_trials_ann=sr_var_ann, bars_per_year=BARS_PER_YEAR_4H,
    )
    dsr_v4 = deflated_sharpe_ratio(
        v4_rets, n_trials=12, sr_variance_across_trials_ann=sr_var_ann, bars_per_year=BARS_PER_YEAR_4H,
    )
    cscv_res = cscv_probability_of_backtest_overfitting(ret_mat, n_slices=10, bars_per_year=BARS_PER_YEAR_4H)
    rc_vs_zero = whites_reality_check_and_romano_wolf(
        ret_mat, block_len=36, n_boot=2000, seed=42,
    )
    btc_vol_scale = float(np.std(best_v5_rets)) / max(float(np.std(btc_rets)), 1e-9)
    rc_vs_vol_matched_btc = whites_reality_check_and_romano_wolf(
        ret_mat - (btc_rets * btc_vol_scale)[:, None], block_len=36, n_boot=2000, seed=42,
    )

    # Evaluate 15m Derivatives Positioning & Tail-Risk Gate on real 48.6k-row Tokyo dataset
    live_slices = json.loads(gzip.decompress(TOKYO_SLICES_GZ.read_bytes()).decode("utf-8"))
    oi_df = pd.DataFrame(live_slices["oi_15m"] or [])
    oi_summary: dict[str, Any] = {}
    if not oi_df.empty:
        oi_df["ts"] = pd.to_datetime(oi_df["ts_sec"], unit="s", utc=True)
        st15 = compute_15m_crowding_state(oi_df, config=CrowdingGateConfig())
        q_mat = st15["q_tail_score"]
        r_mat = st15["ret_4h"]
        # Future 4h absolute volatility / tail drawdown conditional on top-decile Q_{i,t}
        h16 = 16
        if len(r_mat) > h16 + 30:
            q_now = q_mat[24:-h16].ravel()
            fut_r4h = r_mat[24 + h16 :].ravel()
            q90_cut = float(np.quantile(q_now, 0.90))
            hi_mask = q_now >= q90_cut
            lo_mask = ~hi_mask
            vol_hi = float(np.std(fut_r4h[hi_mask])) * 100.0 if np.any(hi_mask) else 0.0
            vol_lo = float(np.std(fut_r4h[lo_mask])) * 100.0 if np.any(lo_mask) else 0.0
            es_hi = _expected_shortfall_95_pct(fut_r4h[hi_mask]) if np.any(hi_mask) else 0.0
            es_lo = _expected_shortfall_95_pct(fut_r4h[lo_mask]) if np.any(lo_mask) else 0.0
            gate_active_pct = float(np.mean(st15["gate_multiplier"] < 0.999) * 100.0)
            oi_summary = {
                "n_rows": int(len(oi_df)),
                "n_symbols": len(st15["symbols"]),
                "start_utc": str(st15["index"][0]),
                "end_utc": str(st15["index"][-1]),
                "top_decile_q_threshold": round(q90_cut, 3),
                "future_4h_vol_top_decile_q_pct": round(vol_hi, 3),
                "future_4h_vol_normal_q_pct": round(vol_lo, 3),
                "vol_amplification_ratio": round(vol_hi / max(vol_lo, 1e-6), 3),
                "future_4h_es95_top_decile_q_pct": es_hi,
                "future_4h_es95_normal_q_pct": es_lo,
                "gate_throttled_cells_pct": round(gate_active_pct, 2),
            }

    return {
        "universe_sha256": sha,
        "n_symbols": len(aligned),
        "n_bars_total": n_t,
        "prefix_invariance_v5": inv_v5,
        "variants": variant_results,
        "econometrics": {
            "candidate_names": maker_keys,
            "dsr_v5_full_maker": dsr_v5,
            "dsr_v4_baseline_maker": dsr_v4,
            "cscv_pbo_10slices": cscv_res,
            "white_rc_and_romano_wolf_vs_zero": rc_vs_zero,
            "white_rc_and_romano_wolf_vs_vol_matched_btc": rc_vs_vol_matched_btc,
        },
        "live_15m_oi_crowding_audit": oi_summary,
    }


def evaluate_workstream_2_execution_and_microstructure_v3() -> dict[str, Any]:
    print("[WS2] Evaluating Cartea-Jaimungal Execution Alpha, 20-Level Ridge MLOFI & Spot-Perp v3...", flush=True)
    live_slices = json.loads(gzip.decompress(TOKYO_SLICES_GZ.read_bytes()).decode("utf-8"))

    # 1) Real 20-level L2 MLOFI & Top-1 displayed depth calibration
    l2_raw = pd.DataFrame(live_slices["l2_top20_sample"] or [])
    mlofi_eval: dict[str, Any] = {}
    median_best_depth_coins: dict[str, float] = {"BTCUSDT": 1.2, "ETHUSDT": 22.0, "BNBUSDT": 35.0}

    if not l2_raw.empty:
        for sym in ("BTCUSDT", "ETHUSDT", "BNBUSDT"):
            sub = l2_raw[l2_raw["symbol"] == sym].reset_index(drop=True)
            if len(sub) < 60:
                continue
            b1_q = [float(x[0]) for x in sub["bids_qty"] if x]
            a1_q = [float(x[0]) for x in sub["asks_qty"] if x]
            if b1_q and a1_q:
                median_best_depth_coins[sym] = round(0.5 * (float(np.median(b1_q)) + float(np.median(a1_q))), 4)

            ml_1s = compute_multilevel_ofi_from_l2(sub, n_levels=20)
            if len(ml_1s) >= 120:
                ml_cols = [f"mlofi_{k+1}" for k in range(20)]
                mat = ml_1s[ml_cols].to_numpy(dtype=float)
                nxt_ret = (ml_1s["midprice"].shift(-5) / ml_1s["midprice"] - 1.0).fillna(0.0).to_numpy(dtype=float) * 1e4
                split = int(len(ml_1s) * 0.65)
                rmod = fit_ridge_integrated_ofi(mat[:split], nxt_ret[:split], ridge_lambda=80.0)
                pred_ridge = apply_ridge_integrated_ofi(mat[split:-5], rmod)
                best_lvl = mat[split:-5, 0]
                y_eval = nxt_ret[split:-5]
                ic_best = float(np.corrcoef(best_lvl, y_eval)[0, 1]) if np.std(best_lvl) > 0 and np.std(y_eval) > 0 else 0.0
                ic_ridge = float(np.corrcoef(pred_ridge, y_eval)[0, 1]) if np.std(pred_ridge) > 0 and np.std(y_eval) > 0 else 0.0
                mlofi_eval[sym] = {
                    "n_raw_l2_snapshots": int(len(sub)),
                    "n_1s_bars": int(len(ml_1s)),
                    "median_best_level_depth_coins": median_best_depth_coins[sym],
                    "oos_5s_ic_best_level_ofi": round(ic_best, 4),
                    "oos_5s_ic_20level_ridge_mlofi": round(ic_ridge, 4),
                }

    # 2) Synchronized 1s Spot vs USDM Perp + Mark/Funding telemetry
    spot_rec = pd.DataFrame(live_slices["spot_1s_recent"] or [])
    perp_rec = pd.DataFrame(live_slices["perp_1s_recent"] or [])
    spot_perp_eval: dict[str, Any] = {}
    if not spot_rec.empty and not perp_rec.empty:
        for sym in ("BTCUSDT", "ETHUSDT", "BNBUSDT"):
            s_sym = spot_rec[spot_rec["symbol"] == sym]
            p_sym = perp_rec[perp_rec["symbol"] == sym]
            v3 = compute_spot_perp_v3_microstructure(s_sym, p_sym)
            if len(v3) > 120:
                # Check 5s cross-venue lead-lag correlations: Perp OFI -> Spot 5s return vs Spot OFI -> Perp 5s return
                r_spot_5s = (pd.Series(v3["spot_mid"]).shift(-5) / pd.Series(v3["spot_mid"]) - 1.0).fillna(0.0).to_numpy() * 1e4
                r_perp_5s = (pd.Series(v3["perp_mid"]).shift(-5) / pd.Series(v3["perp_mid"]) - 1.0).fillna(0.0).to_numpy() * 1e4
                ll_arr = v3["lead_lag_10s"].to_numpy()[:-5]
                b_z = v3["basis_z300"].to_numpy()[:-5]
                c_ll_spot = float(np.corrcoef(ll_arr, r_spot_5s[:-5])[0, 1]) if np.std(ll_arr) > 0 else 0.0
                c_basis_mr = float(np.corrcoef(-b_z, (r_perp_5s - r_spot_5s)[:-5])[0, 1]) if np.std(b_z) > 0 else 0.0
                non_null_mark = int(p_sym["mark_price"].notna().sum()) if "mark_price" in p_sym.columns else 0
                spot_perp_eval[sym] = {
                    "n_synced_1s_rows": int(len(v3)),
                    "mean_basis_bps": round(float(np.mean(v3["basis_bps"])), 3),
                    "lead_lag_to_spot_5s_corr": round(c_ll_spot, 4),
                    "basis_mean_reversion_5s_corr": round(c_basis_mr, 4),
                    "recent_perp_rows_with_mark_price": non_null_mark,
                }

    # 3) Cartea-Jaimungal 15m Rebalance Execution Alpha on real 23-day Tokyo 1s Holdout
    print("  Loading 23-day 5.87M-row 1s dataset for OOS 4h rebalance execution benchmark...", flush=True)
    df_23d = pd.read_csv(
        HFT_23D_GZ,
        usecols=["ts_sec", "symbol", "ofi", "microprice", "depth_imb", "spread_bps", "trade_imb", "n_updates"],
    )
    bars_1m = aggregate_seconds_to_closed_bars(df_23d, bar_minutes=1)
    exec_by_sym: dict[str, Any] = {}
    all_is_imm: list[float] = []
    all_is_twap: list[float] = []
    all_is_cj: list[float] = []

    # Parent rebalance notional per coin = $2,500 (typical 4h rebalance slice on $50k-$100k account)
    parent_usd = 2500.0
    cfg_exec = ExecutionAlphaConfig()

    for sym in ("BTCUSDT", "ETHUSDT", "BNBUSDT"):
        ptr_fp = HFT_WEIGHTS_DIR / f"{sym}_1m/.active.json"
        if not ptr_fp.exists() or sym not in bars_1m:
            continue
        ptr = json.loads(ptr_fp.read_text(encoding="utf-8"))
        bundle = PortableHFTBundle.load(HFT_WEIGHTS_DIR / ptr["bundle_relpath"])

        X_all, meta = build_symbol_features_and_targets(bars_1m, sym, bar_minutes=1)
        bars_sym = bars_1m[sym].sort_values("minute").reset_index(drop=True)
        p_up = bundle.predict_proba_up(X_all)
        exp_bps, _, _ = bundle.predict_expected_return_bps(p_up)

        # Strictly untouched final 20% OOS Holdout window!
        i_ho_start = int(len(bars_sym) * 0.80)
        mids = bars_sym["microprice_close"].to_numpy(dtype=float)
        sprs = np.maximum(bars_sym["spread_bps_mean"].to_numpy(dtype=float), 0.15)
        # Exact opposite-side aggressive 1m volume from signed trade_imb_sum & trade_imb_abs_sum:
        # buy_vol + sell_vol = abs_sum, buy_vol - sell_vol = sum => buy_vol = 0.5*(abs+sum), sell_vol = 0.5*(abs-sum)
        t_sum = bars_sym["trade_imb_sum"].to_numpy(dtype=float)
        t_abs = bars_sym["trade_imb_abs_sum"].to_numpy(dtype=float)
        agg_buy_1m = np.maximum(0.0, 0.5 * (t_abs + t_sum))
        agg_sell_1m = np.maximum(0.0, 0.5 * (t_abs - t_sum))

        # Causal 1m toxicity proxy: z(|ofi_sum|) + z(spread) + z(bar_range_bps)
        ofi_abs = pd.Series(bars_sym["ofi_sum"].abs())
        rng_bps = pd.Series(((bars_sym["microprice_high"] - bars_sym["microprice_low"]) / bars_sym["microprice_close"].clip(lower=1e-8)) * 1e4)
        sp_ser = pd.Series(sprs)

        def _z60(ser: pd.Series) -> np.ndarray:
            return ((ser - ser.rolling(120, min_periods=20).mean()) / ser.rolling(120, min_periods=20).std().clip(lower=1e-6)).fillna(0.0).to_numpy()

        tox_1m = _z60(ofi_abs) + _z60(sp_ser) + _z60(rng_bps)
        tox_q80 = float(np.quantile(tox_1m[:i_ho_start], cfg_exec.tox_quantile_veto))

        # Evaluate at every 1-hour boundary in Holdout (both BUY +1 and SELL -1 parent orders
        # so directional market drift over the 5-day holdout cancels out symmetrically!)
        minutes_dt = pd.DatetimeIndex(bars_sym["minute"])
        is_imm_l, is_twap_l, is_cj_l, mk_share_l = [], [], [], []
        disp_depth_c = median_best_depth_coins[sym]

        for idx_bar in range(i_ho_start, len(bars_sym) - 16):
            if minutes_dt[idx_bar].minute != 0:
                continue
            sl = slice(idx_bar, idx_bar + 15)
            p_qty = parent_usd / max(mids[idx_bar], 1e-6)
            for side in (+1, -1):
                opp_flow = agg_sell_1m[sl] if side > 0 else agg_buy_1m[sl]
                res_w = simulate_rebalance_execution_window(
                    side=side,
                    parent_qty=p_qty,
                    minute_mid=mids[sl],
                    minute_spread_bps=sprs[sl],
                    minute_disp_depth=np.full(15, disp_depth_c),
                    minute_opp_agg_vol=opp_flow,
                    minute_alpha_bps=exp_bps[sl],
                    minute_toxicity=tox_1m[sl],
                    tox_veto_threshold=tox_q80,
                    config=cfg_exec,
                )
                is_imm_l.append(res_w["immediate_taker"]["is_net_bps"])
                is_twap_l.append(res_w["blind_passive_twap"]["is_net_bps"])
                is_cj_l.append(res_w["cartea_jaimungal_alpha"]["is_net_bps"])
                mk_share_l.append(res_w["cartea_jaimungal_alpha"]["maker_fill_share_pct"])

        all_is_imm.extend(is_imm_l)
        all_is_twap.extend(is_twap_l)
        all_is_cj.extend(is_cj_l)

        gw_vs_taker = giacomini_white_cpa_test(np.asarray(is_cj_l), np.asarray(is_imm_l), hac_lags=2)
        gw_vs_twap = giacomini_white_cpa_test(np.asarray(is_cj_l), np.asarray(is_twap_l), hac_lags=2)
        exec_by_sym[sym] = {
            "n_rebalance_windows_oos": len(is_cj_l),
            "parent_order_usd": parent_usd,
            "displayed_best_depth_coins": disp_depth_c,
            "mean_is_immediate_taker_bps": round(float(np.mean(is_imm_l)), 3),
            "mean_is_blind_passive_twap_bps": round(float(np.mean(is_twap_l)), 3),
            "mean_is_cartea_jaimungal_bps": round(float(np.mean(is_cj_l)), 3),
            "mean_savings_vs_taker_bps": round(float(np.mean(is_imm_l) - np.mean(is_cj_l)), 3),
            "mean_savings_vs_blind_twap_bps": round(float(np.mean(is_twap_l) - np.mean(is_cj_l)), 3),
            "mean_maker_fill_share_pct": round(float(np.mean(mk_share_l)), 2),
            "gw_test_cj_vs_taker_pvalue": gw_vs_taker["p_value"],
            "gw_test_cj_vs_blind_twap_pvalue": gw_vs_twap["p_value"],
        }
        print(
            f"  [Exec {sym}] Windows={len(is_cj_l)} | IS Taker={np.mean(is_imm_l):.2f}bp -> "
            f"BlindTWAP={np.mean(is_twap_l):.2f}bp -> CJ-Alpha={np.mean(is_cj_l):.2f}bp "
            f"(Saved {np.mean(is_imm_l)-np.mean(is_cj_l):+.2f}bp vs Taker, {np.mean(is_twap_l)-np.mean(is_cj_l):+.2f}bp vs TWAP | Maker={np.mean(mk_share_l):.1f}%)",
            flush=True,
        )

    gw_pool_taker = giacomini_white_cpa_test(np.asarray(all_is_cj), np.asarray(all_is_imm), hac_lags=2)
    gw_pool_twap = giacomini_white_cpa_test(np.asarray(all_is_cj), np.asarray(all_is_twap), hac_lags=2)
    pooled_exec = {
        "total_oos_rebalance_windows": len(all_is_cj),
        "pooled_is_immediate_taker_bps": round(float(np.mean(all_is_imm)), 3),
        "pooled_is_blind_passive_twap_bps": round(float(np.mean(all_is_twap)), 3),
        "pooled_is_cartea_jaimungal_bps": round(float(np.mean(all_is_cj)), 3),
        "pooled_savings_vs_taker_bps": round(float(np.mean(all_is_imm) - np.mean(all_is_cj)), 3),
        "pooled_savings_vs_blind_twap_bps": round(float(np.mean(all_is_twap) - np.mean(all_is_cj)), 3),
        "annualized_return_uplift_at_53x_turnover_pct": round(
            53.0 * (float(np.mean(all_is_imm) - np.mean(all_is_cj))) * 1e-2, 3,
        ),
        "gw_cpa_vs_taker": gw_pool_taker,
        "gw_cpa_vs_blind_twap": gw_pool_twap,
    }

    return {
        "mlofi_20level_eval": mlofi_eval,
        "spot_perp_v3_lead_lag": spot_perp_eval,
        "execution_alpha_by_symbol": exec_by_sym,
        "execution_alpha_pooled": pooled_exec,
    }


def evaluate_workstream_3_adaptive_conformal_27_assets() -> dict[str, Any]:
    print("[WS3] Evaluating Static Split Conformal vs Vol-Normalized NexCP + ACI across all 27 Daily Assets...", flush=True)
    cfg_aci = AdaptiveConformalConfig(
        alpha_target=0.10,
        gamma=0.005,
        vol_halflife=20.0,
        ew_halflife=63.0,
        window_size=252,
        horizon_bars=1,
        use_vol_norm=True,
    )
    asset_rows: list[dict[str, Any]] = []
    static_covs, aci_covs = [], []
    static_kupiec_pass, aci_kupiec_pass = 0, 0
    static_cc_pass, aci_cc_pass = 0, 0
    winkler_static_all, winkler_aci_all = [], []

    for tk, asset_name, cls in DAILY_27_ASSETS:
        slot = _safe_ticker_dir(tk)
        ptr_fp = DAILY_WEIGHTS_DIR / slot / ".active.json"
        if not ptr_fp.exists():
            continue
        ptr = json.loads(ptr_fp.read_text(encoding="utf-8"))
        bundle = PortableDailyBundle.load(DAILY_WEIGHTS_DIR / ptr["bundle_relpath"])

        df = fetch_yahoo_daily_ohlcv(tk, range_str="6y")
        d = df.sort_values("date").reset_index(drop=True)
        X_all = build_daily_portable_features(d)
        closes = d["close"].astype(float).to_numpy()
        y_next = np.full(len(d), np.nan, dtype=float)
        y_next[:-1] = np.log(np.maximum(closes[1:], 1e-9) / np.maximum(closes[:-1], 1e-9))

        pred_all, _ = bundle.predict_return_and_meta(X_all)

        valid_rows = np.arange(62, len(d) - 1)
        n_v = len(valid_rows)
        i_tr = int(n_v * 0.65)
        i_val = int(n_v * 0.80)
        val_idx = valid_rows[i_tr : max(i_tr + 20, i_val - 2)]
        ho_idx = valid_rows[i_val:]

        y_val, p_val = y_next[val_idx], pred_all[val_idx]
        y_ho, p_ho = y_next[ho_idx], pred_all[ho_idx]

        # Static Split Conformal from validation fold
        q05_s = float(bundle.spec["conformal_q05_log"])
        q95_s = float(bundle.spec["conformal_q95_log"])
        lo_s = p_ho + q05_s
        hi_s = p_ho + q95_s
        viol_s = ((y_ho < lo_s) | (y_ho > hi_s)).astype(int)
        cc_s = christoffersen_cc_test(viol_s, alpha=0.10)

        # Online Vol-Normalized NexCP + Gibbs-Candès ACI (zero CatBoost retraining!)
        aci_res = run_online_conformal(
            y_ho, p_ho, val_y_true=y_val, val_y_pred=p_val, config=cfg_aci,
        )
        cc_a = aci_res["christoffersen"]

        if tk == "SLV":
            inv_slv = verify_conformal_prefix_invariance(
                y_ho, p_ho, val_y_true=y_val, val_y_pred=p_val, config=cfg_aci,
            )
            assert inv_slv["passed"]

        ws_s = _winkler_interval_score(y_ho, lo_s, hi_s, alpha=0.10)
        ws_a = _winkler_interval_score(y_ho, aci_res["lower"], aci_res["upper"], alpha=0.10)
        winkler_static_all.extend(ws_s.tolist())
        winkler_aci_all.extend(ws_a.tolist())

        pt_res = pesaran_timmermann_test(y_ho, p_ho)

        static_covs.append(cc_s["empirical_coverage_pct"])
        aci_covs.append(cc_a["empirical_coverage_pct"])
        if not cc_s["reject_5pct"]:
            static_kupiec_pass += 1
        if not cc_a["reject_5pct"]:
            aci_kupiec_pass += 1
        if not cc_s["reject_cc_5pct"]:
            static_cc_pass += 1
        if not cc_a["reject_cc_5pct"]:
            aci_cc_pass += 1

        asset_rows.append({
            "ticker": tk,
            "asset": asset_name,
            "asset_class": cls,
            "n_holdout_days": int(len(y_ho)),
            "static_coverage_90_pct": cc_s["empirical_coverage_pct"],
            "aci_nexcp_coverage_90_pct": cc_a["empirical_coverage_pct"],
            "static_kupiec_lr_uc": cc_s["lr_uc"],
            "aci_kupiec_lr_uc": cc_a["lr_uc"],
            "static_christoffersen_lr_cc": cc_s["lr_cc"],
            "aci_christoffersen_lr_cc": cc_a["lr_cc"],
            "static_cc_pass_5pct": not cc_s["reject_cc_5pct"],
            "aci_cc_pass_5pct": not cc_a["reject_cc_5pct"],
            "static_winkler_score": round(float(np.mean(ws_s)), 5),
            "aci_winkler_score": round(float(np.mean(ws_a)), 5),
            "pesaran_timmermann_stat": pt_res["pt_stat"],
        })

    gw_winkler = giacomini_white_cpa_test(
        np.asarray(winkler_aci_all), np.asarray(winkler_static_all), hac_lags=2,
    )
    n_a = len(asset_rows)
    summary = {
        "n_assets": n_a,
        "target_coverage_pct": 90.0,
        "static_mean_coverage_pct": round(float(np.mean(static_covs)), 2),
        "static_min_coverage_pct": round(float(np.min(static_covs)), 2),
        "static_std_coverage_pct": round(float(np.std(static_covs)), 2),
        "static_kupiec_pass_count": f"{static_kupiec_pass}/{n_a}",
        "static_christoffersen_cc_pass_count": f"{static_cc_pass}/{n_a}",
        "aci_nexcp_mean_coverage_pct": round(float(np.mean(aci_covs)), 2),
        "aci_nexcp_min_coverage_pct": round(float(np.min(aci_covs)), 2),
        "aci_nexcp_std_coverage_pct": round(float(np.std(aci_covs)), 2),
        "aci_nexcp_kupiec_pass_count": f"{aci_kupiec_pass}/{n_a}",
        "aci_nexcp_christoffersen_cc_pass_count": f"{aci_cc_pass}/{n_a}",
        "pooled_winkler_score_static": round(float(np.mean(winkler_static_all)), 5),
        "pooled_winkler_score_aci_nexcp": round(float(np.mean(winkler_aci_all)), 5),
        "giacomini_white_winkler_cpa": gw_winkler,
    }
    print(
        f"  [Conformal 27 Assets] Static Mean={summary['static_mean_coverage_pct']:.2f}% "
        f"(Min={summary['static_min_coverage_pct']:.2f}%, Kupiec pass={summary['static_kupiec_pass_count']}, CC pass={summary['static_christoffersen_cc_pass_count']}) -> "
        f"Vol-Norm NexCP+ACI Mean={summary['aci_nexcp_mean_coverage_pct']:.2f}% "
        f"(Min={summary['aci_nexcp_min_coverage_pct']:.2f}%, Kupiec pass={summary['aci_nexcp_kupiec_pass_count']}, CC pass={summary['aci_nexcp_christoffersen_cc_pass_count']})",
        flush=True,
    )
    return {"summary": summary, "per_asset": asset_rows}


def main() -> None:
    t0 = time.monotonic()
    ws1 = evaluate_workstream_1_portfolio_v5()
    ws2 = evaluate_workstream_2_execution_and_microstructure_v3()
    ws3 = evaluate_workstream_3_adaptive_conformal_27_assets()

    payload: dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluated_on": "MacBook-AppleSilicon-Local",
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "workstream_1_portfolio_v5": ws1,
        "workstream_2_execution_alpha_and_v3": ws2,
        "workstream_3_adaptive_conformal_27_assets": ws3,
    }
    raw_sorted = json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True)
    payload["report_sha256"] = hashlib.sha256(raw_sorted.encode("utf-8")).hexdigest()
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\nSaved signed V5 benchmark suite -> {REPORT_OUT} (sha256={payload['report_sha256'][:16]}...)", flush=True)


if __name__ == "__main__":
    main()
