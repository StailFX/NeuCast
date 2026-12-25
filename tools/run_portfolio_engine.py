"""Reproducible CLI runner & auditor for the 15-Pair Commercial Multi-Strategy Engine.

Usage:
    python3 -B tools/run_portfolio_engine.py \
        --universe /path/to/neucast_15_universe.json.gz \
        --out docs/diploma/experiments/commercial_portfolio_15pairs_20261225.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.highfreq.portfolio_engine import (
    BARS_PER_YEAR_4H,
    PortfolioEngineConfig,
    circular_block_bootstrap_sharpe,
    compute_portfolio_metrics,
    load_universe_from_json_gz,
    run_multi_sleeve_portfolio,
    verify_portfolio_prefix_invariance,
)


def _json_clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    return obj


def evaluate_and_export(universe_path: Path, out_path: Path) -> dict[str, Any]:
    aligned, idx, data_sha256 = load_universe_from_json_gz(universe_path)
    syms = sorted(aligned.keys())

    base_cfg = PortfolioEngineConfig()
    warm_cut = idx.min() + pd.Timedelta(days=base_cfg.warmup_days)
    valid_mask = (idx >= warm_cut) & (idx < idx.max())
    holdout_start = idx.max() - pd.Timedelta(days=base_cfg.holdout_days)
    idx_eval = idx[valid_mask]
    dev_m = idx_eval < holdout_start
    ho_m = idx_eval >= holdout_start

    prefix_check = verify_portfolio_prefix_invariance(aligned, idx, config=base_cfg)
    if not prefix_check["passed"]:
        raise RuntimeError(f"Prefix-invariance gate FAILED: {prefix_check}")

    btc_bh = aligned["BTCUSDT"]["fut_ret_next"].fillna(0.0).to_numpy()[valid_mask]
    ew_bh = np.mean([aligned[s]["fut_ret_next"].fillna(0.0).to_numpy()[valid_mask] for s in syms], axis=0)
    z_turn = np.zeros_like(btc_bh)

    def summarize_series(nr: np.ndarray, gr: np.ndarray, tr: np.ndarray) -> dict[str, Any]:
        return {
            "full_oos": compute_portfolio_metrics(nr, tr, gross_rets=gr, idx=idx_eval),
            "dev": compute_portfolio_metrics(nr[dev_m], tr[dev_m], gross_rets=gr[dev_m], idx=idx_eval[dev_m]),
            "frozen_holdout_12m": compute_portfolio_metrics(nr[ho_m], tr[ho_m], gross_rets=gr[ho_m], idx=idx_eval[ho_m]),
        }

    scenarios_spec = [
        ("vip_maker_2bp", 2.0, 4.0, 0),
        ("retail_taker_5bp", 5.0, 12.5, 0),
        ("stress_slip_10bp", 10.0, 20.0, 0),
        ("stress_extreme_15bp", 15.0, 25.0, 0),
        ("stress_4h_lag_retail_5bp", 5.0, 12.5, 1),
    ]
    scenarios_out: dict[str, Any] = {}
    retail_res = None
    maker_res = None

    for key, fut_fee, carry_fee, lag in scenarios_spec:
        cfg = PortfolioEngineConfig(
            futures_fee_bps_per_side=fut_fee,
            carry_two_leg_fee_bps_per_side=carry_fee,
            extra_lag_bars=lag,
        )
        res = run_multi_sleeve_portfolio(aligned, idx, config=cfg)
        if key == "retail_taker_5bp":
            retail_res = res
        if key == "vip_maker_2bp":
            maker_res = res
        nr = res["net_returns"][valid_mask]
        gr = res["gross_returns"][valid_mask]
        tr = res["turnover"][valid_mask]
        entry = summarize_series(nr, gr, tr)
        if key in ("vip_maker_2bp", "retail_taker_5bp"):
            entry["bootstrap_sharpe"] = {
                "full_oos": circular_block_bootstrap_sharpe(nr),
                "dev": circular_block_bootstrap_sharpe(nr[dev_m]),
                "frozen_holdout_12m": circular_block_bootstrap_sharpe(nr[ho_m]),
            }
        scenarios_out[key] = entry

    assert retail_res is not None and maker_res is not None

    # Risk & margin audit on retail_taker_5bp
    gp_lev = retail_res["gross_perp_leverage"][valid_mask]
    gs_lev = retail_res["gross_spot_exposure"][valid_mask]
    net_exp = retail_res["net_market_exposure"][valid_mask]
    r_ret = retail_res["net_returns"][valid_mask]
    s_port = pd.Series(r_ret, index=idx_eval)
    s_btc = pd.Series(btc_bh, index=idx_eval)

    annual_breakdown = {}
    for yr in sorted(s_port.index.year.unique()):
        yp = s_port[s_port.index.year == yr]
        yb = s_btc[s_btc.index.year == yr]
        eq = (1.0 + yp).cumprod()
        mdd = float(((eq / eq.cummax()) - 1.0).min() * 100.0)
        sh = float((yp.mean() / yp.std(ddof=1)) * math.sqrt(BARS_PER_YEAR_4H)) if yp.std(ddof=1) > 1e-12 else 0.0
        annual_breakdown[str(yr)] = {
            "portfolio_return_pct": float(((1.0 + yp).prod() - 1.0) * 100.0),
            "portfolio_sharpe": sh,
            "portfolio_max_dd_pct": mdd,
            "btc_return_pct": float(((1.0 + yb).prod() - 1.0) * 100.0),
        }

    mo_btc = ((1.0 + s_btc).resample("M").prod() - 1.0) * 100.0
    mo_port = ((1.0 + s_port).resample("M").prod() - 1.0) * 100.0
    worst_btc_months = [
        {
            "month": dt.strftime("%Y-%m"),
            "btc_return_pct": float(b_val),
            "portfolio_retail_5bp_return_pct": float(mo_port.loc[dt]),
        }
        for dt, b_val in mo_btc.nsmallest(6).items()
    ]

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "universe_sha256": data_sha256,
        "symbols": syms,
        "n_symbols": len(syms),
        "eval_window_utc": [idx_eval.min().isoformat(), idx_eval.max().isoformat()],
        "dev_window_utc": [idx_eval[dev_m].min().isoformat(), idx_eval[dev_m].max().isoformat()],
        "holdout_window_utc": [idx_eval[ho_m].min().isoformat(), idx_eval[ho_m].max().isoformat()],
        "n_bars_full": int(len(idx_eval)),
        "n_bars_dev": int(dev_m.sum()),
        "n_bars_holdout": int(ho_m.sum()),
        "config": base_cfg.to_dict(),
        "prefix_invariance_audit": prefix_check,
        "benchmarks": {
            "btc_buy_and_hold": summarize_series(btc_bh, btc_bh, z_turn),
            "ew15_buy_and_hold": summarize_series(ew_bh, ew_bh, z_turn),
        },
        "scenarios": scenarios_out,
        "margin_and_tail_risk_retail_5bp": {
            "perp_gross_leverage_mean": float(gp_lev.mean()),
            "perp_gross_leverage_p95": float(np.quantile(gp_lev, 0.95)),
            "perp_gross_leverage_max": float(gp_lev.max()),
            "spot_carry_exposure_mean": float(gs_lev.mean()),
            "spot_carry_exposure_max": float(gs_lev.max()),
            "net_market_beta_mean": float(net_exp.mean()),
            "net_market_beta_min": float(net_exp.min()),
            "net_market_beta_max": float(net_exp.max()),
            "worst_4h_bar_pct": float(r_ret.min() * 100.0),
            "best_4h_bar_pct": float(r_ret.max() * 100.0),
            "worst_24h_day_pct": float(s_port.resample("D").sum().min() * 100.0),
        },
        "annual_breakdown_retail_5bp": annual_breakdown,
        "worst_6_btc_months_retail_5bp": worst_btc_months,
    }

    cleaned = _json_clean(report)
    serialized = json.dumps(cleaned, indent=2, ensure_ascii=False, sort_keys=True)
    cleaned["report_sha256"] = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(cleaned, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    return cleaned


def main() -> None:
    parser = argparse.ArgumentParser(description="Run audited 15-pair commercial multi-strategy engine")
    parser.add_argument("--universe", type=Path, required=True, help="Path to neucast_15_universe.json.gz")
    parser.add_argument("--out", type=Path, required=True, help="Output JSON report path")
    args = parser.parse_args()
    rep = evaluate_and_export(args.universe, args.out)
    r5 = rep["scenarios"]["retail_taker_5bp"]
    v2 = rep["scenarios"]["vip_maker_2bp"]
    print(f"Wrote {args.out} (report_sha256={rep['report_sha256'][:16]}...)")
    print(f"  Prefix invariance: PASS (max_diff={rep['prefix_invariance_audit']['max_diff_w_perp']})")
    print(
        f"  VIP Maker 2bp  : Full CAGR={v2['full_oos']['cagr_pct']:+.1f}% Sharpe={v2['full_oos']['sharpe']:+.2f} "
        f"MaxDD={v2['full_oos']['max_drawdown_pct']:+.1f}% (p={v2['bootstrap_sharpe']['full_oos']['p_value_one_sided']:.4f}) | "
        f"Hold12m CAGR={v2['frozen_holdout_12m']['cagr_pct']:+.1f}% Sharpe={v2['frozen_holdout_12m']['sharpe']:+.2f}"
    )
    print(
        f"  Retail Taker 5bp: Full CAGR={r5['full_oos']['cagr_pct']:+.1f}% Sharpe={r5['full_oos']['sharpe']:+.2f} "
        f"MaxDD={r5['full_oos']['max_drawdown_pct']:+.1f}% (p={r5['bootstrap_sharpe']['full_oos']['p_value_one_sided']:.4f}) | "
        f"Hold12m CAGR={r5['frozen_holdout_12m']['cagr_pct']:+.1f}% Sharpe={r5['frozen_holdout_12m']['sharpe']:+.2f}"
    )


if __name__ == "__main__":
    main()
