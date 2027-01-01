"""MacBook Out-of-Sample Historical Stress-Test for the High-Leverage Perpetual Futures League.

Evaluates strictly out-of-sample (zero lookahead, worst-case-first intrabar OHLC):
  Guarded V5.2 retail and fund accounts use separate active and carry books.
  Run with --v52-only to print SIM gates without updating the legacy report.
  1. Deprecated ``v5_cross_10x`` — 47-Pair 4h V5 Portfolio at 10x Half-Kelly Cross-Margin + CPPI
     across Full 3-Year OOS (6,184 bars) and Frozen 12-Month Bear Holdout (2,189 bars),
     including Binance Cross Maintenance Margin (MMR = 0.5%) liquidation checks.
  2. ``sniper_20x``   — 20x Isolated-Margin ATR-Guarded Sniper (4.0% equity/trade)
     on untouched 20% OOS Holdouts of 15m (BTC/ETH/BNB) and 1h (15 USDM Perps).
  3. ``sniper_50x``   — 50x Isolated-Margin Ultra-Sniper (2.5% equity/trade) on
     untouched 20% OOS Holdout of 15m Majors (BTC/ETH/BNB).
  4. ``gambler_50x_no_sl`` — Unprotected 50x Retail Gambler Benchmark (no ATR SL,
     20% margin/trade, 5bp Taker fees) demonstrating empirical wick liquidation ruin.
"""
from __future__ import annotations

import argparse
import dataclasses
import gzip
import hashlib
import json
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.highfreq.high_leverage_futures import (
    GAMBLER_50X_NO_SL_CONFIG,
    SNIPER_20X_CONFIG,
    SNIPER_50X_CONFIG,
    SniperBotConfig,
    GuardedCrossConfig,
    V52_AGGRESSIVE_FUND_3X,
    V52_CONSERVATIVE_RETAIL_2X,
    compute_guarded_v52_cross_from_ledger,
    compute_v5_cross_10x_from_ledger,
    simulate_sniper_on_historical_bars,
)
from app.highfreq.portable_perp_bundle import (
    PortablePerpMLBundle,
    attach_funding_and_spot_to_perp_bars,
    build_perp_intraday_features,
)
from app.highfreq.portfolio_engine import (
    BARS_PER_DAY_4H,
    PortfolioEngineConfig,
    PORTFOLIO_V52_FULL_MAKER_CONFIG,
    PORTFOLIO_V52_PURE_PERP_CONFIG,
    portfolio_stress,
    load_universe_from_json_gz,
    run_multi_sleeve_portfolio,
)

ARTIFACTS_DIR = Path("/Users/stailfx/Desktop/unik/Диплом/artifacts")
UNIVERSE_50_GZ = ARTIFACTS_DIR / "exports/neucast_50_universe.json.gz"
PERP_15M_1H_GZ = ARTIFACTS_DIR / "exports/binance_perp_15m_1h_dataset_20261227.json.gz"
PERP_WEIGHTS_DIR = ARTIFACTS_DIR / "weights/perp_intraday_live"
REPORT_OUT = Path("docs/diploma/experiments/high_leverage_futures_oos_20261227.json")


def _hydrate_perp_frames(
    raw_klines_map: dict[str, list[Any]],
    funding_map: dict[str, list[Any]],
    *,
    bar_seconds: int,
    spot_map: dict[str, list[Any]] | None = None,
) -> dict[str, pd.DataFrame]:
    cols = ["open_sec", "open", "high", "low", "close", "vol", "qvol", "n_trades", "taker_buy"]
    out: dict[str, pd.DataFrame] = {}
    for sym, rows in raw_klines_map.items():
        base_df = pd.DataFrame(rows, columns=cols)
        out[sym] = attach_funding_and_spot_to_perp_bars(
            base_df,
            bar_seconds=bar_seconds,
            funding_rows=funding_map.get(sym),
            spot_rows=spot_map.get(sym) if spot_map else None,
        )
    return out


def _select_edge_on_validation(
    val_bars: dict[str, pd.DataFrame],
    val_probs: dict[str, np.ndarray],
    *,
    bar_seconds: int,
    base_cfg: SniperBotConfig,
    candidates: tuple[float, ...] = (0.032, 0.040, 0.048, 0.058, 0.068),
) -> tuple[SniperBotConfig, float, dict[str, Any]]:
    best_cfg = base_cfg
    best_score = -1e9
    candidates_meta: list[dict[str, Any]] = []
    best_result: dict[str, Any] | None = None
    for ed in candidates:
        cand = dataclasses.replace(base_cfg, min_prob_edge=ed)
        res = simulate_sniper_on_historical_bars(val_bars, val_probs, bar_seconds=bar_seconds, cfg=cand)
        candidates_meta.append({"edge": ed, **res})
        if res["n_trades"] >= 15:
            score = float(res["total_return_pct"]) - 0.5 * abs(float(res["max_dd_pct"]))
            if score > best_score:
                best_score = score
                best_cfg = cand
                best_result = res
    return best_cfg, float(best_cfg.min_prob_edge), {
        "selected_edge": float(best_cfg.min_prob_edge),
        "selection_score": round(best_score, 6) if best_result is not None else None,
        "selected_result": best_result,
        "candidates": candidates_meta,
    }


def deployment_eligibility_gate(
    holdout_results: dict[str, dict[str, Any]],
    *,
    validation_results: dict[str, dict[str, Any]] | None = None,
    min_profit_factor: float = 1.05,
    max_drawdown_pct: float = -25.0,
) -> dict[str, Any]:
    """Apply a deterministic paper-only gate to isolated strategy holdouts."""
    checks: dict[str, dict[str, Any]] = {}
    reasons: list[str] = []
    validation_checks: dict[str, dict[str, Any]] = {}
    for name, result in sorted((validation_results or {}).items()):
        n_trades = int(result.get("n_trades", 0))
        passed = n_trades >= 20
        validation_checks[name] = {"n_trades": n_trades, "passed": passed}
        if not passed:
            reasons.append(f"{name}:validation_trade_count_low")
    for name, result in sorted(holdout_results.items()):
        if name.startswith("gambler_"):
            continue
        pf = result.get("profit_factor")
        ret = float(result.get("total_return_pct", -1e9))
        dd = float(result.get("max_dd_pct", -1e9))
        liq = int(result.get("n_liquidations", 0))
        trade_count = result.get("n_trades")
        strategy_reasons: list[str] = []
        if ret < 0.0:
            strategy_reasons.append("holdout_return_negative")
        if pf is None or float(pf) < min_profit_factor:
            strategy_reasons.append(f"holdout_profit_factor_below_{min_profit_factor:.2f}")
        if dd < max_drawdown_pct:
            strategy_reasons.append(f"holdout_max_dd_below_{max_drawdown_pct:.0f}")
        if liq > 0:
            strategy_reasons.append("holdout_liquidations_nonzero")
        if result.get("isolated_margin_loss_cap_ok") is False:
            strategy_reasons.append("isolated_margin_loss_cap_exceeded")
        margin_fraction = result.get("margin_fraction")
        max_concurrent = result.get("max_concurrent")
        exposure_fraction = None
        if margin_fraction is not None and max_concurrent is not None:
            exposure_fraction = float(margin_fraction) * int(max_concurrent)
            if exposure_fraction > 0.12 + 1e-9:
                strategy_reasons.append("isolated_margin_exposure_cap_exceeded")
        if trade_count is not None and int(trade_count) < 20:
            strategy_reasons.append("holdout_trade_count_low")
        checks[name] = {
            "passed": not strategy_reasons,
            "reasons": strategy_reasons,
            "return_pct": ret,
            "max_dd_pct": dd,
            "profit_factor": pf,
            "n_liquidations": liq,
            "n_trades": trade_count,
            "isolated_margin_loss_cap_ok": result.get("isolated_margin_loss_cap_ok"),
            "margin_fraction": margin_fraction,
            "max_concurrent": max_concurrent,
            "max_isolated_exposure_fraction": exposure_fraction,
        }
        reasons.extend(f"{name}:{reason}" for reason in strategy_reasons)
    return {
        "sim_only": True,
        "deployment_eligible": bool(checks) and not reasons,
        "criteria": {
            "min_profit_factor": min_profit_factor,
            "max_drawdown_pct": max_drawdown_pct,
            "min_return_pct": 0.0,
            "max_liquidations": 0,
            "max_total_isolated_margin_fraction": 0.12,
        },
        "strategy_checks": checks,
        "validation_checks": validation_checks,
        "reasons": reasons,
    }


def _portfolio_ledger(aligned: dict[str, pd.DataFrame], sim: dict[str, Any]) -> list[dict[str, float]]:
    """Each target at close t is held through the OHLC of t+1."""
    syms = sim["symbols"]
    close = np.column_stack([aligned[s]["close"] for s in syms])[:-1]
    low = np.column_stack([aligned[s]["low"] for s in syms])[1:] / close - 1
    high = np.column_stack([aligned[s]["high"] for s in syms])[1:] / close - 1
    rows = []
    for i in range(len(close)):
        stress = portfolio_stress(syms, sim["w_perp"][i], sim["w_carry"][i], low[i], high[i])
        rows.append({
            **stress,
            "perp_gross_bps": float(sim["gross_perp_returns"][i] * 1e4),
            "carry_gross_bps": float(sim["gross_carry_returns"][i] * 1e4),
            "turnover_perp": float(sim["turnover_perp"][i]),
            "turnover_carry": float(sim["turnover_carry"][i]),
            # Legacy envelope has no offset between opposite adverse wicks.
            "cross_stress_loss_bps": stress["active_indep_stress_loss_bps"] + stress["carry_stress_loss_bps"],
            "cross_stress_gross": stress["gross_perp_leverage"] + stress["gross_carry_leverage"],
        })
    return rows


def v52_deployment_eligibility_gate(
    cfg: GuardedCrossConfig, *, n_liquidations: int, sync_stress_dd: float,
    bear_holdout_sharpe: float, plus_5bp_slip_cagr: float,
) -> dict[str, Any]:
    """SIM eligibility only. Drawdown and CAGR are expressed in percentage points."""
    checks = {
        "n_liquidations": n_liquidations == 0,
        "sync_stress_dd": -cfg.hard_kill_dd_pct <= sync_stress_dd <= 0,
        "bear_holdout_sharpe": 1.5 <= bear_holdout_sharpe < float("inf"),
        "plus_5bp_slip_cagr": 0 < plus_5bp_slip_cagr < float("inf"),
    }
    return {
        "deployment_eligible": all(checks.values()),
        "reasons": [k for k, passed in checks.items() if not passed],
        "n_liquidations": n_liquidations, "sync_stress_dd": sync_stress_dd,
        "bear_holdout_sharpe": bear_holdout_sharpe, "plus_5bp_slip_cagr": plus_5bp_slip_cagr,
    }


def evaluate_v52_guarded_oos() -> dict[str, Any]:
    aligned, idx, sha = load_universe_from_json_gz(UNIVERSE_50_GZ)
    if len(idx) <= (65 + 365) * BARS_PER_DAY_4H:
        raise ValueError("archive does not cover warmup and bear holdout")
    out = {}
    for cfg, engine, accounts in (
        (V52_CONSERVATIVE_RETAIL_2X, PORTFOLIO_V52_PURE_PERP_CONFIG, ("retail",)),
        (V52_AGGRESSIVE_FUND_3X, PORTFOLIO_V52_FULL_MAKER_CONFIG, ("maker", "fund")),
    ):
        ledger = _portfolio_ledger(aligned, run_multi_sleeve_portfolio(aligned, idx, config=engine))
        windows = {}
        for label, start in (
            ("full_3y_oos", engine.warmup_days * BARS_PER_DAY_4H),
            ("bear_12m_holdout", len(idx) - engine.holdout_days * BARS_PER_DAY_4H),
        ):
            rows = ledger[start:]
            stats = {}
            for slip in (0, 5):
                replay = compute_guarded_v52_cross_from_ledger(rows, cfg, extra_slip_bps=slip)
                for name in accounts:
                    result = replay["accounts"][name]
                    cagr = (result["equity_usd"] / 10_000) ** (365 * BARS_PER_DAY_4H / len(rows)) - 1
                    stats[name + ("_plus_5bp" if slip else "")] = {**result, "cagr_pct": cagr * 100}
            windows[label] = {"n_bars": len(rows), "accounts": stats}
        gates = {}
        for name in accounts:
            base = [w["accounts"][name] for w in windows.values()]
            stressed = [w["accounts"][name + "_plus_5bp"] for w in windows.values()]
            gates[name] = v52_deployment_eligibility_gate(
                cfg, n_liquidations=sum(x["n_liquidations"] for x in base + stressed),
                sync_stress_dd=min(x["sync_stress_dd"] for x in base),
                bear_holdout_sharpe=windows["bear_12m_holdout"]["accounts"][name]["sharpe"],
                plus_5bp_slip_cagr=min(x["cagr_pct"] for x in stressed),
            )
        out[cfg.profile_id] = {
            "universe_sha256": sha, **windows, "gates": gates,
            "deployment_eligible": all(g["deployment_eligible"] for g in gates.values()),
        }
    return out


def evaluate_v5_10x_cross_oos() -> dict[str, Any]:
    aligned, idx, _sha = load_universe_from_json_gz(UNIVERSE_50_GZ)
    n_t = len(idx)
    warmup = 65 * BARS_PER_DAY_4H
    holdout_n = 365 * BARS_PER_DAY_4H
    i_ho = n_t - holdout_n

    cfg_m = PortfolioEngineConfig(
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
    )
    cfg_r = dataclasses.replace(cfg_m, futures_fee_bps_per_side=5.0, carry_two_leg_fee_bps_per_side=12.5)
    sim_m = run_multi_sleeve_portfolio(aligned, idx, config=cfg_m)
    sim_r = run_multi_sleeve_portfolio(aligned, idx, config=cfg_r)
    ledger = _portfolio_ledger(aligned, sim_m)

    out: dict[str, Any] = {}
    for slice_name, sl in (("full_3y_oos", slice(warmup, n_t - 1)), ("bear_12m_holdout", slice(i_ho, n_t - 1))):
        rm = sim_m["net_returns"][sl]
        rr = sim_r["net_returns"][sl]
        years = max(0.25, len(rm) / (365.25 * BARS_PER_DAY_4H))
        with tempfile.TemporaryDirectory() as td:
            tpath = Path(td)
            rows = [
                {
                    "net_maker_bps": float(m_v * 1e4),
                    "net_retail_bps": float(r_v * 1e4),
                    **row,
                }
                for row, m_v, r_v in zip(ledger[sl], rm, rr)
            ]
            (tpath / "portfolio_paper_ledger.jsonl").write_text(
                "\n".join(json.dumps(x) for x in rows) + "\n", encoding="utf-8",
            )
            res = compute_v5_cross_10x_from_ledger(tpath, base_leverage=10.0)
            cagr_m = ((float(res["equity_maker_usd"]) / 10_000.0) ** (1.0 / years) - 1.0) * 100.0
            cagr_r = ((float(res["equity_retail_usd"]) / 10_000.0) ** (1.0 / years) - 1.0) * 100.0
            res["years"] = round(years, 2)
            res["cagr_maker_pct"] = round(cagr_m, 2)
            res["cagr_retail_pct"] = round(cagr_r, 2)
            out[slice_name] = res
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v52-only", action="store_true", help="Print guarded SIM results without writing reports")
    args = parser.parse_args()
    t0 = time.monotonic()
    v52 = evaluate_v52_guarded_oos()
    if args.v52_only:
        print(json.dumps(v52, indent=2, allow_nan=False))
        return
    print("[1/3] Evaluating 4h V5 10x Half-Kelly Cross-Margin + CPPI across 3y OOS & 12m Bear Holdout...", flush=True)
    v5_10x = evaluate_v5_10x_cross_oos()
    f3 = v5_10x["full_3y_oos"]
    bh = v5_10x["bear_12m_holdout"]
    print(
        f"  [v5_cross_10x Full 3y]  $10,000 -> ${f3['equity_maker_usd']:,.2f} "
        f"(+{f3['return_pct']:,.1f}%, CAGR +{f3['cagr_maker_pct']:.1f}%, MaxDD {f3['max_dd_pct']:.2f}%, Liq={f3['n_liquidations']})",
        flush=True,
    )
    print(
        f"  [v5_cross_10x 12m Bear] $10,000 -> ${bh['equity_maker_usd']:,.2f} "
        f"(+{bh['return_pct']:,.1f}%, CAGR +{bh['cagr_maker_pct']:.1f}%, MaxDD {bh['max_dd_pct']:.2f}%, Liq={bh['n_liquidations']})",
        flush=True,
    )

    print("\n[2/3] Loading cached 15m & 1h USDM Perpetual archive and MacBook ML bundles...", flush=True)
    raw = json.loads(gzip.decompress(PERP_15M_1H_GZ.read_bytes()).decode("utf-8"))
    frames_1h = _hydrate_perp_frames(raw["perp_1h"], raw["funding"], bar_seconds=3600)
    frames_15m = _hydrate_perp_frames(raw["perp_15m"], raw["funding"], bar_seconds=900, spot_map=raw.get("spot_15m"))

    ptr_1h = json.loads((PERP_WEIGHTS_DIR / "PERP_15P_1h/.active.json").read_text(encoding="utf-8"))
    b_1h = PortablePerpMLBundle.load(PERP_WEIGHTS_DIR / ptr_1h["bundle_relpath"])

    val_1h_bars, val_1h_probs, ho_1h_bars, ho_1h_probs = {}, {}, {}, {}
    for sym, df in sorted(frames_1h.items()):
        X = build_perp_intraday_features(frames_1h, sym, bar_seconds=3600)
        p_up, _ = b_1h.predict_proba_and_expected_pct(X)
        n = len(df)
        i_tr, i_val = int(n * 0.65), int(n * 0.80)
        val_1h_bars[sym] = df.iloc[i_tr:i_val].reset_index(drop=True)
        val_1h_probs[sym] = p_up[i_tr:i_val]
        ho_1h_bars[sym] = df.iloc[i_val:].reset_index(drop=True)
        ho_1h_probs[sym] = p_up[i_val:]

    val_15_bars, val_15_probs, ho_15_bars, ho_15_probs = {}, {}, {}, {}
    for sym, df in sorted(frames_15m.items()):
        ptr_s = json.loads((PERP_WEIGHTS_DIR / f"{sym}_PERP_15m/.active.json").read_text(encoding="utf-8"))
        b_s = PortablePerpMLBundle.load(PERP_WEIGHTS_DIR / ptr_s["bundle_relpath"])
        X = build_perp_intraday_features(frames_15m, sym, bar_seconds=900)
        p_up, _ = b_s.predict_proba_and_expected_pct(X)
        n = len(df)
        i_tr, i_val = int(n * 0.65), int(n * 0.80)
        val_15_bars[sym] = df.iloc[i_tr:i_val].reset_index(drop=True)
        val_15_probs[sym] = p_up[i_tr:i_val]
        ho_15_bars[sym] = df.iloc[i_val:].reset_index(drop=True)
        ho_15_probs[sym] = p_up[i_val:]

    print("\n[3/3] Evaluating Isolated 20x / 50x Snipers vs Unprotected 50x Retail Gambler on untouched 20% Holdout...", flush=True)
    cfg20_1h, ed20_1h, val20_1h_meta = _select_edge_on_validation(val_1h_bars, val_1h_probs, bar_seconds=3600, base_cfg=SNIPER_20X_CONFIG)
    cfg20_15, ed20_15, val20_15_meta = _select_edge_on_validation(val_15_bars, val_15_probs, bar_seconds=900, base_cfg=SNIPER_20X_CONFIG)
    cfg50_15, ed50_15, val50_15_meta = _select_edge_on_validation(
        val_15_bars, val_15_probs, bar_seconds=900, base_cfg=SNIPER_50X_CONFIG,
        candidates=(0.040, 0.048, 0.056, 0.065, 0.075),
    )

    ho_20x_1h = simulate_sniper_on_historical_bars(ho_1h_bars, ho_1h_probs, bar_seconds=3600, cfg=cfg20_1h)
    ho_20x_15m = simulate_sniper_on_historical_bars(ho_15_bars, ho_15_probs, bar_seconds=900, cfg=cfg20_15)
    ho_50x_15m = simulate_sniper_on_historical_bars(ho_15_bars, ho_15_probs, bar_seconds=900, cfg=cfg50_15)
    ho_gambler_50x_1h = simulate_sniper_on_historical_bars(ho_1h_bars, ho_1h_probs, bar_seconds=3600, cfg=GAMBLER_50X_NO_SL_CONFIG)
    ho_gambler_50x_15m = simulate_sniper_on_historical_bars(ho_15_bars, ho_15_probs, bar_seconds=900, cfg=GAMBLER_50X_NO_SL_CONFIG)

    for tag, r in (
        (f"sniper_20x_1h (val_edge={ed20_1h:.3f}, ~6m OOS)", ho_20x_1h),
        (f"sniper_20x_15m (val_edge={ed20_15:.3f}, ~2.4m OOS)", ho_20x_15m),
        (f"sniper_50x_15m (val_edge={ed50_15:.3f}, ~2.4m OOS)", ho_50x_15m),
        ("gambler_50x_no_sl_1h (Unprotected Retail, ~6m OOS)", ho_gambler_50x_1h),
        ("gambler_50x_no_sl_15m (Unprotected Retail, ~2.4m OOS)", ho_gambler_50x_15m),
    ):
        print(
            f"  [{tag:50s}] $10k -> ${r['final_equity_usd']:9,.2f} ({r['total_return_pct']:+6.2f}%) | "
            f"DD={r['max_dd_pct']:6.2f}% | Trades={r['n_trades']:4d} | WR={r['win_rate_pct']:5.1f}% | "
            f"PF={r['profit_factor']:.2f} | TP={r['n_take_profit']} SL={r['n_stop_loss']} LIQ={r['n_liquidations']}",
            flush=True,
        )

    validation_results = {
        "sniper_20x_1h": val20_1h_meta.get("selected_result") or {},
        "sniper_20x_15m": val20_15_meta.get("selected_result") or {},
        "sniper_50x_15m": val50_15_meta.get("selected_result") or {},
    }
    deployment_gate = deployment_eligibility_gate({
        "sniper_20x_1h": ho_20x_1h,
        "sniper_20x_15m": ho_20x_15m,
        "sniper_50x_15m": ho_50x_15m,
    }, validation_results=validation_results)
    deployment_gate["deployment_eligible"] = False
    deployment_gate["reasons"].append("v5_cross_10x_replay_realism_review_required")
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluated_on": "MacBook-AppleSilicon-Local",
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "validation_selected_edges": {
            "sniper_20x_1h": ed20_1h,
            "sniper_20x_15m": ed20_15,
            "sniper_50x_15m": ed50_15,
        },
        "validation_selection": {
            "sniper_20x_1h": val20_1h_meta,
            "sniper_20x_15m": val20_15_meta,
            "sniper_50x_15m": val50_15_meta,
        },
        "deployment_eligibility": deployment_gate,
        "v5_cross_10x": {**v5_10x, "status": "deprecated_stress_benchmark"},
        "v52_guarded": v52,
        "isolated_snipers_holdout": {
            "sniper_20x_1h": ho_20x_1h,
            "sniper_20x_15m": ho_20x_15m,
            "sniper_50x_15m": ho_50x_15m,
        },
        "unprotected_retail_50x_benchmark": {
            "gambler_50x_no_sl_1h": ho_gambler_50x_1h,
            "gambler_50x_no_sl_15m": ho_gambler_50x_15m,
        },
    }
    raw_json = json.dumps(report, indent=2, sort_keys=True)
    report["report_sha256"] = hashlib.sha256(raw_json.encode("utf-8")).hexdigest()
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\nSaved OOS stress-test report ({report['elapsed_seconds']}s) -> {REPORT_OUT}", flush=True)


if __name__ == "__main__":
    main()
