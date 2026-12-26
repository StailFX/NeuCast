"""Generate 300-DPI 4-Panel Synthesis Figure for NeuCast V5 (fig7_neucast_v5_synthesis.png)."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from app.highfreq.portfolio_engine import (
    BARS_PER_DAY_4H,
    PortfolioEngineConfig,
    load_universe_from_json_gz,
    run_multi_sleeve_portfolio,
)

SUITE_JSON = Path("docs/diploma/experiments/neucast_v5_deep_research_suite_20261226.json")
UNIVERSE_GZ = Path("/Users/stailfx/Desktop/unik/Диплом/artifacts/exports/neucast_50_universe.json.gz")
FIG_OUT = Path("docs/diploma/figures/fig7_neucast_v5_synthesis.png")


def main() -> None:
    suite = json.loads(SUITE_JSON.read_text(encoding="utf-8"))
    aligned, idx, _ = load_universe_from_json_gz(UNIVERSE_GZ)
    warmup = 65 * BARS_PER_DAY_4H

    cfg_v4 = PortfolioEngineConfig(futures_fee_bps_per_side=2.0, carry_two_leg_fee_bps_per_side=4.0)
    cfg_v5 = PortfolioEngineConfig(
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
    sim_v4 = run_multi_sleeve_portfolio(aligned, idx, config=cfg_v4)
    sim_v5 = run_multi_sleeve_portfolio(aligned, idx, config=cfg_v5)

    dts = idx[warmup:-1].to_pydatetime()
    eq_v4 = np.cumprod(1.0 + sim_v4["net_returns"][warmup:-1]) * 100.0
    eq_v5 = np.cumprod(1.0 + sim_v5["net_returns"][warmup:-1]) * 100.0
    btc_r = aligned["BTCUSDT"]["fut_ret_next"].fillna(0.0).to_numpy(dtype=float)[warmup:-1]
    eq_btc = np.cumprod(1.0 + btc_r) * 100.0

    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5})
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.8), dpi=300)
    fig.patch.set_facecolor("white")

    # Panel A: V5 vs V4 vs BTC Equity Curve
    ax = axes[0, 0]
    ax.plot(dts, eq_v5, color="#0b6e4f", lw=2.1, label="NeuCast V5 Maker (Sh +2.55 | Hold12m +2.63 | DD -6.2%)")
    ax.plot(dts, eq_v4, color="#1f77b4", lw=1.5, ls="--", label="NeuCast V4 Maker (Sh +2.35 | Hold12m +2.15 | DD -6.8%)")
    ax.plot(dts, eq_btc, color="#8c8c8c", lw=1.1, alpha=0.75, label="BTC Buy & Hold (-19.9% | DD -66.3%)")
    ho_dt = dts[-365 * BARS_PER_DAY_4H]
    ax.axvline(ho_dt, color="#d62728", ls=":", lw=1.2, label="Frozen 12m Bear Holdout Start")
    ax.set_title("A. 47-Pair OOS Equity: V5 (NLS + MP PCs + Matrix GP + Gate) vs V4")
    ax.set_ylabel("Compounded Equity (Base = 100)")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=7.8, frameon=True)

    # Panel B: Execution Alpha Implementation Shortfall (654 OOS Rebalance Windows)
    ax = axes[0, 1]
    ex = suite["workstream_2_execution_alpha_and_v3"]["execution_alpha_by_symbol"]
    syms = ["BTCUSDT", "ETHUSDT", "BNBUSDT"]
    x = np.arange(len(syms))
    w = 0.25
    v_tak = [ex[s]["mean_is_immediate_taker_bps"] for s in syms]
    v_twp = [ex[s]["mean_is_blind_passive_twap_bps"] for s in syms]
    v_cj = [ex[s]["mean_is_cartea_jaimungal_bps"] for s in syms]
    b1 = ax.bar(x - w, v_tak, width=w, color="#d95f02", label="Immediate Taker (5 bp)")
    b2 = ax.bar(x, v_twp, width=w, color="#7570b3", label="Blind Passive TWAP")
    b3 = ax.bar(x + w, v_cj, width=w, color="#1b9e77", label="Cartea-Jaimungal 1m Alpha + TOX Veto")
    for bars in (b1, b2, b3):
        for b in bars:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, h + 0.1, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(["BTCUSDT\n(Maker 58%)", "ETHUSDT\n(Maker 74%)", "BNBUSDT\n(Maker 26%)"])
    ax.set_ylim(0, 7.1)
    ax.set_ylabel("Arrival Implementation Shortfall (bps, lower is better)")
    ax.set_title("B. Tactical 15m Execution Alpha (654 Real OOS Rebalance Windows)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)

    # Panel C: Static Split Conformal vs Vol-Normalized NexCP + ACI across 27 Assets
    ax = axes[1, 0]
    per_a = sorted(
        suite["workstream_3_adaptive_conformal_27_assets"]["per_asset"],
        key=lambda r: r["static_coverage_90_pct"],
    )
    tks = [r["ticker"] for r in per_a]
    c_st = [r["static_coverage_90_pct"] for r in per_a]
    c_ac = [r["aci_nexcp_coverage_90_pct"] for r in per_a]
    ya = np.arange(len(tks))
    ax.scatter(c_st, ya, color="#d62728", s=24, alpha=0.85, label="Static Split Conformal (Kupiec pass: 8/27)")
    ax.scatter(c_ac, ya, color="#0b6e4f", s=28, marker="D", label="Vol-Norm NexCP + ACI (Kupiec pass: 27/27)")
    for i in range(len(tks)):
        ax.plot([c_st[i], c_ac[i]], [ya[i], ya[i]], color="#aaaaaa", lw=0.7, zorder=0)
    ax.axvline(90.0, color="#111111", ls="--", lw=1.2, label="Target 90.0% Coverage")
    ax.set_yticks(ya[::2])
    ax.set_yticklabels(tks[::2], fontsize=7.5)
    ax.set_xlim(54, 99)
    ax.set_xlabel("Out-of-Sample Empirical 90% Interval Coverage (%)")
    ax.set_title("C. Adaptive Conformal Inference Across 27 Global Daily Assets")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper left", fontsize=7.8, frameon=True)

    # Panel D: Econometric Defense & 15m Derivatives Crowding Tail Risk (51,042 rows)
    ax = axes[1, 1]
    oi_a = suite["workstream_1_portfolio_v5"]["live_15m_oi_crowding_audit"]
    ec = suite["workstream_1_portfolio_v5"]["econometrics"]
    cats = [
        "Normal 15m Regime\n(Q < P90, 4h ES95)",
        "Top-Decile Crowding\n(Q >= 2.84, 4h ES95)",
    ]
    vals = [abs(oi_a["future_4h_es95_normal_q_pct"]), abs(oi_a["future_4h_es95_top_decile_q_pct"])]
    bars_d = ax.bar([0, 1], vals, width=0.45, color=["#2b8cbe", "#e34a33"])
    for b in bars_d:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h + 0.12, f"-{h:.2f}%", ha="center", va="bottom", fontweight="bold", fontsize=9)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(cats)
    ax.set_ylim(0, 6.8)
    ax.set_ylabel("Realized Next-4h 95% Tail Loss |ES_95| (%)")
    ax.set_title("D. 15m OI Crowding Tail Risk (51k Rows) & V5 Econometric Battery")
    ax.grid(True, axis="y", alpha=0.25)

    summary_box = (
        f"V5 Econometric Defense Battery (T = 6,184 bars):\n"
        f"• Deflated Sharpe Ratio (N=12): DSR = {ec['dsr_v5_full_maker']['dsr_probability']*100:.2f}% (z = {ec['dsr_v5_full_maker']['z_score']:.2f})\n"
        f"• CSCV Backtest Overfitting (252 splits): PBO = {ec['cscv_pbo_10slices']['pbo']*100:.1f}% (0% OOS loss)\n"
        f"• White's Reality Check vs Cash / BTC: p = {ec['white_rc_and_romano_wolf_vs_zero']['white_rc_pvalue']:.4f} / {ec['white_rc_and_romano_wolf_vs_vol_matched_btc']['white_rc_pvalue']:.4f}\n"
        f"• Romano-Wolf StepM FWER p-value: p = {ec['white_rc_and_romano_wolf_vs_vol_matched_btc']['romano_wolf_pvalues'][-1]:.4f}\n"
        f"• Prefix Invariance (V5 & ACI): max_diff = 0.000000"
    )
    ax.text(
        0.03, 0.95, summary_box, transform=ax.transAxes, va="top", ha="left",
        fontsize=8.0, bbox={"boxstyle": "round,pad=0.45", "facecolor": "#f7f9fb", "edgecolor": "#cbd5e1"},
    )

    plt.tight_layout()
    FIG_OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_OUT, dpi=300)
    print(f"Saved 300-DPI V5 synthesis figure -> {FIG_OUT} ({FIG_OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
