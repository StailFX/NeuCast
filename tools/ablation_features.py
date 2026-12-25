"""Feature-group ablation study.

The boosting branch in ``app.prediction`` uses ``MODEL_COLS`` (OHLCV +
moving averages) + ``BOOSTING_EXTRA_COLS`` (HAR-RV, cross-asset macro,
Kalman, Regime). MODEL_COLS are structural — TCN's pre-trained shape
depends on them so we can't disable any of those without breaking the
model. The ablation here targets ``BOOSTING_EXTRA_COLS`` grouped by
meaning:

  * **rv** — HAR-RV vol proxies (RV_1d, RV_5d, RV_22d)
  * **macro_vol** — VIX, VIX_term, HY_OAS (volatility-related macro)
  * **macro_econ** — DXY, SP500_ret, TNX, Yield_Curve (economic macro)
  * **kalman** — Kalman_trend, Kalman_dev (zero-lag trend)
  * **regime** — HMM regime label

"Disabling" a group means **replacing every value of those columns
with the training-fold mean** before calling ``run_prediction``. The
boosting branch still receives constant columns of the right shape,
so the model trains end-to-end — but the constant column carries zero
signal. ΔMAPE / Δdir_acc vs baseline = the group's contribution.

For each group we also report bootstrap CI on the delta (n=2000) so
significance can be assessed honestly.

Run
===

::

    python -m tools.ablation_features \\
        --since-days 1500 --days-ahead 30 \\
        --tickers BTC-USD,GC=F,SPY,AAPL,USO \\
        --out docs/diploma/experiments/ablation_features.json

By default uses 5 representative tickers (one per asset class) — ~2h
on a 4 vCPU machine, ~30 min on the 16-vCPU VM.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

logger = logging.getLogger("ablation_features")


# Feature groups — exhaustively cover BOOSTING_EXTRA_COLS.
FEATURE_GROUPS: dict[str, list[str]] = {
    "rv":         ["RV_1d", "RV_5d", "RV_22d"],
    "macro_vol":  ["VIX", "VIX_term", "HY_OAS"],
    "macro_econ": ["DXY", "SP500_ret", "TNX", "Yield_Curve"],
    "kalman":     ["Kalman_trend", "Kalman_dev"],
    "regime":     ["Regime"],
}


DEFAULT_TICKERS_FOR_ABLATION = [
    ("BTC-USD", "Биткоин", "Крипто"),
    ("GC=F",    "Золото (GC=F)", "Сырьё"),
    ("SPY",     "S&P 500 ETF",  "Индексы"),
    ("AAPL",    "Apple",         "Акции (Tech)"),
    ("USO",     "Нефть (USO)",   "Энергия"),
]


def _ablate_df(df, columns, train_split_idx):
    """Return a copy of df where `columns` are flattened to their
    training-fold mean (constant per column)."""
    import pandas as pd
    df2 = df.copy()
    for col in columns:
        if col in df2.columns:
            mean_val = float(df2[col].iloc[:train_split_idx].mean())
            df2[col] = mean_val
    return df2


def _run_one(ticker, asset, asset_class, start_date, end_date,
             days_ahead, ablate_columns: list[str] | None):
    from app.prediction import fetch_and_preprocess, run_prediction, TRAIN_RATIO

    t0 = time.monotonic()
    out: dict = {"ticker": ticker, "asset": asset, "asset_class": asset_class,
                 "ablation": ablate_columns or []}
    try:
        df = fetch_and_preprocess(ticker, start_date, end_date)
        if df is None or len(df) < 200:
            return {**out, "ok": False, "reason": "no_data"}
        if ablate_columns:
            split_idx = int(len(df) * TRAIN_RATIO)
            df = _ablate_df(df, ablate_columns, split_idx)
        res = run_prediction(
            df, days_ahead=int(days_ahead),
            sentiment_score=0.0, use_foundation=False,
        )
        return {
            **out, "ok": True,
            "mape": float(res.get("mape", 0)),
            "dir_acc": float(res.get("dir_acc", 0)),
            "r2": float(res.get("r2", 0)),
            "n_test": int(len(res.get("y_act", [])) - int(res.get("train_size", 0))),
            "elapsed_seconds": round(time.monotonic() - t0, 1),
        }
    except Exception as exc:
        return {**out, "ok": False, "reason": str(exc)}


def _bootstrap_delta_ci(
    deltas: np.ndarray, n_boot: int = 2000, alpha: float = 0.05,
) -> dict:
    """Percentile bootstrap CI on the mean delta across tickers."""
    if len(deltas) < 3:
        return {"mean": float(np.mean(deltas)) if len(deltas) else None,
                "ci_low": None, "ci_high": None, "n": len(deltas)}
    rng = np.random.default_rng(seed=11)
    n = len(deltas)
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = deltas[idx].mean(axis=1)
    return {
        "mean": round(float(deltas.mean()), 4),
        "ci_low": round(float(np.quantile(boot, alpha / 2)), 4),
        "ci_high": round(float(np.quantile(boot, 1 - alpha / 2)), 4),
        "n": int(n),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--since-days", type=int, default=1500)
    p.add_argument("--days-ahead", type=int, default=30)
    p.add_argument("--tickers", default=None,
                   help="comma-separated tickers (default: 5 cross-class)")
    p.add_argument("--out",
                   default="docs/diploma/experiments/ablation_features.json")
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)

    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stdout,
    )

    if args.tickers:
        # Minimal triples: pretty labels not critical here.
        tickers = [(t.strip(), t.strip(), "Custom")
                   for t in args.tickers.split(",") if t.strip()]
    else:
        tickers = DEFAULT_TICKERS_FOR_ABLATION

    end_date = datetime.utcnow().date()
    start_date = end_date - timedelta(days=int(args.since_days))

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    logger.info("ablation study: %d tickers × (baseline + %d groups) = %d runs",
                len(tickers), len(FEATURE_GROUPS),
                len(tickers) * (1 + len(FEATURE_GROUPS)))

    # ── 1. Baseline per ticker ──
    baseline_rows = []
    for i, (t, asset, cls) in enumerate(tickers, 1):
        logger.info("[baseline %d/%d] %s", i, len(tickers), t)
        row = _run_one(t, asset, cls, str(start_date), str(end_date),
                       int(args.days_ahead), ablate_columns=None)
        baseline_rows.append(row)
        if row.get("ok"):
            logger.info("  baseline: MAPE=%.2f%% dir_acc=%.1f%%",
                        row["mape"], row["dir_acc"])
        else:
            logger.warning("  baseline failed: %s", row.get("reason"))

    # Map ticker → baseline for delta computation.
    baseline_by_ticker = {r["ticker"]: r for r in baseline_rows if r.get("ok")}

    # ── 2. For each group: ablated runs per ticker ──
    group_rows: dict[str, list[dict]] = {g: [] for g in FEATURE_GROUPS}
    for group_name, cols in FEATURE_GROUPS.items():
        for i, (t, asset, cls) in enumerate(tickers, 1):
            if t not in baseline_by_ticker:
                continue
            logger.info("[ablate %s %d/%d] %s (drop %s)",
                        group_name, i, len(tickers), t, ",".join(cols))
            row = _run_one(t, asset, cls, str(start_date), str(end_date),
                           int(args.days_ahead), ablate_columns=cols)
            if row.get("ok"):
                base = baseline_by_ticker[t]
                row["delta_mape"] = round(row["mape"] - base["mape"], 4)
                row["delta_dir_acc"] = round(row["dir_acc"] - base["dir_acc"], 4)
                logger.info(
                    "  MAPE=%.2f%% (Δ%+.3f%%) dir_acc=%.1f%% (Δ%+.2f%%)",
                    row["mape"], row["delta_mape"],
                    row["dir_acc"], row["delta_dir_acc"],
                )
            else:
                logger.warning("  failed: %s", row.get("reason"))
            group_rows[group_name].append(row)

    # ── 3. Aggregate group impact with bootstrap CI ──
    group_summary: dict = {}
    for group_name, rows in group_rows.items():
        ok = [r for r in rows if r.get("ok") and "delta_mape" in r]
        if not ok:
            group_summary[group_name] = {"n": 0}
            continue
        d_mape = np.array([r["delta_mape"] for r in ok])
        d_dir = np.array([r["delta_dir_acc"] for r in ok])
        group_summary[group_name] = {
            "columns_ablated": FEATURE_GROUPS[group_name],
            "n_tickers": len(ok),
            "delta_mape": _bootstrap_delta_ci(d_mape),
            "delta_dir_acc": _bootstrap_delta_ci(d_dir),
            "verdict": _verdict_for(d_mape, d_dir),
        }

    final = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "window_start": str(start_date),
        "window_end": str(end_date),
        "tickers": [t[0] for t in tickers],
        "baseline_rows": baseline_rows,
        "group_rows": group_rows,
        "group_summary": group_summary,
    }
    Path(args.out).write_text(json.dumps(final, indent=2, ensure_ascii=False))
    logger.info("wrote %s", args.out)

    # ─── Markdown summary ─────────────────────────────────
    print()
    print("Feature-group ablation — вклад каждой группы (по mean delta vs baseline)")
    print()
    print("| Группа | Колонки | n | ΔMAPE [95% CI] | Δdir_acc [95% CI] | Вердикт |")
    print("|--------|---------|---|-----------------|--------------------|---------|")
    for group_name, agg in group_summary.items():
        if agg.get("n_tickers", 0) == 0:
            print(f"| {group_name} | — | 0 | — | — | no data |")
            continue
        dm = agg["delta_mape"]
        dd = agg["delta_dir_acc"]
        cols = ",".join(agg["columns_ablated"])
        print(
            f"| {group_name} | {cols} | {agg['n_tickers']} | "
            f"{dm['mean']:+.3f} [{dm.get('ci_low','—')}, {dm.get('ci_high','—')}] | "
            f"{dd['mean']:+.2f} [{dd.get('ci_low','—')}, {dd.get('ci_high','—')}] | "
            f"{agg['verdict']} |"
        )

    return 0


def _verdict_for(delta_mape, delta_dir_acc) -> str:
    """Quick verdict on group importance."""
    # Positive ΔMAPE = without group, MAPE got worse = group helped.
    # Positive Δdir_acc = without group, dir_acc went up = group HURT.
    helps_mape = float(delta_mape.mean()) > 0.05
    hurts_dir = float(delta_dir_acc.mean()) > 0.5
    helps_dir = float(delta_dir_acc.mean()) < -0.5
    if helps_mape and helps_dir:
        return "strong contributor"
    if helps_mape:
        return "helps MAPE"
    if helps_dir:
        return "helps dir_acc"
    if hurts_dir:
        return "noise (drop it)"
    return "neutral"


if __name__ == "__main__":
    sys.exit(main())
