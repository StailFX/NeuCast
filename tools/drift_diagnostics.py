"""Time-stability check — does model accuracy drift across the test fold?

The standard ``run_prediction`` reports one MAPE / dir_acc over the
full test fold. If the fold spans ~6-12 months, that single number
hides whether the model degrades over time (the typical signature of
**concept drift** — distribution shift between train and inference).

What this script does
=====================

For each ticker:

1. Run the pipeline, extract test-fold (y_act, y_pred).
2. Split test fold into N (default 4) equal time-windows.
3. Compute MAPE + dir_acc per window.
4. Fit a linear trend over per-window MAPE → slope = MAPE drift
   per window. Positive slope = the model degrades over time.
5. Bootstrap p-value on the trend (is the slope significant?).

Plus an aggregate by asset class: "crypto drifts +0.3%/window with
p=0.02 → retrain more often"; "equity is flat (no drift)".

Run
===

::

    python -m tools.drift_diagnostics \\
        --since-days 1500 --days-ahead 30 \\
        --n-windows 4 \\
        --out docs/diploma/experiments/drift_diagnostics.json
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

from tools.run_extended_experiments import TICKERS

logger = logging.getLogger("drift_diagnostics")


def _linear_trend(y: np.ndarray, n_perm: int = 2000):
    """OLS slope + permutation p-value (2-sided) for x = 0..n-1."""
    n = len(y)
    if n < 3:
        return {"slope": None, "intercept": None, "p_value": None}
    x = np.arange(n, dtype=np.float64)
    sx = x - x.mean()
    sy = y - y.mean()
    denom = float((sx ** 2).sum())
    if denom < 1e-12:
        return {"slope": 0.0, "intercept": float(y.mean()), "p_value": 1.0}
    slope = float((sx * sy).sum() / denom)
    intercept = float(y.mean() - slope * x.mean())

    # Permutation: shuffle y, recompute slope, count |slope_perm| >= |slope|.
    rng = np.random.default_rng(seed=21)
    perm_slopes = np.empty(n_perm, dtype=np.float64)
    for i in range(n_perm):
        y_perm = rng.permutation(y)
        sy_p = y_perm - y_perm.mean()
        perm_slopes[i] = (sx * sy_p).sum() / denom
    p_value = float((np.abs(perm_slopes) >= abs(slope)).mean())

    return {"slope": round(slope, 6),
            "intercept": round(intercept, 4),
            "p_value": round(p_value, 4)}


def _mape(y_t, y_p):
    denom = np.where(np.abs(y_t) > 1e-12, y_t, 1e-12)
    return float(np.mean(np.abs((y_t - y_p) / denom)) * 100.0)


def _dir_acc(y_t, y_p):
    if len(y_t) < 2:
        return None
    dy_t = np.sign(np.diff(y_t))
    dy_p = np.sign(np.diff(y_p))
    return float(np.mean(dy_t == dy_p) * 100.0)


def _run_ticker(ticker, asset, asset_class, start_date, end_date,
                days_ahead, n_windows):
    from app.prediction import fetch_and_preprocess, run_prediction

    t0 = time.monotonic()
    out = {"ticker": ticker, "asset": asset, "asset_class": asset_class}
    try:
        df = fetch_and_preprocess(ticker, start_date, end_date)
        if df is None or len(df) < 200:
            return {**out, "ok": False, "reason": "no_data"}
        res = run_prediction(
            df, days_ahead=int(days_ahead),
            sentiment_score=0.0, use_foundation=False,
        )
    except Exception as exc:
        return {**out, "ok": False, "reason": str(exc)}

    y_act = np.asarray(res["y_act"], dtype=np.float64)
    y_pred = np.asarray(res["y_pred"], dtype=np.float64)
    train_size = int(res["train_size"])
    y_act_test = y_act[train_size:]
    y_pred_test = y_pred[train_size:]
    L = min(len(y_act_test), len(y_pred_test))
    y_act_test = y_act_test[:L]
    y_pred_test = y_pred_test[:L]

    if L < n_windows * 5:
        return {**out, "ok": False,
                "reason": f"test_fold_too_small ({L}<{n_windows*5})"}

    # Split into n_windows equal slices.
    edges = np.linspace(0, L, n_windows + 1).astype(int)
    windows = []
    for w in range(n_windows):
        lo, hi = edges[w], edges[w + 1]
        yt = y_act_test[lo:hi]
        yp = y_pred_test[lo:hi]
        windows.append({
            "window": w,
            "lo_idx": int(lo),
            "hi_idx": int(hi),
            "n": int(hi - lo),
            "mape": round(_mape(yt, yp), 4),
            "dir_acc": (round(_dir_acc(yt, yp), 2)
                        if _dir_acc(yt, yp) is not None else None),
        })

    mapes = np.array([w["mape"] for w in windows])
    diracs = np.array([w["dir_acc"] for w in windows
                       if w["dir_acc"] is not None])
    trend_mape = _linear_trend(mapes)
    trend_dir = _linear_trend(diracs) if len(diracs) >= 3 else None

    out.update({
        "ok": True,
        "n_test": int(L),
        "n_windows": int(n_windows),
        "overall_mape": float(res["mape"]),
        "overall_dir_acc": float(res["dir_acc"]),
        "windows": windows,
        "trend_mape": trend_mape,
        "trend_dir_acc": trend_dir,
        "mape_first_vs_last": round(float(mapes[-1] - mapes[0]), 4),
        "elapsed_seconds": round(time.monotonic() - t0, 1),
    })
    return out


def _class_aggregate(rows):
    by_class: dict = {}
    for r in rows:
        if not r.get("ok"):
            continue
        by_class.setdefault(r["asset_class"], []).append(r)

    out: dict = {}
    for cls, rs in sorted(by_class.items()):
        slopes_m = [r["trend_mape"]["slope"] for r in rs
                    if r["trend_mape"]["slope"] is not None]
        p_values_m = [r["trend_mape"]["p_value"] for r in rs
                      if r["trend_mape"]["p_value"] is not None]
        last_first = [r["mape_first_vs_last"] for r in rs]
        if not slopes_m:
            out[cls] = {"n": 0}
            continue
        n_sig = sum(1 for p in p_values_m if p < 0.05)
        out[cls] = {
            "n_tickers": len(slopes_m),
            "mean_mape_slope": round(float(np.mean(slopes_m)), 4),
            "median_mape_slope": round(float(np.median(slopes_m)), 4),
            "n_significant_drift_p005": int(n_sig),
            "mean_first_vs_last_mape": round(float(np.mean(last_first)), 4),
            "verdict": (
                "stable" if abs(float(np.mean(slopes_m))) < 0.05 else
                "drifting up (degrading)" if float(np.mean(slopes_m)) > 0 else
                "drifting down (improving)"
            ),
        }
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--since-days", type=int, default=1500)
    p.add_argument("--days-ahead", type=int, default=30)
    p.add_argument("--n-windows", type=int, default=4)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--out",
                   default="docs/diploma/experiments/drift_diagnostics.json")
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)

    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stdout,
    )

    end_date = datetime.utcnow().date()
    start_date = end_date - timedelta(days=int(args.since_days))
    tickers = TICKERS[:args.limit] if args.limit else TICKERS

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    logger.info("drift diagnostics: %d tickers, %d windows",
                len(tickers), args.n_windows)

    rows = []
    for i, (t, asset, cls) in enumerate(tickers, 1):
        logger.info("[%d/%d] %s", i, len(tickers), t)
        row = _run_ticker(t, asset, cls,
                          str(start_date), str(end_date),
                          int(args.days_ahead), int(args.n_windows))
        rows.append(row)
        if row.get("ok"):
            tm = row["trend_mape"]
            logger.info(
                "  windows MAPE: %s · slope=%+.4f%%/win (p=%.3f)",
                [w["mape"] for w in row["windows"]],
                tm.get("slope", 0), tm.get("p_value", 1),
            )
        else:
            logger.warning("  failed: %s", row.get("reason"))

    by_class = _class_aggregate(rows)

    Path(args.out).write_text(json.dumps({
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "window_start": str(start_date),
        "window_end": str(end_date),
        "n_windows": int(args.n_windows),
        "rows": rows,
        "by_class": by_class,
    }, indent=2, ensure_ascii=False))
    logger.info("wrote %s", args.out)

    print()
    print(f"Drift по классам (slope = ΔMAPE на одно окно из {args.n_windows})")
    print()
    print("| Класс | n | Средний slope MAPE | Mediana slope | "
          "Значимы (p<0.05) | Δ MAPE first→last | Вердикт |")
    print("|-------|---|---------------------|----------------|"
          "------------------|--------------------|---------|")
    for cls, agg in by_class.items():
        if agg.get("n_tickers", 0) == 0:
            print(f"| {cls} | 0 | — | — | — | — | no data |")
            continue
        print(
            f"| {cls} | {agg['n_tickers']} | "
            f"{agg['mean_mape_slope']:+.4f}%/win | "
            f"{agg['median_mape_slope']:+.4f}%/win | "
            f"{agg['n_significant_drift_p005']} | "
            f"{agg['mean_first_vs_last_mape']:+.4f}% | {agg['verdict']} |"
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
