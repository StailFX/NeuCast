"""Empirical calibration check for the model's conformal intervals.

The diploma quotes 90% conformal bands (``future_p5``…``future_p95``)
on future forecasts. The question is whether those bands are actually
calibrated — does the (p5, p95) interval really cover 90% of true
values on out-of-sample data?

Methodology (honest split)
==========================

Naive check (compute residual quantiles on the test fold then check
coverage on the same fold) is circular — by construction coverage ≈
90%. To get an honest answer we split the test fold in two:

1. **Early half** — compute q05 / q95 of residuals
   ``e_t = y_act_t − y_pred_t`` here.
2. **Late half** — for each step, build the interval
   ``[y_pred_t + q05, y_pred_t + q95]`` using the early-half quantiles
   and ask: does the actual value fall inside?

Coverage rate on the late half is the honest estimate of how well the
model's conformal bands generalize.

Output per ticker
=================

* point estimate of empirical 90% coverage
* signed gap to nominal 90% (positive = under-covers, negative = over)
* binomial-test p-value against H0: coverage = 0.9
* per-class aggregation

If a class systematically under-covers (e.g. crypto), it means the
conformal residual distribution shifts across regimes — the diploma
discussion can frame this as motivation for regime-aware quantile heads.

Run
===

::

    python -m tools.calibration_check \\
        --since-days 1500 --days-ahead 30 \\
        --nominal 0.9 \\
        --out docs/diploma/experiments/calibration_coverage.json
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

logger = logging.getLogger("calibration_check")


def _binom_two_sided_p(k: int, n: int, p0: float) -> float:
    """Two-sided binomial test against H0: P=p0.

    Returns the prob of an outcome at least as extreme as k successes
    out of n. scipy.stats.binom_test is deprecated; reimplement small.
    """
    if n == 0:
        return 1.0
    from math import comb
    # Probability under H0 of each k.
    probs = np.array([comb(n, kk) * (p0 ** kk) * ((1 - p0) ** (n - kk))
                      for kk in range(n + 1)])
    p_obs = probs[k]
    # Sum probabilities ≤ observed.
    return float(probs[probs <= p_obs + 1e-12].sum())


def _run_ticker(ticker, asset, asset_class, start_date, end_date,
                days_ahead, nominal: float):
    from app.prediction import fetch_and_preprocess, run_prediction

    t0 = time.monotonic()
    out: dict = {"ticker": ticker, "asset": asset, "asset_class": asset_class}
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

    if L < 30:
        return {**out, "ok": False, "reason": f"test_fold_too_small ({L})"}

    # ── Honest split: calibrate on early half, check on late half ──
    split = L // 2
    resid_early = y_act_test[:split] - y_pred_test[:split]
    alpha = (1.0 - nominal) / 2.0      # 0.05 for nominal=0.9
    q_lo = float(np.quantile(resid_early, alpha))
    q_hi = float(np.quantile(resid_early, 1.0 - alpha))

    yt_late = y_act_test[split:]
    yp_late = y_pred_test[split:]
    ci_lo = yp_late + q_lo
    ci_hi = yp_late + q_hi
    inside = ((yt_late >= ci_lo) & (yt_late <= ci_hi)).astype(np.int64)
    n_late = int(len(inside))
    k_covered = int(inside.sum())
    coverage = k_covered / n_late if n_late > 0 else None

    p_value = _binom_two_sided_p(k_covered, n_late, nominal) if n_late > 0 else None

    return {
        **out,
        "ok": True,
        "n_test_total": int(L),
        "n_calibration_early": int(split),
        "n_check_late": int(n_late),
        "nominal_coverage": nominal,
        "empirical_coverage": (round(coverage, 4) if coverage is not None else None),
        "coverage_gap": (round(coverage - nominal, 4) if coverage is not None else None),
        "binom_p_value": (round(p_value, 6) if p_value is not None else None),
        "q_lo": round(q_lo, 4),
        "q_hi": round(q_hi, 4),
        "ci_width_mean": round(float(np.mean(ci_hi - ci_lo)), 4),
        "miscalibrated_at_005": bool(p_value is not None and p_value < 0.05),
        "elapsed_seconds": round(time.monotonic() - t0, 1),
    }


def _class_aggregate(rows, nominal: float):
    by_class: dict = {}
    for r in rows:
        if not r.get("ok") or r.get("empirical_coverage") is None:
            continue
        by_class.setdefault(r["asset_class"], []).append(r)

    out: dict = {}
    for cls, rs in sorted(by_class.items()):
        covs = np.array([r["empirical_coverage"] for r in rs])
        gaps = covs - nominal
        n_mis = sum(1 for r in rs if r.get("miscalibrated_at_005"))
        out[cls] = {
            "n_tickers": len(rs),
            "mean_coverage": round(float(covs.mean()), 4),
            "mean_gap": round(float(gaps.mean()), 4),
            "n_miscalibrated_a005": int(n_mis),
            "verdict": (
                "well-calibrated" if abs(float(gaps.mean())) < 0.03 else
                "under-covered" if float(gaps.mean()) < 0 else "over-covered"
            ),
        }
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--since-days", type=int, default=1500)
    p.add_argument("--days-ahead", type=int, default=30)
    p.add_argument("--nominal", type=float, default=0.9)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--out",
                   default="docs/diploma/experiments/calibration_coverage.json")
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
    logger.info("calibration check on %d tickers, nominal=%.2f",
                len(tickers), args.nominal)

    rows = []
    for i, (t, asset, cls) in enumerate(tickers, 1):
        logger.info("[%d/%d] %s (%s)", i, len(tickers), t, cls)
        row = _run_ticker(t, asset, cls,
                          str(start_date), str(end_date),
                          int(args.days_ahead), float(args.nominal))
        rows.append(row)
        if row.get("ok"):
            logger.info(
                "  coverage=%.3f (nominal %.2f, gap %+.3f) p=%s mis@0.05=%s",
                row["empirical_coverage"], row["nominal_coverage"],
                row["coverage_gap"], row["binom_p_value"],
                row["miscalibrated_at_005"],
            )
        else:
            logger.warning("  failed: %s", row.get("reason"))

    by_class = _class_aggregate(rows, float(args.nominal))

    Path(args.out).write_text(json.dumps({
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "nominal_coverage": args.nominal,
        "window_start": str(start_date),
        "window_end": str(end_date),
        "rows": rows,
        "by_class": by_class,
    }, indent=2, ensure_ascii=False))
    logger.info("wrote %s", args.out)

    print()
    print(f"Калибровка conformal-интервалов (номинальное покрытие {args.nominal:.0%})")
    print()
    print("| Класс | Тикеров | Среднее покрытие | Смещение | Сломаны @ α=0.05 | Вердикт |")
    print("|-------|---------|------------------|----------|------------------|---------|")
    for cls, agg in by_class.items():
        print(
            f"| {cls} | {agg['n_tickers']} | {agg['mean_coverage']:.3f} | "
            f"{agg['mean_gap']:+.3f} | {agg['n_miscalibrated_a005']} | {agg['verdict']} |"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
