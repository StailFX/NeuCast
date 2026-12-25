"""Per-regime breakdown of model accuracy on test fold.

``app.prediction.preprocess`` already attaches a ``Regime`` column to
the DataFrame (HMM-based, 3 classes: 0=calm, 1=normal, 2=crisis, sorted
by volatility). This script:

1. Runs the full pipeline on each ticker.
2. Slices the test fold by regime value at each timestep.
3. Computes per-regime MAPE / dir_acc / hit-rate / n_samples.
4. Builds the regime transition matrix (how often regime t→t+1
   transitions).
5. Aggregates by asset class — "Crypto bull-regime dir_acc =",
   "Equities sideways dir_acc =", etc.

What it tells you
=================

If the model has dir_acc 56% globally but 62% in calm + 48% in crisis,
then ensemble weights for the crisis regime are wrong. The regime-NNLS
already runs per-regime; this script makes the per-regime metrics
visible so you can sanity-check.

Run
===

::

    python -m tools.regime_analysis \\
        --since-days 1500 --days-ahead 30 \\
        --out docs/diploma/experiments/regime_breakdown.json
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

logger = logging.getLogger("regime_analysis")


REGIME_LABELS = {0: "calm", 1: "normal", 2: "crisis"}


def _transition_matrix(regimes: np.ndarray, n_regimes: int = 3) -> np.ndarray:
    """3×3 transition matrix: M[i][j] = P(regime t+1 = j | regime t = i)."""
    m = np.zeros((n_regimes, n_regimes), dtype=np.float64)
    for t in range(len(regimes) - 1):
        i = int(regimes[t])
        j = int(regimes[t + 1])
        if 0 <= i < n_regimes and 0 <= j < n_regimes:
            m[i, j] += 1.0
    row_sums = m.sum(axis=1, keepdims=True)
    return np.where(row_sums > 0, m / row_sums, 0.0)


def _run_ticker(ticker, asset, asset_class, start_date, end_date, days_ahead):
    from app.prediction import fetch_and_preprocess, run_prediction, SEQ_LEN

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

    # Regime column is in df at original indexing. After preprocess, df starts
    # at row SEQ_LEN of original price series. Match to test fold timing.
    regimes_full = df["Regime"].values  # length = full df
    # Test fold in y_act/y_pred starts at train_size; corresponds to df row
    # SEQ_LEN + train_size. (y_act has length n_total - SEQ_LEN.)
    regime_test = regimes_full[SEQ_LEN + train_size:
                               SEQ_LEN + train_size + len(y_act[train_size:])]
    y_act_test = y_act[train_size:]
    y_pred_test = y_pred[train_size:]

    L = min(len(regime_test), len(y_act_test), len(y_pred_test))
    regime_test = regime_test[:L].astype(int)
    y_act_test = y_act_test[:L]
    y_pred_test = y_pred_test[:L]

    # ── Per-regime metrics ─────────────────────────────────────
    by_regime: dict = {}
    for r in (0, 1, 2):
        mask = regime_test == r
        n = int(mask.sum())
        if n < 5:
            by_regime[REGIME_LABELS[r]] = {"n": n}
            continue
        yt = y_act_test[mask]
        yp = y_pred_test[mask]
        denom = np.where(np.abs(yt) > 1e-12, yt, 1e-12)
        mape = float(np.mean(np.abs((yt - yp) / denom)) * 100.0)
        # Directional accuracy within regime: compare consecutive moves
        # *that fall inside this regime*. Need at least 2 points.
        idx = np.where(mask)[0]
        consec = idx[np.where(np.diff(idx) == 1)[0]]  # pairs (t, t+1) both in regime
        if len(consec) < 5:
            dir_acc = None
        else:
            dy_true = np.sign(y_act_test[consec + 1] - y_act_test[consec])
            dy_pred = np.sign(y_pred_test[consec + 1] - y_pred_test[consec])
            dir_acc = float(np.mean(dy_true == dy_pred) * 100.0)
        by_regime[REGIME_LABELS[r]] = {
            "n": n,
            "mape": round(mape, 4),
            "dir_acc": (round(dir_acc, 2) if dir_acc is not None else None),
        }

    # ── Transition matrix on test fold ────────────────────────
    trans = _transition_matrix(regime_test)

    return {
        **out, "ok": True,
        "n_test": int(L),
        "mape_overall": float(res["mape"]),
        "dir_acc_overall": float(res["dir_acc"]),
        "by_regime": by_regime,
        "regime_distribution": {
            REGIME_LABELS[r]: int((regime_test == r).sum())
            for r in (0, 1, 2)
        },
        "transition_matrix": trans.round(4).tolist(),
        "elapsed_seconds": round(time.monotonic() - t0, 1),
    }


def _class_aggregate(rows):
    """Aggregate per-regime metrics across tickers in same asset class."""
    by_class: dict = {}
    for r in rows:
        if not r.get("ok"):
            continue
        cls = r["asset_class"]
        by_class.setdefault(cls, {"calm": [], "normal": [], "crisis": []})
        for reg_lbl in ("calm", "normal", "crisis"):
            reg = r["by_regime"].get(reg_lbl, {})
            if reg.get("mape") is not None and reg.get("dir_acc") is not None:
                by_class[cls][reg_lbl].append(
                    (reg["mape"], reg["dir_acc"], reg["n"])
                )

    summary: dict = {}
    for cls, regs in by_class.items():
        summary[cls] = {}
        for reg_lbl, vals in regs.items():
            if not vals:
                summary[cls][reg_lbl] = {"n_tickers": 0}
                continue
            mapes = np.array([v[0] for v in vals])
            diracs = np.array([v[1] for v in vals])
            total_n = sum(v[2] for v in vals)
            summary[cls][reg_lbl] = {
                "n_tickers": len(vals),
                "n_samples_total": int(total_n),
                "mean_mape": round(float(mapes.mean()), 4),
                "mean_dir_acc": round(float(diracs.mean()), 2),
            }
    return summary


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--since-days", type=int, default=1500)
    p.add_argument("--days-ahead", type=int, default=30)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--out",
                   default="docs/diploma/experiments/regime_breakdown.json")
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
    logger.info("regime analysis on %d tickers, window %s → %s",
                len(tickers), start_date, end_date)

    rows = []
    for i, (t, asset, cls) in enumerate(tickers, 1):
        logger.info("[%d/%d] %s (%s)", i, len(tickers), t, cls)
        row = _run_ticker(t, asset, cls, str(start_date),
                          str(end_date), int(args.days_ahead))
        rows.append(row)
        if row.get("ok"):
            br = row["by_regime"]
            logger.info(
                "  calm n=%s MAPE=%s%% dir=%s%% · normal n=%s MAPE=%s%% dir=%s%% · "
                "crisis n=%s MAPE=%s%% dir=%s%%",
                br.get("calm", {}).get("n", "—"),
                br.get("calm", {}).get("mape", "—"),
                br.get("calm", {}).get("dir_acc", "—"),
                br.get("normal", {}).get("n", "—"),
                br.get("normal", {}).get("mape", "—"),
                br.get("normal", {}).get("dir_acc", "—"),
                br.get("crisis", {}).get("n", "—"),
                br.get("crisis", {}).get("mape", "—"),
                br.get("crisis", {}).get("dir_acc", "—"),
            )
        else:
            logger.warning("  failed: %s", row.get("reason"))

    by_class = _class_aggregate(rows)
    Path(args.out).write_text(json.dumps({
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "window_start": str(start_date),
        "window_end": str(end_date),
        "since_days": int(args.since_days),
        "rows": rows,
        "by_class_x_regime": by_class,
    }, indent=2, ensure_ascii=False))
    logger.info("wrote %s", args.out)

    # ─── Markdown summary ───────────────────────────────────────
    print()
    print("Сводка по классам × режимам (средние по тикерам внутри класса)")
    print()
    print("| Класс | Calm dir_acc | Normal dir_acc | Crisis dir_acc | "
          "Calm MAPE | Normal MAPE | Crisis MAPE |")
    print("|-------|--------------|----------------|----------------|"
          "-----------|-------------|-------------|")
    for cls, regs in by_class.items():
        def _fmt(r, key):
            v = regs.get(r, {})
            if v.get("n_tickers", 0) == 0:
                return "—"
            return f"{v.get(key, '—')}"
        print(
            f"| {cls} | {_fmt('calm','mean_dir_acc')}% | "
            f"{_fmt('normal','mean_dir_acc')}% | {_fmt('crisis','mean_dir_acc')}% | "
            f"{_fmt('calm','mean_mape')}% | {_fmt('normal','mean_mape')}% | "
            f"{_fmt('crisis','mean_mape')}% |"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
