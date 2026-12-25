"""Significance check for the Optuna best-params trial.

The Optuna study reports a "best" trial, but if the top-1 trial's
objective is within run-to-run noise of trials #2-#10, then the "best"
parameter combination is statistically indistinguishable from the
runner-ups — picking it for production is cargo-culting noise.

What this script does
=====================

1. Reads the best params (and top-K) from Optuna study DB or
   ``best_params_v2.json``.
2. Runs the *best* combo N times with different ``TF_DETERMINISTIC_SEED``
   / numpy RNG seeds — this generates the run-to-run noise distribution.
3. Compares the SD of the objective over those N runs vs the gap to
   the top-K-th best trial.
4. Reports: stable / unstable verdict + multi-seed mean ± SD.

If ``noise_sd > top1_vs_topK_gap`` then top-1 is overfit to noise.
You should pick **whichever combo has lowest variance**, not lowest
mean.

CLI
===

::

    python -m tools.significance_test \\
        --study-name neucast_tcn_v2 \\
        --storage sqlite:///tools/optuna_studies/tcn_v2.db \\
        --n-seeds 5 \\
        --top-k 10 \\
        --tickers BTC-USD,GC=F,SPY \\
        --since-days 1500 --days-ahead 30 \\
        --out tools/optuna_studies/significance_report.json
"""
from __future__ import annotations

import argparse
import importlib
import json
import logging
import os
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

logger = logging.getLogger("significance_test")


def _normalized_objective(mape_pct, dir_acc_pct, mape_baseline=3.0, w_mape=0.5):
    """Same objective formula as optuna_search_tcn.py v2."""
    mape_score = mape_pct / mape_baseline
    dir_score = 2.0 * (0.5 - dir_acc_pct / 100.0)
    return float(w_mape * mape_score + (1.0 - w_mape) * dir_score)


def _reload_prediction():
    try:
        import tensorflow as tf
        tf.keras.backend.clear_session()
    except Exception:
        pass
    import app.prediction as _p
    importlib.reload(_p)
    return _p


def _run_one_seed(
    params: dict, tickers, start_date, end_date, days_ahead, seed,
) -> dict:
    """Apply params + seed, run all tickers, return per-ticker metrics + objective."""
    for k, v in params.items():
        os.environ[k] = str(v)
    os.environ["TCN_SNAPSHOT_ENABLED"] = (
        "0" if str(params.get("TCN_SNAPSHOT_LAST_N", "1")) == "0" else "1"
    )
    # Seed Python + numpy + TF — pieces of run_prediction read these.
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["TF_DETERMINISTIC_OPS"] = "1"
    np.random.seed(seed)
    try:
        import random
        random.seed(seed)
    except Exception:
        pass
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except Exception:
        pass

    prediction_mod = _reload_prediction()
    per_ticker = []
    for sym in tickers:
        t0 = time.monotonic()
        try:
            df = prediction_mod.fetch_and_preprocess(sym, start_date, end_date)
            if df is None or len(df) < 200:
                per_ticker.append({"ticker": sym, "ok": False, "reason": "no_data"})
                continue
            res = prediction_mod.run_prediction(
                df, days_ahead=int(days_ahead), sentiment_score=0.0,
                use_foundation=False,
            )
            per_ticker.append({
                "ticker": sym, "ok": True,
                "mape": float(res.get("mape", 0)),
                "dir_acc": float(res.get("dir_acc", 0)),
                "r2": float(res.get("r2", 0)),
                "elapsed_seconds": round(time.monotonic() - t0, 1),
            })
        except Exception as exc:
            per_ticker.append({"ticker": sym, "ok": False, "reason": str(exc)})

    ok = [r for r in per_ticker if r.get("ok")]
    if not ok:
        return {"seed": seed, "ok": False, "per_ticker": per_ticker}
    mean_mape = sum(r["mape"] for r in ok) / len(ok)
    mean_dir = sum(r["dir_acc"] for r in ok) / len(ok)
    return {
        "seed": seed, "ok": True,
        "mean_mape": round(mean_mape, 4),
        "mean_dir_acc": round(mean_dir, 4),
        "objective": round(_normalized_objective(mean_mape, mean_dir), 6),
        "per_ticker": per_ticker,
    }


def _top_k_objectives(study, k: int) -> list[float]:
    """Top-K trial objectives from study (ascending = best first)."""
    import optuna
    completed = [
        t for t in study.trials
        if t.state == optuna.trial.TrialState.COMPLETE
        and t.value is not None
    ]
    completed.sort(key=lambda t: t.value)
    return [float(t.value) for t in completed[:k]]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--study-name", default="neucast_tcn_v2")
    p.add_argument("--storage", default="sqlite:///tools/optuna_studies/tcn_v2.db")
    p.add_argument("--best-params-json", default=None,
                   help="alternative: read params from JSON instead of study DB")
    p.add_argument("--n-seeds", type=int, default=5)
    p.add_argument("--top-k", type=int, default=10)
    p.add_argument("--tickers", default="BTC-USD,GC=F,SPY")
    p.add_argument("--since-days", type=int, default=1500)
    p.add_argument("--days-ahead", type=int, default=30)
    p.add_argument("--out",
                   default="tools/optuna_studies/significance_report.json")
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)

    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stdout,
    )

    # ─── Load best params + top-K gap ────────────────────────────
    if args.best_params_json:
        params_blob = json.loads(Path(args.best_params_json).read_text())
        best_params = params_blob["best_params"]
        top_k_objs = None  # unknown without study
        best_obj_reported = params_blob.get("best_objective")
    else:
        import optuna
        study = optuna.load_study(study_name=args.study_name,
                                  storage=args.storage)
        best_params = study.best_trial.params
        top_k_objs = _top_k_objectives(study, args.top_k)
        best_obj_reported = float(study.best_value)

    logger.info("best params from study: %s", best_params)
    if top_k_objs:
        logger.info("top-%d objectives: %s (gap top1↔top%d = %.4f)",
                    args.top_k, [round(o, 4) for o in top_k_objs[:args.top_k]],
                    args.top_k,
                    top_k_objs[-1] - top_k_objs[0] if len(top_k_objs) > 1 else 0.0)

    # ─── Run N seeds with best params ────────────────────────────
    tickers = [t.strip() for t in args.tickers.split(",") if t.strip()]
    end_date = datetime.utcnow().date()
    start_date = end_date - timedelta(days=int(args.since_days))

    seed_results = []
    for i in range(args.n_seeds):
        seed = 1000 + i * 137
        logger.info("[%d/%d] seed=%d", i + 1, args.n_seeds, seed)
        r = _run_one_seed(
            best_params, tickers, str(start_date), str(end_date),
            int(args.days_ahead), seed,
        )
        seed_results.append(r)
        if r.get("ok"):
            logger.info("  obj=%.4f (MAPE=%.2f dir_acc=%.1f)",
                        r["objective"], r["mean_mape"], r["mean_dir_acc"])

    ok_runs = [r for r in seed_results if r.get("ok")]
    if not ok_runs:
        logger.error("no successful seed runs — cannot compute significance")
        return 1

    objs = np.array([r["objective"] for r in ok_runs], dtype=np.float64)
    mapes = np.array([r["mean_mape"] for r in ok_runs], dtype=np.float64)
    diracs = np.array([r["mean_dir_acc"] for r in ok_runs], dtype=np.float64)

    obj_mean, obj_sd = float(objs.mean()), float(objs.std(ddof=1))
    mape_mean, mape_sd = float(mapes.mean()), float(mapes.std(ddof=1))
    dir_mean, dir_sd = float(diracs.mean()), float(diracs.std(ddof=1))

    # ─── Significance verdict ───────────────────────────────────
    verdict = "unknown"
    verdict_explain = ""
    if top_k_objs and len(top_k_objs) > 1:
        gap = top_k_objs[-1] - top_k_objs[0]
        ratio = obj_sd / gap if gap > 1e-9 else float("inf")
        if ratio < 0.5:
            verdict = "stable"
            verdict_explain = (
                f"noise SD ({obj_sd:.4f}) is < 0.5× top-1↔top-{args.top_k} "
                f"gap ({gap:.4f}). Best-params choice is statistically meaningful."
            )
        elif ratio < 1.0:
            verdict = "marginal"
            verdict_explain = (
                f"noise SD ({obj_sd:.4f}) approaches the top-K gap "
                f"({gap:.4f}). Mean of top-{args.top_k} is safer than top-1."
            )
        else:
            verdict = "unstable"
            verdict_explain = (
                f"noise SD ({obj_sd:.4f}) exceeds top-1↔top-{args.top_k} "
                f"gap ({gap:.4f}). Top-1 choice is noise; widen ranges or "
                f"refactor — current search has saturated."
            )

    report = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "study_name": args.study_name,
        "best_params": best_params,
        "best_obj_reported_by_optuna": best_obj_reported,
        "n_seeds": args.n_seeds,
        "n_ok_seeds": len(ok_runs),
        "multi_seed_obj_mean": round(obj_mean, 4),
        "multi_seed_obj_sd": round(obj_sd, 4),
        "multi_seed_mape_mean": round(mape_mean, 4),
        "multi_seed_mape_sd": round(mape_sd, 4),
        "multi_seed_dir_acc_mean": round(dir_mean, 4),
        "multi_seed_dir_acc_sd": round(dir_sd, 4),
        "top_k_objectives": top_k_objs,
        "verdict": verdict,
        "verdict_explain": verdict_explain,
        "seed_results": seed_results,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    logger.info("wrote %s", args.out)

    print()
    print("=" * 70)
    print("Стабильность лучших гиперпараметров — N-seed test")
    print("=" * 70)
    print(f"Multi-seed (N={len(ok_runs)}):")
    print(f"  objective  = {obj_mean:.4f} ± {obj_sd:.4f}")
    print(f"  MAPE       = {mape_mean:.2f}% ± {mape_sd:.2f}%")
    print(f"  dir_acc    = {dir_mean:.1f}% ± {dir_sd:.1f}%")
    if top_k_objs:
        print(f"\nOptuna reported: top-1={top_k_objs[0]:.4f}  "
              f"top-{args.top_k}={top_k_objs[-1]:.4f}  "
              f"gap={top_k_objs[-1] - top_k_objs[0]:.4f}")
    print(f"\nВердикт: {verdict.upper()}")
    print(f"  {verdict_explain}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
