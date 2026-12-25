"""Robustness suite v2 — real DM-test matrix via per-model OOS arrays.

What v2 fixes from v1
=====================

* **DM-test was degenerate in v1** because the code tried to import
  ``tools.diebold_mariano.dm_test`` but the function is named
  ``diebold_mariano``. The matrix silently fell back to "ensemble vs
  itself" and the diploma got no statistically valid model comparisons.
* **Per-model arrays were not available** from ``run_prediction``.
  Fixed in this PR by adding ``per_model_returns_test`` to the return
  dict — now we compute pairwise DM-tests on canonical log-return errors.
* **No multiple-comparisons control on the full study.** v1 had a BH
  helper but it was applied only per-ticker. v2 collects all
  k·(k-1)/2 per-ticker p-values across all tickers and runs BH on the
  full flat list (270 hypotheses for 27 tickers × 10 model pairs).
* **No parallelism.** v2 adds ``--workers N`` so tickers run in a
  ProcessPool (each ticker is one process to dodge TF memory leakage).

Output
======

JSON at ``--out`` with, per ticker:
  * point metrics (MAPE / R² / dir_acc / per-model breakdown)
  * 95% bootstrap CI for MAPE and dir_acc
  * 5×5 (or k×k) DM-test p-value matrix on squared-error loss
  * BH-adjusted q-values flagged where q < 0.05

Plus a ``by_class`` aggregate with bootstrap CI of cross-asset means.
Markdown table on stdout for copy-paste into the diploma chapter.

Run
===

::

    python -m tools.bootstrap_full_27 \\
        --since-days 1500 --days-ahead 30 \\
        --n-bootstrap 10000 \\
        --workers 4 \\
        --out docs/diploma/experiments/robustness_full_27.json
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

logger = logging.getLogger("bootstrap_full_27_v2")


from tools.run_extended_experiments import TICKERS  # noqa: E402


# ─── Bootstrap CI helpers ─────────────────────────────────────────


def _bootstrap_mape_ci(y_true, y_pred, n_bootstrap=10_000, alpha=0.05, rng=None):
    rng = rng or np.random.default_rng(seed=42)
    n = len(y_true)
    if n < 5:
        return {"point": None, "ci_low": None, "ci_high": None,
                "n_bootstrap": 0, "n_obs": n}
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    yt = y_true[idx]
    yp = y_pred[idx]
    denom = np.where(np.abs(yt) > 1e-12, yt, 1e-12)
    boot_mapes = np.mean(np.abs((yt - yp) / denom), axis=1) * 100.0
    point = float(np.mean(np.abs((y_true - y_pred) / np.where(
        np.abs(y_true) > 1e-12, y_true, 1e-12,
    ))) * 100.0)
    lo = float(np.quantile(boot_mapes, alpha / 2.0))
    hi = float(np.quantile(boot_mapes, 1.0 - alpha / 2.0))
    return {"point": round(point, 4), "ci_low": round(lo, 4),
            "ci_high": round(hi, 4), "n_bootstrap": int(n_bootstrap),
            "n_obs": int(n)}


def _bootstrap_diracc_ci(y_true, y_pred, n_bootstrap=10_000, alpha=0.05, rng=None):
    rng = rng or np.random.default_rng(seed=43)
    if len(y_true) < 2:
        return {"point": None, "ci_low": None, "ci_high": None,
                "n_bootstrap": 0, "n_obs": 0}
    dy_true = np.sign(np.diff(y_true))
    dy_pred = np.sign(np.diff(y_pred))
    correct = (dy_true == dy_pred).astype(np.float64)
    n = len(correct)
    if n < 5:
        return {"point": float(correct.mean()) * 100.0,
                "ci_low": None, "ci_high": None,
                "n_bootstrap": 0, "n_obs": n}
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    boot = correct[idx].mean(axis=1) * 100.0
    return {"point": round(float(correct.mean()) * 100.0, 4),
            "ci_low": round(float(np.quantile(boot, alpha / 2.0)), 4),
            "ci_high": round(float(np.quantile(boot, 1.0 - alpha / 2.0)), 4),
            "n_bootstrap": int(n_bootstrap), "n_obs": int(n)}


# ─── DM-test matrix on returns ────────────────────────────────────


def _dm_matrix_on_returns(
    y_true_returns: np.ndarray,
    per_model_returns: dict[str, np.ndarray],
    horizon: int = 1,
) -> dict:
    """Pairwise Diebold-Mariano on log-return forecast errors.

    Canonical financial setup: error_i = y_true_returns - y_pred_returns_i,
    loss = squared, HLN small-sample correction = on, horizon = 1.

    Returns
    -------
    {
      "models": [model_name, ...],
      "p_matrix": [[None, p_01, ...], [p_01, None, ...], ...],  # symmetric, diagonal None
      "stat_matrix": same shape (DM statistic; sign tells which model has lower loss),
      "n_obs": sample size,
    }
    """
    from tools.diebold_mariano import diebold_mariano

    models = list(per_model_returns.keys())
    k = len(models)
    p = [[None] * k for _ in range(k)]
    stat = [[None] * k for _ in range(k)]
    errors = {
        name: y_true_returns - np.asarray(arr, dtype=np.float64)
        for name, arr in per_model_returns.items()
    }
    n_obs = int(len(y_true_returns))

    for i in range(k):
        for j in range(i + 1, k):
            try:
                res = diebold_mariano(
                    errors[models[i]], errors[models[j]],
                    horizon=horizon, loss="squared", use_hln_correction=True,
                )
                p[i][j] = p[j][i] = float(res["p_value"])
                stat[i][j] = float(res["dm_stat"])
                stat[j][i] = -float(res["dm_stat"])  # antisymmetric
            except Exception as exc:
                logger.warning("DM %s vs %s failed: %s",
                               models[i], models[j], exc)
    return {"models": models, "p_matrix": p, "stat_matrix": stat,
            "n_obs": n_obs}


def _benjamini_hochberg(p_values: list, alpha: float = 0.05) -> list:
    """BH FDR correction → q-values. Preserves position; None passes through."""
    valid_idx = [i for i, p in enumerate(p_values) if p is not None]
    if not valid_idx:
        return list(p_values)
    m = len(valid_idx)
    ranked = sorted(valid_idx, key=lambda i: p_values[i])
    q = list(p_values)
    raw_adj = [None] * len(p_values)
    for rank, i in enumerate(ranked, start=1):
        raw_adj[i] = min(1.0, p_values[i] * m / rank)
    prev = 1.0
    for i in reversed(ranked):
        if raw_adj[i] is None:
            continue
        prev = min(prev, raw_adj[i])
        q[i] = round(prev, 6)
    _ = alpha
    return q


# ─── Per-ticker run ────────────────────────────────────────────────


def _run_ticker(
    ticker: str, asset: str, asset_class: str,
    start_date: str, end_date: str, days_ahead: int,
    n_bootstrap: int, rng_seed: int,
) -> dict:
    """Run pipeline + bootstrap CIs + DM-matrix for one ticker."""
    # Lazy import to avoid TF init in supervisor process.
    from app.prediction import fetch_and_preprocess, run_prediction

    rng = np.random.default_rng(seed=rng_seed)
    t0 = time.monotonic()
    out: dict = {"ticker": ticker, "asset": asset, "asset_class": asset_class}
    try:
        df = fetch_and_preprocess(ticker, start_date, end_date)
        if df is None or len(df) < 200:
            out.update({"ok": False, "reason": "insufficient_data"})
            return out
        res = run_prediction(
            df, days_ahead=int(days_ahead),
            sentiment_score=0.0, use_foundation=False,
        )
    except Exception as exc:
        out.update({"ok": False, "reason": f"error: {exc}"})
        return out

    y_act = np.asarray(res.get("y_act", []), dtype=np.float64)
    y_pred = np.asarray(res.get("y_pred", []), dtype=np.float64)
    train_size = int(res.get("train_size", 0))
    y_act_test = y_act[train_size:]
    y_pred_test = y_pred[train_size:]
    L = min(len(y_act_test), len(y_pred_test))
    y_act_test = y_act_test[:L]
    y_pred_test = y_pred_test[:L]

    out.update({
        "ok": True,
        "n_test": int(L),
        "n_rows": int(len(df)),
        "mape_point": float(res.get("mape", 0)),
        "r2_point": float(res.get("r2", 0)),
        "dir_acc_point": float(res.get("dir_acc", 0)),
        "model_name": res.get("model_name", "?"),
        "model_metrics_point": res.get("model_metrics") or {},
    })

    # ── Bootstrap CIs on the test fold (price scale) ──
    if L >= 10:
        out["mape_ci"] = _bootstrap_mape_ci(
            y_act_test, y_pred_test, n_bootstrap=n_bootstrap, rng=rng,
        )
        out["dir_acc_ci"] = _bootstrap_diracc_ci(
            y_act_test, y_pred_test, n_bootstrap=n_bootstrap, rng=rng,
        )

    # ── DM-test matrix on log-return errors (using new per_model_returns_test) ──
    pmrt = res.get("per_model_returns_test") or {}
    y_true_ret_test = res.get("y_true_returns_test") or []
    if pmrt and len(y_true_ret_test) >= 10:
        try:
            y_true_arr = np.asarray(y_true_ret_test, dtype=np.float64)
            per_model_arr = {
                name: np.asarray(arr, dtype=np.float64)
                for name, arr in pmrt.items()
            }
            # Lengths can mismatch by one due to log-return diff vs price.
            # Align to the shortest array.
            min_len = min(
                [len(y_true_arr)] + [len(a) for a in per_model_arr.values()]
            )
            y_true_arr = y_true_arr[-min_len:]
            per_model_arr = {n: a[-min_len:] for n, a in per_model_arr.items()}
            out["dm_matrix"] = _dm_matrix_on_returns(y_true_arr, per_model_arr)
        except Exception as exc:
            logger.warning("DM-matrix build failed for %s: %s", ticker, exc)

    out["elapsed_seconds"] = round(time.monotonic() - t0, 1)
    return out


# ─── Class-level aggregation with bootstrap CI ────────────────────


def _class_aggregate(rows, n_bootstrap=10_000):
    rng = np.random.default_rng(seed=99)
    by_class: dict[str, list[dict]] = {}
    for r in rows:
        if not r.get("ok"):
            continue
        by_class.setdefault(r["asset_class"], []).append(r)

    out: dict = {}
    for cls, rs in sorted(by_class.items()):
        mapes = np.array([r["mape_point"] for r in rs], dtype=np.float64)
        diracs = np.array([r["dir_acc_point"] for r in rs], dtype=np.float64)
        n = len(rs)
        if n < 2:
            out[cls] = {"n": n, "mean_mape": float(mapes.mean()),
                       "mean_dir_acc": float(diracs.mean()),
                       "mape_ci": None, "dir_acc_ci": None}
            continue
        idx = rng.integers(0, n, size=(n_bootstrap, n))
        m_boot = mapes[idx].mean(axis=1)
        d_boot = diracs[idx].mean(axis=1)
        out[cls] = {
            "n": n,
            "mean_mape": round(float(mapes.mean()), 4),
            "mean_dir_acc": round(float(diracs.mean()), 4),
            "mape_ci": {"ci_low": round(float(np.quantile(m_boot, 0.025)), 4),
                        "ci_high": round(float(np.quantile(m_boot, 0.975)), 4)},
            "dir_acc_ci": {"ci_low": round(float(np.quantile(d_boot, 0.025)), 4),
                           "ci_high": round(float(np.quantile(d_boot, 0.975)), 4)},
        }
    return out


# ─── Cross-ticker BH correction on DM-matrices ────────────────────


def _apply_bh_to_dm_matrices(rows: list[dict]) -> dict:
    """Collect all DM-test p-values across all tickers, run BH globally,
    write q-values back into each ticker's matrix as ``q_matrix``.

    Reports: number of comparisons, number significant at α=0.05 after BH.
    """
    flat_p: list = []
    addresses: list = []  # (ticker_idx_in_rows, i, j)
    for r_idx, r in enumerate(rows):
        dm = r.get("dm_matrix")
        if not dm:
            continue
        p_mat = dm["p_matrix"]
        for i in range(len(p_mat)):
            for j in range(i + 1, len(p_mat)):
                flat_p.append(p_mat[i][j])
                addresses.append((r_idx, i, j))

    if not flat_p:
        return {"n_comparisons": 0, "n_significant": 0}

    flat_q = _benjamini_hochberg(flat_p)
    n_sig = sum(1 for q in flat_q if q is not None and q < 0.05)

    # Write back symmetric q_matrices.
    for r in rows:
        dm = r.get("dm_matrix")
        if dm:
            k = len(dm["p_matrix"])
            dm["q_matrix"] = [[None] * k for _ in range(k)]
    for (r_idx, i, j), q in zip(addresses, flat_q):
        dm = rows[r_idx]["dm_matrix"]
        dm["q_matrix"][i][j] = q
        dm["q_matrix"][j][i] = q

    return {
        "n_comparisons": len(flat_p),
        "n_significant": n_sig,
        "alpha": 0.05,
    }


# ─── Main ────────────────────────────────────────────────────────


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--since-days", type=int, default=1500)
    p.add_argument("--days-ahead", type=int, default=30)
    p.add_argument("--n-bootstrap", type=int, default=10_000)
    p.add_argument("--out",
                   default="docs/diploma/experiments/robustness_full_27.json")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--workers", type=int, default=1,
                   help="parallel ticker workers (each process loads TF). "
                        "On a 16 vCPU VM, 4 is a good default — leaves "
                        "headroom for catboost threads inside each.")
    p.add_argument("--checkpoint", default=None,
                   help="JSON to resume from; defaults to --out path.")
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)

    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stdout,
    )

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    end_date = datetime.utcnow().date()
    start_date = end_date - timedelta(days=int(args.since_days))
    tickers = TICKERS[:args.limit] if args.limit else TICKERS

    checkpoint_path = args.checkpoint or args.out
    completed_rows: list[dict] = []
    completed_keys: set = set()
    if Path(checkpoint_path).exists():
        try:
            ckpt = json.loads(Path(checkpoint_path).read_text())
            completed_rows = [
                r for r in ckpt.get("rows", []) if r.get("ok")
            ]
            completed_keys = {r.get("ticker") for r in completed_rows}
            logger.info("resume: %d tickers already complete in %s",
                        len(completed_keys), checkpoint_path)
        except Exception as exc:
            logger.warning("checkpoint load failed (%s) — starting fresh", exc)

    pending = [
        (t, asset, cls) for (t, asset, cls) in tickers
        if t not in completed_keys
    ]

    logger.info("=" * 60)
    logger.info(
        "Bootstrap suite v2: %d pending tickers (workers=%d), "
        "window %s → %s, h=%d, n_bootstrap=%d",
        len(pending), args.workers, start_date, end_date,
        args.days_ahead, args.n_bootstrap,
    )

    rows: list[dict] = list(completed_rows)

    def _save_checkpoint():
        Path(args.out).write_text(json.dumps({
            "in_progress": True,
            "generated_at": datetime.utcnow().isoformat() + "Z",
            "rows": rows,
        }, indent=2, ensure_ascii=False))

    if args.workers <= 1:
        # ── Serial ──
        for i, (ticker, asset, cls) in enumerate(pending, 1):
            logger.info("[%d/%d] %s (%s, %s)",
                        i, len(pending), ticker, asset, cls)
            row = _run_ticker(
                ticker, asset, cls,
                str(start_date), str(end_date), int(args.days_ahead),
                int(args.n_bootstrap), rng_seed=12345 + i,
            )
            rows.append(row)
            _log_row(row)
            _save_checkpoint()
    else:
        # ── Parallel ──
        # Limit catboost/xgb/lgbm threads inside each worker so we don't
        # oversubscribe CPU.
        threads_per_worker = max(1, (os.cpu_count() or 4) // args.workers)
        os.environ["OMP_NUM_THREADS"] = str(threads_per_worker)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(
                    _run_ticker, ticker, asset, cls,
                    str(start_date), str(end_date), int(args.days_ahead),
                    int(args.n_bootstrap), 12345 + idx,
                ): (ticker, asset, cls)
                for idx, (ticker, asset, cls) in enumerate(pending)
            }
            for fut in as_completed(futures):
                row = fut.result()
                rows.append(row)
                _log_row(row)
                _save_checkpoint()

    # ── BH correction across all tickers ──
    bh_report = _apply_bh_to_dm_matrices(rows)
    logger.info(
        "BH correction: %d comparisons across all tickers, %d significant at α=0.05",
        bh_report["n_comparisons"], bh_report["n_significant"],
    )

    # ── Class aggregate ──
    by_class = _class_aggregate(rows, n_bootstrap=int(args.n_bootstrap))

    final = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "window_start": str(start_date),
        "window_end": str(end_date),
        "since_days": int(args.since_days),
        "days_ahead": int(args.days_ahead),
        "n_bootstrap": int(args.n_bootstrap),
        "n_tickers_attempted": len(tickers),
        "n_tickers_ok": sum(1 for r in rows if r.get("ok")),
        "rows": rows,
        "by_class": by_class,
        "dm_bh_report": bh_report,
    }
    Path(args.out).write_text(json.dumps(final, indent=2, ensure_ascii=False))
    logger.info("wrote %s", args.out)

    _print_markdown_summary(rows, by_class, bh_report, args.n_bootstrap)
    return 0


def _log_row(row: dict) -> None:
    if row.get("ok"):
        mci = row.get("mape_ci") or {}
        dci = row.get("dir_acc_ci") or {}
        dm = row.get("dm_matrix") or {}
        n_sig_local = "—"
        if dm.get("p_matrix"):
            n_sig_local = sum(
                1 for i in range(len(dm["p_matrix"]))
                for j in range(i + 1, len(dm["p_matrix"]))
                if dm["p_matrix"][i][j] is not None and dm["p_matrix"][i][j] < 0.05
            )
        logger.info(
            "  %s: MAPE=%.2f%% CI[%.2f,%.2f] · dir_acc=%.1f%% CI[%.1f,%.1f] "
            "· DM pairs <0.05: %s · %.1fs",
            row["ticker"],
            row["mape_point"],
            mci.get("ci_low") or 0, mci.get("ci_high") or 0,
            row["dir_acc_point"],
            dci.get("ci_low") or 0, dci.get("ci_high") or 0,
            n_sig_local,
            row.get("elapsed_seconds", 0),
        )
    else:
        logger.warning("  %s: failed — %s", row.get("ticker"), row.get("reason"))


def _print_markdown_summary(rows, by_class, bh_report, n_bootstrap):
    print()
    print(f"Таблица — точность с бутстрэп-CI (n_bootstrap={n_bootstrap})")
    print()
    print("| Класс | Тикер | Актив | MAPE,% (95% CI) | Dir. acc,% (95% CI) | DM-пар <0.05 |")
    print("|-------|-------|-------|------------------|---------------------|--------------|")
    for r in rows:
        if not r.get("ok"):
            print(f"| {r['asset_class']} | {r['ticker']} | {r['asset']} | — | — | — |")
            continue
        mci = r.get("mape_ci") or {}
        dci = r.get("dir_acc_ci") or {}
        dm = r.get("dm_matrix") or {}
        n_sig = "—"
        if dm.get("p_matrix"):
            n_sig = sum(
                1 for i in range(len(dm["p_matrix"]))
                for j in range(i + 1, len(dm["p_matrix"]))
                if dm["p_matrix"][i][j] is not None and dm["p_matrix"][i][j] < 0.05
            )
        mape_str = (f"{r['mape_point']:.2f} [{mci.get('ci_low','—')},{mci.get('ci_high','—')}]"
                    if mci.get('ci_low') is not None else f"{r['mape_point']:.2f}")
        dir_str = (f"{r['dir_acc_point']:.1f} [{dci.get('ci_low','—')},{dci.get('ci_high','—')}]"
                   if dci.get('ci_low') is not None else f"{r['dir_acc_point']:.1f}")
        print(f"| {r['asset_class']} | {r['ticker']} | {r['asset']} | "
              f"{mape_str} | {dir_str} | {n_sig} |")

    print()
    print("Сводка по классам:")
    for cls, agg in by_class.items():
        mci = agg.get("mape_ci") or {}
        dci = agg.get("dir_acc_ci") or {}
        print(
            f"  {cls:<25} n={agg['n']:2d}  "
            f"⌀MAPE={agg['mean_mape']:.2f}% CI[{mci.get('ci_low','—')},{mci.get('ci_high','—')}]  "
            f"⌀dir_acc={agg['mean_dir_acc']:.1f}% CI[{dci.get('ci_low','—')},{dci.get('ci_high','—')}]"
        )

    print()
    print(f"DM-тест: {bh_report.get('n_comparisons')} пар попарных сравнений "
          f"между моделями ансамбля; после поправки Benjamini-Hochberg "
          f"{bh_report.get('n_significant')} значимы на α=0.05.")


if __name__ == "__main__":
    sys.exit(main())
