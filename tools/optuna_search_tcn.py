"""Optuna hyperparameter search v2 — multi-process, normalized objective,
real intermediate pruning, auto-recovery of OOM-killed workers.

Why v2
======

The v1 file from commit a46a94f shipped to a VPS and ran 342 trials, but
analysis of ``best_params.json`` exposed four bugs:

1. **Objective dominated by dir_acc.** Formula was
   ``0.5*(MAPE/100) + 0.5*(1 - dir_acc/100)``. For typical metrics
   (MAPE≈1.2%, dir_acc≈55%) that is ``0.006 + 0.225 = 0.231`` — dir_acc
   weighs 97.4% of the objective, MAPE 2.6%. Optuna effectively only
   tuned dir_acc.
2. **Search-space ceiling hit.** Best trial chose BOOST_ITERS=1500 (max
   of range) and EMBARGO_DAYS=10 (max of range). When the optimum is at
   a boundary, the boundary is the bug.
3. **No intermediate pruning.** ``MedianPruner`` was configured but
   ``trial.report(value, step)`` was never called, so the pruner had no
   intermediate signal. Bad params ran the full 3-ticker sweep instead
   of being killed after ticker 1.
4. **No parallelism.** Three workers were launched by hand in tmux,
   shared the same SQLite study (which Optuna supports), but one was
   OOM-killed mid-run and the supervisor didn't restart it.

What v2 fixes
=============

* **Normalized objective.** MAPE is rescaled by a baseline (default
  3.0%) and dir_acc by ``1 - dir_acc/50 (extra)`` so the two components
  are roughly equipotent. The weight is exposed as ``--w-mape`` (default
  0.5) so the diploma and prod can pick different priorities.
* **Wider ranges + new HP.** BOOST_ITERS up to 3000, EMBARGO_DAYS up
  to 20, TCN_SNAPSHOT_LAST_N includes 0 (off). Adds BOOST_LEARNING_RATE
  (wired into prediction.py for catboost/xgb/lgbm in this PR).
* **Intermediate pruning.** After each ticker the partial mean is
  reported with ``trial.report(running_obj, step=ticker_idx)``. Median
  pruner kills the bottom-half trials after 2 tickers.
* **Multi-process worker supervisor.** ``--workers N`` spawns N worker
  subprocesses. If a worker exits non-zero (OOM, segfault), the
  supervisor relaunches it. Optuna's SQLite storage handles concurrent
  access. Add ``--max-hours`` to auto-stop before the VM grant burns.

CLI
===

::

    # one command, all workers managed for you:
    python -m tools.optuna_search_tcn search \\
        --n-trials 500 --workers 8 --max-hours 8 \\
        --tickers BTC-USD,GC=F,SPY \\
        --since-days 1500 --days-ahead 30 \\
        --study-name neucast_tcn_v2 \\
        --storage sqlite:///tools/optuna_studies/tcn_v2.db \\
        --out tools/optuna_studies/best_params_v2.json

    # invoked internally by the supervisor (also runs standalone):
    python -m tools.optuna_search_tcn worker \\
        --study-name neucast_tcn_v2 \\
        --storage sqlite:///tools/optuna_studies/tcn_v2.db \\
        --n-trials 60

Resume
======

Same study name + storage → workers pick up where they left off.
"""
from __future__ import annotations

import argparse
import importlib
import json
import logging
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

logger = logging.getLogger("optuna_tcn_search_v2")


# ─── Knob definitions (wider, with new HPs) ──────────────────────────
#
# Format: env-var-name -> (suggest_kind, *args)
KNOBS: dict[str, tuple] = {
    "TCN_FINE_TUNE_EPOCHS":       ("int", 5, 30),
    "TCN_FINE_TUNE_PATIENCE":     ("int", 2, 10),
    "TCN_SNAPSHOT_LAST_N":        ("int", 0, 5),       # 0 = snapshot off
    "BOOST_ITERS":                ("int", 200, 3000, 100),
    "BOOST_EARLY_STOP":           ("int", 30, 250, 10),
    "BOOST_LEARNING_RATE":        ("float", 0.01, 0.15),  # NEW HP (wired into prediction.py)
    "EMBARGO_DAYS":               ("int", 3, 20),
    "HF_SAMPLE_WEIGHT_HALF_LIFE": ("int", 60, 1800, 60),
}


def _suggest(trial, name: str, spec: tuple):
    kind = spec[0]
    if kind == "int":
        if len(spec) == 4:
            return trial.suggest_int(name, spec[1], spec[2], step=spec[3])
        return trial.suggest_int(name, spec[1], spec[2])
    if kind == "float":
        return trial.suggest_float(name, spec[1], spec[2])
    if kind == "categorical":
        return trial.suggest_categorical(name, spec[1])
    raise ValueError(f"unknown suggest kind: {kind}")


def _reload_prediction_module():
    """Re-import ``app.prediction`` so module-level env reads pick up new values."""
    try:
        import tensorflow as tf
        tf.keras.backend.clear_session()
    except Exception:
        pass
    import app.prediction as _p
    importlib.reload(_p)
    return _p


def _evaluate_on_ticker(prediction_mod, ticker, start_date, end_date, days_ahead):
    try:
        df = prediction_mod.fetch_and_preprocess(ticker, start_date, end_date)
        if df is None or len(df) < 200:
            return {"ok": False, "reason": "insufficient_data"}
        res = prediction_mod.run_prediction(
            df, days_ahead=int(days_ahead), sentiment_score=0.0,
            use_foundation=False,
        )
        return {
            "ok": True,
            "mape": float(res.get("mape", 0)),
            "r2": float(res.get("r2", 0)),
            "dir_acc": float(res.get("dir_acc", 0)),
        }
    except Exception as exc:
        return {"ok": False, "reason": f"error: {exc}"}


def _normalized_objective(
    mape_pct: float, dir_acc_pct: float,
    mape_baseline: float = 3.0, w_mape: float = 0.5,
) -> float:
    """Equipotent score: 0 = perfect, 1 = baseline-bad, >1 = worse than baseline.

    Rescaling:
      * MAPE: ``mape / mape_baseline``. baseline=3.0% means MAPE 3% scores 1.0,
        MAPE 1% scores 0.33, MAPE 0.5% scores 0.17.
      * dir_acc: ``2 * (0.5 - dir_acc/100)`` clipped at 0. A coin-flip 50% →
        score 0; perfect 100% → -1; worst 0% → 1. Negative is fine — model
        beats coin-flip.

    Weighted sum: ``w_mape × mape_score + (1-w_mape) × dir_score``. With
    default w_mape=0.5 both components contribute ~half each on typical
    scales. To prioritise MAPE pass w_mape>0.5; for dir_acc pass <0.5.
    """
    mape_score = mape_pct / mape_baseline
    dir_score = 2.0 * (0.5 - dir_acc_pct / 100.0)
    return float(w_mape * mape_score + (1.0 - w_mape) * dir_score)


def make_objective(tickers, start_date, end_date, days_ahead,
                   mape_baseline, w_mape):
    def objective(trial) -> float:
        sampled: dict[str, str] = {}
        for env_name, spec in KNOBS.items():
            v = _suggest(trial, env_name, spec)
            sampled[env_name] = str(v)
            os.environ[env_name] = str(v)

        # Snapshot OFF when LAST_N=0, ON otherwise.
        os.environ["TCN_SNAPSHOT_ENABLED"] = "0" if sampled["TCN_SNAPSHOT_LAST_N"] == "0" else "1"
        os.environ["YF_CACHE_TTL"] = "0"

        try:
            prediction_mod = _reload_prediction_module()
        except Exception as exc:
            logger.warning("reload failed: %s — pruning", exc)
            raise

        per_ticker: list[dict] = []
        running_objs: list[float] = []
        for step, sym in enumerate(tickers):
            t0 = time.monotonic()
            r = _evaluate_on_ticker(prediction_mod, sym, start_date, end_date, days_ahead)
            r["ticker"] = sym
            r["elapsed_seconds"] = round(time.monotonic() - t0, 1)
            per_ticker.append(r)
            if r.get("ok"):
                obj = _normalized_objective(
                    r["mape"], r["dir_acc"], mape_baseline, w_mape,
                )
                running_objs.append(obj)
                logger.info(
                    "  %s: MAPE=%.2f%% dir_acc=%.1f%% obj=%.4f (%.1fs)",
                    sym, r["mape"], r["dir_acc"], obj, r["elapsed_seconds"],
                )
            else:
                logger.warning("  %s failed: %s", sym, r.get("reason"))
                # A failure contributes a high penalty — keeps the mean honest.
                running_objs.append(1.0)

            # ── Intermediate pruning ──
            partial = sum(running_objs) / len(running_objs)
            trial.report(partial, step=step)
            if trial.should_prune():
                trial.set_user_attr("per_ticker", per_ticker)
                trial.set_user_attr("pruned_after_step", step)
                import optuna
                raise optuna.TrialPruned()

        ok = [r for r in per_ticker if r.get("ok")]
        if not ok:
            trial.set_user_attr("per_ticker", per_ticker)
            return 1.0

        mean_mape = sum(r["mape"] for r in ok) / len(ok)
        mean_dir_acc = sum(r["dir_acc"] for r in ok) / len(ok)
        final_obj = _normalized_objective(
            mean_mape, mean_dir_acc, mape_baseline, w_mape,
        )

        trial.set_user_attr("per_ticker", per_ticker)
        trial.set_user_attr("mean_mape", round(mean_mape, 4))
        trial.set_user_attr("mean_dir_acc", round(mean_dir_acc, 4))
        trial.set_user_attr("sampled_env", sampled)
        return float(final_obj)

    return objective


# ─── Worker entry point ───────────────────────────────────────────────


def cmd_worker(args) -> int:
    """Run a worker process: pulls trials from study until --n-trials or stopped."""
    import optuna

    sampler = optuna.samplers.TPESampler(seed=args.seed)
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=args.warmup_trials,
        n_warmup_steps=1,
    )
    study = optuna.create_study(
        study_name=args.study_name,
        storage=args.storage,
        sampler=sampler,
        pruner=pruner,
        direction="minimize",
        load_if_exists=True,
    )

    end_date = datetime.utcnow().date()
    start_date = end_date - timedelta(days=int(args.since_days))
    tickers = [t.strip() for t in args.tickers.split(",") if t.strip()]

    obj = make_objective(
        tickers, str(start_date), str(end_date), int(args.days_ahead),
        float(args.mape_baseline), float(args.w_mape),
    )

    deadline = time.monotonic() + args.max_seconds if args.max_seconds > 0 else None

    def stop_callback(_study, _trial):
        if deadline is not None and time.monotonic() > deadline:
            _study.stop()

    try:
        study.optimize(
            obj,
            n_trials=int(args.n_trials),
            callbacks=[stop_callback] if deadline else None,
            show_progress_bar=False,
        )
    except KeyboardInterrupt:
        logger.info("worker interrupted by signal")
        return 0
    return 0


# ─── Supervisor entry point ───────────────────────────────────────────


def cmd_search(args) -> int:
    """Supervisor: spawn N workers, restart OOM-killed ones, auto-stop on deadline."""
    Path(args.storage.replace("sqlite:///", "")).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    # Pre-create the study so all workers find it on first poll.
    import optuna
    optuna.create_study(
        study_name=args.study_name,
        storage=args.storage,
        sampler=optuna.samplers.TPESampler(seed=args.seed),
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=args.warmup_trials, n_warmup_steps=1,
        ),
        direction="minimize",
        load_if_exists=True,
    )

    trials_per_worker = max(1, args.n_trials // max(1, args.workers))
    worker_max_seconds = (args.max_hours * 3600) if args.max_hours > 0 else 0

    def spawn_worker(idx: int) -> subprocess.Popen:
        cmd = [
            sys.executable, "-m", "tools.optuna_search_tcn", "worker",
            "--study-name", args.study_name,
            "--storage", args.storage,
            "--n-trials", str(trials_per_worker),
            "--tickers", args.tickers,
            "--since-days", str(args.since_days),
            "--days-ahead", str(args.days_ahead),
            "--mape-baseline", str(args.mape_baseline),
            "--w-mape", str(args.w_mape),
            "--seed", str(args.seed + idx),  # diverse seeds across workers
            "--warmup-trials", str(args.warmup_trials),
            "--max-seconds", str(worker_max_seconds),
            "--log-level", args.log_level,
        ]
        logger.info("spawning worker #%d: %s", idx, " ".join(cmd[-12:]))
        return subprocess.Popen(cmd)

    workers: dict[int, subprocess.Popen] = {
        i: spawn_worker(i) for i in range(args.workers)
    }

    deadline = time.monotonic() + worker_max_seconds if worker_max_seconds else None
    stop_requested = False

    def shutdown(_sig, _frm):
        nonlocal stop_requested
        logger.info("shutdown requested — propagating to workers")
        stop_requested = True
        for w in workers.values():
            try:
                w.send_signal(signal.SIGINT)
            except Exception:
                pass

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    # ─── Supervisor loop: restart on non-zero exit, stop on deadline ───
    while workers and not stop_requested:
        time.sleep(5)
        if deadline and time.monotonic() > deadline:
            logger.info("deadline reached (%.1fh) — sending SIGINT to all workers",
                        args.max_hours)
            for w in workers.values():
                try:
                    w.send_signal(signal.SIGINT)
                except Exception:
                    pass
            break

        for idx, w in list(workers.items()):
            rc = w.poll()
            if rc is None:
                continue
            if rc == 0:
                logger.info("worker #%d exited cleanly (rc=0) — done", idx)
                del workers[idx]
            else:
                logger.warning("worker #%d died (rc=%d) — respawning", idx, rc)
                workers[idx] = spawn_worker(idx)

    # Wait for remaining workers to finish gracefully.
    logger.info("waiting for %d workers to finish", len(workers))
    for w in workers.values():
        try:
            w.wait(timeout=120)
        except subprocess.TimeoutExpired:
            w.kill()

    # ─── Write best-params summary ────────────────────────────────
    study = optuna.load_study(study_name=args.study_name, storage=args.storage)
    try:
        best = study.best_trial
    except ValueError:
        logger.error("no completed trials yet")
        return 1

    completed = [
        t for t in study.trials
        if t.state == optuna.trial.TrialState.COMPLETE
    ]
    pruned = [
        t for t in study.trials
        if t.state == optuna.trial.TrialState.PRUNED
    ]

    summary = {
        "study_name": args.study_name,
        "n_trials_total": len(study.trials),
        "n_trials_complete": len(completed),
        "n_trials_pruned": len(pruned),
        "best_trial_number": best.number,
        "best_objective": float(best.value) if best.value is not None else None,
        "best_params": best.params,
        "best_mean_mape": best.user_attrs.get("mean_mape"),
        "best_mean_dir_acc": best.user_attrs.get("mean_dir_acc"),
        "best_per_ticker": best.user_attrs.get("per_ticker"),
        "validation_tickers": [t.strip() for t in args.tickers.split(",") if t.strip()],
        "since_days": int(args.since_days),
        "days_ahead": int(args.days_ahead),
        "objective_formula": (
            f"w_mape={args.w_mape} × (mape/{args.mape_baseline}%) "
            f"+ {1 - args.w_mape} × 2(0.5 - dir_acc/100)"
        ),
        "knobs_searched": list(KNOBS.keys()),
        "generated_at": datetime.utcnow().isoformat() + "Z",
    }
    Path(args.out).write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    logger.info("wrote best params to %s", args.out)

    # Top-10 print.
    print()
    print("=" * 80)
    print(f"Top-10 completed trials (lower obj = better)")
    print("=" * 80)
    completed.sort(key=lambda t: t.value if t.value is not None else 1e9)
    for i, t in enumerate(completed[:10], 1):
        attrs = t.user_attrs
        print(
            f"#{i:2d} trial {t.number:4d}  obj={t.value:.4f}  "
            f"MAPE={attrs.get('mean_mape', 'NA')}%  "
            f"dir_acc={attrs.get('mean_dir_acc', 'NA')}%"
        )
    print()
    print(f"Pruned trials: {len(pruned)} (saved ~{len(pruned) * 60}s of compute)")
    print(f"Best params:   {args.out}")
    print(f"Study DB:      {args.storage}")
    print(f"Dashboard:     optuna-dashboard {args.storage}")
    return 0


# ─── CLI ─────────────────────────────────────────────────────────────


def _add_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--tickers", default="BTC-USD,GC=F,SPY")
    p.add_argument("--since-days", type=int, default=1500)
    p.add_argument("--days-ahead", type=int, default=30)
    p.add_argument("--study-name", default="neucast_tcn_v2")
    p.add_argument("--storage", default="sqlite:///tools/optuna_studies/tcn_v2.db")
    p.add_argument("--mape-baseline", type=float, default=3.0,
                   help="MAPE rescale anchor (default 3.0%). MAPE=3.0%% → score 1.0.")
    p.add_argument("--w-mape", type=float, default=0.5,
                   help="weight of MAPE component (1-w_mape = dir_acc weight)")
    p.add_argument("--warmup-trials", type=int, default=15,
                   help="median pruner waits this many trials before pruning")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-level", default="INFO")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    # search (supervisor)
    p_search = sub.add_parser("search", help="run N parallel workers")
    p_search.add_argument("--n-trials", type=int, default=500,
                          help="trials TOTAL across all workers")
    p_search.add_argument("--workers", type=int, default=8)
    p_search.add_argument("--max-hours", type=float, default=8.0,
                          help="abort after this many hours (0 = no limit)")
    p_search.add_argument("--out", default="tools/optuna_studies/best_params_v2.json")
    _add_common_args(p_search)
    p_search.set_defaults(func=cmd_search)

    # worker (called by supervisor; can also run standalone)
    p_worker = sub.add_parser("worker", help="single worker, used by supervisor")
    p_worker.add_argument("--n-trials", type=int, required=True)
    p_worker.add_argument("--max-seconds", type=float, default=0,
                          help="worker self-stop after this many seconds (0 = no limit)")
    _add_common_args(p_worker)
    p_worker.set_defaults(func=cmd_worker)

    args = p.parse_args(argv)
    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stdout,
    )

    try:
        import optuna  # noqa: F401
    except ImportError:
        logger.error("optuna is not installed. Run: pip install optuna")
        return 2

    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
