"""Train 1-hour HFT CatBoost models for BTC / ETH / BNB — parallel v2.

v1 ran the 3 symbols serially (~3h total on 16 vCPU). v2 launches all
three ``app.highfreq.pretrain`` subprocesses concurrently, sharing the
CPU pool — wall time drops to ~max(per-symbol time) ≈ 1h on a 16-core
VM, because CatBoost is the dominant cost and parallel CatBoost
instances time-slice the cores.

OMP_NUM_THREADS / threadpool env vars are split across the workers so
they don't oversubscribe (default: cpu_count // n_symbols).

Pipeline per symbol
===================

1. Download 60-min Klines (3 years default) → parquet
2. Pretrain CatBoost via ``app.highfreq.pretrain`` with
   ``--bar-minutes 60 --horizon 1`` (1 bar of 60 minutes = 60-minute / 1-hour
   forecast horizon; fixes P0 audit defect where ``--horizon 60`` predicted
   60 hours ahead)
3. Validate the .cbm reloads cleanly

Run
===

::

    python -m tools.train_hft_60m \\
        --symbols BTCUSDT,ETHUSDT,BNBUSDT \\
        --years 3 \\
        --weights-dir weights/highfreq \\
        --data-dir data/historical

    # Force serial (debugging):
    python -m tools.train_hft_60m --serial ...
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import IO

logger = logging.getLogger("train_hft_60m_v2")


def _download_klines(symbol: str, years: float, out_dir: Path) -> Path | None:
    """Run binance_klines_download for one symbol at 60m bars."""
    parquet = out_dir / f"{symbol.lower()}_1h_klines.parquet"
    if parquet.exists() and parquet.stat().st_size > 1024:
        logger.info("%s: parquet already present (%d KB) — skip download",
                    symbol, parquet.stat().st_size // 1024)
        return parquet
    logger.info("%s: downloading %.1fy of 1h Klines", symbol, years)
    rc = subprocess.run([
        sys.executable, "-m", "tools.binance_klines_download",
        "--symbol", symbol, "--interval", "1h",
        "--years", str(years), "--out-dir", str(out_dir),
    ]).returncode
    if rc != 0 or not parquet.exists():
        logger.error("%s: download failed (rc=%d)", symbol, rc)
        return None
    return parquet


def build_pretrain_60m_cmd(
    symbol: str,
    parquet: Path,
    weights_dir: Path,
    *,
    python_exe: str = sys.executable,
) -> list[str]:
    """Construct the canonical ``app.highfreq.pretrain`` invocation for 1h bars.

    On 60-minute bars, ``--horizon`` is measured in **bars**, so a 60-minute
    (1-hour) target requires ``--bar-minutes 60 --horizon 1`` (NOT ``--horizon 60``,
    which predicted 60 hours ahead).
    """
    if not isinstance(symbol, str) or not symbol.strip():
        raise ValueError(f"symbol must be a non-empty string, got {symbol!r}")
    clean_sym = symbol.strip()
    sym_l = clean_sym.lower()
    cbm_out = weights_dir / f"{sym_l}_60m.cbm"
    json_out = weights_dir / f"{sym_l}_60m_metrics.json"
    return [
        python_exe, "-m", "app.highfreq.pretrain",
        "--data", str(parquet),
        "--symbol", clean_sym.upper(),
        "--out", str(cbm_out),
        "--report", str(json_out),
        "--bar-minutes", "60",
        "--horizon", "1",
    ]


def _launch_pretrain(
    symbol: str, parquet: Path, weights_dir: Path,
    threads_per_worker: int, log_path: Path,
) -> tuple[subprocess.Popen, IO[bytes]]:
    """Spawn app.highfreq.pretrain for one symbol (non-blocking).

    The subprocess inherits an env with OMP_NUM_THREADS/MKL_NUM_THREADS
    capped so concurrent workers don't oversubscribe the CPU pool.
    """
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(threads_per_worker)
    env["MKL_NUM_THREADS"] = str(threads_per_worker)
    env["OPENBLAS_NUM_THREADS"] = str(threads_per_worker)

    cmd = build_pretrain_60m_cmd(symbol, parquet, weights_dir)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(log_path, "wb")
    logger.info("%s: launching pretrain (threads=%d, log=%s)",
                symbol, threads_per_worker, log_path)
    try:
        proc = subprocess.Popen(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT)
    except Exception:
        fh.close()
        raise
    return proc, fh


def _validate_cbm(cbm_path: Path) -> bool:
    try:
        from catboost import CatBoostClassifier
        m = CatBoostClassifier()
        m.load_model(str(cbm_path))
        return True
    except Exception as exc:
        logger.error("validate %s: %s", cbm_path, exc)
        return False


def _collect_result(
    symbol: str, weights_dir: Path, rc: int, elapsed: float,
) -> dict:
    sym_l = symbol.lower()
    cbm_out = weights_dir / f"{sym_l}_60m.cbm"
    json_out = weights_dir / f"{sym_l}_60m_metrics.json"
    result = {
        "symbol": symbol,
        "ok": rc == 0 and cbm_out.exists(),
        "rc": int(rc),
        "elapsed_seconds": round(elapsed, 1),
        "cbm_path": str(cbm_out),
        "json_path": str(json_out),
        "cbm_size_kb": (cbm_out.stat().st_size // 1024
                        if cbm_out.exists() else 0),
    }
    if json_out.exists():
        try:
            metrics = json.loads(json_out.read_text(encoding="utf-8"))
            result["dir_acc_mean"] = metrics.get("dir_acc_mean")
            result["dir_acc_ci_low"] = metrics.get("dir_acc_ci_low")
            result["dir_acc_ci_high"] = metrics.get("dir_acc_ci_high")
            result["n_folds"] = metrics.get("n_folds")
        except Exception as exc:
            logger.warning("%s: metrics JSON read failed: %s", symbol, exc)
    return result


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--symbols", default="BTCUSDT,ETHUSDT,BNBUSDT")
    p.add_argument("--years", type=float, default=3.0)
    p.add_argument("--weights-dir", default="weights/highfreq")
    p.add_argument("--data-dir", default="data/historical")
    p.add_argument("--skip-download", action="store_true")
    p.add_argument("--serial", action="store_true",
                   help="disable parallelism (for debugging)")
    p.add_argument("--threads-per-worker", type=int, default=0,
                   help="OMP threads per pretrain (0 = auto cpu_count // n_symbols)")
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)

    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stdout,
    )

    symbols = [s.strip().upper() for s in args.symbols.split(",") if s.strip()]
    weights_dir = Path(args.weights_dir)
    data_dir = Path(args.data_dir)
    weights_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    ncpu = os.cpu_count() or 4
    threads = (args.threads_per_worker
               if args.threads_per_worker > 0
               else max(1, ncpu // max(1, len(symbols))))

    logger.info("=" * 60)
    logger.info(
        "HFT 60m training v2: symbols=%s years=%.1f parallel=%s threads/worker=%d cpu=%d",
        symbols, args.years, not args.serial, threads, ncpu,
    )

    # ─── 1. Download (serial, network-bound, cheap) ────────────────
    parquets: dict[str, Path] = {}
    for sym in symbols:
        if args.skip_download:
            pq = data_dir / f"{sym.lower()}_1h_klines.parquet"
            if not pq.exists():
                logger.error("%s: --skip-download but %s missing", sym, pq)
                continue
            parquets[sym] = pq
            continue
        pq = _download_klines(sym, args.years, data_dir)
        if pq is not None:
            parquets[sym] = pq

    # ─── 2. Pretrain (parallel or serial) ───────────────────────────
    results: list[dict] = []
    if args.serial:
        for sym in symbols:
            if sym not in parquets:
                results.append({"symbol": sym, "ok": False,
                                "reason": "no_parquet"})
                continue
            log_path = weights_dir / f"{sym.lower()}_60m_train.log"
            t0 = time.monotonic()
            proc, fh = _launch_pretrain(sym, parquets[sym], weights_dir,
                                        threads, log_path)
            try:
                rc = proc.wait()
            finally:
                fh.close()
            elapsed = time.monotonic() - t0
            results.append(_collect_result(sym, weights_dir, rc, elapsed))
    else:
        # Spawn all pretrains concurrently.
        running: dict[str, tuple[subprocess.Popen, IO[bytes], float]] = {}
        for sym in symbols:
            if sym not in parquets:
                results.append({"symbol": sym, "ok": False,
                                "reason": "no_parquet"})
                continue
            log_path = weights_dir / f"{sym.lower()}_60m_train.log"
            t0 = time.monotonic()
            proc, fh = _launch_pretrain(sym, parquets[sym], weights_dir,
                                        threads, log_path)
            running[sym] = (proc, fh, t0)

        # Wait for each (poll every 30s; log progress).
        try:
            while running:
                done_syms: list[str] = []
                for sym, (proc, fh, t0) in running.items():
                    rc = proc.poll()
                    if rc is not None:
                        fh.close()
                        elapsed = time.monotonic() - t0
                        logger.info("%s: pretrain finished (rc=%d, %.0fs)",
                                    sym, rc, elapsed)
                        results.append(
                            _collect_result(sym, weights_dir, rc, elapsed)
                        )
                        done_syms.append(sym)
                for sym in done_syms:
                    del running[sym]
                if running:
                    time.sleep(30)
        finally:
            for _proc, fh, _t0 in running.values():
                fh.close()

    # ─── 3. Validate each .cbm ──────────────────────────────────────
    for r in results:
        if not r.get("ok"):
            logger.warning("%s ✗ rc=%s reason=%s",
                           r["symbol"], r.get("rc"), r.get("reason"))
            continue
        if not _validate_cbm(Path(r["cbm_path"])):
            r["ok"] = False
            r["reason"] = "validate_failed"
            logger.error("%s ✗ cbm reload failed", r["symbol"])
        else:
            logger.info(
                "%s ✓  CBM %d KB · dir_acc=%s · folds=%s · %.0fs",
                r["symbol"], r["cbm_size_kb"],
                r.get("dir_acc_mean"), r.get("n_folds"),
                r["elapsed_seconds"],
            )

    # ─── 4. Summary ─────────────────────────────────────────────────
    summary = {
        "generated_at": datetime.now(tz=timezone.utc).isoformat(),
        "symbols": symbols, "years_history": args.years,
        "weights_dir": str(weights_dir), "results": results,
        "n_ok": sum(1 for r in results if r.get("ok")),
        "parallel": not args.serial,
        "threads_per_worker": threads,
    }
    summary_path = weights_dir / "60m_training_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    logger.info("wrote %s", summary_path)

    print()
    print("Сводка обучения 60-минутных моделей:")
    for r in results:
        if r.get("ok"):
            print(
                f"  {r['symbol']:<8} ✓  dir_acc={r.get('dir_acc_mean','NA')} "
                f"n_folds={r.get('n_folds','NA')}  size={r.get('cbm_size_kb',0)} KB "
                f"elapsed={r.get('elapsed_seconds',0):.0f}s"
            )
        else:
            print(f"  {r['symbol']:<8} ✗  {r.get('reason', r.get('rc'))}")
    print()
    print("rsync на Tokyo:")
    print(f"  rsync -avz {weights_dir}/*_60m.* "
          "root@147.45.49.40:/opt/neucast/weights/highfreq/")
    return 0 if all(r.get("ok") for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
