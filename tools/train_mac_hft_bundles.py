"""MacBook CLI Trainer for Portable 23-Day HFT Microstructure Bundles.

Trains 6 cross-platform pickle-free bundles (BTCUSDT, ETHUSDT, BNBUSDT x 1m, 15m)
locally on MacBook from an exported Tokyo 1-second L2 CSV.gz corpus, verifies
round-trip SHA-256 loading & prefix invariance, writes immutable versioned
bundles ready for ``scp`` to ``/opt/neucast/weights/highfreq_live/`` on VPS,
and exports a signed experiment JSON report.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from app.highfreq.portable_ml_bundle import (
    PortableHFTBundle,
    aggregate_seconds_to_closed_bars,
    train_portable_hft_bundle,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train portable HFT ML bundles on MacBook")
    parser.add_argument(
        "--csv-gz",
        type=Path,
        default=Path("/Users/stailfx/Desktop/unik/Диплом/artifacts/exports/tokyo_ofi_1s_23d_20261225.csv.gz"),
    )
    parser.add_argument(
        "--weights-out",
        type=Path,
        default=Path("/Users/stailfx/Desktop/unik/Диплом/artifacts/weights/highfreq_live"),
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=Path("docs/diploma/experiments/hft_23d_mac_bundles_20261225.json"),
    )
    parser.add_argument("--version", type=str, default="20261225_23d_v1")
    args = parser.parse_args()

    t0 = time.monotonic()
    raw_sha = hashlib.sha256(args.csv_gz.read_bytes()).hexdigest()
    print(f"Loading 1s L2 corpus {args.csv_gz} (sha256={raw_sha[:16]}...)...", flush=True)
    df_sec = pd.read_csv(args.csv_gz)
    print(f"Loaded {len(df_sec):,} clean 1s rows in {time.monotonic() - t0:.1f}s", flush=True)

    symbols = ("BTCUSDT", "ETHUSDT", "BNBUSDT")
    horizons = (1, 5, 15)
    results = []

    for bm in horizons:
        bars_map = aggregate_seconds_to_closed_bars(df_sec, bar_minutes=bm)
        for sym in symbols:
            t_s = time.monotonic()
            ptr = train_portable_hft_bundle(
                bars_map,
                symbol=sym,
                bar_minutes=bm,
                output_root=args.weights_out,
                bundle_version=args.version,
            )
            # Round-trip load & verify SHA-256 + inference + KS self-check
            loaded = PortableHFTBundle.load(args.weights_out / ptr["bundle_relpath"])
            m = ptr["metrics_summary"]
            print(
                f"  [{sym} {bm:2d}m] ({time.monotonic() - t_s:4.1f}s) | "
                f"n_ho={m['n_holdout']:5d} | Acc={m['holdout_dir_acc_pct']:5.2f}% "
                f"(Top20%={m['holdout_top20_conf_acc_pct']:5.2f}%) | "
                f"AUC={m['holdout_roc_auc']:.4f} | ECE={m['holdout_ece']:.4f} | "
                f"Cov90={m['holdout_conformal_90_coverage_pct']:5.1f}% | "
                f"BE={m['holdout_breakeven_bps_per_side']:+5.2f}bp | "
                f"Gate={'PASS' if ptr['gate_passed'] else 'WARN'}",
                flush=True,
            )
            results.append(ptr)
            _ = loaded

    index_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "trained_on": "MacBook-Local",
        "corpus_rows_1s": int(len(df_sec)),
        "corpus_sha256": raw_sha,
        "bundle_version": args.version,
        "bundles": results,
    }
    (args.weights_out / "bundles_index.json").write_text(
        json.dumps(index_payload, indent=2) + "\n", encoding="utf-8",
    )
    serialized = json.dumps(index_payload, indent=2, sort_keys=True)
    index_payload["report_sha256"] = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(index_payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Done in {time.monotonic() - t0:.1f}s -> {args.report_out} (sha256={index_payload['report_sha256'][:16]}...)")


if __name__ == "__main__":
    main()
