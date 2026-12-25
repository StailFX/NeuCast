"""MacBook CLI Trainer for All 27 Global Multi-Asset Daily Bundles.

Fetches 6 years of daily OHLCV via Yahoo Chart v8 JSON, trains 27 portable
pickle-free bundles (CatBoost + Ridge + Split-Conformal 90% Fan + López de Prado
Meta-Labeling), verifies SHA-256 round-trip load, and writes weights ready for
``scp`` to ``/opt/neucast/weights/daily_live/`` on Tokyo VPS.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from app.highfreq.portable_daily_bundle import (
    DAILY_27_ASSETS,
    PortableDailyBundle,
    fetch_yahoo_daily_ohlcv,
    train_portable_daily_bundle,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train 27 portable Daily ML bundles on MacBook")
    parser.add_argument(
        "--weights-out",
        type=Path,
        default=Path("/Users/stailfx/Desktop/unik/Диплом/artifacts/weights/daily_live"),
    )
    parser.add_argument(
        "--report-out",
        type=Path,
        default=Path("docs/diploma/experiments/daily_27_mac_bundles_20261225.json"),
    )
    parser.add_argument("--version", type=str, default="20261225_daily_v1")
    args = parser.parse_args()

    t0 = time.monotonic()
    results = []
    for idx_i, (tk, asset, cls) in enumerate(DAILY_27_ASSETS, start=1):
        ts = time.monotonic()
        df = fetch_yahoo_daily_ohlcv(tk, range_str="6y")
        ptr = train_portable_daily_bundle(
            df,
            ticker=tk,
            asset=asset,
            asset_class=cls,
            output_root=args.weights_out,
            bundle_version=args.version,
        )
        # Verify SHA-256 round-trip load + forecast fan build
        loaded = PortableDailyBundle.load(args.weights_out / ptr["bundle_relpath"])
        fan_probe = loaded.build_forecast_fan(df.tail(120), days_ahead=30)
        assert len(fan_probe["forecast_fan"]) == 30
        m = ptr["metrics"]
        print(
            f"  [{idx_i:2d}/27] {tk:8s} ({time.monotonic() - ts:4.2f}s) | "
            f"MAPE={m['mape_pct']:5.2f}% | R2={m['r2']:6.4f} | "
            f"DA={m['dir_acc_pct']:5.1f}% -> MetaTop35={m['meta_top35_dir_acc_pct']:5.1f}% | "
            f"Cov90={m['conformal_90_coverage_pct']:5.1f}%",
            flush=True,
        )
        results.append(ptr)

    mean_mape = round(float(np.mean([r["metrics"]["mape_pct"] for r in results])), 3)
    mean_da = round(float(np.mean([r["metrics"]["dir_acc_pct"] for r in results])), 2)
    mean_meta_da = round(float(np.mean([r["metrics"]["meta_top35_dir_acc_pct"] for r in results])), 2)
    mean_cov = round(float(np.mean([r["metrics"]["conformal_90_coverage_pct"] for r in results])), 2)

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "trained_on": "MacBook-Local",
        "bundle_version": args.version,
        "n_assets": len(results),
        "summary": {
            "mean_mape_pct": mean_mape,
            "mean_dir_acc_pct": mean_da,
            "mean_meta_top35_dir_acc_pct": mean_meta_da,
            "mean_conformal_90_coverage_pct": mean_cov,
        },
        "bundles": results,
    }
    (args.weights_out / "daily_index.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )
    serialized = json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True)
    payload["report_sha256"] = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
    args.report_out.parent.mkdir(parents=True, exist_ok=True)
    args.report_out.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"\nTrained all {len(results)} daily bundles in {time.monotonic() - t0:.1f}s | "
        f"Mean MAPE={mean_mape}% | DA={mean_da}% -> MetaTop35={mean_meta_da}% | Cov90={mean_cov}%"
    )


if __name__ == "__main__":
    main()
