"""MacBook Downloader & Trainer for 15m (3 Majors, 1y) & 1h (15 Perps, 2.5y) USDM Perpetual ML Bundles.

Downloads official Binance Vision CDN monthly + December-2026 daily archives
(``https://data.binance.vision`` — geo-unrestricted static CloudFront zips) for:
  * 15 liquid USDM Perpetuals @ ``1h`` (``2024-06`` .. ``2026-12``, ~22,400 bars/symbol = ~336,000 bars)
  * 15 liquid USDM Perpetual ``fundingRate`` settlements (``2024-06`` .. ``2026-11``)
  * 3 Major USDM Perpetuals + Spot @ ``15m`` (``2025-12`` .. ``2026-12``, ~37,400 bars/symbol)

Caches the hydrated archive locally in ``artifacts/exports/``, trains pickle-free
CatBoost + LogReg + Isotonic bundles on MacBook Apple Silicon, verifies bit-exact
prefix invariance, and writes SHA-256 manifests ready for ``scp`` to Tokyo VPS.
"""
from __future__ import annotations

import concurrent.futures
import gzip
import hashlib
import io
import json
import ssl
import time
import urllib.error
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.highfreq.portable_perp_bundle import (
    PortablePerpMLBundle,
    attach_funding_and_spot_to_perp_bars,
    build_perp_intraday_features,
    train_portable_perp_bundle,
)
from app.highfreq.portfolio_live_runner import DEFAULT_UNIVERSE_15

VISION_BASE = "https://data.binance.vision"
ARTIFACTS_ROOT = Path("/Users/stailfx/Desktop/unik/Диплом/artifacts")
CACHE_GZ = ARTIFACTS_ROOT / "exports/binance_perp_15m_1h_dataset_20261227.json.gz"
WEIGHTS_OUT = ARTIFACTS_ROOT / "weights/perp_intraday_live"
REPORT_OUT = Path("docs/diploma/experiments/perp_intraday_15m_1h_bundles_20261227.json")


def _build_ssl_ctx() -> ssl.SSLContext:
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        return ssl.create_default_context()


_SSL_CTX = _build_ssl_ctx()


def _ts_to_sec(raw_val: str | int) -> int:
    v = int(raw_val)
    if v >= 10**14:
        return v // 1_000_000
    if v >= 10**11:
        return v // 1_000
    return v


def _ts_to_ms(raw_val: str | int) -> int:
    v = int(raw_val)
    if v >= 10**14:
        return v // 1_000
    if v >= 10**11:
        return v
    return v * 1_000


def _fetch_vision_zip_lines(url: str, retries: int = 3) -> list[str]:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "NeuCast-MacTrainer/5.0"})
            with urllib.request.urlopen(req, timeout=20, context=_SSL_CTX) as resp:
                raw = resp.read()
            zf = zipfile.ZipFile(io.BytesIO(raw))
            txt = zf.read(zf.namelist()[0]).decode("utf-8", errors="ignore")
            return [ln.strip() for ln in txt.splitlines() if ln.strip()]
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return []
            if attempt == retries - 1:
                return []
            time.sleep(0.4 * (attempt + 1))
        except Exception:
            if attempt == retries - 1:
                return []
            time.sleep(0.4 * (attempt + 1))
    return []


def _month_list(start_ym: tuple[int, int], end_ym: tuple[int, int]) -> list[str]:
    y, m = start_ym
    ey, em = end_ym
    out: list[str] = []
    while (y, m) <= (ey, em):
        out.append(f"{y:04d}-{m:02d}")
        m += 1
        if m > 12:
            m = 1
            y += 1
    return out


def _parse_kline_csv_lines(lines: list[str], *, spot_close_only: bool = False) -> list[list[Any]]:
    rows: list[list[Any]] = []
    for ln in lines:
        if not ln[0].isdigit():
            continue
        p = ln.split(",")
        if len(p) < 10:
            continue
        osec = _ts_to_sec(p[0])
        if spot_close_only:
            rows.append([osec, float(p[4])])
        else:
            rows.append([
                osec,
                float(p[1]),
                float(p[2]),
                float(p[3]),
                float(p[4]),
                float(p[5]),
                float(p[7]),
                int(float(p[8])),
                float(p[9]),
            ])
    return rows


def _parse_funding_csv_lines(lines: list[str]) -> list[list[Any]]:
    rows: list[list[Any]] = []
    for ln in lines:
        if not ln[0].isdigit():
            continue
        p = ln.split(",")
        if len(p) < 3:
            continue
        rows.append([_ts_to_ms(p[0]), float(p[2])])
    return rows


def download_or_load_dataset() -> dict[str, Any]:
    if CACHE_GZ.exists() and CACHE_GZ.stat().st_size > 1_000_000:
        print(f"Loading cached Binance Perp 15m/1h archive: {CACHE_GZ}", flush=True)
        return json.loads(gzip.decompress(CACHE_GZ.read_bytes()).decode("utf-8"))

    months_1h = _month_list((2024, 6), (2026, 11))
    months_15m = _month_list((2025, 12), (2026, 11))
    dec_days = [f"2026-12-{d:02d}" for d in range(1, 26)]

    print(
        f"Downloading Binance Vision CDN archives ({len(months_1h)}m + {len(dec_days)}d 1h x 15 perps, "
        f"{len(months_15m)}m + {len(dec_days)}d 15m Perp+Spot x 3 majors)...",
        flush=True,
    )

    def _download_urls_parallel(urls: list[str], workers: int = 24) -> list[str]:
        all_lines: list[str] = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            for lines in pool.map(_fetch_vision_zip_lines, urls):
                all_lines.extend(lines)
        return all_lines

    data_1h: dict[str, Any] = {}
    funding_all: dict[str, Any] = {}
    for sym in DEFAULT_UNIVERSE_15:
        k_urls = [
            f"{VISION_BASE}/data/futures/um/monthly/klines/{sym}/1h/{sym}-1h-{ym}.zip"
            for ym in months_1h
        ] + [
            f"{VISION_BASE}/data/futures/um/daily/klines/{sym}/1h/{sym}-1h-{dd}.zip"
            for dd in dec_days
        ]
        f_urls = [
            f"{VISION_BASE}/data/futures/um/monthly/fundingRate/{sym}/{sym}-fundingRate-{ym}.zip"
            for ym in months_1h
        ]
        kl_rows = _parse_kline_csv_lines(_download_urls_parallel(k_urls, workers=24))
        fn_rows = _parse_funding_csv_lines(_download_urls_parallel(f_urls, workers=16))
        # Deduplicate & sort by timestamp
        kl_dedup = list({r[0]: r for r in kl_rows}.values())
        kl_dedup.sort(key=lambda r: r[0])
        fn_dedup = list({r[0]: r for r in fn_rows}.values())
        fn_dedup.sort(key=lambda r: r[0])
        data_1h[sym] = kl_dedup
        funding_all[sym] = fn_dedup
        print(f"  [1h] {sym:8s}: {len(kl_dedup):6d} closed bars | {len(fn_dedup):4d} funding prints", flush=True)

    data_15m: dict[str, Any] = {}
    spot_15m: dict[str, Any] = {}
    for sym in ("BTCUSDT", "ETHUSDT", "BNBUSDT"):
        p_urls = [
            f"{VISION_BASE}/data/futures/um/monthly/klines/{sym}/15m/{sym}-15m-{ym}.zip"
            for ym in months_15m
        ] + [
            f"{VISION_BASE}/data/futures/um/daily/klines/{sym}/15m/{sym}-15m-{dd}.zip"
            for dd in dec_days
        ]
        s_urls = [
            f"{VISION_BASE}/data/spot/monthly/klines/{sym}/15m/{sym}-15m-{ym}.zip"
            for ym in months_15m
        ] + [
            f"{VISION_BASE}/data/spot/daily/klines/{sym}/15m/{sym}-15m-{dd}.zip"
            for dd in dec_days
        ]
        p_rows = _parse_kline_csv_lines(_download_urls_parallel(p_urls, workers=20))
        s_rows = _parse_kline_csv_lines(_download_urls_parallel(s_urls, workers=20), spot_close_only=True)
        p_dedup = sorted({r[0]: r for r in p_rows}.values(), key=lambda r: r[0])
        s_dedup = sorted({r[0]: r for r in s_rows}.values(), key=lambda r: r[0])
        data_15m[sym] = p_dedup
        spot_15m[sym] = s_dedup
        print(f"  [15m] {sym:8s}: {len(p_dedup):6d} perp bars | {len(s_dedup):6d} spot bars", flush=True)

    payload = {
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": VISION_BASE,
        "perp_1h": data_1h,
        "perp_15m": data_15m,
        "spot_15m": spot_15m,
        "funding": funding_all,
    }
    CACHE_GZ.parent.mkdir(parents=True, exist_ok=True)
    CACHE_GZ.write_bytes(gzip.compress(json.dumps(payload).encode("utf-8"), compresslevel=6))
    print(f"Cached archive -> {CACHE_GZ} ({CACHE_GZ.stat().st_size / (1024*1024):.1f} MB)", flush=True)
    return payload


def _hydrate_frames(
    raw_klines_map: dict[str, list[Any]],
    funding_map: dict[str, list[Any]],
    *,
    bar_seconds: int,
    spot_map: dict[str, list[Any]] | None = None,
) -> dict[str, pd.DataFrame]:
    cols = ["open_sec", "open", "high", "low", "close", "vol", "qvol", "n_trades", "taker_buy"]
    out: dict[str, pd.DataFrame] = {}
    for sym, rows in raw_klines_map.items():
        base_df = pd.DataFrame(rows, columns=cols)
        out[sym] = attach_funding_and_spot_to_perp_bars(
            base_df,
            bar_seconds=bar_seconds,
            funding_rows=funding_map.get(sym),
            spot_rows=spot_map.get(sym) if spot_map else None,
        )
    return out


def main() -> None:
    t0 = time.monotonic()
    raw = download_or_load_dataset()

    frames_1h = _hydrate_frames(raw["perp_1h"], raw["funding"], bar_seconds=3600)
    frames_15m = _hydrate_frames(raw["perp_15m"], raw["funding"], bar_seconds=900, spot_map=raw.get("spot_15m"))

    # Verify strict prefix invariance on feature builder before training
    sub_1h = {k: v.iloc[-300:].copy() for k, v in list(frames_1h.items())[:4]}
    f_base = build_perp_intraday_features(sub_1h, "BTCUSDT", bar_seconds=3600)
    sub_pert = {k: v.copy() for k, v in sub_1h.items()}
    for d_p in sub_pert.values():
        d_p.iloc[220:, d_p.columns.get_loc("close")] *= 2.5
        d_p.iloc[220:, d_p.columns.get_loc("taker_buy")] *= 3.0
    f_pert = build_perp_intraday_features(sub_pert, "BTCUSDT", bar_seconds=3600)
    max_pref_diff = float(np.max(np.abs(f_base.iloc[:220].to_numpy() - f_pert.iloc[:220].to_numpy())))
    assert max_pref_diff == 0.0, f"Prefix invariance violated: {max_pref_diff}"

    bundles: list[dict[str, Any]] = []
    # 1. Pooled 15-Pair 1h Perpetual ML Bundle
    print("\nTraining Pooled 15-Pair 1h USDM Perpetual ML Bundle...", flush=True)
    ptr_1h = train_portable_perp_bundle(
        frames_1h,
        horizon_label="1h",
        bar_seconds=3600,
        target_symbols=sorted(frames_1h.keys()),
        output_root=WEIGHTS_OUT,
        slot_name="PERP_15P_1h",
        deadband_bps=2.5,
    )
    loaded_1h = PortablePerpMLBundle.load(WEIGHTS_OUT / ptr_1h["bundle_relpath"])
    _ = loaded_1h.predict_proba_and_expected_pct(f_base.tail(10))
    m1 = ptr_1h["metrics"]
    print(
        f"  [PERP_15P_1h] Train={m1['n_train']:,} Holdout={m1['n_holdout']:,} | "
        f"DirAcc={m1['holdout_dir_acc_pct']:.2f}% | Top20={m1['holdout_top20_conf_acc_pct']:.2f}% | "
        f"BigMove={m1['holdout_big_move_acc_pct']:.2f}% | AUC={m1['holdout_roc_auc']:.4f} | "
        f"ECE={m1['holdout_ece']:.4f} | PT z={m1['pesaran_timmermann_z']:.2f} (p={m1['pesaran_timmermann_pvalue']:.6f})",
        flush=True,
    )
    bundles.append(ptr_1h)

    # 2. Per-symbol 15m USDM Perpetual + Spot-Basis ML Bundles (BTC, ETH, BNB)
    for sym in ("BTCUSDT", "ETHUSDT", "BNBUSDT"):
        slot = f"{sym}_PERP_15m"
        ptr_15 = train_portable_perp_bundle(
            frames_15m,
            horizon_label="15m",
            bar_seconds=900,
            target_symbols=[sym],
            output_root=WEIGHTS_OUT,
            slot_name=slot,
            deadband_bps=1.5,
        )
        _ = PortablePerpMLBundle.load(WEIGHTS_OUT / ptr_15["bundle_relpath"])
        ms = ptr_15["metrics"]
        print(
            f"  [{slot:16s}] Train={ms['n_train']:,} Holdout={ms['n_holdout']:,} | "
            f"DirAcc={ms['holdout_dir_acc_pct']:.2f}% | Top20={ms['holdout_top20_conf_acc_pct']:.2f}% | "
            f"BigMove={ms['holdout_big_move_acc_pct']:.2f}% | AUC={ms['holdout_roc_auc']:.4f} | "
            f"ECE={ms['holdout_ece']:.4f} | PT z={ms['pesaran_timmermann_z']:.2f} (p={ms['pesaran_timmermann_pvalue']:.6f})",
            flush=True,
        )
        bundles.append(ptr_15)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "trained_on": "MacBook-AppleSilicon-Local",
        "elapsed_seconds": round(time.monotonic() - t0, 2),
        "prefix_invariance_max_diff": max_pref_diff,
        "bundles": bundles,
    }
    raw_str = json.dumps(report, indent=2, sort_keys=True)
    report["report_sha256"] = hashlib.sha256(raw_str.encode("utf-8")).hexdigest()
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (WEIGHTS_OUT / "perp_intraday_index.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nCompleted in {report['elapsed_seconds']}s -> {REPORT_OUT}", flush=True)


if __name__ == "__main__":
    main()
