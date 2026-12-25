"""Lightweight VPS Inference & KS-Drift Runner for MacBook-Trained HFT Bundles.

Strictly SIM-ONLY & INFERENCE-ONLY (never trains on the VPS; <60 MB RAM):
  1. Queries the last 36 hours of 1-second Spot L2 rows (``highfreq_ofi_1s``)
     plus the latest 1-second Perpetual Futures snapshot
     (``highfreq_futures_ofi_1s``) from local PostgreSQL.
  2. Loads SHA-256-verified portable bundles from ``/opt/neucast/weights/highfreq_live``
     via ``.active.json`` pointers (BTCUSDT, ETHUSDT, BNBUSDT x 1m, 15m).
  3. Computes live calibrated ``P(up)``, 90% split-conformal return-bps bounds,
     Garleanu-Pedersen hysteresis signal (``LONG / SHORT / FLAT``), Spot-Perp
     live basis bps, and 3-hour ``median_ks`` covariate-shift status.
  4. Atomically writes ``ml_live_state.json`` and exports Prometheus gauges to
     ``neucast_ml_live.prom``.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import asyncpg
import pandas as pd

from app.highfreq.feature_pipeline_hybrid import build_hybrid_microstructure_features
from app.highfreq.portable_ml_bundle import (
    PortableHFTBundle,
    aggregate_seconds_to_closed_bars,
)
from app.highfreq.portfolio_live_runner import _atomic_write_text

logger = logging.getLogger("neucast.live_ml")

DEFAULT_WEIGHTS_ROOT = Path(os.environ.get("NEUCAST_HFT_WEIGHTS_DIR", "/opt/neucast/weights/highfreq_live"))
DEFAULT_STATE_DIR = Path(os.environ.get("NEUCAST_PORTFOLIO_STATE_DIR", "/var/lib/neucast-portfolio-paper"))


def _normalise_dsn(dsn: str) -> str:
    if dsn.startswith("postgres://"):
        return "postgresql://" + dsn[len("postgres://"):]
    return dsn


async def _fetch_recent_l2_from_pg(
    dsn: str,
    *,
    symbols: tuple[str, ...] = ("BTCUSDT", "ETHUSDT", "BNBUSDT"),
    lookback_hours: int = 36,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]], int]:
    conn = await asyncpg.connect(_normalise_dsn(dsn), command_timeout=20)
    try:
        now_sec = int(time.time())
        since_sec = now_sec - int(lookback_hours * 3600)
        rows = await conn.fetch(
            """
            SELECT extract(epoch FROM ts)::bigint AS ts_sec,
                   symbol, ofi, microprice, depth_imb,
                   spread_bps, trade_imb, vpin, n_updates
            FROM highfreq_ofi_1s
            WHERE ts >= to_timestamp($1)
              AND symbol = ANY($2::text[])
              AND microprice > 0
              AND n_updates > 0
            ORDER BY ts ASC
            """,
            float(since_sec),
            list(symbols),
        )
        fut_rows = await conn.fetch(
            """
            SELECT DISTINCT ON (symbol)
                   symbol,
                   extract(epoch FROM ts)::bigint AS ts_sec,
                   microprice AS fut_microprice,
                   ofi AS fut_ofi,
                   depth_imb AS fut_depth_imb,
                   spread_bps AS fut_spread_bps,
                   funding_rate
            FROM highfreq_futures_ofi_1s
            WHERE symbol = ANY($1::text[])
              AND ts >= to_timestamp($2)
              AND microprice > 0
            ORDER BY symbol, ts DESC
            """,
            list(symbols),
            float(now_sec - 600),
        )
        oi_rows: list[Any] = []
        try:
            oi_rows = await conn.fetch(
                """
                SELECT DISTINCT ON (symbol)
                       symbol,
                       extract(epoch FROM ts)::bigint AS ts_sec,
                       open_interest_usd,
                       top_ls_ratio,
                       global_ls_ratio,
                       taker_buy_sell_ratio
                FROM highfreq_oi_crowding_15m
                ORDER BY symbol, ts DESC
                """
            )
        except Exception:
            oi_rows = []
    finally:
        await conn.close()

    if not rows:
        df_sec = pd.DataFrame(
            columns=["ts_sec", "symbol", "ofi", "microprice", "depth_imb", "spread_bps", "trade_imb", "vpin", "n_updates"]
        )
    else:
        df_sec = pd.DataFrame(
            rows,
            columns=["ts_sec", "symbol", "ofi", "microprice", "depth_imb", "spread_bps", "trade_imb", "vpin", "n_updates"],
        )

    fut_latest: dict[str, dict[str, Any]] = {}
    for r in fut_rows:
        fut_latest[str(r["symbol"])] = {
            "ts_sec": int(r["ts_sec"]),
            "fut_microprice": float(r["fut_microprice"]),
            "fut_ofi": float(r["fut_ofi"] or 0.0),
            "fut_depth_imb": float(r["fut_depth_imb"] or 0.0),
            "fut_spread_bps": float(r["fut_spread_bps"] or 0.0),
            "funding_rate": float(r["funding_rate"]) if r["funding_rate"] is not None else None,
        }
    for r in oi_rows:
        sym = str(r["symbol"])
        fut_latest.setdefault(sym, {})["oi"] = {
            "ts_sec": int(r["ts_sec"]),
            "open_interest_usd": float(r["open_interest_usd"] or 0.0),
            "top_ls_ratio": float(r["top_ls_ratio"] or 1.0),
            "global_ls_ratio": float(r["global_ls_ratio"] or 1.0),
            "taker_buy_sell_ratio": float(r["taker_buy_sell_ratio"] or 1.0),
        }
    return df_sec, fut_latest, now_sec


def evaluate_live_bundles(
    df_sec: pd.DataFrame,
    *,
    weights_root: Path,
    fut_latest: dict[str, dict[str, Any]] | None = None,
    prev_signals: dict[str, str] | None = None,
    now_sec: int | None = None,
) -> dict[str, Any]:
    """Evaluate all active portable bundles on recent 1-second L2 history."""
    fut_map = fut_latest or {}
    prev_sig = prev_signals or {}
    cutoff = int(now_sec) if now_sec is not None else (int(df_sec["ts_sec"].max()) if not df_sec.empty else int(time.time()))

    active_files = sorted(weights_root.glob("*/.active.json"))
    bars_cache: dict[int, dict[str, pd.DataFrame]] = {}
    signals: list[dict[str, Any]] = []

    for af in active_files:
        ptr = json.loads(af.read_text(encoding="utf-8"))
        bdir = weights_root / ptr["bundle_relpath"]
        bundle = PortableHFTBundle.load(bdir)
        sym = str(bundle.spec["symbol"])
        bm = int(bundle.spec["bar_minutes"])
        slot = f"{sym}_{bm}m"

        if bm not in bars_cache:
            bars_cache[bm] = aggregate_seconds_to_closed_bars(df_sec, bar_minutes=bm, max_closed_ts_sec=cutoff)
        bmap = bars_cache[bm]
        if sym not in bmap or len(bmap[sym]) < 5:
            continue

        df_sym = bmap[sym].sort_values("minute").reset_index(drop=True)
        peers = {k: v for k, v in bmap.items() if k != sym}
        X_df = build_hybrid_microstructure_features(df_sym, peer_bars=peers)

        probs = bundle.predict_proba_up(X_df)
        p_now = float(probs[-1])
        exp_bps, lo90_bps, hi90_bps = bundle.predict_expected_return_bps(probs[-1:])

        ent = float(bundle.spec["hysteresis_enter"])
        ex = float(bundle.spec["hysteresis_exit"])
        cur_pos = prev_sig.get(slot, "FLAT")
        if cur_pos == "FLAT":
            if p_now >= ent:
                new_pos = "LONG"
            elif p_now <= 1.0 - ent:
                new_pos = "SHORT"
            else:
                new_pos = "FLAT"
        elif cur_pos == "LONG":
            new_pos = "FLAT" if p_now < ex else ("SHORT" if p_now <= 1.0 - ent else "LONG")
        else:
            new_pos = "FLAT" if p_now > 1.0 - ex else ("LONG" if p_now >= ent else "SHORT")

        # KS drift over latest 3 hours (180 bars for 1m; 36 bars = 9h for 15m so sample >= 30)
        drift_win = 180 if bm == 1 else 36
        drift = bundle.compute_ks_drift(X_df.iloc[-drift_win:])

        spot_px = float(df_sym["microprice_close"].iloc[-1])
        f_info = fut_map.get(sym, {})
        fut_px = f_info.get("fut_microprice")
        basis_bps = round(((fut_px / spot_px) - 1.0) * 1e4, 2) if (fut_px and spot_px > 0) else None

        signals.append({
            "slot": slot,
            "symbol": sym,
            "bar_minutes": bm,
            "gate_passed": bool(ptr.get("gate_passed", True)),
            "bundle_version": str(bundle.spec["bundle_version"]),
            "bar_ts_utc": df_sym["minute"].iloc[-1].isoformat(),
            "spot_microprice": round(spot_px, 4),
            "fut_microprice": round(fut_px, 4) if fut_px else None,
            "spot_perp_basis_bps": basis_bps,
            "prob_up": round(p_now, 4),
            "expected_move_bps": round(float(exp_bps[0]), 3),
            "conformal_90_bps": [round(float(lo90_bps[0]), 2), round(float(hi90_bps[0]), 2)],
            "hysteresis_signal": new_pos,
            "enter_threshold": ent,
            "exit_threshold": ex,
            "drift": drift,
            "holdout_auc": ptr["metrics_summary"]["holdout_roc_auc"],
            "holdout_acc_pct": ptr["metrics_summary"]["holdout_dir_acc_pct"],
            "holdout_ece": ptr["metrics_summary"]["holdout_ece"],
        })

    # Attach latest OI crowding summary across tracked universe
    oi_summary = []
    for sym, info in sorted(fut_map.items()):
        if "oi" in info:
            oi_summary.append({"symbol": sym, **info["oi"]})

    return {
        "schema": "neucast.ml_live_state.v1",
        "is_paper_only": True,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_1s_rows_window": int(len(df_sec)),
        "n_active_bundles": len(signals),
        "signals": signals,
        "oi_crowding_count": len(oi_summary),
        "oi_crowding_top": sorted(oi_summary, key=lambda r: -r["open_interest_usd"])[:12],
    }


def format_ml_prometheus_metrics(state: dict[str, Any]) -> str:
    lines = [
        "# HELP neucast_ml_prob_up Calibrated probability of upward move",
        "# TYPE neucast_ml_prob_up gauge",
    ]
    for s in state.get("signals", []):
        lbl = f'symbol="{s["symbol"]}",horizon="{s["bar_minutes"]}m"'
        lines.append(f"neucast_ml_prob_up{{{lbl}}} {s['prob_up']:.4f}")
    lines += [
        "# HELP neucast_ml_drift_median_ks Median feature KS distance against reference window",
        "# TYPE neucast_ml_drift_median_ks gauge",
    ]
    for s in state.get("signals", []):
        lbl = f'symbol="{s["symbol"]}",horizon="{s["bar_minutes"]}m"'
        lines.append(f"neucast_ml_drift_median_ks{{{lbl}}} {s['drift']['median_ks']:.4f}")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="NeuCast Live HFT ML Inference & KS-Drift Runner")
    parser.add_argument("--weights-root", type=Path, default=DEFAULT_WEIGHTS_ROOT)
    parser.add_argument("--state-dir", type=Path, default=DEFAULT_STATE_DIR)
    parser.add_argument("--prom-out", type=Path, default=None)
    parser.add_argument("--lookback-hours", type=int, default=36)
    args = parser.parse_args()

    dsn = os.environ.get("DATABASE_URL", "").strip()
    if not dsn:
        raise SystemExit("DATABASE_URL is required")

    prev_map: dict[str, str] = {}
    state_fp = args.state_dir / "ml_live_state.json"
    if state_fp.exists():
        try:
            old = json.loads(state_fp.read_text(encoding="utf-8"))
            prev_map = {s["slot"]: s["hysteresis_signal"] for s in old.get("signals", [])}
        except Exception:
            prev_map = {}

    df_sec, fut_latest, now_sec = asyncio.run(
        _fetch_recent_l2_from_pg(dsn, lookback_hours=args.lookback_hours),
    )
    state = evaluate_live_bundles(
        df_sec,
        weights_root=args.weights_root,
        fut_latest=fut_latest,
        prev_signals=prev_map,
        now_sec=now_sec,
    )
    _atomic_write_text(state_fp, json.dumps(state, indent=2, ensure_ascii=False) + "\n")
    prom_txt = format_ml_prometheus_metrics(state)
    _atomic_write_text(args.state_dir / "ml_live.prom", prom_txt)
    if args.prom_out is not None:
        _atomic_write_text(args.prom_out, prom_txt)
    logger.info(
        "Evaluated %d live ML bundles on %d 1s rows | oi_symbols=%d",
        state["n_active_bundles"],
        state["n_1s_rows_window"],
        state["oi_crowding_count"],
    )


if __name__ == "__main__":
    main()
