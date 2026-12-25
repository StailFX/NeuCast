"""Lightweight VPS Inference, KS-Drift, Live P(Y|X) Scoreboard & Squeeze Radar Runner.

Strictly SIM-ONLY & INFERENCE-ONLY (never trains on the VPS; <60 MB RAM):
  1. Queries the last 36 hours of 1-second Spot L2 rows (``highfreq_ofi_1s``),
     latest 1-second Perpetual Futures snapshot (``highfreq_futures_ofi_1s``),
     and 7-day 47-pair OI & Crowding Squeeze Radar (``highfreq_oi_crowding_15m``).
  2. Loads SHA-256-verified MacBook-trained portable bundles from
     ``/opt/neucast/weights/highfreq_live`` via ``.active.json`` pointers.
  3. Computes live calibrated ``P(up)``, 90% split-conformal return-bps bounds,
     Garleanu-Pedersen hysteresis signal, Spot-Perp basis, and 3-hour
     ``median_ks`` covariate-shift status ``P(X)``.
  4. Grades previously emitted forward predictions against subsequently realized
     closed-bar microprices (``ml_live_scoreboard.jsonl``) to monitor true live
     concept drift ``P(Y | X)`` (realized Win-Rate, Live Brier, shadow bps).
  5. Atomically writes ``ml_live_state.json`` and Prometheus ``neucast_ml_live.prom``.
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
import numpy as np
import pandas as pd

from app.highfreq.feature_pipeline_hybrid import build_hybrid_microstructure_features
from app.highfreq.oi_crowding_collector import query_squeeze_radar_from_pg
from app.highfreq.portable_ml_bundle import (
    PortableHFTBundle,
    aggregate_seconds_to_closed_bars,
)
from app.highfreq.portfolio_live_runner import _atomic_write_text

logger = logging.getLogger("neucast.live_ml")

DEFAULT_WEIGHTS_ROOT = Path(os.environ.get("NEUCAST_HFT_WEIGHTS_DIR", "/opt/neucast/weights/highfreq_live"))
DEFAULT_STATE_DIR = Path(os.environ.get("NEUCAST_PORTFOLIO_STATE_DIR", "/var/lib/neucast-portfolio-paper"))
MAX_SCOREBOARD_LINES = 5000


def _normalise_dsn(dsn: str) -> str:
    if dsn.startswith("postgres://"):
        return "postgresql://" + dsn[len("postgres://"):]
    return dsn


async def _fetch_recent_l2_from_pg(
    dsn: str,
    *,
    symbols: tuple[str, ...] = ("BTCUSDT", "ETHUSDT", "BNBUSDT"),
    lookback_hours: int = 36,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]], list[dict[str, Any]], int]:
    conn = await asyncpg.connect(_normalise_dsn(dsn), command_timeout=25)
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
        try:
            oi_radar = await query_squeeze_radar_from_pg(conn)
        except Exception as exc:
            logger.warning("OI squeeze radar query failed (non-fatal): %s", exc)
            oi_radar = []
    finally:
        await conn.close()

    cols = ["ts_sec", "symbol", "ofi", "microprice", "depth_imb", "spread_bps", "trade_imb", "vpin", "n_updates"]
    df_sec = pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)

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
    return df_sec, fut_latest, oi_radar, now_sec


def _step_hysteresis(cur_pos: str, p_now: float, ent: float, ex: float) -> str:
    if cur_pos == "FLAT":
        if p_now >= ent:
            return "LONG"
        if p_now <= 1.0 - ent:
            return "SHORT"
        return "FLAT"
    if cur_pos == "LONG":
        return "FLAT" if p_now < ex else ("SHORT" if p_now <= 1.0 - ent else "LONG")
    return "FLAT" if p_now > 1.0 - ex else ("LONG" if p_now >= ent else "SHORT")


def update_live_forward_scoreboard(
    state_dir: Path,
    *,
    slot_series: dict[str, dict[str, Any]],
    now_sec: int,
    deadband_bps: float = 0.25,
) -> dict[str, Any]:
    """Grade matured forward predictions against realized closed-bar prices and enqueue new bars.

    Maintains:
      - ``ml_pending_predictions.json`` — unmatured forward calls awaiting target bar close
      - ``ml_live_scoreboard.jsonl``    — immutable settled ``P(Y | X)`` audit records
    """
    state_dir.mkdir(parents=True, exist_ok=True)
    pend_fp = state_dir / "ml_pending_predictions.json"
    board_fp = state_dir / "ml_live_scoreboard.jsonl"

    pending: list[dict[str, Any]] = []
    if pend_fp.exists():
        try:
            pending = json.loads(pend_fp.read_text(encoding="utf-8"))
        except Exception:
            pending = []

    settled_rows: list[dict[str, Any]] = []
    if board_fp.exists():
        try:
            settled_rows = [
                json.loads(ln)
                for ln in board_fp.read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
        except Exception:
            settled_rows = []

    seen_keys: set[str] = {f"{r['slot']}:{r['pred_bar_sec']}" for r in settled_rows}

    # 1) Settle any pending prediction whose target_bar_sec is now closed & observed
    still_pending: list[dict[str, Any]] = []
    newly_settled: list[dict[str, Any]] = []

    for item in pending:
        slot = str(item["slot"])
        key = f"{slot}:{item['pred_bar_sec']}"
        if key in seen_keys:
            continue
        ser = slot_series.get(slot)
        px_map: dict[int, float] = ser["px_by_sec"] if ser else {}
        tgt_sec = int(item["target_bar_sec"])
        if tgt_sec in px_map:
            px0 = float(item["pred_close_px"])
            px1 = float(px_map[tgt_sec])
            if px0 > 0 and px1 > 0:
                ret_bps = ((px1 / px0) - 1.0) * 1e4
                p_up = float(item["prob_up"])
                sig = str(item["hysteresis_signal"])
                if abs(ret_bps) > deadband_bps:
                    y_true = 1 if ret_bps > 0 else 0
                    hit = int((p_up >= 0.5) == (ret_bps > 0))
                    brier = round(float((y_true - p_up) ** 2), 6)
                else:
                    y_true = -1
                    hit = None
                    brier = None
                shadow_bps = ret_bps if sig == "LONG" else (-ret_bps if sig == "SHORT" else 0.0)
                rec = {
                    "slot": slot,
                    "symbol": item["symbol"],
                    "bar_minutes": int(item["bar_minutes"]),
                    "pred_bar_sec": int(item["pred_bar_sec"]),
                    "target_bar_sec": tgt_sec,
                    "settled_at_utc": datetime.now(timezone.utc).isoformat(),
                    "prob_up": round(p_up, 4),
                    "hysteresis_signal": sig,
                    "realized_ret_bps": round(ret_bps, 3),
                    "y_true": y_true,
                    "hit": hit,
                    "brier": brier,
                    "shadow_gross_bps": round(shadow_bps, 3),
                }
                newly_settled.append(rec)
                seen_keys.add(key)
        elif now_sec - tgt_sec < 6 * 3600:
            still_pending.append(item)

    if newly_settled:
        settled_rows.extend(newly_settled)
        settled_rows = settled_rows[-MAX_SCOREBOARD_LINES:]
        _atomic_write_text(
            board_fp,
            "\n".join(json.dumps(r, ensure_ascii=False) for r in settled_rows) + "\n",
        )

    pending_keys = {f"{p['slot']}:{p['pred_bar_sec']}" for p in still_pending}

    # 2) Enqueue latest up to 3 closed bars per slot (captures every 1m bar between 2m timer ticks)
    for slot, ser in slot_series.items():
        bm = int(ser["bar_minutes"])
        step_sec = bm * 60
        bsecs: list[int] = ser["bucket_secs"]
        pxs: list[float] = ser["closes"]
        probs: np.ndarray = ser["probs"]
        sigs: list[str] = ser["signals"]
        tail_k = 3 if bm == 1 else 1
        start_i = max(0, len(bsecs) - tail_k)
        for idx_i in range(start_i, len(bsecs)):
            t_sec = int(bsecs[idx_i])
            k = f"{slot}:{t_sec}"
            if k in seen_keys or k in pending_keys:
                continue
            tgt = t_sec + step_sec
            # Only enqueue forward bars whose target was NOT already settled before this tick;
            # if target is already closed (e.g. bar t-2 on a 2m timer tick), settle on next tick or immediately:
            if tgt in ser["px_by_sec"]:
                px0, px1 = float(pxs[idx_i]), float(ser["px_by_sec"][tgt])
                if px0 > 0 and px1 > 0:
                    ret_bps = ((px1 / px0) - 1.0) * 1e4
                    p_up = float(probs[idx_i])
                    sig = sigs[idx_i]
                    if abs(ret_bps) > deadband_bps:
                        y_true = 1 if ret_bps > 0 else 0
                        hit = int((p_up >= 0.5) == (ret_bps > 0))
                        brier = round(float((y_true - p_up) ** 2), 6)
                    else:
                        y_true, hit, brier = -1, None, None
                    shadow_bps = ret_bps if sig == "LONG" else (-ret_bps if sig == "SHORT" else 0.0)
                    rec = {
                        "slot": slot,
                        "symbol": ser["symbol"],
                        "bar_minutes": bm,
                        "pred_bar_sec": t_sec,
                        "target_bar_sec": tgt,
                        "settled_at_utc": datetime.now(timezone.utc).isoformat(),
                        "prob_up": round(p_up, 4),
                        "hysteresis_signal": sig,
                        "realized_ret_bps": round(ret_bps, 3),
                        "y_true": y_true,
                        "hit": hit,
                        "brier": brier,
                        "shadow_gross_bps": round(shadow_bps, 3),
                    }
                    settled_rows.append(rec)
                    seen_keys.add(k)
            else:
                still_pending.append({
                    "slot": slot,
                    "symbol": ser["symbol"],
                    "bar_minutes": bm,
                    "pred_bar_sec": t_sec,
                    "target_bar_sec": tgt,
                    "pred_close_px": float(pxs[idx_i]),
                    "prob_up": round(float(probs[idx_i]), 6),
                    "hysteresis_signal": sigs[idx_i],
                })
                pending_keys.add(k)

    settled_rows = settled_rows[-MAX_SCOREBOARD_LINES:]
    if settled_rows:
        _atomic_write_text(
            board_fp,
            "\n".join(json.dumps(r, ensure_ascii=False) for r in settled_rows) + "\n",
        )
    _atomic_write_text(pend_fp, json.dumps(still_pending, indent=2) + "\n")

    # 3) Summarize per-slot & global realized P(Y | X) concept-drift metrics
    by_slot: dict[str, list[dict[str, Any]]] = {}
    for r in settled_rows:
        by_slot.setdefault(str(r["slot"]), []).append(r)

    slot_summaries: dict[str, dict[str, Any]] = {}
    all_hits: list[int] = []
    all_briers: list[float] = []
    for slot, srows in sorted(by_slot.items()):
        recent = srows[-1440:]  # rolling 24h on 1m
        dir_rows = [r for r in recent if r.get("hit") is not None]
        hits = [int(r["hit"]) for r in dir_rows]
        briers = [float(r["brier"]) for r in dir_rows if r.get("brier") is not None]
        all_hits.extend(hits)
        all_briers.extend(briers)
        n_dir = len(hits)
        acc = round(float(np.mean(hits) * 100.0), 2) if n_dir > 0 else None
        br = round(float(np.mean(briers)), 5) if briers else None
        sh_bps = round(float(sum(float(r.get("shadow_gross_bps", 0.0)) for r in recent)), 2)
        if n_dir < 20:
            cd_status = "WARMING_UP"
        elif acc is not None and acc >= 49.0:
            cd_status = "HEALTHY"
        elif acc is not None and acc >= 46.0:
            cd_status = "WATCH"
        else:
            cd_status = "CONCEPT_DRIFT_ALERT"
        slot_summaries[slot] = {
            "n_settled": len(recent),
            "n_directional": n_dir,
            "live_dir_acc_pct": acc,
            "live_brier": br,
            "shadow_gross_bps_24h": sh_bps,
            "concept_drift_status": cd_status,
        }

    return {
        "total_settled": len(settled_rows),
        "total_pending": len(still_pending),
        "aggregate_directional_n": len(all_hits),
        "aggregate_live_acc_pct": round(float(np.mean(all_hits) * 100.0), 2) if all_hits else None,
        "aggregate_live_brier": round(float(np.mean(all_briers)), 5) if all_briers else None,
        "per_slot": slot_summaries,
    }


def evaluate_live_bundles(
    df_sec: pd.DataFrame,
    *,
    weights_root: Path,
    fut_latest: dict[str, dict[str, Any]] | None = None,
    oi_radar: list[dict[str, Any]] | None = None,
    prev_signals: dict[str, str] | None = None,
    now_sec: int | None = None,
    state_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate all active portable bundles, update live P(Y|X) scoreboard & OI squeeze radar."""
    fut_map = fut_latest or {}
    radar_list = list(oi_radar or [])
    prev_sig = prev_signals or {}
    cutoff = int(now_sec) if now_sec is not None else (int(df_sec["ts_sec"].max()) if not df_sec.empty else int(time.time()))

    active_files = sorted(weights_root.glob("*/.active.json"))
    bars_cache: dict[int, dict[str, pd.DataFrame]] = {}
    signals: list[dict[str, Any]] = []
    slot_series: dict[str, dict[str, Any]] = {}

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

        # Walk hysteresis over recent tail so multi-bar forward queue is consistent
        tail_start = max(0, len(probs) - 15)
        pos_walk = prev_sig.get(slot, "FLAT")
        sig_seq: list[str] = ["FLAT"] * tail_start
        for p_v in probs[tail_start:]:
            pos_walk = _step_hysteresis(pos_walk, float(p_v), ent, ex)
            sig_seq.append(pos_walk)
        new_pos = sig_seq[-1]

        bsecs = [int(v) for v in df_sym["bucket_sec"].to_numpy()]
        closes = [float(v) for v in df_sym["microprice_close"].to_numpy()]
        slot_series[slot] = {
            "symbol": sym,
            "bar_minutes": bm,
            "bucket_secs": bsecs,
            "closes": closes,
            "px_by_sec": dict(zip(bsecs, closes)),
            "probs": probs,
            "signals": sig_seq,
        }

        drift_win = 180 if bm == 1 else 36
        drift = bundle.compute_ks_drift(X_df.iloc[-drift_win:])

        spot_px = closes[-1]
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

    scoreboard: dict[str, Any] = {"total_settled": 0, "total_pending": 0, "per_slot": {}}
    if state_dir is not None and slot_series:
        scoreboard = update_live_forward_scoreboard(
            state_dir, slot_series=slot_series, now_sec=cutoff,
        )
        for s in signals:
            s["live_scoreboard"] = scoreboard["per_slot"].get(s["slot"])

    squeeze_alerts = sorted(
        [r for r in radar_list if r.get("squeeze_status") != "NORMAL"],
        key=lambda r: (-float(r.get("squeeze_score", 0.0)), -float(r.get("open_interest_usd", 0.0))),
    )[:15]
    top_oi = sorted(radar_list, key=lambda r: -float(r.get("open_interest_usd", 0.0)))[:20]

    return {
        "schema": "neucast.ml_live_state.v2",
        "is_paper_only": True,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "n_1s_rows_window": int(len(df_sec)),
        "n_active_bundles": len(signals),
        "signals": signals,
        "live_scoreboard": scoreboard,
        "oi_crowding_count": len(radar_list),
        "oi_squeeze_alerts": squeeze_alerts,
        "oi_crowding_top": top_oi,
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
    sb = state.get("live_scoreboard") or {}
    lines += [
        "# HELP neucast_ml_live_settled_total Total live forward predictions graded against realized L2",
        "# TYPE neucast_ml_live_settled_total gauge",
        f"neucast_ml_live_settled_total {int(sb.get('total_settled', 0))}",
    ]
    if sb.get("aggregate_live_acc_pct") is not None:
        lines += [
            "# HELP neucast_ml_live_dir_acc_pct Realized forward directional accuracy percentage",
            "# TYPE neucast_ml_live_dir_acc_pct gauge",
            f"neucast_ml_live_dir_acc_pct {float(sb['aggregate_live_acc_pct']):.2f}",
        ]
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="NeuCast Live HFT ML Inference, Scoreboard & Squeeze Runner")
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

    df_sec, fut_latest, oi_radar, now_sec = asyncio.run(
        _fetch_recent_l2_from_pg(dsn, lookback_hours=args.lookback_hours),
    )
    state = evaluate_live_bundles(
        df_sec,
        weights_root=args.weights_root,
        fut_latest=fut_latest,
        oi_radar=oi_radar,
        prev_signals=prev_map,
        now_sec=now_sec,
        state_dir=args.state_dir,
    )
    _atomic_write_text(state_fp, json.dumps(state, indent=2, ensure_ascii=False) + "\n")
    prom_txt = format_ml_prometheus_metrics(state)
    _atomic_write_text(args.state_dir / "ml_live.prom", prom_txt)
    if args.prom_out is not None:
        _atomic_write_text(args.prom_out, prom_txt)
    logger.info(
        "Evaluated %d live ML bundles | settled=%d pending=%d | oi_symbols=%d squeezes=%d",
        state["n_active_bundles"],
        state["live_scoreboard"]["total_settled"],
        state["live_scoreboard"]["total_pending"],
        state["oi_crowding_count"],
        len(state["oi_squeeze_alerts"]),
    )


if __name__ == "__main__":
    main()
