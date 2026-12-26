"""Multi-Horizon Live Forward Forecasting & Paper-Trading Arena (SIM-ONLY).

Executes strictly causal, idempotent forward out-of-sample forecasting and
virtual $10,000 paper-trading accounts across ALL NeuCast time scales with
ZERO idle RAM (`Type=oneshot` systemd timers):

  * **1m Horizon**  — BTC/ETH/BNB L2+OFI PortableHFTBundle + causal toxicity veto
  * **5m Horizon**  — BTC/ETH/BNB intraday L2+OFI PortableHFTBundle + GP hysteresis
  * **15m Horizon** — BTC/ETH/BNB 15m PortableHFTBundle + 47-pair OI Crowding filter
  * **1h Horizon**  — 15-pair USDM Perpetual intraday TSMOM/Residual + Taker/OI gate
  * **4h Horizon**  — 47-pair Institutional Multi-Sleeve Portfolio V5 (linked ledger)
  * **1d–30d Horizon** — 27 Global Assets (Commodities, Energy, Tech/Finance Equities,
                         Indices, Bonds, Crypto) Meta-Labeled Quarter-Kelly Book +
                         Vol-Normalized NexCP + Gibbs–Candès ACI 90% Forecast Fans.

Every horizon maintains:
  1. Independent $10,000 virtual equity under Gross (0 bp), Maker/Institutional,
     and Retail Taker fee schedules (`arena_state.json` + `arena_ledger.jsonl`).
  2. Forward forecast queue settled strictly against subsequently closed real
     market prices (`arena_forecasts_settled.jsonl`) tracking live Directional
     Accuracy and empirical 90% Adaptive Conformal Interval Coverage.
  3. Prometheus textfile metrics (`neucast_arena.prom`) for 24/7 Grafana tracking.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import asyncpg
import numpy as np
import pandas as pd

from app.highfreq.adaptive_conformal import AdaptiveConformalConfig, run_online_conformal
from app.highfreq.feature_pipeline_hybrid import build_hybrid_microstructure_features
from app.highfreq.oi_crowding_collector import query_squeeze_radar_from_pg
from app.highfreq.portable_daily_bundle import (
    DAILY_27_ASSETS,
    PortableDailyBundle,
    _safe_ticker_dir,
    fetch_yahoo_daily_ohlcv,
)
from app.highfreq.portable_ml_bundle import (
    PortableHFTBundle,
    aggregate_seconds_to_closed_bars,
)
from app.highfreq.portfolio_engine import _cross_sectional_zscore, beta_neutralize_weights
from app.highfreq.portfolio_live_runner import (
    DEFAULT_UNIVERSE_15,
    FAPI_BASE,
    _atomic_write_text,
    load_paper_state,
    send_telegram_notification,
)

logger = logging.getLogger("neucast.arena")

DEFAULT_PAPER_ROOT = Path(os.environ.get("NEUCAST_PORTFOLIO_STATE_DIR", "/var/lib/neucast-portfolio-paper"))
DEFAULT_HFT_WEIGHTS = Path(os.environ.get("NEUCAST_HFT_WEIGHTS_DIR", "/opt/neucast/weights/highfreq_live"))
DEFAULT_DAILY_WEIGHTS = Path(os.environ.get("NEUCAST_DAILY_WEIGHTS_DIR", "/opt/neucast/weights/daily_live"))
INITIAL_CAPITAL_USD = 10_000.0
MAX_SETTLED_RECORDS = 6000
MAX_LEDGER_RECORDS = 6000


def _normalise_dsn(dsn: str) -> str:
    if dsn.startswith("postgres://"):
        return "postgresql://" + dsn[len("postgres://"):]
    return dsn


def _default_http_get_json(url: str, timeout: float = 12.0) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "NeuCast-MultiHorizonArena/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _new_book_state(horizon: str, fee_maker_bps: float, fee_taker_bps: float) -> dict[str, Any]:
    now_iso = datetime.now(timezone.utc).isoformat()
    return {
        "horizon": horizon,
        "initial_capital_usd": INITIAL_CAPITAL_USD,
        "equity_gross_usd": INITIAL_CAPITAL_USD,
        "equity_maker_usd": INITIAL_CAPITAL_USD,
        "equity_retail_usd": INITIAL_CAPITAL_USD,
        "peak_maker_usd": INITIAL_CAPITAL_USD,
        "peak_retail_usd": INITIAL_CAPITAL_USD,
        "max_dd_maker_pct": 0.0,
        "max_dd_retail_pct": 0.0,
        "fee_maker_bps": fee_maker_bps,
        "fee_retail_bps": fee_taker_bps,
        "cum_turnover": 0.0,
        "n_bars_processed": 0,
        "n_rebalances": 0,
        "last_bar_key": None,
        "started_at_utc": now_iso,
        "updated_at_utc": now_iso,
        "positions": {},
        "last_prices": {},
        "latest_forecasts": [],
        "live_accuracy": {
            "n_settled": 0,
            "n_directional": 0,
            "dir_acc_pct": None,
            "cov90_pct": None,
        },
    }


def load_arena_state(arena_dir: Path) -> dict[str, Any]:
    fp = arena_dir / "arena_state.json"
    if fp.exists():
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "books" in data:
                return data
        except Exception:
            logger.warning("Failed to parse existing arena_state.json; re-initializing", exc_info=True)
    return {
        "schema": "neucast.multi_horizon_arena.v5",
        "is_paper_only": True,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "books": {
            "1m": _new_book_state("1m", fee_maker_bps=2.0, fee_taker_bps=5.0),
            "5m": _new_book_state("5m", fee_maker_bps=2.0, fee_taker_bps=5.0),
            "15m": _new_book_state("15m", fee_maker_bps=2.0, fee_taker_bps=5.0),
            "1h": _new_book_state("1h", fee_maker_bps=2.0, fee_taker_bps=5.0),
            "1d": _new_book_state("1d", fee_maker_bps=3.5, fee_taker_bps=7.0),
        },
    }


def _apply_book_return_and_turnover(
    book: dict[str, Any],
    *,
    gross_ret: float,
    turnover: float,
    bar_key: str,
    new_positions: dict[str, float],
    new_prices: dict[str, float],
) -> dict[str, Any]:
    fee_m = turnover * (float(book["fee_maker_bps"]) / 1e4)
    fee_r = turnover * (float(book["fee_retail_bps"]) / 1e4)
    net_m = max(-0.95, gross_ret - fee_m)
    net_r = max(-0.95, gross_ret - fee_r)

    book["equity_gross_usd"] = float(book["equity_gross_usd"]) * (1.0 + max(-0.95, gross_ret))
    book["equity_maker_usd"] = float(book["equity_maker_usd"]) * (1.0 + net_m)
    book["equity_retail_usd"] = float(book["equity_retail_usd"]) * (1.0 + net_r)

    book["peak_maker_usd"] = max(float(book["peak_maker_usd"]), float(book["equity_maker_usd"]))
    book["peak_retail_usd"] = max(float(book["peak_retail_usd"]), float(book["equity_retail_usd"]))

    dd_m = ((float(book["equity_maker_usd"]) / float(book["peak_maker_usd"])) - 1.0) * 100.0
    dd_r = ((float(book["equity_retail_usd"]) / float(book["peak_retail_usd"])) - 1.0) * 100.0
    book["max_dd_maker_pct"] = min(float(book["max_dd_maker_pct"]), dd_m)
    book["max_dd_retail_pct"] = min(float(book["max_dd_retail_pct"]), dd_r)

    book["cum_turnover"] = float(book["cum_turnover"]) + float(turnover)
    book["n_bars_processed"] = int(book["n_bars_processed"]) + 1
    if turnover > 1e-6:
        book["n_rebalances"] = int(book["n_rebalances"]) + 1
    book["last_bar_key"] = bar_key
    book["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    book["positions"] = {k: round(float(v), 6) for k, v in new_positions.items() if abs(v) > 1e-6}
    book["last_prices"] = {k: round(float(v), 6) for k, v in new_prices.items()}

    return {
        "horizon": book["horizon"],
        "bar_key": bar_key,
        "ts_utc": book["updated_at_utc"],
        "gross_bps": round(gross_ret * 1e4, 3),
        "net_maker_bps": round(net_m * 1e4, 3),
        "net_retail_bps": round(net_r * 1e4, 3),
        "turnover": round(turnover, 5),
        "equity_gross_usd": round(float(book["equity_gross_usd"]), 2),
        "equity_maker_usd": round(float(book["equity_maker_usd"]), 2),
        "equity_retail_usd": round(float(book["equity_retail_usd"]), 2),
        "n_active_positions": len(book["positions"]),
    }


def _append_jsonl_capped(path: Path, new_rows: list[dict[str, Any]], max_lines: int) -> list[dict[str, Any]]:
    existing: list[dict[str, Any]] = []
    if path.exists():
        try:
            existing = [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        except Exception:
            existing = []
    if new_rows:
        existing.extend(new_rows)
        existing = existing[-max_lines:]
        _atomic_write_text(path, "\n".join(json.dumps(r, ensure_ascii=False) for r in existing) + "\n")
    return existing


def _settle_and_enqueue_forecasts(
    arena_dir: Path,
    *,
    horizon: str,
    observed_prices_by_key: dict[tuple[str, str], float],
    new_forecasts: list[dict[str, Any]],
    deadband_pct: float = 0.0025,
) -> dict[str, Any]:
    """Grade matured forward forecasts for ``horizon`` against realized prices & enqueue new calls."""
    pend_fp = arena_dir / "arena_pending_forecasts.json"
    settled_fp = arena_dir / "arena_forecasts_settled.jsonl"

    pending: list[dict[str, Any]] = []
    if pend_fp.exists():
        try:
            pending = json.loads(pend_fp.read_text(encoding="utf-8"))
        except Exception:
            pending = []

    settled_all = _append_jsonl_capped(settled_fp, [], MAX_SETTLED_RECORDS)
    seen_ids = {f"{r['horizon']}:{r['symbol']}:{r['bar_key']}" for r in settled_all}

    keep_pending: list[dict[str, Any]] = []
    newly_settled: list[dict[str, Any]] = []

    for p in pending:
        if p.get("horizon") != horizon:
            keep_pending.append(p)
            continue
        fid = f"{horizon}:{p['symbol']}:{p['bar_key']}"
        if fid in seen_ids:
            continue
        lookup = (str(p["symbol"]), str(p["target_key"]))
        if lookup in observed_prices_by_key:
            px0 = float(p["entry_price"])
            px1 = float(observed_prices_by_key[lookup])
            if px0 > 0 and px1 > 0:
                real_pct = ((px1 / px0) - 1.0) * 100.0
                pred_pct = float(p["pred_ret_pct"])
                lo90 = float(p["lo90_ret_pct"])
                hi90 = float(p["hi90_ret_pct"])
                in_90 = int(lo90 <= real_pct <= hi90)
                if abs(real_pct) > deadband_pct and abs(pred_pct) > 1e-6:
                    hit: int | None = int((pred_pct > 0) == (real_pct > 0))
                else:
                    hit = None
                newly_settled.append({
                    "horizon": horizon,
                    "symbol": p["symbol"],
                    "bar_key": p["bar_key"],
                    "target_key": p["target_key"],
                    "settled_at_utc": datetime.now(timezone.utc).isoformat(),
                    "pred_ret_pct": round(pred_pct, 4),
                    "realized_ret_pct": round(real_pct, 4),
                    "lo90_ret_pct": round(lo90, 4),
                    "hi90_ret_pct": round(hi90, 4),
                    "hit": hit,
                    "covered_90": in_90,
                })
                seen_ids.add(fid)
        else:
            keep_pending.append(p)

    pend_ids = {f"{p['horizon']}:{p['symbol']}:{p['bar_key']}" for p in keep_pending}
    for nf in new_forecasts:
        fid = f"{horizon}:{nf['symbol']}:{nf['bar_key']}"
        if fid in seen_ids or fid in pend_ids:
            continue
        lookup = (str(nf["symbol"]), str(nf["target_key"]))
        if lookup in observed_prices_by_key:
            px0 = float(nf["entry_price"])
            px1 = float(observed_prices_by_key[lookup])
            if px0 > 0 and px1 > 0:
                real_pct = ((px1 / px0) - 1.0) * 100.0
                pred_pct = float(nf["pred_ret_pct"])
                lo90 = float(nf["lo90_ret_pct"])
                hi90 = float(nf["hi90_ret_pct"])
                in_90 = int(lo90 <= real_pct <= hi90)
                hit = int((pred_pct > 0) == (real_pct > 0)) if (abs(real_pct) > deadband_pct and abs(pred_pct) > 1e-6) else None
                newly_settled.append({
                    "horizon": horizon,
                    "symbol": nf["symbol"],
                    "bar_key": nf["bar_key"],
                    "target_key": nf["target_key"],
                    "settled_at_utc": datetime.now(timezone.utc).isoformat(),
                    "pred_ret_pct": round(pred_pct, 4),
                    "realized_ret_pct": round(real_pct, 4),
                    "lo90_ret_pct": round(lo90, 4),
                    "hi90_ret_pct": round(hi90, 4),
                    "hit": hit,
                    "covered_90": in_90,
                })
                seen_ids.add(fid)
        else:
            keep_pending.append({
                "horizon": horizon,
                "symbol": nf["symbol"],
                "bar_key": nf["bar_key"],
                "target_key": nf["target_key"],
                "entry_price": float(nf["entry_price"]),
                "pred_ret_pct": float(nf["pred_ret_pct"]),
                "lo90_ret_pct": float(nf["lo90_ret_pct"]),
                "hi90_ret_pct": float(nf["hi90_ret_pct"]),
            })
            pend_ids.add(fid)

    # Bound pending queue size
    keep_pending = keep_pending[-2000:]
    _atomic_write_text(pend_fp, json.dumps(keep_pending, indent=2, ensure_ascii=False) + "\n")
    settled_all = _append_jsonl_capped(settled_fp, newly_settled, MAX_SETTLED_RECORDS)

    h_rows = [r for r in settled_all if r.get("horizon") == horizon][-1500:]
    hits = [int(r["hit"]) for r in h_rows if r.get("hit") is not None]
    covs = [int(r["covered_90"]) for r in h_rows if r.get("covered_90") is not None]
    return {
        "n_settled": len(h_rows),
        "n_directional": len(hits),
        "dir_acc_pct": round(float(np.mean(hits) * 100.0), 2) if hits else None,
        "cov90_pct": round(float(np.mean(covs) * 100.0), 2) if covs else None,
    }


def _step_hft_hysteresis_weight(
    prev_w: float,
    prob_up: float,
    enter_thr: float,
    exit_thr: float,
    tox_high: bool,
    max_slot_w: float,
) -> float:
    if abs(prev_w) < 1e-6:
        if tox_high:
            return 0.0
        if prob_up >= enter_thr:
            return max_slot_w
        if prob_up <= 1.0 - enter_thr:
            return -max_slot_w
        return 0.0
    if prev_w > 0.0:
        if prob_up < exit_thr:
            return -max_slot_w if (prob_up <= 1.0 - enter_thr and not tox_high) else 0.0
        return max_slot_w
    if prob_up > 1.0 - exit_thr:
        return max_slot_w if (prob_up >= enter_thr and not tox_high) else 0.0
    return -max_slot_w


def step_hft_horizons(
    arena_state: dict[str, Any],
    arena_dir: Path,
    df_sec: pd.DataFrame,
    *,
    hft_weights_root: Path = DEFAULT_HFT_WEIGHTS,
    fut_latest: dict[str, dict[str, Any]] | None = None,
    oi_radar: list[dict[str, Any]] | None = None,
    now_sec: int | None = None,
) -> list[dict[str, Any]]:
    """Advance 1m, 5m, and 15m books & forecasts causally across newly closed L2 bars."""
    if df_sec.empty:
        return []
    cutoff = int(now_sec) if now_sec is not None else int(df_sec["ts_sec"].max())
    oi_map = {str(r["symbol"]): r for r in (oi_radar or [])}
    fut_map = fut_latest or {}
    ledger_rows: list[dict[str, Any]] = []

    for bm in (1, 5, 15):
        h_key = f"{bm}m"
        book = arena_state["books"][h_key]
        step_sec = bm * 60
        bars_map = aggregate_seconds_to_closed_bars(df_sec, bar_minutes=bm, max_closed_ts_sec=cutoff)
        if not bars_map:
            continue

        # Load bundles & compute causal probabilities, ACI 90% intervals, and toxicity per symbol
        sym_data: dict[str, dict[str, Any]] = {}
        common_bsecs: set[int] | None = None
        for sym in ("BTCUSDT", "ETHUSDT", "BNBUSDT"):
            ptr_fp = hft_weights_root / f"{sym}_{bm}m/.active.json"
            if not ptr_fp.exists() or sym not in bars_map or len(bars_map[sym]) < 25:
                continue
            ptr = json.loads(ptr_fp.read_text(encoding="utf-8"))
            bundle = PortableHFTBundle.load(hft_weights_root / ptr["bundle_relpath"])
            d_sym = bars_map[sym].sort_values("minute").reset_index(drop=True)
            peers = {k: v for k, v in bars_map.items() if k != sym}
            X_df = build_hybrid_microstructure_features(d_sym, peer_bars=peers)
            probs = bundle.predict_proba_up(X_df)
            exp_bps, lo_static, hi_static = bundle.predict_expected_return_bps(probs)

            closes = d_sym["microprice_close"].to_numpy(dtype=float)
            bsecs = d_sym["bucket_sec"].to_numpy(dtype="int64")

            # Online Vol-Norm NexCP + ACI on trailing realized bars for sharp live 90% bounds
            aci_hw_bps = float(hi_static[-1] - exp_bps[-1])
            if len(closes) >= 45:
                real_ret_bps = ((closes[1:] / np.maximum(closes[:-1], 1e-9)) - 1.0) * 1e4
                pred_prev_bps = exp_bps[:-1]
                seed_k = min(30, len(real_ret_bps) // 2)
                if len(real_ret_bps) > seed_k + 5:
                    aci = run_online_conformal(
                        real_ret_bps[seed_k:],
                        pred_prev_bps[seed_k:],
                        val_y_true=real_ret_bps[:seed_k],
                        val_y_pred=pred_prev_bps[:seed_k],
                        config=AdaptiveConformalConfig(alpha_target=0.10, gamma=0.005, vol_halflife=20.0, ew_halflife=63.0),
                    )
                    aci_hw_bps = max(1.5, float(aci["final_half_width"]))

            # Causal order-book toxicity filter (top-20% spread + range + |OFI| spike)
            ofi_a = d_sym["ofi_sum"].abs()
            rng_b = ((d_sym["microprice_high"] - d_sym["microprice_low"]) / d_sym["microprice_close"].clip(lower=1e-8)) * 1e4
            spr_s = d_sym["spread_bps_mean"].clip(lower=0.1)

            def _z_roll(s: pd.Series) -> np.ndarray:
                return ((s - s.rolling(60, min_periods=10).mean()) / s.rolling(60, min_periods=10).std().clip(lower=1e-6)).fillna(0.0).to_numpy()

            tox = _z_roll(ofi_a) + _z_roll(spr_s) + _z_roll(rng_b)
            tox_cut = float(np.quantile(tox[:-1], 0.82)) if len(tox) > 15 else 2.5

            sym_data[sym] = {
                "bundle": bundle,
                "bsecs": bsecs,
                "px_by_sec": {int(b): float(c) for b, c in zip(bsecs, closes)},
                "prob_by_sec": {int(b): float(p) for b, p in zip(bsecs, probs)},
                "exp_by_sec": {int(b): float(e) for b, e in zip(bsecs, exp_bps)},
                "tox_by_sec": {int(b): bool(tx >= tox_cut) for b, tx in zip(bsecs, tox)},
                "aci_hw_bps": aci_hw_bps,
                "enter": float(bundle.spec["hysteresis_enter"]),
                "exit": float(bundle.spec["hysteresis_exit"]),
            }
            s_bsecs = {int(b) for b in bsecs}
            common_bsecs = s_bsecs if common_bsecs is None else (common_bsecs & s_bsecs)

        if not sym_data or not common_bsecs:
            continue

        sorted_secs = sorted(common_bsecs)
        last_key = book.get("last_bar_key")
        if last_key is None:
            # Cold-start: process last min(12, len) bars so live simulation starts immediately
            start_pos = max(0, len(sorted_secs) - (15 if bm == 1 else (6 if bm == 5 else 3)))
            new_secs = sorted_secs[start_pos:]
        else:
            last_sec_int = int(last_key)
            new_secs = [s for s in sorted_secs if s > last_sec_int]
            # Safety cap after long downtime: advance over at most last 30 bars
            new_secs = new_secs[-30:]

        obs_px_keys: dict[tuple[str, str], float] = {}
        for sym, sd in sym_data.items():
            for b_s, px_v in sd["px_by_sec"].items():
                obs_px_keys[(sym, str(b_s))] = px_v

        emitted_forecasts: list[dict[str, Any]] = []
        slot_cap = round(0.90 / max(1, len(sym_data)), 4)  # max 0.90x total gross leverage across 3 majors

        for t_sec in new_secs:
            cur_pos: dict[str, float] = {s: float(book["positions"].get(s, 0.0)) for s in sym_data}
            prev_px: dict[str, float] = {s: float(book["last_prices"].get(s, 0.0)) for s in sym_data}

            # 1) Mark-to-market open positions over (prev_bar -> t_sec)
            gross_r = 0.0
            if book.get("last_bar_key") is not None:
                for sym, sd in sym_data.items():
                    p0 = prev_px.get(sym, 0.0)
                    p1 = sd["px_by_sec"][t_sec]
                    if p0 > 0.0 and p1 > 0.0 and abs(cur_pos[sym]) > 1e-8:
                        gross_r += cur_pos[sym] * ((p1 / p0) - 1.0)

            # 2) Compute new target weights at close of t_sec
            next_pos: dict[str, float] = {}
            now_prices: dict[str, float] = {}
            for sym, sd in sym_data.items():
                px_now = sd["px_by_sec"][t_sec]
                p_up = sd["prob_by_sec"][t_sec]
                e_bps = sd["exp_by_sec"][t_sec]
                tox_hi = sd["tox_by_sec"][t_sec]
                now_prices[sym] = px_now

                w_prop = _step_hft_hysteresis_weight(
                    cur_pos[sym], p_up, sd["enter"], sd["exit"], tox_hi, slot_cap,
                )
                # On 15m horizon, condition against extreme OI counter-squeeze risk!
                if bm == 15 and sym in oi_map:
                    sq = str(oi_map[sym].get("squeeze_status", "NORMAL"))
                    if (sq == "LONG_SQUEEZE_RISK" and w_prop > 0) or (sq == "SHORT_SQUEEZE_RISK" and w_prop < 0):
                        w_prop *= 0.5
                next_pos[sym] = w_prop

                hw_pct = sd["aci_hw_bps"] / 100.0
                pred_pct = e_bps / 100.0
                emitted_forecasts.append({
                    "symbol": sym,
                    "bar_key": str(t_sec),
                    "target_key": str(t_sec + step_sec),
                    "bar_ts_utc": datetime.fromtimestamp(t_sec, tz=timezone.utc).isoformat(),
                    "entry_price": round(px_now, 4),
                    "prob_up": round(p_up, 4),
                    "pred_ret_pct": round(pred_pct, 4),
                    "lo90_ret_pct": round(pred_pct - hw_pct, 4),
                    "hi90_ret_pct": round(pred_pct + hw_pct, 4),
                    "target_price_p50": round(px_now * (1.0 + pred_pct / 100.0), 4),
                    "interval_90_price": [
                        round(px_now * (1.0 + (pred_pct - hw_pct) / 100.0), 4),
                        round(px_now * (1.0 + (pred_pct + hw_pct) / 100.0), 4),
                    ],
                    "position_weight": round(w_prop, 4),
                    "spot_perp_basis_bps": (
                        round(((float(fut_map[sym]["fut_microprice"]) / px_now) - 1.0) * 1e4, 2)
                        if (sym in fut_map and px_now > 0)
                        else None
                    ),
                })

            turnover = sum(abs(next_pos[s] - cur_pos[s]) for s in sym_data)
            led = _apply_book_return_and_turnover(
                book,
                gross_ret=gross_r,
                turnover=turnover,
                bar_key=str(t_sec),
                new_positions=next_pos,
                new_prices=now_prices,
            )
            ledger_rows.append(led)

        # Keep latest snapshot per symbol in book["latest_forecasts"]
        latest_t = str(sorted_secs[-1])
        latest_fc = [f for f in emitted_forecasts if f["bar_key"] == latest_t]
        if latest_fc:
            book["latest_forecasts"] = latest_fc

        book["live_accuracy"] = _settle_and_enqueue_forecasts(
            arena_dir,
            horizon=h_key,
            observed_prices_by_key=obs_px_keys,
            new_forecasts=emitted_forecasts,
            deadband_pct=0.0025,
        )

    if ledger_rows:
        _append_jsonl_capped(arena_dir / "arena_ledger.jsonl", ledger_rows, MAX_LEDGER_RECORDS)
    return ledger_rows


def step_1h_crypto_swing(
    arena_state: dict[str, Any],
    arena_dir: Path,
    *,
    symbols: tuple[str, ...] = DEFAULT_UNIVERSE_15,
    oi_radar: list[dict[str, Any]] | None = None,
    http_get_json: Callable[[str], Any] | None = None,
    sleep_sec: float = 0.03,
) -> list[dict[str, Any]]:
    """Advance the 1-Hour 15-Pair Crypto Swing + OI Crowding Book on closed 1h bars."""
    getter = http_get_json or _default_http_get_json
    srv_ms = int(getter(f"{FAPI_BASE}/fapi/v1/time")["serverTime"])
    book = arena_state["books"]["1h"]

    # Fast early exit if current closed 1h bar open_ms is already processed!
    latest_closed_open_ms = ((srv_ms // 3_600_000) - 1) * 3_600_000
    if book.get("last_bar_key") is not None and int(book["last_bar_key"]) >= latest_closed_open_ms:
        return []

    frames: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        q = urllib.parse.urlencode({"symbol": sym, "interval": "1h", "limit": 168})
        raw = getter(f"{FAPI_BASE}/fapi/v1/klines?{q}")
        closed = [x for x in raw if int(x[6]) <= srv_ms]
        if len(closed) < 80:
            continue
        df = pd.DataFrame(
            [
                [int(x[0]) // 1000, float(x[4]), float(x[5]), float(x[9])]
                for x in closed
            ],
            columns=["open_sec", "close", "vol", "taker_buy"],
        ).drop_duplicates("open_sec").sort_values("open_sec").set_index("open_sec")
        frames[sym] = df
        if sleep_sec > 0:
            time.sleep(sleep_sec)

    if len(frames) < 5:
        return []

    common_idx: pd.Index | None = None
    for d in frames.values():
        common_idx = d.index if common_idx is None else common_idx.intersection(d.index)
    if common_idx is None or len(common_idx) < 80:
        return []
    secs = sorted(int(x) for x in common_idx)
    syms = sorted(frames.keys())
    n_t, n_s = len(secs), len(syms)

    px_mat = np.column_stack([frames[s].reindex(secs)["close"].to_numpy(dtype=float) for s in syms])
    vol_mat = np.column_stack([frames[s].reindex(secs)["vol"].to_numpy(dtype=float) for s in syms])
    tb_mat = np.column_stack([frames[s].reindex(secs)["taker_buy"].to_numpy(dtype=float) for s in syms])

    ret_mat = np.zeros_like(px_mat)
    ret_mat[1:] = (px_mat[1:] / np.maximum(px_mat[:-1], 1e-9)) - 1.0

    # Causal 1h multi-horizon vol-scaled momentum (6h, 24h, 72h) + 4h persistent taker flow
    rv24 = pd.DataFrame(ret_mat).rolling(24, min_periods=12).std().clip(lower=1e-3).fillna(0.01).to_numpy()
    m6 = np.zeros_like(px_mat)
    m24 = np.zeros_like(px_mat)
    m72 = np.zeros_like(px_mat)
    m6[6:] = (px_mat[6:] / np.maximum(px_mat[:-6], 1e-9) - 1.0) / (rv24[6:] * math.sqrt(6.0))
    m24[24:] = (px_mat[24:] / np.maximum(px_mat[:-24], 1e-9) - 1.0) / (rv24[24:] * math.sqrt(24.0))
    m72[72:] = (px_mat[72:] / np.maximum(px_mat[:-72], 1e-9) - 1.0) / (rv24[72:] * math.sqrt(72.0))

    ti_1h = (2.0 * tb_mat - vol_mat) / np.maximum(vol_mat, 1e-9)
    pti_4h = pd.DataFrame(ti_1h).ewm(span=4, adjust=False).mean().fillna(0.0).to_numpy()

    raw_score = 0.30 * np.tanh(m6 * 0.8) + 0.35 * np.tanh(m24 * 0.8) + 0.20 * np.tanh(m72 * 0.8) + 0.15 * np.clip(pti_4h * 3.0, -1.0, 1.0)
    # Blend 50% beta-neutral cross-sectional + 50% directional vol-scaled CTA
    ref_j = syms.index("BTCUSDT") if "BTCUSDT" in syms else 0
    ref_r = pd.Series(ret_mat[:, ref_j])
    ref_var = ref_r.rolling(72, min_periods=24).var().clip(lower=1e-8)
    beta_m = np.ones((n_t, n_s), dtype=float)
    for j in range(n_s):
        cov_j = pd.Series(ret_mat[:, j]).rolling(72, min_periods=24).cov(ref_r)
        beta_m[:, j] = (cov_j / ref_var).fillna(1.0).clip(0.2, 3.0).to_numpy()

    cs_z = _cross_sectional_zscore(raw_score) / np.clip(rv24, 0.003, 0.06)
    mn_w = beta_neutralize_weights(cs_z, beta_m)
    cta_raw = raw_score / np.clip(rv24 * math.sqrt(8760.0), 0.25, 2.50)
    cta_l1 = np.maximum(np.sum(np.abs(cta_raw), axis=1, keepdims=True), 1e-9)
    cta_w = cta_raw / cta_l1
    aim_all = 0.55 * mn_w + 0.45 * cta_w  # unit-gross ~1.0x conservative leverage

    oi_map = {str(r["symbol"]): r for r in (oi_radar or [])}
    last_key = book.get("last_bar_key")
    if last_key is None:
        pos_indices = [n_t - 1]
    else:
        last_open_sec = int(last_key) // 1000
        pos_indices = [i for i, s_v in enumerate(secs) if s_v > last_open_sec][-12:]

    obs_px_keys = {(syms[j], str(secs[i] * 1000)): float(px_mat[i, j]) for i in range(n_t) for j in range(n_s)}
    emitted_fc: list[dict[str, Any]] = []
    ledger_rows: list[dict[str, Any]] = []

    for pos_i in pos_indices:
        cur_pos = {s: float(book["positions"].get(s, 0.0)) for s in syms}
        prev_px = {s: float(book["last_prices"].get(s, 0.0)) for s in syms}
        gross_r = 0.0
        if book.get("last_bar_key") is not None:
            for j, s in enumerate(syms):
                p0 = prev_px.get(s, 0.0)
                p1 = float(px_mat[pos_i, j])
                if p0 > 0 and p1 > 0 and abs(cur_pos[s]) > 1e-8:
                    gross_r += cur_pos[s] * ((p1 / p0) - 1.0)

        next_pos: dict[str, float] = {}
        now_px: dict[str, float] = {}
        bar_ms_key = str(secs[pos_i] * 1000)
        tgt_ms_key = str((secs[pos_i] + 3600) * 1000)

        for j, s in enumerate(syms):
            px_now = float(px_mat[pos_i, j])
            now_px[s] = px_now
            aim_j = float(aim_all[pos_i, j])
            if s in oi_map:
                sq = str(oi_map[s].get("squeeze_status", "NORMAL"))
                if (sq == "LONG_SQUEEZE_RISK" and aim_j > 0) or (sq == "SHORT_SQUEEZE_RISK" and aim_j < 0):
                    aim_j *= 0.5
            # Garleanu-Pedersen 1h smoothing (phi = 0.22, deadzone = 0.015)
            prop = 0.78 * cur_pos[s] + 0.22 * aim_j
            nw = prop if abs(prop - cur_pos[s]) >= 0.015 else cur_pos[s]
            next_pos[s] = nw

            # Expected 1h return % & 90% volatility-scaled interval (1.645 * sigma_1h)
            sig_1h_pct = float(rv24[pos_i, j]) * 100.0
            pred_1h_pct = float(raw_score[pos_i, j]) * sig_1h_pct * 0.18
            hw90 = max(0.15, 1.68 * sig_1h_pct)
            emitted_fc.append({
                "symbol": s,
                "bar_key": bar_ms_key,
                "target_key": tgt_ms_key,
                "bar_ts_utc": datetime.fromtimestamp(secs[pos_i], tz=timezone.utc).isoformat(),
                "entry_price": round(px_now, 4),
                "pred_ret_pct": round(pred_1h_pct, 4),
                "lo90_ret_pct": round(pred_1h_pct - hw90, 4),
                "hi90_ret_pct": round(pred_1h_pct + hw90, 4),
                "target_price_p50": round(px_now * (1.0 + pred_1h_pct / 100.0), 4),
                "interval_90_price": [
                    round(px_now * (1.0 + (pred_1h_pct - hw90) / 100.0), 4),
                    round(px_now * (1.0 + (pred_1h_pct + hw90) / 100.0), 4),
                ],
                "position_weight": round(nw, 4),
            })

        turnover = sum(abs(next_pos[s] - cur_pos[s]) for s in syms)
        led = _apply_book_return_and_turnover(
            book,
            gross_ret=gross_r,
            turnover=turnover,
            bar_key=bar_ms_key,
            new_positions=next_pos,
            new_prices=now_px,
        )
        ledger_rows.append(led)

    if emitted_fc:
        last_k = str(secs[pos_indices[-1]] * 1000)
        book["latest_forecasts"] = sorted(
            [f for f in emitted_fc if f["bar_key"] == last_k],
            key=lambda r: -abs(float(r["position_weight"])),
        )
    book["live_accuracy"] = _settle_and_enqueue_forecasts(
        arena_dir,
        horizon="1h",
        observed_prices_by_key=obs_px_keys,
        new_forecasts=emitted_fc,
        deadband_pct=0.02,
    )
    if ledger_rows:
        _append_jsonl_capped(arena_dir / "arena_ledger.jsonl", ledger_rows, MAX_LEDGER_RECORDS)
    return ledger_rows


def step_1d_multi_asset_27(
    arena_state: dict[str, Any],
    arena_dir: Path,
    *,
    daily_weights_root: Path = DEFAULT_DAILY_WEIGHTS,
    http_get_json: Callable[[str], dict[str, Any]] | None = None,
    force_refresh_forecasts: bool = False,
) -> list[dict[str, Any]]:
    """Advance the 27-Asset Daily Meta-Labeled Quarter-Kelly Book & 1d/5d/30d NexCP+ACI Fans."""
    book = arena_state["books"]["1d"]
    obs_px_keys: dict[tuple[str, str], float] = {}
    fans_by_tk: dict[str, dict[str, Any]] = {}
    now_px: dict[str, float] = {}
    as_of_dates: list[str] = []

    for tk, _asset, _cls in DAILY_27_ASSETS:
        slot = _safe_ticker_dir(tk)
        ptr_fp = daily_weights_root / slot / ".active.json"
        if not ptr_fp.exists():
            continue
        try:
            ptr = json.loads(ptr_fp.read_text(encoding="utf-8"))
            bundle = PortableDailyBundle.load(daily_weights_root / ptr["bundle_relpath"])
            df = fetch_yahoo_daily_ohlcv(tk, range_str="1y", http_get_json=http_get_json)
            # Strictly drop today's incomplete intraday candle if its date == current UTC date before 21:30 UTC
            now_utc = datetime.now(timezone.utc)
            if len(df) > 2 and now_utc.hour < 21 and not tk.endswith("-USD"):
                today_norm = pd.Timestamp(now_utc).normalize()
                if pd.Timestamp(df["date"].iloc[-1]) >= today_norm:
                    df = df.iloc[:-1].reset_index(drop=True)
            if len(df) < 70:
                continue
            for _, row in df.tail(10).iterrows():
                d_str = pd.Timestamp(row["date"]).strftime("%Y-%m-%d")
                obs_px_keys[(tk, d_str)] = float(row["close"])

            fan = bundle.build_forecast_fan(df, days_ahead=30)
            fans_by_tk[tk] = fan
            now_px[tk] = float(fan["last_close"])
            as_of_dates.append(str(fan["as_of_date"]))
        except Exception as exc:
            logger.warning("Daily arena fetch/forecast skipped for %s: %s", tk, exc)

    if not fans_by_tk:
        return []

    latest_date_key = max(as_of_dates)
    already_done = book.get("last_bar_key") == latest_date_key
    if already_done and not force_refresh_forecasts:
        return []

    cur_pos = {tk: float(book["positions"].get(tk, 0.0)) for tk in fans_by_tk}
    prev_px = {tk: float(book["last_prices"].get(tk, 0.0)) for tk in fans_by_tk}

    # 1) Mark-to-market previous day's open Meta-Labeled positions
    gross_r = 0.0
    if book.get("last_bar_key") is not None and not already_done:
        for tk, px1 in now_px.items():
            p0 = prev_px.get(tk, 0.0)
            w0 = cur_pos.get(tk, 0.0)
            if p0 > 0 and px1 > 0 and abs(w0) > 1e-8:
                gross_r += w0 * ((px1 / p0) - 1.0)

    # 2) Build Meta-Labeled Quarter-Kelly portfolio weights capped at 1.20x total gross leverage
    raw_w: dict[str, float] = {}
    for tk, fan in fans_by_tk.items():
        sig = str(fan["meta_signal"])
        sz = float(fan["recommended_size_pct"]) / 100.0
        ann_vol = max(0.08, float(fan["ann_realized_vol_pct"]) / 100.0)
        vol_mult = min(1.8, 0.18 / ann_vol)
        if sig == "LONG":
            raw_w[tk] = sz * vol_mult
        elif sig == "SHORT":
            raw_w[tk] = -sz * vol_mult
        else:
            raw_w[tk] = 0.0

    gross_sum = sum(abs(v) for v in raw_w.values())
    scale_cap = min(1.0, 1.20 / gross_sum) if gross_sum > 1.20 else 1.0
    next_pos = {tk: round(v * scale_cap, 5) for tk, v in raw_w.items()}

    emitted_fc: list[dict[str, Any]] = []
    for tk, fan in sorted(fans_by_tk.items()):
        f_list = fan["forecast_fan"]
        f1 = f_list[0]
        f5 = f_list[min(4, len(f_list) - 1)]
        f30 = f_list[-1]
        px0 = float(fan["last_close"])
        lo1_pct = ((float(f1["p05"]) / px0) - 1.0) * 100.0
        hi1_pct = ((float(f1["p95"]) / px0) - 1.0) * 100.0
        emitted_fc.append({
            "symbol": tk,
            "asset": fan["asset"],
            "asset_class": fan["asset_class"],
            "bar_key": str(fan["as_of_date"]),
            "target_key": str(f1["date"]),
            "entry_price": px0,
            "pred_ret_pct": float(fan["pred_1d_return_pct"]),
            "lo90_ret_pct": round(lo1_pct, 3),
            "hi90_ret_pct": round(hi1_pct, 3),
            "pred_5d_p50": float(f5["p50"]),
            "pred_5d_ret_pct": round(((float(f5["p50"]) / px0) - 1.0) * 100.0, 2),
            "pred_30d_p50": float(f30["p50"]),
            "pred_30d_ret_pct": float(fan["pred_end_return_pct"]),
            "pred_30d_90_interval": fan["pred_end_90_interval"],
            "meta_confidence_pct": float(fan["meta_confidence_pct"]),
            "meta_signal": fan["meta_signal"],
            "position_weight": next_pos[tk],
        })

    book["latest_forecasts"] = emitted_fc
    book["live_accuracy"] = _settle_and_enqueue_forecasts(
        arena_dir,
        horizon="1d",
        observed_prices_by_key=obs_px_keys,
        new_forecasts=emitted_fc,
        deadband_pct=0.05,
    )

    ledger_rows: list[dict[str, Any]] = []
    if not already_done:
        turnover = sum(abs(next_pos[tk] - cur_pos.get(tk, 0.0)) for tk in next_pos)
        led = _apply_book_return_and_turnover(
            book,
            gross_ret=gross_r,
            turnover=turnover,
            bar_key=latest_date_key,
            new_positions=next_pos,
            new_prices=now_px,
        )
        ledger_rows.append(led)
        _append_jsonl_capped(arena_dir / "arena_ledger.jsonl", ledger_rows, MAX_LEDGER_RECORDS)
    return ledger_rows


def build_unified_arena_snapshot(
    arena_state: dict[str, Any],
    *,
    paper_root: Path = DEFAULT_PAPER_ROOT,
) -> dict[str, Any]:
    """Combine 1m, 5m, 15m, 1h, 4h V5, and 1d–30d books into one coherent snapshot."""
    p4_state = load_paper_state(paper_root / "portfolio_paper_state.json")
    horizons_summary: list[dict[str, Any]] = []

    for h in ("1m", "5m", "15m", "1h"):
        b = arena_state["books"][h]
        horizons_summary.append({
            "horizon": h,
            "label": {
                "1m": "1m HFT Microstructure + TOX Veto (3 Majors)",
                "5m": "5m Intraday Order-Flow + Hysteresis (3 Majors)",
                "15m": "15m Microstructure + OI Crowding Hybrid (3 Majors)",
                "1h": "1h Tactical Crypto Swing + Taker/OI Gate (15 Perps)",
            }[h],
            "equity_gross_usd": round(float(b["equity_gross_usd"]), 2),
            "equity_maker_usd": round(float(b["equity_maker_usd"]), 2),
            "equity_retail_usd": round(float(b["equity_retail_usd"]), 2),
            "return_maker_pct": round(((float(b["equity_maker_usd"]) / INITIAL_CAPITAL_USD) - 1.0) * 100.0, 3),
            "return_retail_pct": round(((float(b["equity_retail_usd"]) / INITIAL_CAPITAL_USD) - 1.0) * 100.0, 3),
            "max_dd_maker_pct": round(float(b["max_dd_maker_pct"]), 3),
            "n_bars_processed": int(b["n_bars_processed"]),
            "n_active_positions": len(b.get("positions", {})),
            "live_dir_acc_pct": b.get("live_accuracy", {}).get("dir_acc_pct"),
            "live_cov90_pct": b.get("live_accuracy", {}).get("cov90_pct"),
            "updated_at_utc": b.get("updated_at_utc"),
        })

    horizons_summary.append({
        "horizon": "4h",
        "label": f"4h Institutional Multi-Sleeve V5 ({len(p4_state.symbols)} Pairs, NLS+MP+MatrixGP)",
        "equity_gross_usd": round(INITIAL_CAPITAL_USD * (1.0 + p4_state.cum_gross_pnl_pct / 100.0), 2),
        "equity_maker_usd": round(float(p4_state.equity_maker_usd), 2),
        "equity_retail_usd": round(float(p4_state.equity_retail_usd), 2),
        "return_maker_pct": round(((float(p4_state.equity_maker_usd) / p4_state.initial_capital_usd) - 1.0) * 100.0, 3),
        "return_retail_pct": round(((float(p4_state.equity_retail_usd) / p4_state.initial_capital_usd) - 1.0) * 100.0, 3),
        "max_dd_maker_pct": round(float(p4_state.max_dd_maker_pct), 3),
        "n_bars_processed": int(p4_state.n_bars_processed),
        "n_active_positions": sum(1 for v in p4_state.w_perp.values() if abs(v) > 1e-4),
        "live_dir_acc_pct": None,
        "live_cov90_pct": None,
        "updated_at_utc": p4_state.last_updated_utc,
    })

    b1d = arena_state["books"]["1d"]
    horizons_summary.append({
        "horizon": "1d",
        "label": "1d–30d Global Multi-Asset Meta-Kelly + NexCP/ACI (27 Assets)",
        "equity_gross_usd": round(float(b1d["equity_gross_usd"]), 2),
        "equity_maker_usd": round(float(b1d["equity_maker_usd"]), 2),
        "equity_retail_usd": round(float(b1d["equity_retail_usd"]), 2),
        "return_maker_pct": round(((float(b1d["equity_maker_usd"]) / INITIAL_CAPITAL_USD) - 1.0) * 100.0, 3),
        "return_retail_pct": round(((float(b1d["equity_retail_usd"]) / INITIAL_CAPITAL_USD) - 1.0) * 100.0, 3),
        "max_dd_maker_pct": round(float(b1d["max_dd_maker_pct"]), 3),
        "n_bars_processed": int(b1d["n_bars_processed"]),
        "n_active_positions": len(b1d.get("positions", {})),
        "live_dir_acc_pct": b1d.get("live_accuracy", {}).get("dir_acc_pct"),
        "live_cov90_pct": b1d.get("live_accuracy", {}).get("cov90_pct"),
        "updated_at_utc": b1d.get("updated_at_utc"),
    })

    out = dict(arena_state)
    out["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    out["horizons_summary"] = horizons_summary
    return out


def format_arena_prometheus_metrics(snapshot: dict[str, Any]) -> str:
    """Render Prometheus metrics across all 6 simulated horizons (1m, 5m, 15m, 1h, 4h, 1d)."""
    lines = [
        "# HELP neucast_arena_equity_usd Simulated $10,000 forward paper equity by time horizon and fee tier",
        "# TYPE neucast_arena_equity_usd gauge",
    ]
    for h in snapshot.get("horizons_summary", []):
        hz = h["horizon"]
        lines.append(f'neucast_arena_equity_usd{{horizon="{hz}",tier="gross_0bp"}} {h["equity_gross_usd"]:.4f}')
        lines.append(f'neucast_arena_equity_usd{{horizon="{hz}",tier="vip_maker"}} {h["equity_maker_usd"]:.4f}')
        lines.append(f'neucast_arena_equity_usd{{horizon="{hz}",tier="retail_taker"}} {h["equity_retail_usd"]:.4f}')

    lines += [
        "# HELP neucast_arena_return_pct Cumulative forward paper return percentage by horizon and tier",
        "# TYPE neucast_arena_return_pct gauge",
    ]
    for h in snapshot.get("horizons_summary", []):
        hz = h["horizon"]
        lines.append(f'neucast_arena_return_pct{{horizon="{hz}",tier="vip_maker"}} {h["return_maker_pct"]:.4f}')
        lines.append(f'neucast_arena_return_pct{{horizon="{hz}",tier="retail_taker"}} {h["return_retail_pct"]:.4f}')

    lines += [
        "# HELP neucast_arena_max_drawdown_pct Realized forward max drawdown percentage by horizon",
        "# TYPE neucast_arena_max_drawdown_pct gauge",
    ]
    for h in snapshot.get("horizons_summary", []):
        lines.append(f'neucast_arena_max_drawdown_pct{{horizon="{h["horizon"]}"}} {h["max_dd_maker_pct"]:.4f}')

    lines += [
        "# HELP neucast_arena_bars_processed_total Closed bars forward-traded per horizon",
        "# TYPE neucast_arena_bars_processed_total gauge",
    ]
    for h in snapshot.get("horizons_summary", []):
        lines.append(f'neucast_arena_bars_processed_total{{horizon="{h["horizon"]}"}} {int(h["n_bars_processed"])}')

    lines += [
        "# HELP neucast_arena_active_positions Active non-zero simulated positions per horizon",
        "# TYPE neucast_arena_active_positions gauge",
    ]
    for h in snapshot.get("horizons_summary", []):
        lines.append(f'neucast_arena_active_positions{{horizon="{h["horizon"]}"}} {int(h["n_active_positions"])}')

    lines += [
        "# HELP neucast_arena_live_dir_acc_pct Realized forward directional accuracy percentage per horizon",
        "# TYPE neucast_arena_live_dir_acc_pct gauge",
    ]
    for h in snapshot.get("horizons_summary", []):
        if h.get("live_dir_acc_pct") is not None:
            lines.append(f'neucast_arena_live_dir_acc_pct{{horizon="{h["horizon"]}"}} {float(h["live_dir_acc_pct"]):.2f}')

    lines += [
        "# HELP neucast_arena_live_cov90_pct Realized forward 90% Adaptive Conformal coverage percentage",
        "# TYPE neucast_arena_live_cov90_pct gauge",
    ]
    for h in snapshot.get("horizons_summary", []):
        if h.get("live_cov90_pct") is not None:
            lines.append(f'neucast_arena_live_cov90_pct{{horizon="{h["horizon"]}"}} {float(h["live_cov90_pct"]):.2f}')

    lines += [
        "# HELP neucast_arena_forecast_ret_pct Latest point forecast return percentage by horizon and symbol",
        "# TYPE neucast_arena_forecast_ret_pct gauge",
    ]
    books = snapshot.get("books") or {}
    for hz in ("1m", "5m", "15m", "1h", "1d"):
        for fc in (books.get(hz) or {}).get("latest_forecasts", []):
            sym = str(fc["symbol"]).replace('"', "")
            lines.append(f'neucast_arena_forecast_ret_pct{{horizon="{hz}",symbol="{sym}"}} {float(fc["pred_ret_pct"]):.4f}')
            if "pred_30d_ret_pct" in fc:
                lines.append(f'neucast_arena_forecast_ret_pct{{horizon="30d",symbol="{sym}"}} {float(fc["pred_30d_ret_pct"]):.4f}')

    lines += [
        "# HELP neucast_arena_last_update_timestamp_seconds UTC epoch of last Multi-Horizon Arena tick",
        "# TYPE neucast_arena_last_update_timestamp_seconds gauge",
        f"neucast_arena_last_update_timestamp_seconds {int(time.time())}",
        "",
    ]
    return "\n".join(lines)


def format_arena_telegram_digest(snapshot: dict[str, Any]) -> str:
    """Concise HTML summary of all 6 paper-trading horizons + top live forecasts."""
    rows = ["<b>NeuCast Multi-Horizon Simulation Arena (SIM-ONLY, $10k/horizon)</b>"]
    for h in snapshot.get("horizons_summary", []):
        hz = h["horizon"]
        eq_m = h["equity_maker_usd"]
        ret_m = h["return_maker_pct"]
        nb = h["n_bars_processed"]
        np_act = h["n_active_positions"]
        acc = f" | DA {h['live_dir_acc_pct']:.1f}%" if h.get("live_dir_acc_pct") is not None else ""
        rows.append(
            f"• <b>{hz:3s}</b>: <code>${eq_m:,.2f}</code> ({ret_m:+.2f}%, {nb} bars, {np_act} pos{acc})"
        )

    b15 = (snapshot.get("books") or {}).get("15m", {}).get("latest_forecasts", [])
    if b15:
        fc15 = ", ".join(f"{r['symbol'][:-4]} {r['pred_ret_pct']*100:+.1f}bp (P={r['prob_up']:.2f})" for r in b15)
        rows.append(f"\n<b>15m L2+OI:</b> <code>{fc15}</code>")

    b1d = (snapshot.get("books") or {}).get("1d", {}).get("latest_forecasts", [])
    active_1d = sorted([r for r in b1d if abs(float(r.get("position_weight", 0.0))) > 0.01], key=lambda x: -abs(float(x["position_weight"])))[:5]
    if active_1d:
        fc1d = ", ".join(
            f"{r['symbol']} {r['meta_signal']} ({r['pred_30d_ret_pct']:+.1f}%/30d)"
            for r in active_1d
        )
        rows.append(f"<b>1d–30d Meta Picks:</b> <code>{fc1d}</code>")
    return "\n".join(rows)


async def _fetch_intraday_pg_inputs(dsn: str, lookback_hours: int = 14) -> tuple[pd.DataFrame, dict[str, dict[str, Any]], list[dict[str, Any]], int]:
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
            ["BTCUSDT", "ETHUSDT", "BNBUSDT"],
        )
        fut_rows = await conn.fetch(
            """
            SELECT DISTINCT ON (symbol)
                   symbol,
                   extract(epoch FROM ts)::bigint AS ts_sec,
                   microprice AS fut_microprice,
                   mark_price,
                   funding_rate
            FROM highfreq_futures_ofi_1s
            WHERE symbol = ANY($1::text[])
              AND ts >= to_timestamp($2)
              AND microprice > 0
            ORDER BY symbol, ts DESC
            """,
            ["BTCUSDT", "ETHUSDT", "BNBUSDT"],
            float(now_sec - 600),
        )
        try:
            oi_radar = await query_squeeze_radar_from_pg(conn)
        except Exception:
            oi_radar = []
    finally:
        await conn.close()

    cols = ["ts_sec", "symbol", "ofi", "microprice", "depth_imb", "spread_bps", "trade_imb", "vpin", "n_updates"]
    df_sec = pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)
    fut_latest = {
        str(r["symbol"]): {
            "ts_sec": int(r["ts_sec"]),
            "fut_microprice": float(r["fut_microprice"]),
            "mark_price": float(r["mark_price"]) if r["mark_price"] is not None else None,
            "funding_rate": float(r["funding_rate"]) if r["funding_rate"] is not None else None,
        }
        for r in fut_rows
    }
    return df_sec, fut_latest, oi_radar, now_sec


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="NeuCast Multi-Horizon Forecasting & Paper-Trading Arena (SIM-ONLY)")
    parser.add_argument("--mode", choices=("intraday", "daily", "all"), default="intraday")
    parser.add_argument("--paper-root", type=Path, default=DEFAULT_PAPER_ROOT)
    parser.add_argument("--hft-weights", type=Path, default=DEFAULT_HFT_WEIGHTS)
    parser.add_argument("--daily-weights", type=Path, default=DEFAULT_DAILY_WEIGHTS)
    parser.add_argument("--prom-out", type=Path, default=None)
    parser.add_argument("--lookback-hours", type=int, default=14)
    parser.add_argument("--notify-telegram", action="store_true")
    args = parser.parse_args()

    arena_dir = args.paper_root / "arena"
    arena_dir.mkdir(parents=True, exist_ok=True)
    arena_state = load_arena_state(arena_dir)

    n_hft_led, n_1h_led, n_1d_led = 0, 0, 0
    if args.mode in ("intraday", "all"):
        dsn = os.environ.get("DATABASE_URL", "").strip()
        if not dsn:
            raise SystemExit("DATABASE_URL is required for intraday mode")
        df_sec, fut_latest, oi_radar, now_sec = asyncio.run(
            _fetch_intraday_pg_inputs(dsn, lookback_hours=args.lookback_hours),
        )
        n_hft_led = len(
            step_hft_horizons(
                arena_state,
                arena_dir,
                df_sec,
                hft_weights_root=args.hft_weights,
                fut_latest=fut_latest,
                oi_radar=oi_radar,
                now_sec=now_sec,
            )
        )
        try:
            n_1h_led = len(step_1h_crypto_swing(arena_state, arena_dir, oi_radar=oi_radar))
        except Exception as exc:
            logger.warning("1h swing step skipped (non-fatal): %s", exc)

    if args.mode in ("daily", "all"):
        n_1d_led = len(
            step_1d_multi_asset_27(
                arena_state,
                arena_dir,
                daily_weights_root=args.daily_weights,
                force_refresh_forecasts=(args.mode == "all"),
            )
        )

    snapshot = build_unified_arena_snapshot(arena_state, paper_root=args.paper_root)
    _atomic_write_text(arena_dir / "arena_state.json", json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n")
    prom_txt = format_arena_prometheus_metrics(snapshot)
    _atomic_write_text(arena_dir / "neucast_arena.prom", prom_txt)
    if args.prom_out is not None:
        _atomic_write_text(args.prom_out, prom_txt)
        try:
            os.chmod(args.prom_out, 0o644)
        except OSError:
            pass

    if args.notify_telegram and (n_1d_led > 0 or args.mode == "all"):
        send_telegram_notification(format_arena_telegram_digest(snapshot))

    logger.info(
        "Arena (%s) complete | new ledger steps: hft=%d 1h=%d 1d=%d",
        args.mode, n_hft_led, n_1h_led, n_1d_led,
    )


if __name__ == "__main__":
    main()
