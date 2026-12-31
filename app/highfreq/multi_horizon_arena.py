"""Multi-Horizon Live Forward Forecasting & Paper-Trading Arena (SIM-ONLY).

Executes strictly causal, idempotent forward out-of-sample forecasting and
virtual $10,000 paper-trading accounts across ALL NeuCast time scales with
ZERO idle RAM (`Type=oneshot` systemd timers):

  * **1m Horizon**  — BTC/ETH/BNB L2+OFI PortableHFTBundle + causal toxicity veto
                      (tracks MM Rebate -0.5bp, VIP9 0bp, VIP Maker 2bp, Retail 5bp)
  * **5m Horizon**  — BTC/ETH/BNB intraday L2+OFI PortableHFTBundle + GP hysteresis
  * **15m Horizon** — BTC/ETH/BNB 55/45 Ensemble (1y USDM Perp+Basis PortablePerpMLBundle
                      + 23d L2 PortableHFTBundle) + 47-pair OI Crowding filter
  * **1h Horizon**  — 15-pair USDM Perpetual Pooled ML (`PERP_15P_1h`, 2.5y trained)
                      + Cross-Sectional/CTA Trend + Taker/OI Squeeze gate
  * **4h Horizon**  — 47-pair Institutional Multi-Sleeve Portfolio V5 (`1x` Institutional
                      + `4h_35x` 3.5x Dynamic Margin Turbo Futures showcase account)
  * **1d–30d Horizon** — 27 Global Assets (Commodities, Energy, Tech/Finance Equities,
                         Indices, Bonds, Crypto) Meta-Labeled Quarter-Kelly Book +
                         Vol-Normalized NexCP + Gibbs–Candès ACI 90% Forecast Fans.
"""
from __future__ import annotations

import argparse
import asyncio
import html as html_lib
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
from app.highfreq.portable_perp_bundle import (
    PortablePerpMLBundle,
    attach_funding_and_spot_to_perp_bars,
    build_perp_intraday_features,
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
DEFAULT_PERP_WEIGHTS = Path(os.environ.get("NEUCAST_PERP_WEIGHTS_DIR", "/opt/neucast/weights/perp_intraday_live"))
DEFAULT_DAILY_WEIGHTS = Path(os.environ.get("NEUCAST_DAILY_WEIGHTS_DIR", "/opt/neucast/weights/daily_live"))
INITIAL_CAPITAL_USD = 10_000.0
DEFAULT_MM_REBATE_FEE_BPS = -0.5  # -0.5 bps fee = +0.5 bps Designated Market-Maker rebate
TURBO_4H_LEVERAGE = 3.5
MAX_SETTLED_RECORDS = 6000
MAX_LEDGER_RECORDS = 6000


def _normalise_dsn(dsn: str) -> str:
    if dsn.startswith("postgres://"):
        return "postgresql://" + dsn[len("postgres://"):]
    return dsn


def _default_http_get_json(url: str, timeout: float = 12.0) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "NeuCast-MultiHorizonArena/5.1"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _new_book_state(horizon: str, fee_maker_bps: float, fee_taker_bps: float) -> dict[str, Any]:
    now_iso = datetime.now(timezone.utc).isoformat()
    return {
        "horizon": horizon,
        "initial_capital_usd": INITIAL_CAPITAL_USD,
        "equity_mm_rebate_usd": INITIAL_CAPITAL_USD,
        "equity_gross_usd": INITIAL_CAPITAL_USD,
        "equity_maker_usd": INITIAL_CAPITAL_USD,
        "equity_retail_usd": INITIAL_CAPITAL_USD,
        "peak_maker_usd": INITIAL_CAPITAL_USD,
        "peak_retail_usd": INITIAL_CAPITAL_USD,
        "max_dd_maker_pct": 0.0,
        "max_dd_retail_pct": 0.0,
        "fee_mm_rebate_bps": DEFAULT_MM_REBATE_FEE_BPS,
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


def _backfill_mm_rebate_from_ledger(arena_dir: Path, books: dict[str, dict[str, Any]]) -> None:
    """Deterministically backfill ``equity_mm_rebate_usd`` for pre-existing v5 state files."""
    missing = [hz for hz, b in books.items() if "equity_mm_rebate_usd" not in b]
    if not missing:
        return
    ledger_fp = arena_dir / "arena_ledger.jsonl"
    rows: list[dict[str, Any]] = []
    if ledger_fp.exists():
        try:
            rows = [json.loads(ln) for ln in ledger_fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        except Exception:
            rows = []

    for hz in missing:
        b = books[hz]
        b.setdefault("fee_mm_rebate_bps", DEFAULT_MM_REBATE_FEE_BPS)
        hz_rows = [r for r in rows if r.get("horizon") == hz]
        if hz_rows:
            eq_mm = INITIAL_CAPITAL_USD
            fee_bps = float(b["fee_mm_rebate_bps"])
            for r in hz_rows:
                gr = float(r.get("gross_bps", 0.0)) / 1e4
                turn = float(r.get("turnover", 0.0))
                net_mm = max(-0.95, gr - turn * (fee_bps / 1e4))
                eq_mm *= 1.0 + net_mm
            b["equity_mm_rebate_usd"] = eq_mm
        else:
            b["equity_mm_rebate_usd"] = float(b.get("equity_gross_usd", INITIAL_CAPITAL_USD))


def load_arena_state(arena_dir: Path) -> dict[str, Any]:
    fp = arena_dir / "arena_state.json"
    if fp.exists():
        try:
            data = json.loads(fp.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "books" in data:
                _backfill_mm_rebate_from_ledger(arena_dir, data["books"])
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
    mm_fee_bps = float(book.setdefault("fee_mm_rebate_bps", DEFAULT_MM_REBATE_FEE_BPS))
    prev_mm = float(book.get("equity_mm_rebate_usd", book.get("equity_gross_usd", INITIAL_CAPITAL_USD)))
    fee_mm = turnover * (mm_fee_bps / 1e4)  # negative fee = maker rebate
    fee_m = turnover * (float(book["fee_maker_bps"]) / 1e4)
    fee_r = turnover * (float(book["fee_retail_bps"]) / 1e4)

    net_mm = max(-0.95, gross_ret - fee_mm)
    net_m = max(-0.95, gross_ret - fee_m)
    net_r = max(-0.95, gross_ret - fee_r)

    book["equity_mm_rebate_usd"] = prev_mm * (1.0 + net_mm)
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
        "net_mm_rebate_bps": round(net_mm * 1e4, 3),
        "net_maker_bps": round(net_m * 1e4, 3),
        "net_retail_bps": round(net_r * 1e4, 3),
        "turnover": round(turnover, 5),
        "equity_mm_rebate_usd": round(float(book["equity_mm_rebate_usd"]), 2),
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


def _fetch_15m_perp_overlay_predictions(
    bars_map_15m: dict[str, pd.DataFrame],
    *,
    perp_weights_root: Path,
    cutoff_sec: int,
    http_get_json: Callable[[str], Any] | None = None,
    frames_out: dict[str, pd.DataFrame] | None = None,
) -> dict[str, tuple[dict[int, float], dict[int, float]]]:
    """Evaluate 1-year trained ``{SYM}_PERP_15m`` bundles on closed 15m USDM Perp + Spot-Basis bars."""
    majors = ("BTCUSDT", "ETHUSDT", "BNBUSDT")
    active_bundles: dict[str, PortablePerpMLBundle] = {}
    for sym in majors:
        ptr_fp = perp_weights_root / f"{sym}_PERP_15m/.active.json"
        if ptr_fp.exists():
            try:
                ptr = json.loads(ptr_fp.read_text(encoding="utf-8"))
                active_bundles[sym] = PortablePerpMLBundle.load(perp_weights_root / ptr["bundle_relpath"])
            except Exception as exc:
                logger.warning("Failed to load %s_PERP_15m bundle: %s", sym, exc)
    if not active_bundles:
        return {}

    getter = http_get_json or _default_http_get_json
    cutoff_ms = int(cutoff_sec) * 1000
    perp_frames: dict[str, pd.DataFrame] = {}
    try:
        for sym in majors:
            qk = urllib.parse.urlencode({"symbol": sym, "interval": "15m", "limit": 120})
            raw_k = getter(f"{FAPI_BASE}/fapi/v1/klines?{qk}")
            closed_k = [x for x in raw_k if isinstance(x, list) and len(x) >= 10 and int(x[6]) <= cutoff_ms]
            if len(closed_k) < 40:
                continue
            k_df = pd.DataFrame(
                [
                    [
                        int(x[0]) // 1000,
                        float(x[1]),
                        float(x[2]),
                        float(x[3]),
                        float(x[4]),
                        float(x[5]),
                        float(x[7]),
                        int(x[8]),
                        float(x[9]),
                    ]
                    for x in closed_k
                ],
                columns=["open_sec", "open", "high", "low", "close", "vol", "qvol", "n_trades", "taker_buy"],
            )
            f_rows: list[tuple[int, float]] = []
            try:
                qf = urllib.parse.urlencode({"symbol": sym, "limit": 16})
                raw_f = getter(f"{FAPI_BASE}/fapi/v1/fundingRate?{qf}")
                if isinstance(raw_f, list):
                    f_rows = [
                        (int(r["fundingTime"]), float(r["fundingRate"]))
                        for r in raw_f
                        if isinstance(r, dict) and int(r.get("fundingTime", 0)) <= cutoff_ms
                    ]
            except Exception:
                f_rows = []

            spot_rows: list[list[Any]] | None = None
            if sym in bars_map_15m and not bars_map_15m[sym].empty:
                b_df = bars_map_15m[sym]
                spot_rows = [
                    [int(bs), float(px)]
                    for bs, px in zip(b_df["bucket_sec"].to_numpy(), b_df["microprice_close"].to_numpy())
                ]
            perp_frames[sym] = attach_funding_and_spot_to_perp_bars(
                k_df,
                bar_seconds=900,
                funding_rows=f_rows,
                spot_rows=spot_rows,
            )
    except Exception as exc:
        logger.warning("15m Perp overlay kline fetch skipped (falling back to L2): %s", exc)
        return {}

    if frames_out is not None:
        frames_out.update({sym: frame.copy() for sym, frame in perp_frames.items()})

    out: dict[str, tuple[dict[int, float], dict[int, float]]] = {}
    for sym, p_bundle in active_bundles.items():
        if sym not in perp_frames:
            continue
        X_p = build_perp_intraday_features(perp_frames, sym, bar_seconds=900)
        p_up, exp_pct = p_bundle.predict_proba_and_expected_pct(X_p)
        osecs = perp_frames[sym]["open_sec"].to_numpy(dtype="int64")
        out[sym] = (
            {int(s): float(p) for s, p in zip(osecs, p_up)},
            {int(s): float(e * 100.0) for s, e in zip(osecs, exp_pct)},  # pct -> bps
        )
    return out


def _valid_forward_frame(df: pd.DataFrame, seconds: int, last: int) -> bool:
    if len(df) < 25 or df.open_sec.iloc[-1] != last or not df.open_sec.diff().dropna().eq(seconds).all():
        return False
    prices = df[["open", "high", "low", "close"]].to_numpy(dtype=float)
    op, hi, lo, close = prices.T
    return bool(np.isfinite(prices).all() and (prices > 0).all()
                and (hi >= np.maximum(op, close)).all() and (lo <= np.minimum(op, close)).all())


def _tox_flags(tox: np.ndarray) -> np.ndarray:
    """Each threshold uses only observations before that bar."""
    cut = pd.Series(tox).shift(1).expanding(min_periods=15).quantile(0.82)
    return tox > cut.fillna(2.5).to_numpy()


def step_hft_horizons(
    arena_state: dict[str, Any],
    arena_dir: Path,
    df_sec: pd.DataFrame,
    *,
    hft_weights_root: Path = DEFAULT_HFT_WEIGHTS,
    perp_weights_root: Path = DEFAULT_PERP_WEIGHTS,
    fut_latest: dict[str, dict[str, Any]] | None = None,
    oi_radar: list[dict[str, Any]] | None = None,
    now_sec: int | None = None,
    http_get_json: Callable[[str], Any] | None = None,
    high_leverage_inputs: dict[str, Any] | None = None,
    forward_signals: list[dict[str, Any]] | None = None,
    horizons: tuple[int, ...] = (1, 5, 15),
) -> list[dict[str, Any]]:
    """Advance 1m, 5m, and 15m books & forecasts causally across newly closed L2 bars."""
    if df_sec.empty:
        return []
    cutoff = int(now_sec) if now_sec is not None else int(df_sec["ts_sec"].max())
    oi_map = {str(r["symbol"]): r for r in (oi_radar or [])}
    fut_map = fut_latest or {}
    ledger_rows: list[dict[str, Any]] = []

    for bm in horizons:
        h_key = f"{bm}m"
        book = arena_state["books"][h_key]
        step_sec = bm * 60
        forward = forward_signals is not None
        if forward and cutoff % step_sec >= 45:
            continue
        bars_map = aggregate_seconds_to_closed_bars(
            df_sec[df_sec.ts_sec >= cutoff - cutoff % step_sec - {1: 2, 5: 8, 15: 24}[bm] * 3600]
            if forward else df_sec, bar_minutes=bm, max_closed_ts_sec=cutoff - int(forward),
        )
        if forward:
            last = cutoff - cutoff % step_sec - step_sec
            end = last + step_sec
            tail = df_sec[(df_sec.ts_sec >= end - 5) & (df_sec.ts_sec < end)
                          & (df_sec.microprice > 0) & (df_sec.n_updates > 0)]
            if set(tail.symbol) != set(bars_map) or len(bars_map) != 3 or any(
                int(d.bucket_sec.iloc[-1]) != last or d.n_sec.tail(61).min() < step_sec * .8
                or len(d) < 61 or not d.bucket_sec.tail(61).diff().dropna().eq(step_sec).all()
                for d in bars_map.values()
            ):
                continue
        if not bars_map:
            continue

        perp_15m_overlay: dict[str, tuple[dict[int, float], dict[int, float]]] = {}
        perp_15m_frames: dict[str, pd.DataFrame] = {}
        if bm == 15:
            perp_15m_overlay = _fetch_15m_perp_overlay_predictions(
                bars_map,
                perp_weights_root=perp_weights_root,
                cutoff_sec=cutoff,
                http_get_json=http_get_json,
                frames_out=perp_15m_frames,
            )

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
            probs = np.asarray(bundle.predict_proba_up(X_df), dtype=float).copy()
            exp_bps, lo_static, hi_static = bundle.predict_expected_return_bps(probs)
            exp_bps = np.asarray(exp_bps, dtype=float).copy()

            closes = d_sym["microprice_close"].to_numpy(dtype=float)
            bsecs = d_sym["bucket_sec"].to_numpy(dtype="int64")

            # Ensemble 55% 1y USDM Perp+Basis ML + 45% 23d L2 Orderbook ML on 15m horizon
            if bm == 15 and sym in perp_15m_overlay:
                p_perp_map, e_perp_map = perp_15m_overlay[sym]
                for idx_b, b_val in enumerate(bsecs):
                    b_int = int(b_val)
                    if b_int in p_perp_map:
                        probs[idx_b] = 0.55 * p_perp_map[b_int] + 0.45 * probs[idx_b]
                        exp_bps[idx_b] = 0.55 * e_perp_map[b_int] + 0.45 * exp_bps[idx_b]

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

            # Causal order-book toxicity filter (top-18% spread + range + |OFI| spike)
            ofi_a = d_sym["ofi_sum"].abs()
            rng_b = ((d_sym["microprice_high"] - d_sym["microprice_low"]) / d_sym["microprice_close"].clip(lower=1e-8)) * 1e4
            spr_s = d_sym["spread_bps_mean"].clip(lower=0.1)

            def _z_roll(s: pd.Series) -> np.ndarray:
                return ((s - s.rolling(60, min_periods=10).mean()) / s.rolling(60, min_periods=10).std().clip(lower=1e-6)).fillna(0.0).to_numpy()

            tox = _z_roll(ofi_a) + _z_roll(spr_s) + _z_roll(rng_b)
            tox[:9] = np.nan  # rolling z-scores have no history yet
            tox_flags = _tox_flags(tox)

            sym_data[sym] = {
                "bundle": bundle,
                "bsecs": bsecs,
                "px_by_sec": {int(b): float(c) for b, c in zip(bsecs, closes)},
                "prob_by_sec": {int(b): float(p) for b, p in zip(bsecs, probs)},
                "exp_by_sec": {int(b): float(e) for b, e in zip(bsecs, exp_bps)},
                "tox_by_sec": {int(b): bool(flag) for b, flag in zip(bsecs, tox_flags)},
                "aci_hw_bps": aci_hw_bps,
                "enter": float(bundle.spec["hysteresis_enter"]),
                "exit": float(bundle.spec["hysteresis_exit"]),
            }
            s_bsecs = {int(b) for b in bsecs}
            common_bsecs = s_bsecs if common_bsecs is None else (common_bsecs & s_bsecs)

        if not sym_data or not common_bsecs:
            continue

        if forward:
            if len(sym_data) != 3 or max(common_bsecs) != last:
                continue
            if bm == 15 and any(
                last not in perp_15m_overlay.get(sym, ({}, {}))[0]
                or sym not in perp_15m_frames or not _valid_forward_frame(perp_15m_frames[sym], 900, last)
                for sym in sym_data
            ):
                continue
            for sym, sd in sym_data.items():
                prob = sd["prob_by_sec"][last]
                toxic = sd["tox_by_sec"][last]
                weights = [
                    _step_hft_hysteresis_weight(
                        book.get(key, {}).get(sym, 0.), prob, sd["enter"], sd["exit"], toxic, .3,
                    )
                    for key in ("positions", "gated_positions")
                ]
                if bm == 15:
                    from app.highfreq.high_leverage_futures import _compute_trailing_atr_pct
                    frame = perp_15m_frames[sym]
                    atr = float(_compute_trailing_atr_pct(frame[frame.open_sec <= last])[-1])
                    squeeze = oi_map.get(sym, {}).get("squeeze_status")
                    for j, weight in enumerate(weights):
                        if (squeeze == "LONG_SQUEEZE_RISK" and weight > 0) or (
                            squeeze == "SHORT_SQUEEZE_RISK" and weight < 0
                        ):
                            weights[j] *= .5
                else:
                    atr = None
                forward_signals.append(dict(
                    horizon=h_key, symbol=sym, close_sec=last + step_sec,
                    prob_up=prob, pred_bps=sd["exp_by_sec"][last], weight=weights[0],
                    gated_weight=weights[1],
                    tox=toxic, atr_pct=atr,
                ))
            continue

        if bm == 15 and high_leverage_inputs is not None:
            klines_15m = high_leverage_inputs.setdefault("klines_15m", {})
            probs_15m = high_leverage_inputs.setdefault("probs_15m", {})
            tox_15m = high_leverage_inputs.setdefault("tox_15m", {})
            for sym, sd in sym_data.items():
                frame = perp_15m_frames.get(sym)
                if frame is None:
                    # Do not feed spot/L2 microprice bars into a futures
                    # liquidation simulator. The hook waits for real USDM
                    # OHLCV frames from the perp overlay instead.
                    continue
                klines_15m[sym] = frame.copy()
                probs_15m[sym] = dict(sd["prob_by_sec"])
                tox_15m[sym] = dict(sd["tox_by_sec"])

        sorted_secs = sorted(common_bsecs)
        last_key = book.get("last_bar_key")
        if last_key is None:
            start_pos = max(0, len(sorted_secs) - (15 if bm == 1 else (6 if bm == 5 else 3)))
            new_secs = sorted_secs[start_pos:]
        else:
            last_sec_int = int(last_key)
            new_secs = [s for s in sorted_secs if s > last_sec_int][-30:]

        obs_px_keys: dict[tuple[str, str], float] = {}
        for sym, sd in sym_data.items():
            for b_s, px_v in sd["px_by_sec"].items():
                obs_px_keys[(sym, str(b_s))] = px_v

        emitted_forecasts: list[dict[str, Any]] = []
        slot_cap = round(0.90 / max(1, len(sym_data)), 4)

        for t_sec in new_secs:
            cur_pos: dict[str, float] = {s: float(book["positions"].get(s, 0.0)) for s in sym_data}
            prev_px: dict[str, float] = {s: float(book["last_prices"].get(s, 0.0)) for s in sym_data}

            gross_r = 0.0
            if book.get("last_bar_key") is not None:
                for sym, sd in sym_data.items():
                    p0 = prev_px.get(sym, 0.0)
                    p1 = sd["px_by_sec"][t_sec]
                    if p0 > 0.0 and p1 > 0.0 and abs(cur_pos[sym]) > 1e-8:
                        gross_r += cur_pos[sym] * ((p1 / p0) - 1.0)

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
    perp_weights_root: Path = DEFAULT_PERP_WEIGHTS,
    http_get_json: Callable[[str], Any] | None = None,
    sleep_sec: float = 0.03,
    high_leverage_inputs: dict[str, Any] | None = None,
    forward_signals: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Advance the 1-Hour 15-Pair USDM Perpetual ML + Swing + OI Crowding Book on closed 1h bars."""
    getter = http_get_json or _default_http_get_json
    srv_ms = int(getter(f"{FAPI_BASE}/fapi/v1/time")["serverTime"])
    book = arena_state["books"]["1h"]

    latest_closed_open_ms = ((srv_ms // 3_600_000) - 1) * 3_600_000
    if book.get("last_bar_key") is not None and int(book["last_bar_key"]) >= latest_closed_open_ms:
        return []

    perp_1h_bundle: PortablePerpMLBundle | None = None
    ptr_1h_fp = perp_weights_root / "PERP_15P_1h/.active.json"
    if ptr_1h_fp.exists():
        try:
            ptr_1h = json.loads(ptr_1h_fp.read_text(encoding="utf-8"))
            perp_1h_bundle = PortablePerpMLBundle.load(perp_weights_root / ptr_1h["bundle_relpath"])
        except Exception as exc:
            logger.warning("Failed to load PERP_15P_1h bundle (using trend fallback): %s", exc)

    frames: dict[str, pd.DataFrame] = {}
    perp_feature_frames: dict[str, pd.DataFrame] = {}
    for sym in symbols:
        q = urllib.parse.urlencode({"symbol": sym, "interval": "1h", "limit": 168})
        raw = getter(f"{FAPI_BASE}/fapi/v1/klines?{q}")
        closed = [x for x in raw if isinstance(x, list) and len(x) >= 10 and int(x[6]) <= srv_ms]
        if len(closed) < 80:
            continue
        k_df = pd.DataFrame(
            [
                [
                    int(x[0]) // 1000,
                    float(x[1]),
                    float(x[2]),
                    float(x[3]),
                    float(x[4]),
                    float(x[5]),
                    float(x[7]),
                    int(x[8]),
                    float(x[9]),
                ]
                for x in closed
            ],
            columns=["open_sec", "open", "high", "low", "close", "vol", "qvol", "n_trades", "taker_buy"],
        ).drop_duplicates("open_sec").sort_values("open_sec").reset_index(drop=True)

        fnd_rows: list[tuple[int, float]] = []
        if perp_1h_bundle is not None:
            try:
                qf = urllib.parse.urlencode({"symbol": sym, "limit": 24})
                rf = getter(f"{FAPI_BASE}/fapi/v1/fundingRate?{qf}")
                if isinstance(rf, list):
                    fnd_rows = [
                        (int(r["fundingTime"]), float(r["fundingRate"]))
                        for r in rf
                        if isinstance(r, dict) and int(r.get("fundingTime", 0)) <= srv_ms
                    ]
            except Exception:
                fnd_rows = []

        hydrated = attach_funding_and_spot_to_perp_bars(k_df, bar_seconds=3600, funding_rows=fnd_rows)
        perp_feature_frames[sym] = hydrated
        frames[sym] = hydrated.set_index("open_sec")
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

    rv24 = pd.DataFrame(ret_mat).rolling(24, min_periods=12).std().clip(lower=1e-3).fillna(0.01).to_numpy()
    m6 = np.zeros_like(px_mat)
    m24 = np.zeros_like(px_mat)
    m72 = np.zeros_like(px_mat)
    m6[6:] = (px_mat[6:] / np.maximum(px_mat[:-6], 1e-9) - 1.0) / (rv24[6:] * math.sqrt(6.0))
    m24[24:] = (px_mat[24:] / np.maximum(px_mat[:-24], 1e-9) - 1.0) / (rv24[24:] * math.sqrt(24.0))
    m72[72:] = (px_mat[72:] / np.maximum(px_mat[:-72], 1e-9) - 1.0) / (rv24[72:] * math.sqrt(72.0))

    ti_1h = (2.0 * tb_mat - vol_mat) / np.maximum(vol_mat, 1e-9)
    pti_4h = pd.DataFrame(ti_1h).ewm(span=4, adjust=False).mean().fillna(0.0).to_numpy()

    trend_score = 0.30 * np.tanh(m6 * 0.8) + 0.35 * np.tanh(m24 * 0.8) + 0.20 * np.tanh(m72 * 0.8) + 0.15 * np.clip(pti_4h * 3.0, -1.0, 1.0)

    ml_prob_mat: np.ndarray | None = None
    ml_exp_pct_mat: np.ndarray | None = None
    if perp_1h_bundle is not None:
        ml_prob_mat = np.full((n_t, n_s), 0.5, dtype=float)
        ml_exp_pct_mat = np.zeros((n_t, n_s), dtype=float)
        aligned_frames = {s: perp_feature_frames[s][perp_feature_frames[s]["open_sec"].isin(secs)].reset_index(drop=True) for s in syms}
        for j, s in enumerate(syms):
            X_s = build_perp_intraday_features(aligned_frames, s, bar_seconds=3600)
            p_arr, e_arr = perp_1h_bundle.predict_proba_and_expected_pct(X_s)
            ml_prob_mat[:, j] = p_arr
            ml_exp_pct_mat[:, j] = e_arr
        ml_conv = np.clip((ml_prob_mat - 0.5) * 8.0, -1.0, 1.0)
        raw_score = 0.50 * trend_score + 0.50 * ml_conv
    else:
        raw_score = trend_score

    if forward_signals is not None:
        from app.highfreq.high_leverage_futures import _compute_trailing_atr_pct

        if (ml_prob_mat is None or ml_exp_pct_mat is None or len(frames) != len(symbols)
                or secs[-1] * 1000 != latest_closed_open_ms
                or any(not _valid_forward_frame(d, 3600, secs[-1]) for d in perp_feature_frames.values())):
            return []
        for j, sym in enumerate(syms):
            if sym in ("BTCUSDT", "ETHUSDT", "BNBUSDT"):
                forward_signals.append(dict(
                    horizon="1h", symbol=sym, close_sec=secs[-1] + 3600,
                    prob_up=float(ml_prob_mat[-1, j]), pred_bps=float(ml_exp_pct_mat[-1, j]) * 100,
                    weight=0., atr_pct=float(_compute_trailing_atr_pct(aligned_frames[sym])[-1]),
                ))
        return []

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
    aim_all = 0.55 * mn_w + 0.45 * cta_w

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
            prop = 0.78 * cur_pos[s] + 0.22 * aim_j
            nw = prop if abs(prop - cur_pos[s]) >= 0.015 else cur_pos[s]
            next_pos[s] = nw

            sig_1h_pct = float(rv24[pos_i, j]) * 100.0
            trend_pct = float(trend_score[pos_i, j]) * sig_1h_pct * 0.18
            if ml_exp_pct_mat is not None and ml_prob_mat is not None:
                pred_1h_pct = 0.80 * float(ml_exp_pct_mat[pos_i, j]) + 0.20 * trend_pct
                p_up_1h = round(float(ml_prob_mat[pos_i, j]), 4)
            else:
                pred_1h_pct = trend_pct
                p_up_1h = round(float(0.5 + 0.25 * np.tanh(float(raw_score[pos_i, j]))), 4)

            hw90 = max(0.15, 1.68 * sig_1h_pct)
            emitted_fc.append({
                "symbol": s,
                "bar_key": bar_ms_key,
                "target_key": tgt_ms_key,
                "bar_ts_utc": datetime.fromtimestamp(secs[pos_i], tz=timezone.utc).isoformat(),
                "entry_price": round(px_now, 4),
                "prob_up": p_up_1h,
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
    if high_leverage_inputs is not None:
        high_leverage_inputs["klines_1h"] = {s: d.copy() for s, d in perp_feature_frames.items()}
        p_matrix = ml_prob_mat
        if p_matrix is None:
            p_matrix = np.clip(0.5 + 0.25 * np.tanh(raw_score), 0.01, 0.99)
        high_leverage_inputs["probs_1h"] = {
            s: {int(sec): float(p_matrix[i, j]) for i, sec in enumerate(secs)}
            for j, s in enumerate(syms)
        }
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

    gross_r = 0.0
    if book.get("last_bar_key") is not None and not already_done:
        for tk, px1 in now_px.items():
            p0 = prev_px.get(tk, 0.0)
            w0 = cur_pos.get(tk, 0.0)
            if p0 > 0 and px1 > 0 and abs(w0) > 1e-8:
                gross_r += w0 * ((px1 / p0) - 1.0)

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


def compute_turbo_4h_from_ledger(
    paper_root: Path,
    *,
    base_leverage: float = TURBO_4H_LEVERAGE,
) -> dict[str, Any]:
    """Causally replay the live 4h V5 ledger at ``3.5x`` Dynamic Futures Margin Leverage.

    Includes an automatic drawdown throttle (linearly de-levers from ``3.5x`` to
    ``1.75x`` between ``-12%`` and ``-18%`` drawdown, floor ``1.5x`` below ``-18%``)
    so retail/pro futures margin risk stays bounded (~-21% OOS 3y MaxDD at ~+155% CAGR).
    """
    p4_state = load_paper_state(paper_root / "portfolio_paper_state.json")
    led_fp = paper_root / "portfolio_paper_ledger.jsonl"

    eq_mm = INITIAL_CAPITAL_USD
    eq_gross = INITIAL_CAPITAL_USD
    eq_maker = INITIAL_CAPITAL_USD
    eq_retail = INITIAL_CAPITAL_USD
    peak_maker = INITIAL_CAPITAL_USD
    peak_retail = INITIAL_CAPITAL_USD
    max_dd_maker = 0.0
    max_dd_retail = 0.0
    eff_lev_now = float(base_leverage)
    n_bars = 0

    if led_fp.exists():
        lines = [ln for ln in led_fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        for ln in lines:
            try:
                r = json.loads(ln)
            except Exception:
                continue
            dd_before = ((eq_maker / peak_maker) - 1.0) * 100.0
            if dd_before >= -12.0:
                eff_lev = float(base_leverage)
            elif dd_before >= -18.0:
                frac = (dd_before + 18.0) / 6.0  # 0 at -18%, 1 at -12%
                eff_lev = float(base_leverage) * (0.50 + 0.50 * frac)
            else:
                eff_lev = max(1.0, float(base_leverage) * 0.43)
            eff_lev_now = eff_lev

            gr = float(r.get("gross_ret_bps", 0.0)) / 1e4
            nm = float(r.get("net_maker_bps", 0.0)) / 1e4
            nr = float(r.get("net_retail_bps", 0.0)) / 1e4
            tp = float(r.get("turnover_perp", 0.0))
            tc = float(r.get("turnover_carry", 0.0))
            nmm = gr + tp * (0.5 / 1e4) - tc * (4.0 / 1e4)

            eq_mm *= 1.0 + max(-0.95, eff_lev * nmm)
            eq_gross *= 1.0 + max(-0.95, eff_lev * gr)
            eq_maker *= 1.0 + max(-0.95, eff_lev * nm)
            eq_retail *= 1.0 + max(-0.95, eff_lev * nr)

            peak_maker = max(peak_maker, eq_maker)
            peak_retail = max(peak_retail, eq_retail)
            max_dd_maker = min(max_dd_maker, ((eq_maker / peak_maker) - 1.0) * 100.0)
            max_dd_retail = min(max_dd_retail, ((eq_retail / peak_retail) - 1.0) * 100.0)
            n_bars += 1
    elif p4_state.n_bars_processed > 0:
        r_m = (float(p4_state.equity_maker_usd) / p4_state.initial_capital_usd) - 1.0
        r_r = (float(p4_state.equity_retail_usd) / p4_state.initial_capital_usd) - 1.0
        r_g = p4_state.cum_gross_pnl_pct / 100.0
        eq_gross = INITIAL_CAPITAL_USD * (1.0 + base_leverage * r_g)
        eq_mm = eq_gross
        eq_maker = INITIAL_CAPITAL_USD * (1.0 + base_leverage * r_m)
        eq_retail = INITIAL_CAPITAL_USD * (1.0 + base_leverage * r_r)
        max_dd_maker = float(p4_state.max_dd_maker_pct) * base_leverage
        max_dd_retail = float(p4_state.max_dd_retail_pct) * base_leverage
        n_bars = int(p4_state.n_bars_processed)

    return {
        "horizon": "4h_35x",
        "label": f"4h V5 Turbo Futures ({base_leverage:.1f}x Dynamic Margin, {len(p4_state.symbols)} Perps)",
        "base_leverage": round(float(base_leverage), 2),
        "effective_leverage": round(float(eff_lev_now), 2),
        "equity_mm_rebate_usd": round(eq_mm, 2),
        "equity_gross_usd": round(eq_gross, 2),
        "equity_maker_usd": round(eq_maker, 2),
        "equity_retail_usd": round(eq_retail, 2),
        "return_mm_rebate_pct": round(((eq_mm / INITIAL_CAPITAL_USD) - 1.0) * 100.0, 3),
        "return_maker_pct": round(((eq_maker / INITIAL_CAPITAL_USD) - 1.0) * 100.0, 3),
        "return_retail_pct": round(((eq_retail / INITIAL_CAPITAL_USD) - 1.0) * 100.0, 3),
        "max_dd_maker_pct": round(max_dd_maker, 3),
        "max_dd_retail_pct": round(max_dd_retail, 3),
        "n_bars_processed": n_bars,
        "n_active_positions": sum(1 for v in p4_state.w_perp.values() if abs(v) > 1e-4),
        "gross_perp_leverage": round(float(p4_state.gross_perp_leverage) * eff_lev_now, 3),
        "updated_at_utc": p4_state.last_updated_utc,
    }


def build_unified_arena_snapshot(
    arena_state: dict[str, Any],
    *,
    paper_root: Path = DEFAULT_PAPER_ROOT,
) -> dict[str, Any]:
    """Combine 1m, 5m, 15m, 1h, 4h V5 (+ 4h_35x Turbo showcase), and 1d–30d books."""
    p4_state = load_paper_state(paper_root / "portfolio_paper_state.json")
    turbo_4h = compute_turbo_4h_from_ledger(paper_root, base_leverage=TURBO_4H_LEVERAGE)
    horizons_summary: list[dict[str, Any]] = []

    for h in ("1m", "5m", "15m", "1h"):
        b = arena_state["books"][h]
        eq_mm = float(b.get("equity_mm_rebate_usd", b["equity_gross_usd"]))
        horizons_summary.append({
            "horizon": h,
            "label": {
                "1m": "1m HFT Microstructure + TOX Veto (3 Majors)",
                "5m": "5m Intraday Order-Flow + Hysteresis (3 Majors)",
                "15m": "15m Perp+Basis ML + L2 + OI Crowding Hybrid (3 Majors)",
                "1h": "1h USDM Perp Pooled ML + Swing/OI Gate (15 Perps)",
            }[h],
            "equity_mm_rebate_usd": round(eq_mm, 2),
            "equity_gross_usd": round(float(b["equity_gross_usd"]), 2),
            "equity_maker_usd": round(float(b["equity_maker_usd"]), 2),
            "equity_retail_usd": round(float(b["equity_retail_usd"]), 2),
            "return_mm_rebate_pct": round(((eq_mm / INITIAL_CAPITAL_USD) - 1.0) * 100.0, 3),
            "return_maker_pct": round(((float(b["equity_maker_usd"]) / INITIAL_CAPITAL_USD) - 1.0) * 100.0, 3),
            "return_retail_pct": round(((float(b["equity_retail_usd"]) / INITIAL_CAPITAL_USD) - 1.0) * 100.0, 3),
            "max_dd_maker_pct": round(float(b["max_dd_maker_pct"]), 3),
            "n_bars_processed": int(b["n_bars_processed"]),
            "n_active_positions": len(b.get("positions", {})),
            "live_dir_acc_pct": b.get("live_accuracy", {}).get("dir_acc_pct"),
            "live_cov90_pct": b.get("live_accuracy", {}).get("cov90_pct"),
            "updated_at_utc": b.get("updated_at_utc"),
        })

    eq_4h_gross = INITIAL_CAPITAL_USD * (1.0 + p4_state.cum_gross_pnl_pct / 100.0)
    eq_4h_mm = eq_4h_gross + INITIAL_CAPITAL_USD * float(p4_state.cum_turnover) * (0.5 / 1e4)
    horizons_summary.append({
        "horizon": "4h",
        "label": f"4h Institutional Multi-Sleeve V5 ({len(p4_state.symbols)} Pairs, NLS+MP+MatrixGP)",
        "equity_mm_rebate_usd": round(eq_4h_mm, 2),
        "equity_gross_usd": round(eq_4h_gross, 2),
        "equity_maker_usd": round(float(p4_state.equity_maker_usd), 2),
        "equity_retail_usd": round(float(p4_state.equity_retail_usd), 2),
        "return_mm_rebate_pct": round(((eq_4h_mm / INITIAL_CAPITAL_USD) - 1.0) * 100.0, 3),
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
    eq_1d_mm = float(b1d.get("equity_mm_rebate_usd", b1d["equity_gross_usd"]))
    horizons_summary.append({
        "horizon": "1d",
        "label": "1d–30d Global Multi-Asset Meta-Kelly + NexCP/ACI (27 Assets)",
        "equity_mm_rebate_usd": round(eq_1d_mm, 2),
        "equity_gross_usd": round(float(b1d["equity_gross_usd"]), 2),
        "equity_maker_usd": round(float(b1d["equity_maker_usd"]), 2),
        "equity_retail_usd": round(float(b1d["equity_retail_usd"]), 2),
        "return_mm_rebate_pct": round(((eq_1d_mm / INITIAL_CAPITAL_USD) - 1.0) * 100.0, 3),
        "return_maker_pct": round(((float(b1d["equity_maker_usd"]) / INITIAL_CAPITAL_USD) - 1.0) * 100.0, 3),
        "return_retail_pct": round(((float(b1d["equity_retail_usd"]) / INITIAL_CAPITAL_USD) - 1.0) * 100.0, 3),
        "max_dd_maker_pct": round(float(b1d["max_dd_maker_pct"]), 3),
        "n_bars_processed": int(b1d["n_bars_processed"]),
        "n_active_positions": len(b1d.get("positions", {})),
        "live_dir_acc_pct": b1d.get("live_accuracy", {}).get("dir_acc_pct"),
        "live_cov90_pct": b1d.get("live_accuracy", {}).get("cov90_pct"),
        "updated_at_utc": b1d.get("updated_at_utc"),
    })

    b1m = arena_state["books"]["1m"]
    b5m = arena_state["books"]["5m"]
    out = dict(arena_state)
    out["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
    out["horizons_summary"] = horizons_summary
    out["turbo_4h_35x"] = turbo_4h
    # Keep the high-leverage league as a read-only SIM-ONLY view of its
    # independently persisted state. The summary cold-starts safely when the
    # league has not received its first live tick yet.
    from app.highfreq.high_leverage_futures import build_high_leverage_summary

    out["high_leverage_league"] = build_high_leverage_summary(paper_root / "arena", paper_root)
    out["showcase_accounts"] = [
        turbo_4h,
        {
            "account": "1m_hft_mm_rebate",
            "label": "1m HFT Institutional Market-Maker (-0.5bp Rebate / 0bp VIP9)",
            "equity_mm_rebate_usd": round(float(b1m.get("equity_mm_rebate_usd", b1m["equity_gross_usd"])), 2),
            "equity_vip9_0bp_usd": round(float(b1m["equity_gross_usd"]), 2),
            "return_mm_rebate_pct": round(((float(b1m.get("equity_mm_rebate_usd", b1m["equity_gross_usd"])) / INITIAL_CAPITAL_USD) - 1.0) * 100.0, 3),
            "live_dir_acc_pct": b1m.get("live_accuracy", {}).get("dir_acc_pct"),
        },
        {
            "account": "5m_hft_mm_rebate",
            "label": "5m Order-Flow Institutional Market-Maker (-0.5bp Rebate / 0bp VIP9)",
            "equity_mm_rebate_usd": round(float(b5m.get("equity_mm_rebate_usd", b5m["equity_gross_usd"])), 2),
            "equity_vip9_0bp_usd": round(float(b5m["equity_gross_usd"]), 2),
            "return_mm_rebate_pct": round(((float(b5m.get("equity_mm_rebate_usd", b5m["equity_gross_usd"])) / INITIAL_CAPITAL_USD) - 1.0) * 100.0, 3),
            "live_dir_acc_pct": b5m.get("live_accuracy", {}).get("dir_acc_pct"),
        },
    ]
    return out


def format_arena_prometheus_metrics(snapshot: dict[str, Any]) -> str:
    """Render Prometheus metrics across all 6 simulated horizons + 4h_35x Turbo + MM Rebate tier."""
    all_rows = list(snapshot.get("horizons_summary", []))
    turbo = snapshot.get("turbo_4h_35x")
    if isinstance(turbo, dict) and turbo.get("horizon") == "4h_35x":
        all_rows.append(turbo)

    lines = [
        "# HELP neucast_arena_equity_usd Simulated $10,000 forward paper equity by time horizon and fee tier",
        "# TYPE neucast_arena_equity_usd gauge",
    ]
    for h in all_rows:
        hz = h["horizon"]
        eq_mm = float(h.get("equity_mm_rebate_usd", h["equity_gross_usd"]))
        lines.append(f'neucast_arena_equity_usd{{horizon="{hz}",tier="mm_rebate_05bp"}} {eq_mm:.4f}')
        lines.append(f'neucast_arena_equity_usd{{horizon="{hz}",tier="gross_0bp"}} {h["equity_gross_usd"]:.4f}')
        lines.append(f'neucast_arena_equity_usd{{horizon="{hz}",tier="vip_maker"}} {h["equity_maker_usd"]:.4f}')
        lines.append(f'neucast_arena_equity_usd{{horizon="{hz}",tier="retail_taker"}} {h["equity_retail_usd"]:.4f}')

    lines += [
        "# HELP neucast_arena_return_pct Cumulative forward paper return percentage by horizon and tier",
        "# TYPE neucast_arena_return_pct gauge",
    ]
    for h in all_rows:
        hz = h["horizon"]
        ret_mm = float(h.get("return_mm_rebate_pct", ((float(h["equity_gross_usd"]) / INITIAL_CAPITAL_USD) - 1.0) * 100.0))
        lines.append(f'neucast_arena_return_pct{{horizon="{hz}",tier="mm_rebate_05bp"}} {ret_mm:.4f}')
        lines.append(f'neucast_arena_return_pct{{horizon="{hz}",tier="vip_maker"}} {h["return_maker_pct"]:.4f}')
        lines.append(f'neucast_arena_return_pct{{horizon="{hz}",tier="retail_taker"}} {h["return_retail_pct"]:.4f}')

    lines += [
        "# HELP neucast_arena_max_drawdown_pct Realized forward max drawdown percentage by horizon",
        "# TYPE neucast_arena_max_drawdown_pct gauge",
    ]
    for h in all_rows:
        lines.append(f'neucast_arena_max_drawdown_pct{{horizon="{h["horizon"]}"}} {h["max_dd_maker_pct"]:.4f}')

    lines += [
        "# HELP neucast_arena_bars_processed_total Closed bars forward-traded per horizon",
        "# TYPE neucast_arena_bars_processed_total gauge",
    ]
    for h in all_rows:
        lines.append(f'neucast_arena_bars_processed_total{{horizon="{h["horizon"]}"}} {int(h["n_bars_processed"])}')

    lines += [
        "# HELP neucast_arena_active_positions Active non-zero simulated positions per horizon",
        "# TYPE neucast_arena_active_positions gauge",
    ]
    for h in all_rows:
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

    from app.highfreq.high_leverage_futures import format_high_leverage_prometheus_metrics

    high_leverage_metrics = format_high_leverage_prometheus_metrics(snapshot.get("high_leverage_league") or [])
    if high_leverage_metrics:
        lines.append(high_leverage_metrics.rstrip("\n"))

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
    """Human-friendly Russian HTML digest of all simulation horizons + 4h Turbo."""
    hz_labels = {
        "1m": "1 мин",
        "5m": "5 мин",
        "15m": "15 мин",
        "1h": "1 час",
        "4h": "4 часа",
        "1d": "1 день",
    }
    sig_labels = {
        "LONG": "Покупка",
        "SHORT": "Продажа",
        "FLAT": "Вне рынка",
        "HOLD": "Держать",
    }
    rows = [
        "📊 <b>Сводка симуляции NeuCast по всем таймфреймам</b>",
        "<i>Только симуляция · старт $10,000 на каждый таймфрейм</i>\n",
    ]
    for h in snapshot.get("horizons_summary", []):
        hz = str(h["horizon"])
        label = hz_labels.get(hz, hz)
        eq_m = float(h["equity_maker_usd"])
        ret_m = float(h["return_maker_pct"])
        diff_usd = eq_m - 10_000.0
        nb = int(h["n_bars_processed"])
        np_act = int(h["n_active_positions"])
        dot = "🟢" if diff_usd > 0.5 else ("🔴" if diff_usd < -0.5 else "⚪️")
        diff_str = f"+${diff_usd:,.2f}" if diff_usd > 0.005 else (f"−${abs(diff_usd):,.2f}" if diff_usd < -0.005 else "$0.00")
        pct_str = f"+{ret_m:.2f}%" if ret_m > 0 else (f"−{abs(ret_m):.2f}%" if ret_m < 0 else "0.00%")
        acc = f" · точность {h['live_dir_acc_pct']:.1f}%" if h.get("live_dir_acc_pct") is not None else ""
        gross_tag = ""
        if "equity_gross_usd" in h and h["equity_gross_usd"] is not None:
            g_ret = (float(h["equity_gross_usd"]) / 10_000.0 - 1.0) * 100.0
            g_str = f"+{g_ret:.2f}%" if g_ret > 0 else (f"−{abs(g_ret):.2f}%" if g_ret < 0 else "0.00%")
            gross_tag = f" · 0 б.п.: {g_str}"
        mm_tag = ""
        if hz in ("1m", "5m", "15m") and "equity_mm_rebate_usd" in h:
            mm_tag = f" · фонд/MM: ${float(h['equity_mm_rebate_usd']):,.2f}"
        rows.append(
            f"{dot} <b>{label}:</b> <b>${eq_m:,.2f}</b> ({diff_str} / {pct_str})\n"
            f"   <i>свечей: {nb} · позиций: {np_act}{gross_tag}{acc}{mm_tag}</i>"
        )

    turbo = snapshot.get("turbo_4h_35x")
    if isinstance(turbo, dict):
        t_eq = float(turbo["equity_maker_usd"])
        t_ret = float(turbo["return_maker_pct"])
        t_pct = f"+{t_ret:.2f}%" if t_ret > 0 else (f"−{abs(t_ret):.2f}%" if t_ret < 0 else "0.00%")
        t_dd = f"−{abs(float(turbo['max_dd_maker_pct'])):.2f}%" if float(turbo["max_dd_maker_pct"]) < 0 else "0.00%"
        rows.append(
            f"\n🚀 <b>Портфель 4ч Турбо ({float(turbo['effective_leverage']):.1f}×):</b> "
            f"<b>${t_eq:,.2f}</b> ({t_pct})\n"
            f"   <i>обычный тариф: ${float(turbo['equity_retail_usd']):,.2f} · макс. просадка {t_dd}</i>"
        )

    b15 = (snapshot.get("books") or {}).get("15m", {}).get("latest_forecasts", [])
    if b15:
        fc15 = ", ".join(
            f"{html_lib.escape(str(r['symbol'])[:-4])} ({float(r['pred_ret_pct']):+.2f}%, рост {float(r['prob_up'])*100:.0f}%)"
            for r in b15
        )
        rows.append(f"\n🔎 <b>Свежий взгляд на 15 мин:</b> {fc15}")

    b1d = (snapshot.get("books") or {}).get("1d", {}).get("latest_forecasts", [])
    active_1d = sorted(
        [r for r in b1d if abs(float(r.get("position_weight", 0.0))) > 0.01],
        key=lambda x: -abs(float(x["position_weight"])),
    )[:5]
    if active_1d:
        fc1d = ", ".join(
            f"{html_lib.escape(str(r['symbol']))} — {sig_labels.get(str(r.get('meta_signal', '')), str(r.get('meta_signal', '')))} ({float(r['pred_30d_ret_pct']):+.1f}% за 30 дн.)"
            for r in active_1d
        )
        rows.append(f"🌍 <b>Идеи на 30 дней:</b> {fc1d}")
    return "\n".join(rows)


async def _fetch_intraday_pg_inputs(dsn: str, lookback_hours: int = 14) -> tuple[pd.DataFrame, dict[str, dict[str, Any]], list[dict[str, Any]], int]:
    conn = await asyncpg.connect(_normalise_dsn(dsn), command_timeout=25,
                                 server_settings={"default_transaction_read_only": "on"})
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


def _sanitize_high_leverage_klines(raw: Any) -> dict[str, pd.DataFrame]:
    """Keep only finite, closed OHLC rows suitable for the SIM physics engine."""
    required = {"open_sec", "open", "high", "low", "close"}
    clean: dict[str, pd.DataFrame] = {}
    if not isinstance(raw, dict):
        return clean
    for symbol, frame in raw.items():
        if not isinstance(frame, pd.DataFrame) or not required.issubset(frame.columns):
            continue
        d = frame.copy()
        for col in required:
            d[col] = pd.to_numeric(d[col], errors="coerce")
        valid = (
            d[list(required)].notna().all(axis=1)
            & np.isfinite(d[list(required)]).all(axis=1)
            & (d["open_sec"] >= 0)
            & (d["open"] > 0)
            & (d["high"] > 0)
            & (d["low"] > 0)
            & (d["close"] > 0)
            & (d["high"] >= d["low"])
        )
        d = d.loc[valid].drop_duplicates("open_sec").sort_values("open_sec").reset_index(drop=True)
        if d.empty:
            continue
        if "funding_obs" not in d.columns:
            d["funding_obs"] = 0.0
        clean[str(symbol)] = d
    return clean


def advance_high_leverage_collector_hook(
    arena_dir: Path,
    *,
    paper_root: Path,
    collector_inputs: dict[str, Any],
    oi_map: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Advance the SIM-ONLY leverage league from transient closed-bar inputs.

    The input dictionary is owned by the current collector tick and is never
    attached to ``arena_state`` or serialized. Missing maps are treated as an
    empty feed so a cold or partially available collector cannot mutate equity.
    """
    from app.highfreq.high_leverage_futures import step_high_leverage_live_league

    return step_high_leverage_live_league(
        arena_dir,
        paper_root=paper_root,
        klines_15m=_sanitize_high_leverage_klines(collector_inputs.get("klines_15m")),
        probs_15m=dict(collector_inputs.get("probs_15m") or {}),
        tox_15m=dict(collector_inputs.get("tox_15m") or {}),
        klines_1h=_sanitize_high_leverage_klines(collector_inputs.get("klines_1h")),
        probs_1h=dict(collector_inputs.get("probs_1h") or {}),
        oi_map=dict(oi_map or {}),
    )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="NeuCast Multi-Horizon Forecasting & Paper-Trading Arena (SIM-ONLY)")
    parser.add_argument("--mode", choices=("intraday", "daily", "all"), default="intraday")
    parser.add_argument("--paper-root", type=Path, default=DEFAULT_PAPER_ROOT)
    parser.add_argument("--hft-weights", type=Path, default=DEFAULT_HFT_WEIGHTS)
    parser.add_argument("--perp-weights", type=Path, default=DEFAULT_PERP_WEIGHTS)
    parser.add_argument("--daily-weights", type=Path, default=DEFAULT_DAILY_WEIGHTS)
    parser.add_argument("--prom-out", type=Path, default=None)
    parser.add_argument("--lookback-hours", type=int, default=14)
    parser.add_argument("--notify-telegram", action="store_true")
    args = parser.parse_args()

    arena_dir = args.paper_root / "arena"
    arena_dir.mkdir(parents=True, exist_ok=True)
    import fcntl

    with (arena_dir / "arena.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _run_control(args, arena_dir)


def _run_control(args: argparse.Namespace, arena_dir: Path) -> None:
    arena_state = load_arena_state(arena_dir)
    arena_state["execution_mode"] = "bar_close_replay"

    n_hft_led, n_1h_led, n_1d_led = 0, 0, 0
    hl_events: list[dict[str, Any]] = []
    if args.mode in ("intraday", "all"):
        dsn = os.environ.get("DATABASE_URL", "").strip()
        if not dsn:
            raise SystemExit("DATABASE_URL is required for intraday mode")
        df_sec, fut_latest, oi_radar, now_sec = asyncio.run(
            _fetch_intraday_pg_inputs(dsn, lookback_hours=args.lookback_hours),
        )
        hl_inputs: dict[str, Any] = {
            "klines_15m": {}, "probs_15m": {}, "tox_15m": {},
            "klines_1h": {}, "probs_1h": {},
        }
        n_hft_led = len(step_hft_horizons(
            arena_state,
            arena_dir,
            df_sec,
            hft_weights_root=args.hft_weights,
            perp_weights_root=args.perp_weights,
            fut_latest=fut_latest,
            oi_radar=oi_radar,
            now_sec=now_sec,
            high_leverage_inputs=hl_inputs,
        ))
        try:
            n_1h_led = len(step_1h_crypto_swing(
                arena_state,
                arena_dir,
                oi_radar=oi_radar,
                perp_weights_root=args.perp_weights,
                high_leverage_inputs=hl_inputs,
            ))
        except Exception as exc:
            logger.warning("1h swing step skipped (non-fatal): %s", exc)
        try:
            _, hl_events = advance_high_leverage_collector_hook(
                arena_dir,
                paper_root=args.paper_root,
                collector_inputs=hl_inputs,
                oi_map={
                    str(r["symbol"]): r
                    for r in oi_radar
                    if isinstance(r, dict) and r.get("symbol")
                },
            )
        except Exception as exc:
            logger.warning("high-leverage SIM hook skipped (non-fatal): %s", exc)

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

    if args.notify_telegram and hl_events:
        from app.highfreq.high_leverage_futures import format_high_leverage_telegram_report

        send_telegram_notification(format_high_leverage_telegram_report(snapshot.get("high_leverage_league") or []))
    if args.notify_telegram and (n_1d_led > 0 or args.mode == "all"):
        send_telegram_notification(format_arena_telegram_digest(snapshot))

    logger.info(
        "Arena (%s) complete | new ledger steps: hft=%d 1h=%d 1d=%d",
        args.mode, n_hft_led, n_1h_led, n_1d_led,
    )


if __name__ == "__main__":
    main()
