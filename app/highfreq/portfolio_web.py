"""Lightweight read-only FastAPI NeuCast Quant Terminal (V5.2 Guarded) & JSON API.

Serves (strictly READ-ONLY / SIM-ONLY, <65 MB RAM, zero external CDN dependencies):
  - ``GET /``                   — 5-Tab responsive dark-mode Quant Terminal:
                                    1) Portfolio V5.2 Live (47 pairs, V5.2 OOS & Risk Ladder, equity SVG, ledger)
                                    2) Orderbook ML, Live P(Y|X) Scoreboard & KS-Drift
                                    3) 47-Pair OI Z-Score & Squeeze Radar
                                    4) Daily Multi-Asset Forecast (27 Assets · 30d Conformal Fan SVG)
                                    5) Multi-Horizon Arena (1m·5m·15m·1h·4h·1d + deprecated HL notice)
  - ``GET /api/v52-status``     — Verified V5.2 OOS eligibility, live MultiHorizonRiskAllocator
                                  risk ladder (L0-L3) for Retail 2x & Fund/VIP 3x, and active/disabled strategies.
  - ``GET /api/state``          — Current paper-trading state JSON (SIM-ONLY).
  - ``GET /api/ledger``         — Recent 4h ledger history JSON (up to 1000 bars).
  - ``GET /api/ml``             — Live HFT ML signals, P(Y|X) scoreboard & OI squeeze radar.
  - ``GET /api/arena``          — Multi-horizon paper-trading books & forecasts.
  - ``GET /api/squeezes``       — Active OI/Crowding squeeze alerts across 47 pairs.
  - ``GET /api/scoreboard``     — Realized live forward P(Y|X) accuracy & Brier scoreboard.
  - ``GET /api/daily/tickers``  — List of 27 MacBook-trained daily bundles & OOS metrics.
  - ``GET /api/daily/forecast`` — On-demand 30-day Split-Conformal forecast + Meta-Labeling.
  - ``GET /health``             — Health check for nginx/systemd.
"""
from __future__ import annotations

import json
import math
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse

from app.highfreq.meta_allocator import (
    FUND_VIP_ALLOCATOR_PROFILE,
    RETAIL_ALLOCATOR_PROFILE,
    AllocatorProfile,
    MultiHorizonRiskAllocator,
)
from app.highfreq.portable_daily_bundle import DAILY_27_ASSETS, forecast_daily_live

DEFAULT_STATE_DIR = Path(os.environ.get("NEUCAST_PORTFOLIO_STATE_DIR", "/var/lib/neucast-portfolio-paper"))
DEFAULT_DAILY_WEIGHTS_DIR = Path(os.environ.get("NEUCAST_DAILY_WEIGHTS_DIR", "/opt/neucast/weights/daily_live"))
DEFAULT_EXPERIMENTS_DIR = Path(
    os.environ.get(
        "NEUCAST_EXPERIMENTS_DIR",
        str(Path(__file__).resolve().parents[2] / "docs" / "diploma" / "experiments"),
    )
)
V52_OOS_REPORT_FILENAME = "v52_guarded_oos_20261231.json"
MSK_TZ = timezone(timedelta(hours=3))

_ALLOCATOR_LEVEL_RU: dict[str, str] = {
    "L0": "Штатный режим",
    "L1": "Снижение плеча",
    "L2": "Защитный режим",
    "L3_KILL": "Аварийная остановка",
}

_SLEEVE_LABELS_RU: dict[str, str] = {
    "v52_4h": "4ч Портфель V5.2",
    "perp_1h": "1ч Фьючерсы",
    "hft_1m": "1м Стакан ML (Фонд)",
    "hft_5m": "5м L2 HFT (откл.)",
    "sniper": "Снайперы 20×/50× (откл.)",
    "cash_reserve": "Резерв USDT",
}

_STRATEGY_STATUS_CATALOG: tuple[dict[str, Any], ...] = (
    {
        "key": "v52_4h",
        "name_ru": "4ч Портфель V5.2 (47 пар)",
        "status": "ACTIVE",
        "status_ru": "Активна · подтверждена OOS",
        "tier": "retail_and_fund",
        "reason_ru": (
            "Основная проверенная стратегия: 3 года OOS +60.9% годовых (розница 2×) "
            "и +95.0% (фонд 3×), 0 ликвидаций."
        ),
    },
    {
        "key": "hft_1m_platt",
        "name_ru": "1м Стакан ML Platt (Фонд / VIP)",
        "status": "ACTIVE",
        "status_ru": "Активна · только Фонд / VIP (≤0 б.п.)",
        "tier": "fund_only",
        "reason_ru": (
            "Калиброванная микроструктурная модель с Platt-шкалированием и гейтом качества; "
            "работает только при мейкер-тарифе, отключена в рознице."
        ),
    },
    {
        "key": "v5_cross_10x",
        "name_ru": "v5_cross_10x (Кросс-маржа 10×)",
        "status": "DISABLED",
        "status_ru": "Отключена · устарела",
        "tier": "deprecated",
        "reason_ru": (
            "Заменена защищённой линейкой V5.2 (2× розница / 3× фонд): плечо 10× "
            "несёт неприемлемый риск синхронной просадки."
        ),
    },
    {
        "key": "sniper_20x",
        "name_ru": "sniper_20x (Снайпер 20×)",
        "status": "DISABLED",
        "status_ru": "Отключена · устарела",
        "tier": "deprecated",
        "reason_ru": (
            "Выведена из эксплуатации: комиссии и проскальзывание на 20× разрушают "
            "матожидание на вневыборочной проверке (вес в аллокаторе 0%)."
        ),
    },
    {
        "key": "sniper_50x",
        "name_ru": "sniper_50x (Ультра-снайпер 50×)",
        "status": "DISABLED",
        "status_ru": "Отключена · устарела",
        "tier": "deprecated",
        "reason_ru": (
            "Жёстко отключена: при плече 50× микроструктурный шум и комиссия делают "
            "риск ликвидации критическим (вес в аллокаторе 0%)."
        ),
    },
    {
        "key": "hft_5m_15m_l2",
        "name_ru": "5м / 15м чистый L2 HFT",
        "status": "DISABLED",
        "status_ru": "Отключена · устарела",
        "tier": "deprecated",
        "reason_ru": (
            "Чистые сигналы стакана на 5м и 15м не окупают рыночные комиссии на OOS "
            "(целевой вес в аллокаторе 0%)."
        ),
    },
)


def _safe_float(val: Any, default: float | None = None) -> float | None:
    if isinstance(val, bool) or val is None:
        return default
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    return num if math.isfinite(num) else default


def _safe_int(val: Any, default: int | None = None) -> int | None:
    if isinstance(val, bool) or val is None:
        return default
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    return int(num) if math.isfinite(num) else default


def _safe_round(val: Any, digits: int = 2) -> float | None:
    num = _safe_float(val)
    return round(num, digits) if num is not None else None


def _format_msk_ts(ts_iso: Any) -> str | None:
    if not isinstance(ts_iso, str) or not ts_iso.strip():
        return None
    try:
        dt = datetime.fromisoformat(ts_iso.strip().replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(MSK_TZ).strftime("%d.%m.%Y %H:%M МСК")
    except ValueError:
        return None


def _parse_utc_epoch_sec(ts_iso: Any) -> int:
    fallback = int(datetime.now(timezone.utc).timestamp())
    if not isinstance(ts_iso, str) or not ts_iso.strip():
        return max(fallback, 2 * 86400)
    try:
        dt = datetime.fromisoformat(ts_iso.strip().replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max(int(dt.timestamp()), 2 * 86400)
    except ValueError:
        return max(fallback, 2 * 86400)


def _default_paper_state(status: str = "initializing") -> dict[str, Any]:
    return {
        "status": status,
        "is_paper_only": True,
        "initial_capital_usd": 10_000.0,
        "equity_retail_usd": 10_000.0,
        "peak_retail_usd": 10_000.0,
        "equity_maker_usd": 10_000.0,
        "peak_maker_usd": 10_000.0,
        "max_dd_retail_pct": 0.0,
        "max_dd_maker_pct": 0.0,
        "gross_perp_leverage": 0.0,
        "gross_spot_exposure": 0.0,
        "net_market_beta": 0.0,
        "n_bars_processed": 0,
        "w_perp": {},
        "w_carry": {},
        "symbols": [],
    }


def _read_state(state_dir: Path) -> dict[str, Any]:
    fp = state_dir / "portfolio_paper_state.json"
    if not fp.exists():
        return _default_paper_state("initializing")
    try:
        raw = json.loads(fp.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return _default_paper_state("corrupt_fallback")
    if not isinstance(raw, dict):
        return _default_paper_state("corrupt_fallback")
    return raw


def _read_ledger(state_dir: Path, limit: int = 200) -> list[dict[str, Any]]:
    fp = state_dir / "portfolio_paper_ledger.jsonl"
    if not fp.exists():
        return []
    try:
        lines = [ln for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    except (OSError, UnicodeDecodeError):
        return []
    tail = lines[-max(1, min(limit, 1000)):]
    rows: list[dict[str, Any]] = []
    for ln in tail:
        try:
            item = json.loads(ln)
            if isinstance(item, dict):
                rows.append(item)
        except json.JSONDecodeError:
            continue
    return rows


def _read_ml_state(state_dir: Path) -> dict[str, Any]:
    fp = state_dir / "ml_live_state.json"
    default: dict[str, Any] = {
        "status": "initializing",
        "is_paper_only": True,
        "n_active_bundles": 0,
        "signals": [],
        "live_scoreboard": {"total_settled": 0, "total_pending": 0, "per_slot": {}},
        "oi_crowding_count": 0,
        "oi_squeeze_alerts": [],
        "oi_crowding_top": [],
    }
    if not fp.exists():
        return default
    try:
        raw = json.loads(fp.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return default
    return raw if isinstance(raw, dict) else default


def _read_arena_state(state_dir: Path) -> dict[str, Any]:
    fp = state_dir / "arena/arena_state.json"
    default: dict[str, Any] = {"status": "initializing", "is_paper_only": True, "horizons_summary": [], "books": {}}
    if not fp.exists():
        return default
    try:
        raw = json.loads(fp.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return default
    return raw if isinstance(raw, dict) else default


def _list_daily_tickers(daily_weights_dir: Path) -> list[dict[str, Any]]:
    idx_fp = daily_weights_dir / "daily_index.json"
    if idx_fp.exists():
        try:
            raw = json.loads(idx_fp.read_text(encoding="utf-8"))
            return list(raw.get("bundles") or [])
        except Exception:
            pass
    return [
        {"ticker": tk, "asset": asset, "asset_class": cls, "metrics": {}}
        for tk, asset, cls in DAILY_27_ASSETS
    ]


def _extract_account_summary(
    section: dict[str, Any],
    account_key: str,
    slip_key: str,
    label_ru: str,
) -> dict[str, Any]:
    full_3y = section.get("full_3y_oos") if isinstance(section.get("full_3y_oos"), dict) else {}
    bear_12m = section.get("bear_12m_holdout") if isinstance(section.get("bear_12m_holdout"), dict) else {}
    full_accs = full_3y.get("accounts") if isinstance(full_3y.get("accounts"), dict) else {}
    bear_accs = bear_12m.get("accounts") if isinstance(bear_12m.get("accounts"), dict) else {}
    gates = section.get("gates") if isinstance(section.get("gates"), dict) else {}

    acc_3y = full_accs.get(account_key) if isinstance(full_accs.get(account_key), dict) else {}
    acc_3y_slip = full_accs.get(slip_key) if isinstance(full_accs.get(slip_key), dict) else {}
    acc_bear = bear_accs.get(account_key) if isinstance(bear_accs.get(account_key), dict) else {}
    acc_bear_slip = bear_accs.get(slip_key) if isinstance(bear_accs.get(slip_key), dict) else {}
    gate = gates.get(account_key) if isinstance(gates.get(account_key), dict) else {}

    reasons_raw = gate.get("reasons")
    reasons = [str(r) for r in reasons_raw] if isinstance(reasons_raw, list) else []

    n_liq = _safe_int(gate.get("n_liquidations"))
    if n_liq is None:
        n_liq = _safe_int(acc_3y.get("n_liquidations"), 0)

    return {
        "label_ru": label_ru,
        "deployment_eligible": bool(gate.get("deployment_eligible", section.get("deployment_eligible", False))),
        "cagr_3y_pct": _safe_round(acc_3y.get("cagr_pct"), 2),
        "sharpe_3y": _safe_round(acc_3y.get("sharpe"), 2),
        "max_dd_3y_pct": _safe_round(acc_3y.get("max_dd_pct"), 2),
        "bear_holdout_cagr_pct": _safe_round(acc_bear.get("cagr_pct"), 2),
        "bear_holdout_sharpe": _safe_round(
            gate.get("bear_holdout_sharpe") if gate.get("bear_holdout_sharpe") is not None else acc_bear.get("sharpe"),
            2,
        ),
        "sync_stress_dd_pct": _safe_round(
            gate.get("sync_stress_dd") if gate.get("sync_stress_dd") is not None else acc_3y.get("sync_stress_dd"),
            2,
        ),
        "plus_5bp_slip_cagr_pct": _safe_round(
            gate.get("plus_5bp_slip_cagr")
            if gate.get("plus_5bp_slip_cagr") is not None
            else acc_bear_slip.get("cagr_pct"),
            2,
        ),
        "full_3y_plus_5bp_cagr_pct": _safe_round(acc_3y_slip.get("cagr_pct"), 2),
        "n_liquidations": n_liq if n_liq is not None else 0,
        "n_bars_3y": _safe_int(full_3y.get("n_bars")),
        "n_bars_bear_12m": _safe_int(bear_12m.get("n_bars")),
        "reasons": reasons,
    }


def _read_v52_oos_report(experiments_dir: Path) -> dict[str, Any]:
    fp = experiments_dir / V52_OOS_REPORT_FILENAME
    empty: dict[str, Any] = {
        "report_available": False,
        "generated_at_utc": None,
        "generated_at_msk": None,
        "report_sha256": None,
        "v52_perp_2x_retail": None,
        "v52_cross_3x_fund": None,
    }
    if not fp.exists():
        return {**empty, "error": "report_missing"}
    try:
        raw = json.loads(fp.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return {**empty, "error": "report_invalid"}
    if not isinstance(raw, dict):
        return {**empty, "error": "report_invalid"}

    oos = raw.get("v52_guarded_oos")
    if not isinstance(oos, dict):
        return {**empty, "error": "report_invalid"}

    retail_sec = oos.get("v52_perp_2x_retail") if isinstance(oos.get("v52_perp_2x_retail"), dict) else None
    fund_sec = oos.get("v52_cross_3x_fund") if isinstance(oos.get("v52_cross_3x_fund"), dict) else None

    retail_summary = (
        _extract_account_summary(
            retail_sec,
            "retail",
            "retail_plus_5bp",
            "Розница 2× PurePerp (комиссия 5 б.п.)",
        )
        if retail_sec is not None
        else None
    )

    fund_summary: dict[str, Any] | None = None
    if fund_sec is not None:
        fund_acc = _extract_account_summary(
            fund_sec,
            "fund",
            "fund_plus_5bp",
            "Фонд 3× Cross (0 б.п. фьючерсы / 2 б.п. спот)",
        )
        maker_acc = _extract_account_summary(
            fund_sec,
            "maker",
            "maker_plus_5bp",
            "VIP Мейкер 3× Cross (2 б.п.)",
        )
        fund_summary = {
            "label_ru": "Фонд / VIP 3× Cross + Carry",
            "deployment_eligible": bool(fund_sec.get("deployment_eligible", False)),
            "cagr_3y_pct": fund_acc["cagr_3y_pct"],
            "sharpe_3y": fund_acc["sharpe_3y"],
            "bear_holdout_sharpe": fund_acc["bear_holdout_sharpe"],
            "bear_holdout_cagr_pct": fund_acc["bear_holdout_cagr_pct"],
            "sync_stress_dd_pct": fund_acc["sync_stress_dd_pct"],
            "plus_5bp_slip_cagr_pct": fund_acc["plus_5bp_slip_cagr_pct"],
            "n_liquidations": max(int(fund_acc["n_liquidations"]), int(maker_acc["n_liquidations"])),
            "n_bars_3y": fund_acc["n_bars_3y"],
            "n_bars_bear_12m": fund_acc["n_bars_bear_12m"],
            "fund": fund_acc,
            "maker": maker_acc,
        }

    gen_utc = raw.get("generated_at_utc") if isinstance(raw.get("generated_at_utc"), str) else None
    sha256 = raw.get("report_sha256") if isinstance(raw.get("report_sha256"), str) else None
    return {
        "report_available": True,
        "generated_at_utc": gen_utc,
        "generated_at_msk": _format_msk_ts(gen_utc),
        "report_sha256": sha256,
        "v52_perp_2x_retail": retail_summary,
        "v52_cross_3x_fund": fund_summary,
    }


def _evaluate_allocator_profile(
    profile: AllocatorProfile,
    *,
    profile_id: str,
    label_ru: str,
    equity_usd: float,
    peak_equity_usd: float,
    utc_ts_sec: int,
    futures_fee_bps: float,
    cross_margin_ratio: float = 0.0,
) -> dict[str, Any]:
    safe_peak = max(peak_equity_usd, equity_usd, 1.0)
    safe_eq = max(0.0, equity_usd)
    safe_cmr = max(0.0, cross_margin_ratio)

    allocator = MultiHorizonRiskAllocator(profile=profile, is_paper_only=True)
    # Prime high-water mark on the prior UTC day so multi-day portfolio drawdown is evaluated
    # without tripping single-day sleeve loss caps on a single state snapshot.
    allocator.evaluate_bar(
        utc_ts_sec=utc_ts_sec - 86400,
        total_equity_usd=safe_peak,
        sleeve_equities={},
        cross_margin_ratio=0.0,
        futures_fee_bps=futures_fee_bps,
    )
    sleeve_equities = {s: w * safe_eq for s, w in profile.weights.items() if w > 0.0}
    directive = allocator.evaluate_bar(
        utc_ts_sec=utc_ts_sec,
        total_equity_usd=safe_eq,
        sleeve_equities=sleeve_equities,
        cross_margin_ratio=safe_cmr,
        futures_fee_bps=futures_fee_bps,
    )

    dd_pct = ((safe_peak - safe_eq) * 100.0 / safe_peak) if safe_peak > 0.0 else 0.0
    weights_list = [
        {
            "key": sleeve,
            "label_ru": _SLEEVE_LABELS_RU.get(sleeve, sleeve),
            "target_weight_pct": round(weight * 100.0, 2),
            "active_mult": round(float(directive.sleeve_multipliers.get(sleeve, 0.0)), 4),
            "halted": sleeve in directive.halted_sleeves,
        }
        for sleeve, weight in profile.weights.items()
    ]
    return {
        "profile_id": profile_id,
        "label_ru": label_ru,
        "level": directive.level,
        "level_ru": _ALLOCATOR_LEVEL_RU.get(directive.level, directive.level),
        "equity_usd": round(safe_eq, 2),
        "peak_equity_usd": round(safe_peak, 2),
        "drawdown_pct": round(dd_pct, 2),
        "current_dd_pct": round(-dd_pct, 2) if dd_pct > 0.0 else 0.0,
        "ladder_thresholds_pct": [float(x) for x in profile.ladder],
        "base_leverage": float(profile.base_leverage),
        "effective_leverage": round(profile.base_leverage * directive.perp_leverage_mult, 4),
        "perp_leverage_mult": round(directive.perp_leverage_mult, 4),
        "carry_leverage_cap": round(directive.carry_leverage_cap, 4),
        "kill_switch_active": bool(directive.kill_switch_active),
        "halted_sleeves": sorted(directive.halted_sleeves),
        "weights": weights_list,
    }


def _build_v52_status(state_dir: Path, experiments_dir: Path) -> dict[str, Any]:
    state = _read_state(state_dir)
    now_utc = datetime.now(timezone.utc).isoformat()
    init_cap = _safe_float(state.get("initial_capital_usd"), 10_000.0)
    if init_cap is None or init_cap <= 0.0:
        init_cap = 10_000.0

    eq_retail = _safe_float(state.get("equity_retail_usd"), init_cap)
    if eq_retail is None:
        eq_retail = init_cap
    peak_retail_raw = _safe_float(state.get("peak_retail_usd"))
    peak_retail = (
        max(eq_retail, peak_retail_raw)
        if (peak_retail_raw is not None and peak_retail_raw > 0.0)
        else max(eq_retail, init_cap)
    )

    eq_maker = _safe_float(state.get("equity_maker_usd"), init_cap)
    if eq_maker is None:
        eq_maker = init_cap
    peak_maker_raw = _safe_float(state.get("peak_maker_usd"))
    peak_maker = (
        max(eq_maker, peak_maker_raw)
        if (peak_maker_raw is not None and peak_maker_raw > 0.0)
        else max(eq_maker, init_cap)
    )

    cmr = _safe_float(state.get("cross_margin_ratio"), 0.0)
    if cmr is None or cmr < 0.0:
        cmr = 0.0

    last_bar_ts = state.get("last_bar_ts") if isinstance(state.get("last_bar_ts"), str) else None
    ts_sec = _parse_utc_epoch_sec(last_bar_ts or state.get("last_updated_utc"))

    raw_status = state.get("status")
    if raw_status in ("initializing", "corrupt_fallback"):
        state_status = str(raw_status)
    else:
        state_status = "live"

    retail_eval = _evaluate_allocator_profile(
        RETAIL_ALLOCATOR_PROFILE,
        profile_id="retail_2x_pure_perp",
        label_ru="Розница (2× PurePerp)",
        equity_usd=eq_retail,
        peak_equity_usd=peak_retail,
        utc_ts_sec=ts_sec,
        futures_fee_bps=5.0,
        cross_margin_ratio=cmr,
    )
    fund_eval = _evaluate_allocator_profile(
        FUND_VIP_ALLOCATOR_PROFILE,
        profile_id="fund_vip_3x_cross",
        label_ru="Фонд / VIP (3× Cross + Carry)",
        equity_usd=eq_maker,
        peak_equity_usd=peak_maker,
        utc_ts_sec=ts_sec,
        futures_fee_bps=2.0,
        cross_margin_ratio=cmr,
    )

    return {
        "sim_only": True,
        "generated_at_utc": now_utc,
        "generated_at_msk": _format_msk_ts(now_utc),
        "state_status": state_status,
        "last_bar_ts_utc": last_bar_ts,
        "last_bar_ts_msk": _format_msk_ts(last_bar_ts),
        "oos_verified": _read_v52_oos_report(experiments_dir),
        "allocator": {
            "retail": retail_eval,
            "fund_vip": fund_eval,
        },
        "strategy_status": [dict(item) for item in _STRATEGY_STATUS_CATALOG],
    }


_DASHBOARD_HTML = """<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>NeuCast V5.2 — Живой квант-терминал (SIM-ONLY)</title>
<style>
  :root {
    --bg:#0b1020; --card:#121a30; --card-inset:#0e1629; --border:#233055; --text:#e8eefc;
    --muted:#8fa2cb; --green:#2ecc71; --blue:#4ea8de; --red:#ff6b6b; --amber:#f4c430;
  }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;
         background:var(--bg); color:var(--text); padding:20px; }
  .wrap { max-width:1260px; margin:0 auto; }
  header { display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center;
           gap:12px; margin-bottom:16px; border-bottom:1px solid var(--border); padding-bottom:14px; }
  h1 { margin:0; font-size:22px; letter-spacing:0.2px; }
  .badge { display:inline-block; padding:4px 10px; border-radius:999px; font-size:12px;
           font-weight:600; background:#19284d; color:var(--blue); border:1px solid #2e4880; }
  .tabs { display:flex; gap:8px; margin-bottom:18px; flex-wrap:wrap; }
  .tab-btn { background:#121a30; color:var(--muted); border:1px solid var(--border);
             padding:8px 15px; border-radius:8px; font-size:13px; font-weight:600; cursor:pointer; }
  .tab-btn.active { background:#1b2c57; color:var(--text); border-color:#4ea8de; }
  .tab-pane { display:none; }
  .tab-pane.active { display:block; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(195px,1fr)); gap:14px; margin-bottom:18px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; }
  .label { font-size:12px; color:var(--muted); text-transform:uppercase; letter-spacing:0.5px; }
  .val { font-size:23px; font-weight:700; margin-top:6px; }
  .sub { font-size:12px; color:var(--muted); margin-top:4px; }
  .pos { color:var(--green); } .neg { color:var(--red); } .amb { color:var(--amber); }
  .panel { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; margin-bottom:18px; overflow-x:auto; }
  .panel h2 { margin:0 0 12px 0; font-size:16px; color:var(--text); }
  .panel-head { display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:10px; margin-bottom:12px; }
  .panel-head h2 { margin:0; }
  table { width:100%; border-collapse:collapse; font-size:13px; }
  th, td { text-align:left; padding:8px 10px; border-bottom:1px solid #1d2744; white-space:nowrap; }
  th { color:var(--muted); font-weight:600; font-size:12px; text-transform:uppercase; }
  .num { text-align:right; font-variant-numeric:tabular-nums; }
  .two { display:grid; grid-template-columns:1.2fr 1fr; gap:16px; }
  .alloc-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(300px,1fr)); gap:14px; margin-bottom:16px; }
  .alloc-card { background:var(--card-inset); border:1px solid var(--border); border-radius:10px; padding:14px; }
  .alloc-head { display:flex; justify-content:space-between; align-items:center; gap:8px; margin-bottom:10px; flex-wrap:wrap; }
  .alloc-title { font-size:14px; font-weight:700; color:var(--text); }
  .alloc-metrics { display:grid; grid-template-columns:repeat(2,minmax(120px,1fr)); gap:8px 12px; font-size:12px; margin-bottom:10px; }
  .alloc-metric-k { color:var(--muted); }
  .alloc-metric-v { font-weight:600; color:var(--text); margin-top:2px; }
  .chips { display:flex; flex-wrap:wrap; gap:6px; margin-top:6px; }
  .chip { display:inline-block; padding:3px 8px; border-radius:6px; font-size:11px;
          background:#16223e; color:var(--muted); border:1px solid #24365e; }
  .chip.active { color:var(--text); border-color:#34508c; }
  .chip.halted { color:var(--red); border-color:#5f2c38; background:#271522; }
  .pill { display:inline-block; padding:3px 10px; border-radius:999px; font-size:11px; font-weight:700; letter-spacing:0.2px; }
  .pill-ok { background:#123326; color:var(--green); border:1px solid #236348; }
  .pill-warn { background:#352c14; color:var(--amber); border:1px solid #725d21; }
  .pill-danger { background:#3b1620; color:var(--red); border:1px solid #802b3e; }
  .pill-muted { background:#1a2238; color:var(--muted); border:1px solid #2c3a5e; }
  .oos-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(230px,1fr)); gap:12px; margin-bottom:16px; }
  .oos-card { background:var(--card-inset); border:1px solid var(--border); border-radius:10px; padding:12px 14px; }
  .oos-title { font-size:12px; color:var(--muted); text-transform:uppercase; letter-spacing:0.4px; }
  .oos-main { font-size:20px; font-weight:700; margin-top:6px; }
  .oos-detail { font-size:12px; color:var(--muted); margin-top:6px; line-height:1.45; }
  .strat-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(280px,1fr)); gap:10px; }
  .strat-item { background:var(--card-inset); border:1px solid var(--border); border-radius:10px; padding:11px 13px; }
  .strat-top { display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; margin-bottom:6px; }
  .strat-name { font-size:13px; font-weight:700; color:var(--text); }
  .strat-reason { font-size:12px; color:var(--muted); line-height:1.4; }
  .v52-banner { background:#2b2313; border:1px solid #6b5420; color:#f6d776; border-radius:10px;
                padding:10px 14px; font-size:13px; line-height:1.45; margin-bottom:12px; }
  @media (max-width:860px) { .two { grid-template-columns:1fr; } }
  svg { width:100%; height:230px; display:block; }
  .pill-l { color:var(--green); font-weight:600; }
  .pill-s { color:var(--red); font-weight:600; }
  .pill-c { color:var(--amber); font-weight:600; }
  .controls { display:flex; gap:10px; align-items:center; flex-wrap:wrap; margin-bottom:14px; }
  select, button.act { background:#182446; color:var(--text); border:1px solid #2e4880;
                       padding:8px 12px; border-radius:8px; font-size:13px; font-weight:600; cursor:pointer; }
  footer { color:var(--muted); font-size:12px; text-align:center; margin-top:16px; line-height:1.5; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>NeuCast V5.2 — Живой квант-терминал</h1>
      <div class="sub">Симуляция (SIM-ONLY) · Базовая платформа: NeuCast Commercial Portfolio V4 / V5.2 Guarded</div>
      <div class="sub" id="subtitle">Загрузка живого состояния...</div>
    </div>
    <div>
      <span class="badge">SIM-ONLY · V5.2 GUARDED · 47 ПАР · 27 ГЛОБАЛЬНЫХ АКТИВОВ</span>
      <a href="/" style="color:#4ea8de;font-size:13px;margin-left:12px;text-decoration:none;">Grafana &rarr;</a>
    </div>
  </header>

  <div class="tabs">
    <button class="tab-btn active" onclick="showTab('port', this)">1. Портфель V5.2 и Риск-контроль (47 пар)</button>
    <button class="tab-btn" onclick="showTab('ml', this)">2. Стакан ML и аудит P(Y|X)</button>
    <button class="tab-btn" onclick="showTab('oi', this)">3. Открытый интерес и сквизы</button>
    <button class="tab-btn" onclick="showTab('daily', this)">4. Daily Forecast (27 Global Assets)</button>
    <button class="tab-btn" onclick="showTab('arena', this)">5. Multi-Horizon Arena (1м&middot;5м&middot;15м&middot;1ч&middot;4ч&middot;1д)</button>
  </div>

  <div id="tab-arena" class="tab-pane">
    <div class="panel">
      <h2>Multi-Horizon Arena — Виртуальные портфели по таймфреймам ($10,000 SIM-ONLY)</h2>
      <div class="sub" id="arena_sub" style="margin-bottom:12px;">Загрузка симуляционных книг по таймфреймам...</div>
      <table>
        <thead>
          <tr>
            <th>Таймфрейм</th><th>Стратегия и вселенная</th>
            <th class="num">MM Рибейт (-0.5 б.п.)</th><th class="num">VIP9 (0 б.п.)</th>
            <th class="num">Капитал Мейкер</th><th class="num">Доходн. Мейкер</th>
            <th class="num">Капитал Розница</th><th class="num">Макс. просадка</th>
            <th class="num">Свечи</th><th class="num">Позиции</th><th class="num">Точность / Cov90</th>
          </tr>
        </thead>
        <tbody id="arena_books_body"></tbody>
      </table>
    </div>
    <div class="panel">
      <h2>Свежие прогнозы по таймфреймам и 90% конформные интервалы (NexCP + ACI)</h2>
      <table>
        <thead>
          <tr>
            <th>Горизонт</th><th>Тикер</th><th class="num">Цена входа</th>
            <th class="num">Прогноз</th><th class="num">90% ACI интервал</th>
            <th class="num">Цель P50 / 30д</th><th class="num">Вес в сим.</th>
          </tr>
        </thead>
        <tbody id="arena_fc_body"></tbody>
      </table>
    </div>
    <div class="panel">
      <h2>High-Leverage Perpetual Futures League (SIM-ONLY)</h2>
      <div class="v52-banner">
        <strong>Важно (архивная витрина):</strong> боты с высоким плечом
        <strong>v5_cross_10x</strong>, <strong>sniper_20x</strong> и <strong>sniper_50x</strong>
        <strong>отключены / устарели</strong> в боевом контуре V5.2 (целевой вес в мета-аллокаторе 0%).
        Для симуляции и оценки доходности используйте проверенную линейку <strong>V5.2 (2× Розница / 3× Фонд)</strong> на вкладке 1.
      </div>
      <div class="sub" style="margin-bottom:12px;">Независимые виртуальные счета по $10,000 с изолированным ограничением убытков. Реальные ордера отключены.</div>
      <table>
        <thead><tr><th>Бот</th><th>Статус и стратегия</th><th class="num">Капитал</th><th class="num">Доходность</th><th class="num">Макс. просадка</th><th class="num">Сделки</th><th class="num">Открыто</th><th class="num">Ликвидации</th></tr></thead>
        <tbody id="arena_hl_body"></tbody>
      </table>
    </div>
  </div>

  <div id="tab-port" class="tab-pane active">
    <div class="panel" id="v52_panel">
      <div class="panel-head">
        <h2>V5.2 Риск-контроль и Доходность (OOS)</h2>
        <span class="pill pill-ok" id="v52_elig_pill">Проверка OOS...</span>
      </div>
      <div class="sub" id="v52_meta" style="margin-bottom:14px;">Загрузка статуса V5.2 и лестницы рисков L0–L3...</div>

      <div class="label" style="margin-bottom:8px;">Статус защиты и лестница рисков (L0–L3)</div>
      <div class="alloc-grid" id="v52_allocator_grid">
        <div class="alloc-card"><div class="sub">Загрузка профиля Розница (2× PurePerp)...</div></div>
        <div class="alloc-card"><div class="sub">Загрузка профиля Фонд / VIP (3× Cross)...</div></div>
      </div>

      <div class="label" style="margin-bottom:8px;">Подтверждённая доходность OOS (3 года и 12м медвежий holdout)</div>
      <div class="oos-grid" id="v52_oos_grid">
        <div class="oos-card"><div class="sub">Загрузка верифицированного OOS-отчёта V5.2...</div></div>
      </div>

      <div class="label" style="margin-bottom:8px;">Статус стратегий и отключённые боты</div>
      <div class="strat-grid" id="v52_strategy_grid">
        <div class="strat-item"><div class="sub">Загрузка реестра стратегий...</div></div>
      </div>
    </div>

    <div class="grid">
      <div class="card"><div class="label">Капитал (Розница 5 б.п.)</div><div class="val" id="eq_ret">—</div><div class="sub" id="eq_ret_sub">—</div></div>
      <div class="card"><div class="label">Капитал (VIP Мейкер 2 б.п.)</div><div class="val" id="eq_mak">—</div><div class="sub" id="eq_mak_sub">—</div></div>
      <div class="card"><div class="label">Валовое плечо фьючерсов</div><div class="val" id="lev">—</div><div class="sub" id="carry_sub">—</div></div>
      <div class="card"><div class="label">Чистая BTC-бета</div><div class="val" id="beta">—</div><div class="sub" id="bars_sub">—</div></div>
      <div class="card"><div class="label">Накопленный фандинг</div><div class="val" id="fund">—</div><div class="sub" id="turn_sub">—</div></div>
    </div>

    <div class="panel">
      <h2>Кривая виртуального капитала (USD — Зелёная: VIP Мейкер 2 б.п., Синяя: Розница 5 б.п.)</h2>
      <svg id="chart" viewBox="0 0 800 220" preserveAspectRatio="none"></svg>
    </div>

    <div class="two">
      <div class="panel">
        <h2>Активные позиции (Топ по модулю веса)</h2>
        <table>
          <thead><tr><th>Тикер</th><th class="num">Вес фьючерс</th><th class="num">Спот-кэрри</th><th class="num">Нетто фьючерс</th></tr></thead>
          <tbody id="pos_body"></tbody>
        </table>
      </div>
      <div class="panel">
        <h2>Последние закрытые 4ч свечи (МСК / UTC)</h2>
        <table>
          <thead><tr><th>Свеча (МСК / UTC)</th><th class="num">Брутто б.п.</th><th class="num">Фандинг б.п.</th><th class="num">Нетто 5 б.п.</th><th class="num">Капитал 5 б.п.</th></tr></thead>
          <tbody id="led_body"></tbody>
        </table>
      </div>
    </div>
  </div>

  <div id="tab-ml" class="tab-pane">
    <div class="panel">
      <h2>Живой стакан ML, дрейф P(X) KS и аудит точности P(Y|X) (23д · 5.87M 1с строк)</h2>
      <div class="sub" id="ml_sub" style="margin-bottom:12px;">Загрузка сигналов ML...</div>
      <table>
        <thead>
          <tr>
            <th>Слот</th><th>Гейт</th><th class="num">Цена спот</th><th class="num">Базис б.п.</th>
            <th class="num">P(Рост)</th><th class="num">90% Конформ.</th>
            <th>Сигнал</th><th class="num">Мед. KS</th><th>Дрейф P(X)</th>
            <th class="num">Закрыто / Точн.</th><th>Аудит P(Y|X)</th><th class="num">Holdout AUC/ECE</th>
          </tr>
        </thead>
        <tbody id="ml_body"></tbody>
      </table>
    </div>
  </div>

  <div id="tab-oi" class="tab-pane">
    <div class="panel">
      <h2>Радар сквизов и аномального открытого интереса (7д OI Z-Score + L/S толпы)</h2>
      <div class="sub" id="sq_sub" style="margin-bottom:12px;">Сканирование 47 пар...</div>
      <table>
        <thead>
          <tr>
            <th>Тикер</th><th>Тип алерта</th><th class="num">Оценка</th>
            <th class="num">OI (USD)</th><th class="num">24ч OI &Delta;%</th><th class="num">7д OI Z</th>
            <th class="num">Топ-трейдеры L/S</th><th class="num">Общий L/S</th><th class="num">Тейкеры B/S</th>
          </tr>
        </thead>
        <tbody id="sq_body"></tbody>
      </table>
    </div>
    <div class="panel">
      <h2>Топ-20 по открытому интересу (15м продольная БД · 47,000+ строк)</h2>
      <table>
        <thead>
          <tr>
            <th>Тикер</th><th class="num">Открытый интерес (USD)</th><th class="num">24ч OI &Delta;%</th>
            <th class="num">7д OI Z</th><th class="num">Топ L/S</th><th class="num">Общий L/S</th>
            <th class="num">Тейкеры B/S</th><th>Статус</th>
          </tr>
        </thead>
        <tbody id="oi_body"></tbody>
      </table>
    </div>
  </div>

  <div id="tab-daily" class="tab-pane">
    <div class="panel">
      <div class="controls">
        <label style="font-size:13px;color:var(--muted);">Актив (27 обученных дневных моделей):</label>
        <select id="daily_ticker" onchange="loadDailyForecast()"></select>
        <select id="daily_days" onchange="loadDailyForecast()">
          <option value="14">Горизонт 14 дней</option>
          <option value="30" selected>Горизонт 30 дней</option>
          <option value="45">Горизонт 45 дней</option>
        </select>
        <button class="act" onclick="loadDailyForecast()">Построить живой прогноз</button>
      </div>
      <div class="grid" id="daily_cards">
        <div class="card"><div class="label">Последнее закрытие</div><div class="val" id="d_px">—</div><div class="sub" id="d_asof">—</div></div>
        <div class="card"><div class="label">Медианная цель (P50)</div><div class="val" id="d_p50">—</div><div class="sub" id="d_ret">—</div></div>
        <div class="card"><div class="label">90% Конформный коридор</div><div class="val" id="d_band" style="font-size:18px;">—</div><div class="sub" id="d_cov">—</div></div>
        <div class="card"><div class="label">Мета-сигнал</div><div class="val" id="d_sig">—</div><div class="sub" id="d_conf">—</div></div>
        <div class="card"><div class="label">OOS аудит holdout</div><div class="val" id="d_mape">—</div><div class="sub" id="d_r2">—</div></div>
      </div>
      <h2 id="daily_chart_title">История 60д и конформный веер прогноза (коридоры 50% и 90%)</h2>
      <svg id="daily_svg" viewBox="0 0 860 260" preserveAspectRatio="none" style="height:260px;"></svg>
    </div>
  </div>

  <footer>
    Верифицированный OOS V5.2 (SIM-ONLY, 47 пар, 3 года / 12м медвежий holdout): Розница 2× (5 б.п.) +60.9% CAGR, Sharpe 2.12, Sync Stress DD −13.3%, 0 ликвидаций · Фонд 3× Cross +95.0% CAGR, Sharpe 2.21, Sync Stress DD −17.3%, 0 ликвидаций. Реальные биржевые ордера отключены.
  </footer>
</div>
<script>
const BASE = window.location.pathname.endsWith('/') ? window.location.pathname : window.location.pathname + '/';
let dailyInitialized = false;

function fmtUsd(x){ return '$' + Number(x || 0).toLocaleString('en-US', {minimumFractionDigits:2, maximumFractionDigits:2}); }
function fmtPct(x, digits = 2){
  if (x === null || x === undefined || Number.isNaN(Number(x))) return '—';
  const n = Number(x);
  return (n >= 0 ? '+' : '') + n.toFixed(digits) + '%';
}
function fmtNum(x, digits = 2){
  if (x === null || x === undefined || Number.isNaN(Number(x))) return '—';
  return Number(x).toFixed(digits);
}
function escHtml(v){
  return String(v == null ? '' : v)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;')
    .replace(/'/g, '&#39;');
}
function mkEl(tag, cls, text){
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}
function fmtMsk(tsIso){
  if (!tsIso) return 'ожидание';
  const d = new Date(tsIso);
  if (Number.isNaN(d.getTime())) return String(tsIso);
  const msk = new Date(d.getTime() + 3 * 3600 * 1000);
  const p2 = n => String(n).padStart(2, '0');
  return `${p2(msk.getUTCDate())}.${p2(msk.getUTCMonth()+1)}.${msk.getUTCFullYear()} ${p2(msk.getUTCHours())}:${p2(msk.getUTCMinutes())} МСК`;
}
function fmtUtcAndMsk(tsIso){
  if (!tsIso) return 'ожидание';
  const d = new Date(tsIso);
  if (Number.isNaN(d.getTime())) return String(tsIso);
  const p2 = n => String(n).padStart(2, '0');
  const utc = `${p2(d.getUTCDate())}.${p2(d.getUTCMonth()+1)} ${p2(d.getUTCHours())}:${p2(d.getUTCMinutes())} UTC`;
  return `${fmtMsk(tsIso)} (${utc})`;
}
function fmtShortBarMsk(tsIso){
  if (!tsIso) return '—';
  const d = new Date(tsIso);
  if (Number.isNaN(d.getTime())) return String(tsIso).slice(5, 16);
  const msk = new Date(d.getTime() + 3 * 3600 * 1000);
  const p2 = n => String(n).padStart(2, '0');
  return `${p2(msk.getUTCDate())}.${p2(msk.getUTCMonth()+1)} ${p2(msk.getUTCHours())}:${p2(msk.getUTCMinutes())} МСК / ${p2(d.getUTCHours())}:${p2(d.getUTCMinutes())}Z`;
}
function showTab(id, btn){
  document.querySelectorAll('.tab-pane').forEach(el => el.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(el => el.classList.remove('active'));
  document.getElementById('tab-' + id).classList.add('active');
  btn.classList.add('active');
  if (id === 'daily' && !dailyInitialized) { initDailyTab(); }
}

function levelPillClass(level){
  if (level === 'L0') return 'pill pill-ok';
  if (level === 'L1' || level === 'L2') return 'pill pill-warn';
  if (level === 'L3_KILL') return 'pill pill-danger';
  return 'pill pill-muted';
}

function buildAllocatorCard(alloc){
  const card = mkEl('div', 'alloc-card');
  if (!alloc) {
    card.appendChild(mkEl('div', 'sub', 'Нет данных аллокатора'));
    return card;
  }
  const head = mkEl('div', 'alloc-head');
  head.appendChild(mkEl('div', 'alloc-title', alloc.label_ru || alloc.profile_id || 'Профиль'));
  head.appendChild(mkEl('span', levelPillClass(alloc.level), `${alloc.level || 'L0'} · ${alloc.level_ru || ''}`));
  card.appendChild(head);

  const metrics = mkEl('div', 'alloc-metrics');
  const thresholds = Array.isArray(alloc.ladder_thresholds_pct) ? alloc.ladder_thresholds_pct.join('% / ') + '%' : '—';
  const ddText = `${fmtPct(alloc.current_dd_pct, 2)} (пороги ${thresholds})`;
  const levText = `${fmtNum(alloc.effective_leverage, 2)}× (множ. ${fmtNum(alloc.perp_leverage_mult, 2)}×)`;
  const carryText = Number(alloc.carry_leverage_cap || 0) > 0 ? `до ${fmtNum(alloc.carry_leverage_cap, 2)}×` : 'выкл. (0×)';
  const ksText = alloc.kill_switch_active ? 'АКТИВЕН (торги остановлены)' : 'Выключен';

  const items = [
    ['Текущая просадка', ddText, Number(alloc.drawdown_pct || 0) >= 8 ? 'amb' : 'pos'],
    ['Эффективное плечо', levText, ''],
    ['Лимит спот-кэрри', carryText, ''],
    ['Аварийный стоп (Kill-Switch)', ksText, alloc.kill_switch_active ? 'neg' : 'pos'],
  ];
  items.forEach(([k, v, cls]) => {
    const box = mkEl('div');
    box.appendChild(mkEl('div', 'alloc-metric-k', k));
    box.appendChild(mkEl('div', 'alloc-metric-v' + (cls ? ' ' + cls : ''), v));
    metrics.appendChild(box);
  });
  card.appendChild(metrics);

  const chips = mkEl('div', 'chips');
  (alloc.weights || []).forEach(w => {
    const wPct = Number(w.target_weight_pct || 0);
    const chipCls = w.halted && wPct > 0 ? 'chip halted' : (wPct > 0 ? 'chip active' : 'chip');
    const suffix = w.halted && wPct > 0 ? ' · СТОП' : '';
    chips.appendChild(mkEl('span', chipCls, `${w.label_ru || w.key}: ${wPct.toFixed(0)}%${suffix}`));
  });
  card.appendChild(chips);
  return card;
}

function buildOosCard(title, mainText, mainCls, lines){
  const card = mkEl('div', 'oos-card');
  card.appendChild(mkEl('div', 'oos-title', title));
  card.appendChild(mkEl('div', 'oos-main' + (mainCls ? ' ' + mainCls : ''), mainText));
  lines.forEach(line => {
    card.appendChild(mkEl('div', 'oos-detail', line));
  });
  return card;
}

function renderV52Status(v52){
  const metaEl = document.getElementById('v52_meta');
  const eligPill = document.getElementById('v52_elig_pill');
  const allocGrid = document.getElementById('v52_allocator_grid');
  const oosGrid = document.getElementById('v52_oos_grid');
  const stratGrid = document.getElementById('v52_strategy_grid');

  const oos = (v52 && v52.oos_verified) || {};
  const alloc = (v52 && v52.allocator) || {};
  const strategies = (v52 && v52.strategy_status) || [];

  const retailOos = oos.v52_perp_2x_retail;
  const fundOos = oos.v52_cross_3x_fund;
  const allEligible = Boolean(oos.report_available && retailOos && retailOos.deployment_eligible && fundOos && fundOos.deployment_eligible);

  if (oos.report_available) {
    eligPill.className = allEligible ? 'pill pill-ok' : 'pill pill-warn';
    eligPill.textContent = allEligible ? 'OOS Подтверждён · Допуск SIM-ONLY' : 'OOS Проверка · Есть ограничения';
  } else {
    eligPill.className = 'pill pill-muted';
    eligPill.textContent = 'Отчёт OOS недоступен';
  }

  const shaShort = oos.report_sha256 ? String(oos.report_sha256).slice(0, 12) : '—';
  const barTime = v52 && v52.last_bar_ts_utc ? fmtUtcAndMsk(v52.last_bar_ts_utc) : 'ожидание первой свечи';
  const repTime = oos.generated_at_utc ? fmtUtcAndMsk(oos.generated_at_utc) : 'нет отчёта';
  const stateLabel = v52 && v52.state_status === 'corrupt_fallback'
    ? 'резервный режим (ошибка файла состояния)'
    : (v52 && v52.state_status === 'initializing' ? 'инициализация' : 'активен');
  metaEl.textContent = `Последняя 4ч свеча: ${barTime} · Отчёт OOS: ${repTime} · SHA-256: ${shaShort} · Состояние: ${stateLabel}`;

  allocGrid.replaceChildren(
    buildAllocatorCard(alloc.retail),
    buildAllocatorCard(alloc.fund_vip)
  );

  const oosCards = [];
  if (oos.report_available && retailOos) {
    oosCards.push(buildOosCard(
      'Розница 2× (5 б.п. · 3 года OOS)',
      `${fmtPct(retailOos.cagr_3y_pct, 1)} CAGR`,
      'pos',
      [
        `Sharpe 3г: ${fmtNum(retailOos.sharpe_3y, 2)} · Ликвидации: ${retailOos.n_liquidations}`,
        `Макс. просадка: ${fmtPct(retailOos.max_dd_3y_pct, 1)} · Свечей: ${retailOos.n_bars_3y || '—'}`,
      ]
    ));
    oosCards.push(buildOosCard(
      'Розница 2× (12м медвежий + стресс)',
      `Bear Sharpe ${fmtNum(retailOos.bear_holdout_sharpe, 2)}`,
      'pos',
      [
        `Sync Stress DD: ${fmtPct(retailOos.sync_stress_dd_pct, 1)} · 0 ликвидаций`,
        `+5 б.п. проск.: ${fmtPct(retailOos.plus_5bp_slip_cagr_pct, 1)} CAGR`,
      ]
    ));
  }
  if (oos.report_available && fundOos && fundOos.fund) {
    const f = fundOos.fund;
    oosCards.push(buildOosCard(
      'Фонд 3× Cross (3 года OOS)',
      `${fmtPct(f.cagr_3y_pct, 1)} CAGR`,
      'pos',
      [
        `Bear Sharpe: ${fmtNum(f.bear_holdout_sharpe, 2)} · Sync DD: ${fmtPct(f.sync_stress_dd_pct, 1)}`,
        `+5 б.п. проск.: ${fmtPct(f.plus_5bp_slip_cagr_pct, 1)} · Ликвидации: ${f.n_liquidations}`,
      ]
    ));
  }
  if (oos.report_available && fundOos && fundOos.maker) {
    const m = fundOos.maker;
    oosCards.push(buildOosCard(
      'VIP Мейкер 3× Cross (2 б.п.)',
      `${fmtPct(m.cagr_3y_pct, 1)} CAGR`,
      'pos',
      [
        `Bear Sharpe: ${fmtNum(m.bear_holdout_sharpe, 2)} · Sync DD: ${fmtPct(m.sync_stress_dd_pct, 1)}`,
        `+5 б.п. проск.: ${fmtPct(m.plus_5bp_slip_cagr_pct, 1)} · Ликвидации: ${m.n_liquidations}`,
      ]
    ));
  }
  if (!oosCards.length) {
    oosCards.push(buildOosCard(
      'Верифицированный отчёт OOS',
      'Не найден',
      'amb',
      ['Файл docs/diploma/experiments/v52_guarded_oos_20261231.json отсутствует или повреждён.']
    ));
  }
  oosGrid.replaceChildren(...oosCards);

  const stratNodes = strategies.map(item => {
    const box = mkEl('div', 'strat-item');
    const top = mkEl('div', 'strat-top');
    top.appendChild(mkEl('div', 'strat-name', item.name_ru || item.key || 'Стратегия'));
    const pillCls = item.status === 'ACTIVE' ? 'pill pill-ok' : 'pill pill-danger';
    top.appendChild(mkEl('span', pillCls, item.status_ru || item.status || '—'));
    box.appendChild(top);
    box.appendChild(mkEl('div', 'strat-reason', item.reason_ru || ''));
    return box;
  });
  stratGrid.replaceChildren(...stratNodes);
}

function drawChart(rows, initCap) {
  const svg = document.getElementById('chart');
  const pts = [{ts:'Start', ret:initCap, mak:initCap}].concat(rows.map(r => ({ts:r.bar_ts, ret:r.equity_retail_usd, mak:r.equity_maker_usd})));
  const vals = pts.flatMap(p => [p.ret, p.mak]);
  const lo = Math.min(...vals) * 0.999, hi = Math.max(...vals) * 1.001;
  const span = Math.max(hi - lo, 1.0);
  const W = 800, H = 220, pad = 18;
  const xAt = i => pad + (pts.length > 1 ? (i / (pts.length - 1)) * (W - 2*pad) : (W - 2*pad)/2);
  const yAt = v => H - pad - ((v - lo) / span) * (H - 2*pad);
  const pathOf = key => pts.map((p,i) => (i===0?'M':'L') + xAt(i).toFixed(1) + ',' + yAt(p[key]).toFixed(1)).join(' ');
  const yBase = yAt(initCap).toFixed(1);
  svg.innerHTML =
    `<line x1="${pad}" y1="${yBase}" x2="${W-pad}" y2="${yBase}" stroke="#2b3a63" stroke-dasharray="4 4" stroke-width="1"/>` +
    `<path d="${pathOf('mak')}" fill="none" stroke="#2ecc71" stroke-width="2.4"/>` +
    `<path d="${pathOf('ret')}" fill="none" stroke="#4ea8de" stroke-width="2.2"/>` +
    `<text x="${pad+4}" y="${pad+10}" fill="#8fa2cb" font-size="11">${escHtml(fmtUsd(hi))}</text>` +
    `<text x="${pad+4}" y="${H-6}" fill="#8fa2cb" font-size="11">${escHtml(fmtUsd(lo))}</text>`;
}

function drawDailyFan(data) {
  const svg = document.getElementById('daily_svg');
  const hist = data.history_60d || [];
  const fan = data.forecast_fan || [];
  if (!hist.length || !fan.length) return;
  const nH = hist.length, nF = fan.length, nTot = nH + nF;
  const allVals = hist.map(h => h.close).concat(fan.flatMap(f => [f.p05, f.p95]));
  const lo = Math.min(...allVals) * 0.985, hi = Math.max(...allVals) * 1.015;
  const span = Math.max(hi - lo, 1e-6);
  const W = 860, H = 260, pad = 22;
  const xAt = idx => pad + (idx / Math.max(1, nTot - 1)) * (W - 2*pad);
  const yAt = v => H - pad - ((v - lo) / span) * (H - 2*pad);

  const histPath = hist.map((h, i) => (i===0?'M':'L') + xAt(i).toFixed(1) + ',' + yAt(h.close).toFixed(1)).join(' ');
  const anchor = {p05:data.last_close, p25:data.last_close, p50:data.last_close, p75:data.last_close, p95:data.last_close};
  const fPts = [anchor].concat(fan);
  const fX = j => xAt(nH - 1 + j).toFixed(1);

  const poly = (loKey, hiKey) => {
    const up = fPts.map((p, j) => fX(j) + ',' + yAt(p[hiKey]).toFixed(1));
    const dn = fPts.slice().reverse().map((p, rj) => fX(fPts.length - 1 - rj) + ',' + yAt(p[loKey]).toFixed(1));
    return up.concat(dn).join(' ');
  };
  const medPath = fPts.map((p, j) => (j===0?'M':'L') + fX(j) + ',' + yAt(p.p50).toFixed(1)).join(' ');
  const xSplit = xAt(nH - 1).toFixed(1);

  svg.innerHTML =
    `<polygon points="${poly('p05','p95')}" fill="#4ea8de" fill-opacity="0.16"/>` +
    `<polygon points="${poly('p25','p75')}" fill="#4ea8de" fill-opacity="0.30"/>` +
    `<line x1="${xSplit}" y1="${pad}" x2="${xSplit}" y2="${H-pad}" stroke="#f4c430" stroke-dasharray="4 4" stroke-width="1.2"/>` +
    `<path d="${histPath}" fill="none" stroke="#e8eefc" stroke-width="2.1"/>` +
    `<path d="${medPath}" fill="none" stroke="#2ecc71" stroke-width="2.3"/>` +
    `<text x="${pad+4}" y="${pad+10}" fill="#8fa2cb" font-size="11">${hi.toFixed(2)}</text>` +
    `<text x="${pad+4}" y="${H-6}" fill="#8fa2cb" font-size="11">${lo.toFixed(2)}</text>` +
    `<text x="${Number(xSplit)+6}" y="${pad+12}" fill="#f4c430" font-size="11">Старт прогноза (${escHtml(data.as_of_date)})</text>`;
}

async function initDailyTab() {
  dailyInitialized = true;
  const sel = document.getElementById('daily_ticker');
  const res = await fetch(BASE + 'api/daily/tickers');
  const items = await res.json();
  sel.replaceChildren(...items.map(it => {
    const opt = mkEl('option', '', `${it.ticker} — ${it.asset} [${it.asset_class}]`);
    opt.value = it.ticker;
    if (it.ticker === 'AAPL') opt.selected = true;
    return opt;
  }));
  await loadDailyForecast();
}

async function loadDailyForecast() {
  const tk = document.getElementById('daily_ticker').value || 'AAPL';
  const days = document.getElementById('daily_days').value || '30';
  document.getElementById('daily_chart_title').textContent = `Загрузка котировок и конформного прогноза для ${tk}...`;
  try {
    const res = await fetch(BASE + `api/daily/forecast?ticker=${encodeURIComponent(tk)}&days=${encodeURIComponent(days)}`);
    const d = await res.json();
    document.getElementById('d_px').textContent = '$' + Number(d.last_close).toLocaleString();
    document.getElementById('d_asof').textContent = `На дату ${d.as_of_date} · Год. волат. ${d.ann_realized_vol_pct}%`;
    document.getElementById('d_p50').textContent = '$' + Number(d.pred_end_p50).toLocaleString();
    const rCls = d.pred_end_return_pct >= 0 ? 'pos' : 'neg';
    const dRet = document.getElementById('d_ret');
    dRet.replaceChildren(
      mkEl('span', rCls, fmtPct(d.pred_end_return_pct)),
      document.createTextNode(` (${d.pred_horizon_days}д) · 1д: ${fmtPct(d.pred_1d_return_pct)}`)
    );
    document.getElementById('d_band').textContent = `$${Number(d.pred_end_90_interval[0]).toFixed(2)} .. $${Number(d.pred_end_90_interval[1]).toFixed(2)}`;
    const m = d.oos_metrics || {};
    document.getElementById('d_cov').textContent = `OOS 90% покрытие: ${m.conformal_90_coverage_pct || '—'}%`;
    const sCls = d.meta_signal === 'LONG' ? 'pos' : (d.meta_signal === 'SHORT' ? 'neg' : 'amb');
    document.getElementById('d_sig').replaceChildren(mkEl('span', sCls, d.meta_signal));
    document.getElementById('d_conf').textContent = `Уверенность: ${d.meta_confidence_pct}% · Размер: ${d.recommended_size_pct}%`;
    document.getElementById('d_mape').textContent = `MAPE ${m.mape_pct || '—'}%`;
    document.getElementById('d_r2').textContent = `R² ${m.r2 || '—'} · MetaTop35 DA ${m.meta_top35_dir_acc_pct || '—'}%`;
    document.getElementById('daily_chart_title').textContent = `${d.ticker} (${d.asset}) — История 60д и конформный веер ${d.pred_horizon_days}д (50% / 90%)`;
    drawDailyFan(d);
  } catch (e) {
    document.getElementById('daily_chart_title').textContent = 'Ошибка прогноза: ' + e;
  }
}

async function refresh() {
  try {
    const [sRes, lRes, mRes, aRes, v52Res] = await Promise.all([
      fetch(BASE + 'api/state'),
      fetch(BASE + 'api/ledger?limit=120'),
      fetch(BASE + 'api/ml'),
      fetch(BASE + 'api/arena'),
      fetch(BASE + 'api/v52-status')
    ]);
    const st = await sRes.json();
    const led = await lRes.json();
    const ml = await mRes.json();
    const ar = await aRes.json();
    const v52 = await v52Res.json();
    const cap = st.initial_capital_usd || 10000;

    renderV52Status(v52);

    document.getElementById('arena_sub').textContent =
      `Обновлено: ${fmtUtcAndMsk(ar.updated_at_utc)} · Независимые виртуальные портфели по $10,000 на 6 таймфреймах`;
    const arenaRows = (ar.horizons_summary || []).slice();
    if (ar.turbo_4h_35x) { arenaRows.push(ar.turbo_4h_35x); }
    document.getElementById('arena_books_body').innerHTML = arenaRows.map(h => {
      const rCls = h.return_maker_pct >= 0 ? 'pos' : 'neg';
      const mmEq = h.equity_mm_rebate_usd != null ? h.equity_mm_rebate_usd : h.equity_gross_usd;
      const mmCls = mmEq >= 10000 ? 'pos' : '';
      const accStr = (h.live_dir_acc_pct != null ? `${h.live_dir_acc_pct}%` : '—') +
                     ' / ' + (h.live_cov90_pct != null ? `${h.live_cov90_pct}%` : '—');
      return `<tr><td><b>${escHtml(h.horizon)}</b></td><td>${escHtml(h.label)}</td>` +
             `<td class="num ${mmCls}"><b>${escHtml(fmtUsd(mmEq))}</b></td>` +
             `<td class="num">${escHtml(fmtUsd(h.equity_gross_usd))}</td>` +
             `<td class="num"><b>${escHtml(fmtUsd(h.equity_maker_usd))}</b></td>` +
             `<td class="num ${rCls}"><b>${escHtml(fmtPct(h.return_maker_pct))}</b></td>` +
             `<td class="num">${escHtml(fmtUsd(h.equity_retail_usd))}</td>` +
             `<td class="num">${Number(h.max_dd_maker_pct||0).toFixed(2)}%</td>` +
             `<td class="num">${escHtml(h.n_bars_processed)}</td>` +
             `<td class="num">${escHtml(h.n_active_positions)}</td>` +
             `<td class="num">${escHtml(accStr)}</td></tr>`;
    }).join('');

    const bks = ar.books || {};
    const fcRows = [];
    ['1m','5m','15m','1h','1d'].forEach(hz => {
      const list = ((bks[hz] || {}).latest_forecasts || []).slice(0, hz === '1d' ? 8 : 5);
      list.forEach(f => fcRows.push(Object.assign({hz}, f)));
    });
    document.getElementById('arena_fc_body').innerHTML = fcRows.map(f => {
      const pCls = f.pred_ret_pct >= 0 ? 'pos' : 'neg';
      const wCls = f.position_weight > 0 ? 'pill-l' : (f.position_weight < 0 ? 'pill-s' : '');
      const tgt = f.pred_30d_ret_pct != null ? `30д: ${fmtPct(f.pred_30d_ret_pct)}` : `$${Number(f.target_price_p50||0).toLocaleString()}`;
      return `<tr><td><b>${escHtml(f.hz)}</b></td><td><b>${escHtml(f.symbol)}</b></td>` +
             `<td class="num">$${Number(f.entry_price||0).toLocaleString()}</td>` +
             `<td class="num ${pCls}">${escHtml(fmtPct(f.pred_ret_pct))}</td>` +
             `<td class="num">[${escHtml(fmtPct(f.lo90_ret_pct))}, ${escHtml(fmtPct(f.hi90_ret_pct))}]</td>` +
             `<td class="num">${escHtml(tgt)}</td>` +
             `<td class="num ${wCls}">${(Number(f.position_weight||0)*100).toFixed(1)}%</td></tr>`;
    }).join('');

    const deprecatedBots = new Set(['v5_cross_10x', 'sniper_20x', 'sniper_50x']);
    const hlRows = ar.high_leverage_league || [];
    document.getElementById('arena_hl_body').innerHTML = hlRows.map(b => {
      const rCls = Number(b.return_pct || 0) >= 0 ? 'pos' : 'neg';
      const depTag = deprecatedBots.has(b.bot_id)
        ? ' <span class="pill pill-danger">ОТКЛЮЧЁН</span>'
        : '';
      return `<tr><td><b>${escHtml(b.bot_id)}</b>${depTag}</td><td>${escHtml(b.label || '')}</td>` +
             `<td class="num">${escHtml(fmtUsd(b.equity_usd))}</td>` +
             `<td class="num ${rCls}">${escHtml(fmtPct(b.return_pct))}</td>` +
             `<td class="num">${Number(b.max_dd_pct || 0).toFixed(2)}%</td>` +
             `<td class="num">${escHtml(b.n_trades_closed || 0)}</td>` +
             `<td class="num">${escHtml(b.n_active_positions || 0)}</td>` +
             `<td class="num">${escHtml(b.n_liquidations || 0)}</td></tr>`;
    }).join('');

    const retP = ((st.equity_retail_usd / cap) - 1) * 100;
    const makP = ((st.equity_maker_usd / cap) - 1) * 100;
    const sb = ml.live_scoreboard || {};

    document.getElementById('subtitle').textContent =
      `Движок: ${st.engine_version || 'v52'} · Последняя 4ч свеча: ${fmtUtcAndMsk(st.last_bar_ts)} · ML-модели: ${ml.n_active_bundles || 0} (закрыто: ${sb.total_settled || 0}) · OI-радар: ${ml.oi_crowding_count || 0} пар`;
    document.getElementById('eq_ret').textContent = fmtUsd(st.equity_retail_usd);
    document.getElementById('eq_ret_sub').replaceChildren(
      mkEl('span', retP >= 0 ? 'pos' : 'neg', fmtPct(retP)),
      document.createTextNode(` · Макс. просадка ${Number(st.max_dd_retail_pct||0).toFixed(2)}%`)
    );
    document.getElementById('eq_mak').textContent = fmtUsd(st.equity_maker_usd);
    document.getElementById('eq_mak_sub').replaceChildren(
      mkEl('span', makP >= 0 ? 'pos' : 'neg', fmtPct(makP)),
      document.createTextNode(` · Макс. просадка ${Number(st.max_dd_maker_pct||0).toFixed(2)}%`)
    );
    document.getElementById('lev').textContent = Number(st.gross_perp_leverage||0).toFixed(2) + 'x';
    document.getElementById('carry_sub').textContent = `Спот-кэрри: ${Number(st.gross_spot_exposure||0).toFixed(2)}x`;
    document.getElementById('beta').textContent = (st.net_market_beta>=0?'+':'') + Number(st.net_market_beta||0).toFixed(3) + 'x';
    document.getElementById('bars_sub').textContent = `Обработано 4ч свечей: ${st.n_bars_processed || 0}`;
    document.getElementById('fund').textContent = fmtPct(st.cum_funding_pnl_pct || 0);
    document.getElementById('turn_sub').textContent = `Оборот: ${Number(st.cum_turnover||0).toFixed(2)}x`;

    drawChart(led, cap);

    const wp = st.w_perp || {}, wc = st.w_carry || {};
    const syms = Array.from(new Set([...Object.keys(wp), ...Object.keys(wc)]));
    syms.sort((a,b) => (Math.abs(wp[b]||0)+Math.abs(wc[b]||0)) - (Math.abs(wp[a]||0)+Math.abs(wc[a]||0)));
    document.getElementById('pos_body').innerHTML = syms.slice(0, 16).map(s => {
      const p = Number(wp[s]||0)*100, c = Number(wc[s]||0)*100, net = p - c;
      const cls = p > 0.05 ? 'pill-l' : (p < -0.05 ? 'pill-s' : '');
      return `<tr><td><b>${escHtml(s)}</b></td><td class="num ${cls}">${p>=0?'+':''}${p.toFixed(2)}%</td>` +
             `<td class="num ${c>0?'pill-c':''}">${c>0?'+'+c.toFixed(2)+'%':'—'}</td>` +
             `<td class="num">${net>=0?'+':''}${net.toFixed(2)}%</td></tr>`;
    }).join('');

    document.getElementById('led_body').innerHTML = led.slice(-16).reverse().map(r => {
      const cls = r.net_retail_bps >= 0 ? 'pos' : 'neg';
      return `<tr><td>${escHtml(fmtShortBarMsk(r.bar_ts))}</td>` +
             `<td class="num">${r.gross_ret_bps>=0?'+':''}${Number(r.gross_ret_bps).toFixed(2)}</td>` +
             `<td class="num">${r.funding_ret_bps>=0?'+':''}${Number(r.funding_ret_bps).toFixed(2)}</td>` +
             `<td class="num ${cls}">${r.net_retail_bps>=0?'+':''}${Number(r.net_retail_bps).toFixed(2)}</td>` +
             `<td class="num">${escHtml(fmtUsd(r.equity_retail_usd))}</td></tr>`;
    }).join('');

    const aggAcc = sb.aggregate_live_acc_pct != null ? `${sb.aggregate_live_acc_pct}%` : 'прогрев';
    document.getElementById('ml_sub').textContent =
      `Обновлено: ${fmtUtcAndMsk(ml.updated_at_utc)} · Окно 36ч (1с): ${Number(ml.n_1s_rows_window||0).toLocaleString()} строк · P(Y|X) закрыто: ${sb.total_settled||0} (в ожидании: ${sb.total_pending||0}, точность: ${aggAcc})`;
    document.getElementById('ml_body').innerHTML = (ml.signals || []).map(s => {
      const sigCls = s.hysteresis_signal === 'LONG' ? 'pill-l' : (s.hysteresis_signal === 'SHORT' ? 'pill-s' : '');
      const dr = s.drift || {};
      const drCls = dr.status === 'OK' ? 'pos' : (dr.status === 'WARN' ? 'amb' : 'neg');
      const gCls = s.gate_passed !== false ? 'pos' : 'amb';
      const basis = s.spot_perp_basis_bps != null ? (s.spot_perp_basis_bps>=0?'+':'') + Number(s.spot_perp_basis_bps).toFixed(2) : '—';
      const cf = s.conformal_90_bps || [0,0];
      const lsb = s.live_scoreboard || {};
      const lAcc = lsb.live_dir_acc_pct != null ? `${lsb.n_directional} / ${lsb.live_dir_acc_pct}%` : `${lsb.n_settled||0} / warm`;
      const cdSt = lsb.concept_drift_status || 'WARMING_UP';
      const cdCls = cdSt === 'HEALTHY' ? 'pos' : (cdSt === 'WARMING_UP' ? 'amb' : 'neg');
      return `<tr><td><b>${escHtml(s.slot)}</b></td><td class="${gCls}">${s.gate_passed !== false ? 'PASS' : 'LOW-N'}</td>` +
             `<td class="num">$${Number(s.spot_microprice).toLocaleString()}</td>` +
             `<td class="num">${escHtml(basis)}</td>` +
             `<td class="num"><b>${(Number(s.prob_up)*100).toFixed(1)}%</b></td>` +
             `<td class="num">[${escHtml(cf[0])}, +${escHtml(cf[1])}] bp</td>` +
             `<td class="${sigCls}">${escHtml(s.hysteresis_signal)}</td>` +
             `<td class="num">${Number(dr.median_ks||0).toFixed(3)}</td>` +
             `<td class="${drCls}"><b>${escHtml(dr.status||'—')}</b></td>` +
             `<td class="num">${escHtml(lAcc)}</td>` +
             `<td class="${cdCls}">${escHtml(cdSt)}</td>` +
             `<td class="num">${Number(s.holdout_auc).toFixed(3)} / ${Number(s.holdout_ece).toFixed(3)}</td></tr>`;
    }).join('');

    const sqList = ml.oi_squeeze_alerts || [];
    document.getElementById('sq_sub').textContent =
      `Активные аномалии перекоса и роста OI: ${sqList.length} из ${ml.oi_crowding_count || 0} пар`;
    document.getElementById('sq_body').innerHTML = (sqList.length ? sqList : [{symbol:'—', squeeze_status:'NO_EXTREME_SQUEEZE', squeeze_score:0, open_interest_usd:0, oi_chg_24h_pct:0, oi_zscore_7d:0, top_ls_ratio:1, global_ls_ratio:1, taker_buy_sell_ratio:1}]).map(r => {
      const aCls = String(r.squeeze_status).includes('SHORT') || r.squeeze_status==='BULL_FLOW' ? 'pos' : (String(r.squeeze_status).includes('LONG') || r.squeeze_status==='BEAR_FLOW' ? 'neg' : 'amb');
      return `<tr><td><b>${escHtml(r.symbol)}</b></td><td class="${aCls}"><b>${escHtml(r.squeeze_status)}</b></td>` +
             `<td class="num">${Number(r.squeeze_score||0).toFixed(2)}</td>` +
             `<td class="num">$${(Number(r.open_interest_usd||0)/1e6).toFixed(1)}M</td>` +
             `<td class="num">${escHtml(fmtPct(r.oi_chg_24h_pct||0))}</td>` +
             `<td class="num">${Number(r.oi_zscore_7d||0).toFixed(2)}&sigma;</td>` +
             `<td class="num">${Number(r.top_ls_ratio||1).toFixed(2)}</td>` +
             `<td class="num">${Number(r.global_ls_ratio||1).toFixed(2)}</td>` +
             `<td class="num">${Number(r.taker_buy_sell_ratio||1).toFixed(3)}</td></tr>`;
    }).join('');

    document.getElementById('oi_body').innerHTML = (ml.oi_crowding_top || []).map(r => {
      const stCls = r.squeeze_status === 'NORMAL' ? '' : 'amb';
      return `<tr><td><b>${escHtml(r.symbol)}</b></td>` +
             `<td class="num">$${(Number(r.open_interest_usd||0)/1e6).toFixed(1)}M</td>` +
             `<td class="num">${escHtml(fmtPct(r.oi_chg_24h_pct||0))}</td>` +
             `<td class="num">${Number(r.oi_zscore_7d||0).toFixed(2)}&sigma;</td>` +
             `<td class="num">${Number(r.top_ls_ratio||1).toFixed(2)}</td>` +
             `<td class="num">${Number(r.global_ls_ratio||1).toFixed(2)}</td>` +
             `<td class="num">${Number(r.taker_buy_sell_ratio||1).toFixed(3)}</td>` +
             `<td class="${stCls}">${escHtml(r.squeeze_status||'NORMAL')}</td></tr>`;
    }).join('');
  } catch (e) {
    document.getElementById('subtitle').textContent = 'Ошибка загрузки живого состояния: ' + e;
  }
}
refresh();
setInterval(refresh, 30000);
</script>
</body>
</html>
"""


def create_portfolio_web_app(
    state_dir: Path | None = None,
    daily_weights_dir: Path | None = None,
    experiments_dir: Path | None = None,
) -> FastAPI:
    sdir = state_dir if state_dir is not None else DEFAULT_STATE_DIR
    ddir = daily_weights_dir if daily_weights_dir is not None else DEFAULT_DAILY_WEIGHTS_DIR
    edir = experiments_dir if experiments_dir is not None else DEFAULT_EXPERIMENTS_DIR
    app = FastAPI(title="NeuCast Quant Terminal V5.2", docs_url=None, redoc_url=None)

    @app.middleware("http")
    async def _security_headers(request: Request, call_next: Any) -> Any:
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        return response

    @app.get("/health")
    def health() -> dict[str, Any]:
        st = _read_state(sdir)
        ml = _read_ml_state(sdir)
        sb = ml.get("live_scoreboard") or {}
        return {
            "status": "ok",
            "is_paper_only": True,
            "n_bars_processed": st.get("n_bars_processed", 0),
            "last_bar_ts": st.get("last_bar_ts"),
            "n_active_ml_bundles": ml.get("n_active_bundles", 0),
            "ml_settled_predictions": sb.get("total_settled", 0),
            "oi_symbols_tracked": ml.get("oi_crowding_count", 0),
            "daily_bundles_available": len(_list_daily_tickers(ddir)),
        }

    @app.get("/api/v52-status")
    def api_v52_status() -> dict[str, Any]:
        return _build_v52_status(sdir, edir)

    @app.get("/api/state")
    def api_state() -> dict[str, Any]:
        return _read_state(sdir)

    @app.get("/api/ledger")
    def api_ledger(limit: int = Query(default=200, ge=1, le=1000)) -> list[dict[str, Any]]:
        return _read_ledger(sdir, limit=limit)

    @app.get("/api/ml")
    def api_ml() -> dict[str, Any]:
        return _read_ml_state(sdir)

    @app.get("/api/arena")
    def api_arena() -> dict[str, Any]:
        return _read_arena_state(sdir)

    @app.get("/api/squeezes")
    def api_squeezes() -> list[dict[str, Any]]:
        return list(_read_ml_state(sdir).get("oi_squeeze_alerts") or [])

    @app.get("/api/scoreboard")
    def api_scoreboard() -> dict[str, Any]:
        return dict(_read_ml_state(sdir).get("live_scoreboard") or {})

    @app.get("/api/daily/tickers")
    def api_daily_tickers() -> list[dict[str, Any]]:
        return _list_daily_tickers(ddir)

    @app.get("/api/daily/forecast")
    def api_daily_forecast(
        ticker: str = Query(default="AAPL", max_length=20),
        days: int = Query(default=30, ge=5, le=60),
    ) -> dict[str, Any]:
        try:
            return forecast_daily_live(ticker, weights_root=ddir, days_ahead=days)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Forecast failed: {exc}") from exc

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> HTMLResponse:
        return HTMLResponse(_DASHBOARD_HTML)

    return app


app = create_portfolio_web_app()
