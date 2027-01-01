from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from fastapi.testclient import TestClient

from app.highfreq.multi_horizon_arena import (
    _settle_and_enqueue_forecasts,
    build_unified_arena_snapshot,
    format_arena_prometheus_metrics,
    format_arena_telegram_digest,
    load_arena_state,
    step_1h_crypto_swing,
)
from app.highfreq.portfolio_telegram_bot import build_command_reply
from app.highfreq.portfolio_web import create_portfolio_web_app


def test_1h_swing_causality_idempotency_and_forward_settlement(tmp_path: Path) -> None:
    arena_dir = tmp_path / "arena"
    arena_dir.mkdir(parents=True)
    st = load_arena_state(arena_dir)

    rng = np.random.default_rng(2026)
    syms = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT")
    base_open_ms = 1_766_400_000_000
    n_bars = 100

    # Pre-generate 100 1h candles (last candle index 99 is still in-flight at t_srv1!)
    series_by_sym: dict[str, list[list[Any]]] = {}
    for j, s in enumerate(syms):
        px = 100.0 * (j + 1) * np.exp(np.cumsum(rng.normal(0.0005, 0.008, size=n_bars)))
        kl = []
        for i in range(n_bars):
            o_ms = base_open_ms + i * 3_600_000
            c_ms = o_ms + 3_599_999
            vol = 1000.0 + 100.0 * (i % 5)
            tb = vol * 0.56
            kl.append([o_ms, str(px[i]), str(px[i]*1.004), str(px[i]*0.996), str(px[i]), str(vol), c_ms, "0", 100, str(tb)])
        series_by_sym[s] = kl

    # Tick 1: serverTime sits inside bar 98 (so bars 0..97 are strictly closed, 98..99 in-flight)
    srv_ms_1 = base_open_ms + 98 * 3_600_000 + 120_000

    def _mock_http_1(url: str) -> Any:
        if "/fapi/v1/time" in url:
            return {"serverTime": srv_ms_1}
        for s in syms:
            if f"symbol={s}" in url:
                return series_by_sym[s][:99]
        return []

    led1 = step_1h_crypto_swing(st, arena_dir, symbols=syms, http_get_json=_mock_http_1, sleep_sec=0.0)
    assert len(led1) == 1
    assert st["books"]["1h"]["n_bars_processed"] == 1
    assert len(st["books"]["1h"]["latest_forecasts"]) == len(syms)

    # Idempotency: re-running at the exact same serverTime produces ZERO new trades/mutations
    led_dup = step_1h_crypto_swing(st, arena_dir, symbols=syms, http_get_json=_mock_http_1, sleep_sec=0.0)
    assert led_dup == []
    assert st["books"]["1h"]["n_bars_processed"] == 1

    # Tick 2: 1 hour later -> bar 98 closes, settling Tick 1's 1h forecasts & marking PnL!
    srv_ms_2 = base_open_ms + 99 * 3_600_000 + 120_000

    def _mock_http_2(url: str) -> Any:
        if "/fapi/v1/time" in url:
            return {"serverTime": srv_ms_2}
        for s in syms:
            if f"symbol={s}" in url:
                return series_by_sym[s]
        return []

    led2 = step_1h_crypto_swing(st, arena_dir, symbols=syms, http_get_json=_mock_http_2, sleep_sec=0.0)
    assert len(led2) == 1
    assert st["books"]["1h"]["n_bars_processed"] == 2
    assert st["books"]["1h"]["live_accuracy"]["n_settled"] == len(syms)
    assert st["books"]["1h"]["live_accuracy"]["cov90_pct"] is not None


def test_unified_arena_snapshot_prometheus_web_and_telegram(tmp_path: Path) -> None:
    arena_dir = tmp_path / "arena"
    arena_dir.mkdir(parents=True)
    st = load_arena_state(arena_dir)

    # Seed & settle a 15m forecast
    acc = _settle_and_enqueue_forecasts(
        arena_dir,
        horizon="15m",
        observed_prices_by_key={("BTCUSDT", "1000"): 50000.0},
        new_forecasts=[{
            "symbol": "BTCUSDT",
            "bar_key": "1000",
            "target_key": "1900",
            "entry_price": 50000.0,
            "pred_ret_pct": 0.12,
            "lo90_ret_pct": -0.35,
            "hi90_ret_pct": 0.59,
        }],
    )
    assert acc["n_settled"] == 0
    acc2 = _settle_and_enqueue_forecasts(
        arena_dir,
        horizon="15m",
        observed_prices_by_key={("BTCUSDT", "1000"): 50000.0, ("BTCUSDT", "1900"): 50100.0},
        new_forecasts=[],
    )
    assert acc2["n_settled"] == 1
    assert acc2["dir_acc_pct"] == 100.0
    assert acc2["cov90_pct"] == 100.0

    st["books"]["15m"]["live_accuracy"] = acc2
    st["books"]["15m"]["latest_forecasts"] = [{
        "symbol": "BTCUSDT",
        "bar_key": "1900",
        "target_key": "2800",
        "entry_price": 50100.0,
        "prob_up": 0.58,
        "pred_ret_pct": 0.09,
        "lo90_ret_pct": -0.30,
        "hi90_ret_pct": 0.48,
        "target_price_p50": 50145.0,
        "position_weight": 0.30,
    }]

    snap = build_unified_arena_snapshot(st, paper_root=tmp_path)
    assert [h["horizon"] for h in snap["horizons_summary"]] == ["1m", "5m", "15m", "1h", "4h", "1d"]

    (arena_dir / "arena_state.json").write_text(__import__("json").dumps(snap), encoding="utf-8")

    prom = format_arena_prometheus_metrics(snap)
    assert 'neucast_arena_equity_usd{horizon="15m",tier="vip_maker"} 10000.0000' in prom
    assert 'neucast_arena_forecast_ret_pct{horizon="15m",symbol="BTCUSDT"} 0.0900' in prom
    assert 'neucast_arena_live_dir_acc_pct{horizon="15m"} 100.00' in prom

    tg = build_command_reply("/arena", state_dir=tmp_path)
    assert "Сводка симуляции NeuCast" in tg
    assert "15 мин" in tg
    assert "4 часа" in tg

    digest = format_arena_telegram_digest(snap)
    assert "Свежий взгляд на 15 мин" in digest

    web_app = create_portfolio_web_app(state_dir=tmp_path)
    client = TestClient(web_app)
    resp = client.get("/api/arena")
    assert resp.status_code == 200
    assert len(resp.json()["horizons_summary"]) == 6
    html_resp = client.get("/")
    assert html_resp.status_code == 200
    assert "Multi-Horizon Arena" in html_resp.text
