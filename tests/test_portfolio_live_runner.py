"""Unit tests for the live 4h paper-trading runner (SIM-ONLY, mocked REST)."""
from __future__ import annotations

import json
import urllib.parse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from app.highfreq.portfolio_live_runner import (
    format_prometheus_metrics,
    load_paper_state,
    run_once,
)


def _make_mock_binance_fetcher(
    symbols: tuple[str, ...],
    n_closed_bars: int = 420,
    include_inflight_bar: bool = True,
    seed: int = 21,
):
    """Return a deterministic mock HTTP JSON fetcher mimicking Binance Spot & Futures REST."""
    rng = np.random.default_rng(seed)
    step_ms = 4 * 3600 * 1000
    base_ms = int(pd.Timestamp("2026-10-01 00:00:00+00:00").value // 10**6)
    total_bars = n_closed_bars + (1 if include_inflight_bar else 0)
    # serverTime is 5 minutes after the close of bar (n_closed_bars - 1)
    server_time_ms = base_ms + n_closed_bars * step_ms + 300_000

    store: dict[str, dict[str, list[Any]]] = {}
    for j, sym in enumerate(symbols):
        rets = rng.normal(0.00015 * (1 if j % 2 == 0 else -1), 0.012 + 0.002 * j, size=total_bars)
        close = 100.0 * np.cumprod(1.0 + rets)
        open_p = np.concatenate([[100.0], close[:-1]])
        high = np.maximum(open_p, close) * 1.004
        low = np.minimum(open_p, close) * 0.996
        spot_close = close * (1.0 - 0.0002)

        fk = []
        sk = []
        fr = []
        for i in range(total_bars):
            ot = base_ms + i * step_ms
            ct = ot + step_ms - 1
            fk.append([ot, str(open_p[i]), str(high[i]), str(low[i]), str(close[i]), "5000.0", ct])
            sk.append([ot, str(open_p[i]), str(high[i]), str(low[i]), str(spot_close[i]), "4000.0", ct])
            if i % 2 == 0 and ot <= server_time_ms:
                rate = 0.0002 if j < 3 else -0.00005
                fr.append({"fundingTime": ot, "fundingRate": str(rate)})
        store[sym] = {"fk": fk, "sk": sk, "fr": fr}

    def fetch(url: str) -> Any:
        if "/fapi/v1/time" in url:
            return {"serverTime": server_time_ms}
        parsed = urllib.parse.urlparse(url)
        qs = urllib.parse.parse_qs(parsed.query)
        sym = qs["symbol"][0]
        if "/fapi/v1/klines" in url:
            return store[sym]["fk"]
        if "/api/v3/klines" in url:
            return store[sym]["sk"]
        if "/fapi/v1/fundingRate" in url:
            return store[sym]["fr"]
        raise AssertionError(f"Unexpected URL: {url}")

    return fetch, base_ms + (n_closed_bars - 1) * step_ms


def test_live_runner_drops_inflight_bar_and_is_idempotent(tmp_path: Path) -> None:
    syms = ("BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "ADAUSDT")
    fetcher, expected_last_ms = _make_mock_binance_fetcher(syms, n_closed_bars=420, include_inflight_bar=True)

    # First run initializes at the latest strictly CLOSED bar (ignoring the in-flight bar!)
    s1, e1 = run_once(tmp_path, symbols=syms, http_get_json=fetcher)
    assert len(e1) == 1
    assert s1.n_bars_processed == 1
    assert s1.is_paper_only is True
    assert pd.Timestamp(s1.last_bar_ts) == pd.Timestamp(expected_last_ms, unit="ms", tz="UTC")
    assert (tmp_path / "portfolio_paper_state.json").exists()
    assert (tmp_path / "portfolio_paper_ledger.jsonl").exists()
    assert (tmp_path / "portfolio_paper.prom").exists()

    # Re-running on the exact same closed bar MUST be a pure idempotent no-op!
    s2, e2 = run_once(tmp_path, symbols=syms, http_get_json=fetcher)
    assert e2 == []
    assert s2.n_bars_processed == 1
    assert s2.equity_retail_usd == pytest.approx(s1.equity_retail_usd)
    assert s2.equity_maker_usd == pytest.approx(s1.equity_maker_usd)
    assert len((tmp_path / "portfolio_paper_ledger.jsonl").read_text().splitlines()) == 1


def test_live_runner_advances_across_new_bars_and_survives_restart(tmp_path: Path) -> None:
    syms = ("BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "ADAUSDT")
    fetcher_t0, _ = _make_mock_binance_fetcher(syms, n_closed_bars=420, include_inflight_bar=False, seed=7)
    s0, e0 = run_once(tmp_path, symbols=syms, http_get_json=fetcher_t0)
    assert len(e0) == 1
    assert s0.gross_perp_leverage > 0.0
    assert s0.gross_spot_exposure > 0.0  # carry sleeve active on positive-funding coins

    # Advance exchange clock by 2 closed 4h bars (simulating missed cron + catch-up!)
    fetcher_t2, last_ms_t2 = _make_mock_binance_fetcher(syms, n_closed_bars=422, include_inflight_bar=True, seed=7)
    s2, e2 = run_once(tmp_path, symbols=syms, http_get_json=fetcher_t2)
    assert len(e2) == 2
    assert s2.n_bars_processed == 3
    assert pd.Timestamp(s2.last_bar_ts) == pd.Timestamp(last_ms_t2, unit="ms", tz="UTC")
    assert s2.equity_maker_usd >= s2.equity_retail_usd  # lower fees -> higher equity

    # Reload from disk (crash-restart check) and verify Prometheus textfile format
    reloaded = load_paper_state(tmp_path / "portfolio_paper_state.json")
    assert reloaded.n_bars_processed == 3
    assert reloaded.equity_retail_usd == pytest.approx(s2.equity_retail_usd)
    prom_text = format_prometheus_metrics(reloaded)
    assert 'neucast_portfolio_equity_usd{tier="retail_taker_5bp"}' in prom_text
    assert 'neucast_portfolio_bars_processed_total 3' in prom_text
    assert len((tmp_path / "portfolio_paper_ledger.jsonl").read_text().splitlines()) == 3
    # Verify JSONL lines are valid JSON
    for line in (tmp_path / "portfolio_paper_ledger.jsonl").read_text().splitlines():
        row = json.loads(line)
        assert "bar_ts" in row and "equity_retail_usd" in row


def test_telegram_notify_fires_only_on_new_bar_and_web_api_serves_state(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient
    from app.highfreq.portfolio_web import create_portfolio_web_app

    syms = ("BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "ADAUSDT")
    fetcher, _ = _make_mock_binance_fetcher(syms, n_closed_bars=420, include_inflight_bar=True, seed=9)
    sent: list[str] = []

    def fake_send(msg: str) -> bool:
        sent.append(msg)
        return True

    run_once(tmp_path, symbols=syms, notify_telegram=True, http_get_json=fetcher, telegram_sender=fake_send)
    assert len(sent) == 1
    assert "Портфель NeuCast" in sent[0]
    assert "Обычный тариф" in sent[0]
    assert "За последние 4 часа" in sent[0]

    # Second run on same closed bar must NOT spam Telegram!
    run_once(tmp_path, symbols=syms, notify_telegram=True, http_get_json=fetcher, telegram_sender=fake_send)
    assert len(sent) == 1

    # Verify read-only FastAPI live dashboard & JSON endpoints
    client = TestClient(create_portfolio_web_app(state_dir=tmp_path))
    assert client.get("/health").json()["n_bars_processed"] == 1
    st = client.get("/api/state").json()
    assert st["is_paper_only"] is True
    assert len(st["symbols"]) == 6
    led = client.get("/api/ledger?limit=10").json()
    assert len(led) == 1
    html = client.get("/").text
    assert "NeuCast Commercial Portfolio V4" in html


def test_telegram_report_includes_all_six_horizons_when_arena_exists(tmp_path: Path) -> None:
    from app.highfreq.portfolio_live_runner import format_telegram_report, load_arena_horizons_summary

    arena_dir = tmp_path / "arena"
    arena_dir.mkdir(parents=True, exist_ok=True)
    (arena_dir / "arena_state.json").write_text(
        json.dumps({
            "horizons_summary": [
                {"horizon": "1m", "equity_gross_usd": 10150.0, "return_retail_pct": -14.27, "return_mm_rebate_pct": 3.16},
                {"horizon": "5m", "equity_gross_usd": 10405.0, "return_retail_pct": -15.07, "return_mm_rebate_pct": 6.40},
                {"horizon": "15m", "equity_gross_usd": 10095.0, "return_retail_pct": -4.97, "return_mm_rebate_pct": 1.58},
                {"horizon": "1h", "equity_gross_usd": 10058.0, "return_retail_pct": 0.24, "return_maker_pct": 0.44},
                {"horizon": "4h", "equity_gross_usd": 10004.0, "return_retail_pct": -0.07, "return_maker_pct": -0.004},
                {"horizon": "1d", "equity_gross_usd": 9901.0, "return_retail_pct": -1.14, "return_maker_pct": -1.07},
            ]
        }),
        encoding="utf-8",
    )
    state = load_paper_state(tmp_path / "missing.json", initial_capital_usd=10_000.0)
    state.n_bars_processed = 35
    state.equity_retail_usd = 9_992.66
    state.equity_maker_usd = 9_999.63
    state.cum_gross_pnl_pct = 0.04
    entry = {
        "bar_ts": "2026-12-31T04:00:00+00:00",
        "net_retail_bps": 1.07,
        "net_maker_bps": 1.14,
        "funding_ret_bps": 0.80,
        "active_carry_coins": ["BTCUSDT", "ETHUSDT"],
    }
    v52_mock = {
        "retail_2x": {"n_bars_processed": 1, "equity_retail_usd": 10042.5, "return_gross_pct": 0.55, "return_retail_pct": 0.43, "effective_leverage": 2.0},
        "fund_3x": {"n_bars_processed": 1, "equity_fund_usd": 10088.0, "return_gross_pct": 0.85, "return_fund_pct": 0.88, "effective_leverage": 3.0},
    }
    msg = format_telegram_report(
        state,
        entry,
        arena_horizons=load_arena_horizons_summary(tmp_path),
        v52_summary=v52_mock,
    )
    assert "Горизонт 4ч" in msg
    assert "Без комиссии (0 б.п.)" in msg
    assert "Живые профили V5.2 Guarded" in msg
    assert "Розница 2×" in msg and "Фонд/VIP 3×" in msg
    assert "Срез по всем 6 горизонтам" in msg
    assert "0 б.п. <b>+4.05%</b>" in msg
    for marker in ("<b>1м</b>", "<b>5м</b>", "<b>15м</b>", "<b>1ч</b>", "<b>4ч</b>", "<b>1д</b>"):
        assert marker in msg
    assert len(msg) < 4096

    # Corrupt arena_state.json degrades safely to 4h-only report without raising
    (arena_dir / "arena_state.json").write_text("{corrupt", encoding="utf-8")
    assert load_arena_horizons_summary(tmp_path) == []
    fallback = format_telegram_report(state, entry, arena_horizons=load_arena_horizons_summary(tmp_path))
    assert "Горизонт 4ч" in fallback
    assert "Срез по всем 6 горизонтам" not in fallback


def test_run_once_updates_v52_parallel_tracks_idempotently(tmp_path: Path) -> None:
    from app.highfreq.portfolio_live_runner import load_v52_live_summary

    syms = ("BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT", "ADAUSDT")
    fetcher, _ = _make_mock_binance_fetcher(syms, n_closed_bars=420, include_inflight_bar=True, seed=11)
    run_once(tmp_path, symbols=syms, http_get_json=fetcher)
    v52 = load_v52_live_summary(tmp_path)
    assert v52 is not None
    assert v52["is_paper_only"] is True
    assert v52["retail_2x"]["n_bars_processed"] == 1
    assert v52["fund_3x"]["n_bars_processed"] == 1
    assert v52["retail_2x"]["n_liquidations"] == 0
    assert v52["fund_3x"]["n_liquidations"] == 0
    # Repeat tick on same bar must be strictly idempotent for V5.2 tracks too
    run_once(tmp_path, symbols=syms, http_get_json=fetcher)
    v52_again = load_v52_live_summary(tmp_path)
    assert v52_again is not None
    assert v52_again["retail_2x"]["n_bars_processed"] == 1
    assert v52_again["fund_3x"]["n_bars_processed"] == 1
