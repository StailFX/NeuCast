"""Conservative OHLC envelope for the 4h SIM-only cross account."""
import json

import pandas as pd
import pytest

from app.highfreq import portfolio_live_runner as runner
from app.highfreq.high_leverage_futures import (
    compute_v5_cross_10x_from_ledger,
    format_high_leverage_prometheus_metrics,
    format_high_leverage_telegram_report,
)


def _ledger_step(monkeypatch, *, carry=0, perp=1, low=89, high=104, gap=False):
    idx = pd.date_range("2026-01-01", periods=2, freq="8h" if gap else "4h", tz="UTC")
    state = runner.PortfolioPaperState(
        last_bar_ts=idx[0].isoformat(), w_perp={"A": perp}, w_carry={"A": carry},
    )
    df = pd.DataFrame({
        "open": 100, "close": 100, "low": low, "high": high, "funding_at_close": 0.001,
        "spot_open": 100, "spot_close": 100, "spot_low": 97, "spot_high": 102,
        "fut_ret_bar": 0, "spot_ret_bar": 0,
    }, index=idx)
    monkeypatch.setattr(runner, "_compute_target_signals_at_bar", lambda *_: ({"A": 0},) * 5)
    _, entries = runner.step_paper_portfolio(state, {"A": df}, idx)
    return entries[0]


def _summary(tmp_path, rows):
    (tmp_path / "portfolio_paper_ledger.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8",
    )
    return compute_v5_cross_10x_from_ledger(tmp_path)


def test_recovery_after_wick_does_not_revive_stress_account(monkeypatch, tmp_path):
    row = _ledger_step(monkeypatch)
    assert row["cross_stress_loss_bps"] == pytest.approx(1110)  # low + adverse funding
    assert row["cross_stress_gross"] == pytest.approx(1.04)
    result = _summary(tmp_path, [row, {"net_maker_bps": 50, "net_retail_bps": 48}])
    assert result["equity_maker_usd"] > 0
    assert result["stress_equity_usd"] == 0
    assert result["stress_max_dd_pct"] == -100
    assert result["stress_liquidated"] is True
    assert result["stress_covered_bars"] == 1
    assert result["stress_unknown_bars"] == 1
    assert result["n_trades_closed"] == 0
    assert 'neucast_hl_cross_stress_equity_usd 0.00' in format_high_leverage_prometheus_metrics([result])
    assert "свечей: 2" in format_high_leverage_telegram_report([result])


def test_net_carry_short_uses_high_and_spot_low(monkeypatch, tmp_path):
    # Existing net perp -0.5 and spot +0.75. Do not credit favorable funding.
    row = _ledger_step(monkeypatch, perp=0.25, carry=0.75)
    assert row["cross_stress_loss_bps"] == pytest.approx(425)
    assert row["cross_stress_gross"] == pytest.approx(0.52)
    result = _summary(tmp_path, [row])
    assert result["stress_max_dd_pct"] == pytest.approx(-42.5)
    assert result["stress_equity_usd"] == result["equity_maker_usd"]


@pytest.mark.parametrize("kwargs", [{"gap": True}, {"low": float("nan")}, {"high": 90}])
def test_bad_or_missing_range_explicitly_unknown(monkeypatch, tmp_path, kwargs):
    row = _ledger_step(monkeypatch, **kwargs)
    assert row["cross_stress_loss_bps"] is None
    result = _summary(tmp_path, [row, {"net_maker_bps": 0, "net_retail_bps": 0}])
    assert result["stress_unknown_bars"] == 2
    assert result["stress_covered_bars"] == 0


def test_close_breach_no_artificial_floor_and_independent_fees(tmp_path):
    result = _summary(tmp_path, [
        {"net_maker_bps": -940, "net_retail_bps": -960},
        {"net_maker_bps": 100, "net_retail_bps": 100},
    ])
    assert result["equity_maker_usd"] > 0
    assert result["equity_retail_usd"] == 0
    result = _summary(tmp_path, [{"net_maker_bps": -960, "net_retail_bps": -990}] * 2)
    assert result["equity_usd"] == result["stress_equity_usd"] == 0
    assert result["n_liquidations"] == 1
    assert result["n_active_positions"] == 0
    assert result["effective_leverage"] == 0


def test_closed_spot_ranges_reach_ledger_for_held_carry(monkeypatch):
    span = 4 * 3_600_000

    def fetch(url):
        if "/time" in url:
            return {"serverTime": 200 * span}
        if "/fundingRate" in url:
            return []
        low = 97 if "/api/v3/" in url else 89
        return [[n * span, 100, 104, low, 100, 10, (n + 1) * span - 1] for n in range(201)]

    aligned, idx, _ = runner.fetch_live_universe_4h(["A"], http_get_json=fetch, sleep_sec=0)
    assert len(idx) == 200
    state = runner.PortfolioPaperState(
        last_bar_ts=idx[-2].isoformat(), w_perp={"A": 0.25}, w_carry={"A": 0.75},
    )
    monkeypatch.setattr(runner, "_compute_target_signals_at_bar", lambda *_: ({"A": 0},) * 5)
    _, entries = runner.step_paper_portfolio(state, aligned, idx)
    assert entries[-1]["cross_stress_loss_bps"] == pytest.approx(425)
