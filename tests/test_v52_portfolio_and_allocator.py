"""Offline regression fixtures for V5.2 paper trading."""

import gzip
import json
from dataclasses import replace

import numpy as np
import pytest

from app.highfreq import high_leverage_futures as hl
from app.highfreq import meta_allocator as meta
from app.highfreq import portfolio_engine as engine
from app.highfreq import portfolio_live_runner as paper
from app.highfreq import sniper_v2
from tests.test_portfolio_engine import _synthetic_universe
from tests.test_portfolio_live_runner import _make_mock_binance_fetcher
from tests.test_sniper_v2 import T, signal, tick


def test_settlements(tmp_path):
    step = 14400000
    payload = {
        "symbols": {
            "BTCUSDT": {
                "fut_4h": [[i * step, 1, 1, 1, 1, 1, 1, 1, 1] for i in range(3)],
                "spot_4h": [[i * step, 1, 1] for i in range(3)],
                "funding": [[i * step, i / 10000] for i in range(4)],
            }
        }
    }
    path = tmp_path / "data.gz"
    path.write_bytes(gzip.compress(json.dumps(payload).encode()))
    frames, _, _ = engine.load_universe_from_json_gz(path)
    assert list(frames["BTCUSDT"].funding_obs) == [0.0001, 0.0002, 0.0003]
    assert list(frames["BTCUSDT"].funding_next) == [0.0002, 0.0003, 0]


@pytest.mark.parametrize("cap", [0, -1, float("inf"), float("nan")])
def test_bad_cap(cap):
    with pytest.raises(ValueError):
        engine.PortfolioEngineConfig(max_symbol_weight=cap)


def test_presets_and_caps():
    frames, idx = _synthetic_universe()
    for j, d in enumerate(frames.values()):
        d["qvol"] = d.vol * d.close * (j + 1)
        d["taker_buy_base"] = d.vol * 0.52
    for cfg in (engine.PORTFOLIO_V52_PURE_PERP_CONFIG, engine.PORTFOLIO_V52_FULL_MAKER_CONFIG):
        inv = engine.verify_portfolio_prefix_invariance(frames, idx, config=cfg)
        assert inv["passed"] and inv["max_diff_w_perp"] == inv["max_diff_w_carry"] == 0
        sim = engine.run_multi_sleeve_portfolio(frames, idx, config=cfg)
        assert 0 < np.abs(sim["w_perp"]).max() <= 0.06
        assert np.abs(sim["w_perp_target"]).max() == 0.06
        assert np.any(sim["w_carry"]) == bool(cfg.w_carry)


def test_paper_parity(monkeypatch):
    syms = ("BTCUSDT", "ETHUSDT", "FOOUSDT", "ZECUSDT")
    fetch, _ = _make_mock_binance_fetcher(syms)

    def mock(url):
        data = fetch(url)
        if "/fapi/v1/klines" in url and "ZEC" not in url:
            return [r + [1e7, 0, 3500] for r in data]
        return data

    frames, idx, _ = paper.fetch_live_universe_4h(syms, http_get_json=mock, sleep_sec=0)
    assert frames["BTCUSDT"].qvol.iloc[0] == 1e7
    assert frames["BTCUSDT"].taker_buy_base.iloc[0] == 3500
    assert frames["ZECUSDT"].qvol.iloc[0] == 0
    assert frames["BTCUSDT"].funding_next.iloc[0] == frames["BTCUSDT"].funding_obs.iloc[1] == 0.0002
    cfg = replace(engine.PORTFOLIO_V52_PURE_PERP_CONFIG, crowding_gate_q0=-1, crowding_gate_q1=0)
    sim = engine.run_multi_sleeve_portfolio(frames, idx, config=cfg)
    ungated = engine.run_multi_sleeve_portfolio(frames, idx, config=replace(cfg, use_4h_crowding_gate=False))
    assert np.any(sim["w_cta_aim"] != ungated["w_cta_aim"])
    state = paper.PortfolioPaperState(
        last_bar_ts=idx[-3].isoformat(), w_perp=dict(zip(sorted(syms), sim["w_perp"][-3]))
    )
    from app.highfreq import portfolio_v5_risk as risk

    gp = risk.matrix_garleanu_pedersen_step

    def spy(*args, **kw):
        assert kw["omega_illiquidity_mult"] > 0
        assert kw["illiquidity_ratio"][-1] > 0
        return gp(*args, **kw)

    monkeypatch.setattr(risk, "matrix_garleanu_pedersen_step", spy)
    state, rows = paper.step_paper_portfolio(state, frames, idx, config=cfg)
    np.testing.assert_allclose(list(state.w_perp.values()), sim["w_perp"][-1], atol=1e-14)
    row = rows[-1]
    assert row["perp_gross_bps"] == pytest.approx(sim["gross_returns"][-2] * 1e4)
    assert row["gross_perp_leverage"] == pytest.approx(abs(sim["w_perp"][-2]).sum())
    assert row["carry_gross_bps"] == row["gross_carry_leverage"] == 0
    assert row["real_stress_loss_bps"] >= row["sync_stress_loss_bps"] >= 0
    assert row["net_retail_real_bps"] <= row["net_maker_real_bps"]
    assert row["net_config_bps"] == row["net_retail_real_bps"]


def test_cross_caps_and_independent_accounts():
    cfg = hl.V52_AGGRESSIVE_FUND_3X
    for cap in (-1, 1.1, float("nan")):
        with pytest.raises(ValueError):
            replace(cfg, carry_leverage_cap=cap)
    row = dict(perp_gross_bps=100, carry_gross_bps=50, gross_perp_leverage=1, gross_carry_leverage=0.4)
    replay = hl.compute_guarded_v52_cross_from_ledger
    assert replay([row], cfg)["equity_fund_usd"] == pytest.approx(10350)
    assert replay([row], hl.V52_CONSERVATIVE_RETAIL_2X)["equity_retail_usd"] == pytest.approx(10200)
    assert replay([dict(row, gross_perp_leverage=4)], cfg)["equity_maker_usd"] == pytest.approx(10150)
    result = replay([dict(row, perp_gross_bps=-390, turnover_perp=20), row], cfg)
    accounts = result["accounts"]
    assert (
        accounts["retail"]["effective_leverage"]
        < accounts["maker"]["effective_leverage"]
        < accounts["fund"]["effective_leverage"]
    )


def test_guard_stress_and_kill():
    cfg = hl.V52_CONSERVATIVE_RETAIL_2X
    replay = hl.compute_guarded_v52_cross_from_ledger
    row = dict(perp_gross_bps=-800, gross_perp_leverage=1, carry_gross_bps=0)
    res = replay([row, dict(row, perp_gross_bps=5000)], cfg)
    assert res["equity_retail_usd"] == pytest.approx(8400)
    assert res["kill_switch_active"] and res["effective_leverage"] == 0
    wick = dict(row, perp_gross_bps=0, real_stress_loss_bps=4870, sync_stress_loss_bps=50, tiered_mmr_req=0.015)
    assert replay([wick], cfg)["n_liquidations"] == 1
    assert replay([wick], replace(cfg, use_tiered_mmr=False))["n_liquidations"] == 0


def test_modes_and_pending(monkeypatch):
    state = {}
    monkeypatch.delenv("NEUCAST_SNIPER_MODE", raising=False)
    assert sniper_v2.sniper_entries_enabled()
    sniper_v2.step_sniper(state, [signal()], [])
    for mode in ("disabled", "shadow_only"):
        monkeypatch.setenv("NEUCAST_SNIPER_MODE", mode)
        assert not sniper_v2.sniper_entries_enabled()
        assert not sniper_v2.step_sniper(state, [], [tick(11)])
        assert not state["pending"]
    monkeypatch.setenv("NEUCAST_SNIPER_MODE", "typo")
    with pytest.raises(ValueError):
        sniper_v2.sniper_entries_enabled()


@pytest.mark.parametrize(
    ("price", "reason"), [(99, "STOP_LOSS"), (104, "TAKE_PROFIT"), (90, "LIQUIDATED"), (100, "TIME_EXIT")]
)
def test_wind_down(price, reason):
    state = {}
    assert sniper_v2.step_sniper(state, [signal()], [tick(11)])
    ticks = [tick(i, price) for i in range(12, 5413, 15)]
    events = sniper_v2.step_sniper(state, [signal(close_sec=T + 1)], ticks, allow_new_entries=False)
    assert {e["exit_reason"] for e in events} == {reason}
    assert all(b["rejects"]["disabled"] == 1 and not b["open_positions"] for b in state["bots"].values())


def test_allocator():
    from app.highfreq.meta_allocator import (
        MultiHorizonRiskAllocator,
        RETAIL_ALLOCATOR_PROFILE,
        FUND_VIP_ALLOCATOR_PROFILE,
    )

    for profile in (RETAIL_ALLOCATOR_PROFILE, FUND_VIP_ALLOCATOR_PROFILE):
        a = MultiHorizonRiskAllocator(profile)
        assert a.is_paper_only and sum(profile.weights.values()) == pytest.approx(1)
        assert a.evaluate_bar(0, 100, {}).level == "L0"
        for i, dd in enumerate(profile.ladder):
            directive = a.evaluate_bar(i + 1, 100 - dd, {})
            assert directive.level == ("L1", "L2", "L3_KILL")[i]
        assert a.evaluate_bar(4, 101, {}).kill_switch_active
        with pytest.raises(ValueError):
            a.reset_kill_switch(" ")
        a.reset_kill_switch("reviewed")
        assert not a.evaluate_bar(5, 101, {}, cross_margin_ratio=0.35).kill_switch_active
        assert a.evaluate_bar(6, 101, {}, cross_margin_ratio=0.351).kill_switch_active
        metrics = a.format_prometheus_metrics()
        for name in ("level", "kill_switch", "leverage_mult", "sleeve_halted"):
            assert f"# TYPE neucast_allocator_{name} gauge" in metrics
    a = MultiHorizonRiskAllocator(RETAIL_ALLOCATOR_PROFILE)
    assert a.evaluate_bar(0, 100, {"perp_1h": 10}, futures_fee_bps=4).carry_leverage_cap == 0
    assert "perp_1h" in a.evaluate_bar(1, 100, {"perp_1h": 9.7}).halted_sleeves
    assert "perp_1h" in a.evaluate_bar(2, 100, {"perp_1h": 10}).halted_sleeves
    assert "perp_1h" not in a.evaluate_bar(86400, 100, {"perp_1h": 10}).halted_sleeves
    assert a.clamp_symbol_notional("X", -500, 1000, leverage=2) == -120
    assert a.clamp_symbol_notional("X", 500, 1000, adv_4h_usd=1000) == 10
    assert a.clamp_symbol_notional("X", -500, 1000, oi_usd=1000) == -20
    assert a.clamp_symbol_notional("X", 1, 1000) == 1


@pytest.mark.parametrize(
    "bad",
    [
        {"n_liquidations": 1},
        {"sync_stress_dd": -15.001},
        {"bear_holdout_sharpe": 1.49},
        {"plus_5bp_slip_cagr": 0},
        {"sync_stress_dd": float("nan")},
    ],
)
def test_oos_gate(bad):
    from tools.eval_high_leverage_futures_oos import v52_deployment_eligibility_gate as gate

    metrics = dict(n_liquidations=0, sync_stress_dd=-15, bear_holdout_sharpe=1.5, plus_5bp_slip_cagr=0.1)
    assert gate(hl.V52_CONSERVATIVE_RETAIL_2X, **metrics)["deployment_eligible"]
    assert not gate(hl.V52_CONSERVATIVE_RETAIL_2X, **(metrics | bad))["deployment_eligible"]
    assert gate(hl.V52_AGGRESSIVE_FUND_3X, **(metrics | {"sync_stress_dd": -20}))["deployment_eligible"]


def test_held_carry_stress_and_fees():
    syms = ("BTCUSDT", "POWRUSDT", "ETHUSDT")
    fetch, _ = _make_mock_binance_fetcher(syms)
    data, idx, _ = paper.fetch_live_universe_4h(syms, http_get_json=fetch, sleep_sec=0)
    cfg = replace(
        engine.PORTFOLIO_V52_FULL_MAKER_CONFIG, carry_enter_ann_pct=1e6, carry_emergency_exit_ann_pct=1e6
    )
    state = paper.PortfolioPaperState(last_bar_ts=idx[-2].isoformat(), w_carry={"BTCUSDT": 0.2})
    state, rows = paper.step_paper_portfolio(state, data, idx, config=cfg)
    row = rows[0]
    assert row["gross_carry_leverage"] == 0.2
    assert row["carry_mmr_req"] == pytest.approx(0.001)
    assert row["carry_stress_loss_bps"] == row["sync_stress_loss_bps"] == 10
    assert row["carry_gross_bps"] == pytest.approx(row["gross_ret_bps"], abs=0.00005)
    assert row["net_config_bps"] == row["net_maker_real_bps"]
    assert row["net_retail_real_bps"] == pytest.approx(
        row["carry_gross_bps"] - 3 - 5 * row["turnover_perp"], abs=1e-5
    )
    assert row["equity_config_usd"] == pytest.approx(10000 + row["net_config_bps"])


def test_stress_scenarios():
    stress = engine.portfolio_stress(
        ["BTCUSDT", "POWRUSDT", "MID", "OTHER"],
        np.array([0.3, -0.2, 0.2, -0.1]),
        np.zeros(4),
        np.full(4, -0.1),
        np.full(4, 0.1),
    )
    assert stress["tiered_mmr_req"] == pytest.approx(0.0075)
    assert stress["sync_stress_loss_bps"] == pytest.approx(200)
    assert stress["real_stress_loss_bps"] == pytest.approx(700)
    assert stress["active_indep_stress_loss_bps"] == pytest.approx(800)


def test_vol_cap_and_stress_isolation():
    cfg = hl.V52_AGGRESSIVE_FUND_3X
    replay = hl.compute_guarded_v52_cross_from_ledger
    row = dict(
        perp_gross_bps=100,
        carry_gross_bps=100,
        gross_perp_leverage=1,
        gross_carry_leverage=2,
        rv14_ann=0.84,
        carry_stress_loss_bps=100,
        sync_stress_loss_bps=200,
    )
    result = replay([row], cfg)
    assert result["equity_usd"] == pytest.approx(10100)
    assert result["effective_leverage"] == pytest.approx(0.5)
    assert result["sync_stress_dd"] == pytest.approx(-1)
    with pytest.raises(ValueError):
        replay([dict(row, real_stress_loss_bps=None)], cfg)


def test_allocator_vol_and_fund_halt():
    from app.highfreq.meta_allocator import MultiHorizonRiskAllocator, FUND_VIP_ALLOCATOR_PROFILE

    a = MultiHorizonRiskAllocator(FUND_VIP_ALLOCATOR_PROFILE)
    first = a.evaluate_bar(1, 100, {"hft_1m": 15, "v52_4h": 70}, realized_vol_ann=0.28, futures_fee_bps=2)
    assert first.perp_leverage_mult == pytest.approx(0.5)
    assert first.carry_leverage_cap == 1
    assert first.sleeve_multipliers["sniper"] == first.sleeve_multipliers["hft_5m"] == 0
    stopped = a.evaluate_bar(2, 98, {"hft_1m": 14, "v52_4h": 66})
    assert {"hft_1m", "v52_4h"} <= stopped.halted_sleeves
    assert stopped.carry_leverage_cap == stopped.perp_leverage_mult == 0
    next_day = a.evaluate_bar(86401, 87.5, {"hft_1m": 5, "v52_4h": 66})
    assert next_day.level == "L1" and next_day.perp_leverage_mult == pytest.approx(0.75)
    assert next_day.sleeve_multipliers["hft_1m"] * 0.15 * 87.5 == pytest.approx(5)
    assert a.evaluate_bar(86402, 85, {}).sleeve_multipliers["perp_1h"] == 0
    with pytest.raises(ValueError):
        a.evaluate_bar(0, 100, {})


def test_disabled_funding_and_no_pending_replay(monkeypatch):
    state = {}
    sniper_v2.step_sniper(state, [signal()], [tick(11, next_funding_ms=(T + 12) * 1000)])
    monkeypatch.setenv("NEUCAST_SNIPER_MODE", "shadow_only")
    closes = sniper_v2.step_sniper(state, [], [tick(12, mark_price=100.25), tick(13, 101.5)])
    assert len(closes) == 2
    for event in closes:
        assert event["funding_usd"] == pytest.approx(
            -event["notional_usd"] / event["entry_price"] * 100.25 * 0.0001
        )
    pending = {}
    assert not sniper_v2.step_sniper(pending, [signal()], [tick(11)])
    monkeypatch.setenv("NEUCAST_SNIPER_MODE", "legacy")
    assert not sniper_v2.step_sniper(pending, [signal()], [tick(12)])


def test_neutral_cap_and_post_gp_outliers():
    cfg = replace(engine.PORTFOLIO_V52_PURE_PERP_CONFIG, use_matrix_gp=False, gp_phi=1, gp_deadzone=0)
    weights = np.array([0.3, -0.2, -0.1])
    clipped = engine._step_perp(np.zeros(3), weights, cfg, None, np.ones(3))
    assert np.abs(clipped).max() <= 0.06
    np.testing.assert_allclose(clipped, weights * 0.2)
    assert abs(clipped.sum()) < 1e-14


def test_archive_ledger_uses_next_bar_and_real_exposure():
    from tools.eval_high_leverage_futures_oos import _portfolio_ledger

    data, idx = _synthetic_universe(n_bars=100)
    sim = engine.run_multi_sleeve_portfolio(data, idx, config=engine.PORTFOLIO_V52_FULL_MAKER_CONFIG)
    rows = _portfolio_ledger(data, sim)
    assert len(rows) == len(idx) - 1
    assert rows[-1]["gross_perp_leverage"] == pytest.approx(abs(sim["w_perp"][-2]).sum())
    assert rows[-1]["gross_carry_leverage"] == pytest.approx(abs(sim["w_carry"][-2]).sum())
    assert rows[-1]["perp_gross_bps"] + rows[-1]["carry_gross_bps"] == pytest.approx(
        sim["gross_returns"][-2] * 1e4
    )
    for frame in data.values():
        frame.iloc[-1, frame.columns.get_loc("high")] *= 10
        frame.iloc[-1, frame.columns.get_loc("low")] /= 10
    stressed = _portfolio_ledger(data, sim)
    assert stressed[:-1] == rows[:-1]
    assert stressed[-1]["real_stress_loss_bps"] > rows[-1]["real_stress_loss_bps"]


def test_trailing_volatility_cannot_see_current_outcome():
    cfg = hl.V52_CONSERVATIVE_RETAIL_2X
    rows = [dict(perp_gross_bps=(-1) ** i * 80, gross_perp_leverage=1) for i in range(19)]
    replay = hl.compute_guarded_v52_cross_from_ledger
    lev = replay(rows, cfg)["effective_leverage"]
    assert 0 < lev < cfg.base_leverage
    rows[-1]["perp_gross_bps"] = 900
    assert replay(rows, cfg)["effective_leverage"] == lev


@pytest.mark.parametrize(
    ("profile", "fee", "expected"),
    [
        (meta.FUND_VIP_ALLOCATOR_PROFILE, 3.99, 1.0),
        (meta.FUND_VIP_ALLOCATOR_PROFILE, 4.0, 0.0),
        (meta.FUND_VIP_ALLOCATOR_PROFILE, 5.0, 0.0),
        (meta.RETAIL_ALLOCATOR_PROFILE, 2.0, 0.0),
    ],
)
def test_carry_requires_profile_and_fee_approval(profile, fee, expected):
    allocator = meta.MultiHorizonRiskAllocator(profile)
    assert allocator.evaluate_bar(0, 100, {}, futures_fee_bps=fee).carry_leverage_cap == expected


@pytest.mark.parametrize("invalid", [False, 1, None])
def test_allocator_cannot_leave_paper_mode(invalid):
    message = "MultiHorizonRiskAllocator is strictly SIM/paper-only"
    with pytest.raises(ValueError, match=message):
        meta.MultiHorizonRiskAllocator(is_paper_only=invalid)
    allocator = meta.MultiHorizonRiskAllocator(is_paper_only=True)
    with pytest.raises(ValueError, match=message):
        allocator.is_paper_only = invalid
    assert allocator.is_paper_only is meta.MultiHorizonRiskAllocator.is_paper_only is True


def test_boolean_symbol_weight_rejected():
    with pytest.raises(ValueError):
        engine.PortfolioEngineConfig(max_symbol_weight=True)


@pytest.mark.parametrize(
    "key",
    [
        "base_leverage",
        "carry_leverage_cap",
        "cppi_dd_start_pct",
        "cppi_dd_end_pct",
        "lev_floor",
        "vol_target_ann",
        "max_gross_notional",
        "hard_kill_dd_pct",
    ],
)
def test_guarded_config_rejects_boolean(key):
    with pytest.raises(ValueError):
        replace(hl.V52_AGGRESSIVE_FUND_3X, **{key: True})


@pytest.mark.parametrize("key", ["initial_capital_usd", "extra_slip_bps"])
def test_replay_rejects_boolean_parameter(key):
    with pytest.raises(ValueError):
        hl.compute_guarded_v52_cross_from_ledger([], hl.V52_CONSERVATIVE_RETAIL_2X, **{key: True})


@pytest.mark.parametrize(
    "key",
    [
        "perp_gross_bps",
        "carry_gross_bps",
        "gross_perp_leverage",
        "gross_carry_leverage",
        "rv14_ann",
        "tiered_mmr_req",
        "carry_mmr_req",
        "turnover_perp",
        "turnover_carry",
        "carry_stress_loss_bps",
        "sync_stress_loss_bps",
        "real_stress_loss_bps",
    ],
)
def test_replay_rejects_boolean_field(key):
    row = {"perp_gross_bps": 50, "gross_perp_leverage": 1, key: False}
    with pytest.raises(ValueError):
        hl.compute_guarded_v52_cross_from_ledger([row], hl.V52_AGGRESSIVE_FUND_3X)


@pytest.mark.parametrize(
    "bad",
    [
        {"weights": {"v52_4h": True}},
        {"ladder": (True, 12, 15)},
        {"max_portfolio_dd_pct": True},
        {"base_leverage": True},
        {"base_leverage": 0},
        {"base_leverage": float("inf")},
        {"vol_target_ann": False},
        {"vol_target_ann": 0},
        {"vol_target_ann": float("nan")},
        {"floor_leverage": True},
        {"floor_leverage": -1},
        {"floor_leverage": 2.1},
        {"daily_sleeve_loss_caps": {"v52_4h": False}},
        {"daily_sleeve_loss_caps": {"v52_4h": -0.1}},
        {"daily_sleeve_loss_caps": {"v52_4h": float("inf")}},
    ],
)
def test_allocator_profile_invalid_numbers(bad):
    with pytest.raises(ValueError):
        replace(meta.RETAIL_ALLOCATOR_PROFILE, **bad)


@pytest.mark.parametrize(
    "bad",
    [
        {"utc_ts_sec": True},
        {"total_equity_usd": True},
        {"sleeve_equities": {"v52_4h": False}},
        {"realized_vol_ann": False},
        {"futures_fee_bps": True},
        {"cross_margin_ratio": True},
    ],
)
def test_allocator_bar_rejects_boolean(bad):
    allocator = meta.MultiHorizonRiskAllocator()
    args = dict(utc_ts_sec=1, total_equity_usd=100, sleeve_equities={})
    with pytest.raises(ValueError):
        allocator.evaluate_bar(**(args | bad))
    assert allocator.evaluate_bar(0, 100, {}).level == "L0"


@pytest.mark.parametrize(
    "key", ["target_notional_usd", "equity_usd", "adv_4h_usd", "oi_usd", "max_symbol_weight", "leverage"]
)
def test_notional_rejects_boolean(key):
    args = dict(target_notional_usd=10, equity_usd=100)
    args[key] = True
    with pytest.raises(ValueError):
        meta.MultiHorizonRiskAllocator.clamp_symbol_notional("X", **args)


def test_unheld_corrupt_wick_does_not_change_held_stress():
    syms = ("BTCUSDT", "ETHUSDT", "ZECUSDT")
    fetch, _ = _make_mock_binance_fetcher(syms)
    data, idx, _ = paper.fetch_live_universe_4h(syms, http_get_json=fetch, sleep_sec=0)

    def stress():
        state = paper.PortfolioPaperState(last_bar_ts=idx[-2].isoformat(), w_perp={"BTCUSDT": 0.05})
        _, rows = paper.step_paper_portfolio(state, data, idx, config=engine.PORTFOLIO_V52_PURE_PERP_CONFIG)
        return rows[0]["sync_stress_loss_bps"], rows[0]["real_stress_loss_bps"]

    expected = stress()
    assert expected[0] > 0
    data["ZECUSDT"].loc[idx[-1], ["low", "high"]] = np.nan
    assert stress() == expected


def test_invalid_mode_rejected_during_wind_down(monkeypatch):
    monkeypatch.setenv("NEUCAST_SNIPER_MODE", "typo")
    state = {}
    with pytest.raises(ValueError, match="NEUCAST_SNIPER_MODE"):
        sniper_v2.step_sniper(state, [], [], allow_new_entries=False)
    assert state == {}
