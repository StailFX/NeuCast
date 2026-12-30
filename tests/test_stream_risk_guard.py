import math
import re
from copy import deepcopy
from dataclasses import FrozenInstanceError, fields

import pytest

from app.highfreq.stream.risk_guard import PreTradeRiskGuard, RiskLimits

BTC = ("BTCUSDT", "1m")
ETH = ("ETHUSDT", "1m")
CLOSE = 1_798_626_840
NOW = CLOSE * 1000
MIDNIGHT = (NOW // 86_400_000 + 1) * 86_400_000


def order(guard, offset=0, units=1.0, **changes):
    args = dict(symbol=BTC[0], horizon=BTC[1], close_sec=CLOSE + offset, now_ms=NOW,
                target_units=units, mid_price=1000.0, quote_age_ms=0, spread_bps=1, equity_usd=10_000)
    return guard.evaluate(**{**args, **changes})


@pytest.mark.parametrize("field", [field.name for field in fields(RiskLimits)])
@pytest.mark.parametrize("bad", [True, 0, -1, float("nan"), float("inf"), "100"])
def test_limits_must_be_positive_finite_numbers(field, bad):
    with pytest.raises(ValueError):
        RiskLimits(**{field: bad})


def test_dry_run_only_and_immutable_limits():
    assert PreTradeRiskGuard().is_dry_run_only is True
    with pytest.raises(ValueError, match="^Live order routing is prohibited outside Gate G6$"):
        PreTradeRiskGuard(is_dry_run_only=False)
    with pytest.raises(FrozenInstanceError):
        RiskLimits().max_orders_per_10s = 0
    with pytest.raises(ValueError):
        RiskLimits(max_orders_per_10s=1.5)


def test_deterministic_id_and_replay_even_after_reconnect():
    g = PreTradeRiskGuard()
    first = order(g)
    assert first.allowed and first.approved_units == 1
    assert first.client_order_id == order(PreTradeRiskGuard()).client_order_id == "ncv3_btc_1m_1798626840_0"
    assert re.fullmatch(r"[A-Za-z0-9_-]{1,36}", first.client_order_id)
    assert order(g, units=2, attempt=1).reason == "duplicate_intent"
    assert order(g, 1, 2, attempt=2).client_order_id.endswith("_2")
    g.reconcile_positions({BTC: 2}, equity_usd=10_000, now_ms=NOW)
    assert order(g, units=0).reason == "duplicate_intent"


@pytest.mark.parametrize("changes", [
    {"mid_price": 0}, {"mid_price": float("inf")}, {"target_units": float("nan")},
    {"quote_age_ms": -1}, {"quote_age_ms": float("nan")}, {"spread_bps": -1},
    {"spread_bps": float("nan")}, {"equity_usd": float("inf")}, {"now_ms": NOW - 1},
    {"symbol": "BTC/USDT"}, {"horizon": "!"}, {"attempt": -1}, {"close_sec": 10**40},
    {"attempt": 10**15},
])
def test_bad_input_never_commits_or_consumes_intent(changes):
    g = PreTradeRiskGuard()
    assert order(g).allowed
    assert not order(g, 1, 0, **changes).allowed
    assert order(g, 1, 0).allowed


def test_per_book_and_per_symbol_absolute_notional():
    g = PreTradeRiskGuard()
    assert order(g, units=3.501).reason == "symbol_notional_cap"
    assert order(g, units=3.5).allowed
    assert order(g, units=-2.501, horizon="5m").reason == "symbol_notional_cap"
    assert order(g, units=-2.5, horizon="5m").allowed
    assert order(g, 1, -3, mid_price=2000).reason == "symbol_notional_cap"
    assert order(g, 1, 3, mid_price=2000).allowed
    assert order(g, 2, 0, mid_price=2000).allowed


def test_gross_revalues_every_horizon_without_netting():
    g = PreTradeRiskGuard()
    assert order(g, units=3).allowed
    assert order(g, units=-2, horizon="5m").allowed
    assert order(g, units=3, symbol=ETH[0]).allowed
    assert order(g, units=-2, symbol="BNBUSDT").allowed
    assert order(g, 1, 3.1, mid_price=1100).reason == "gross_notional_cap"
    assert order(g, 1, 2.9, mid_price=1100).allowed  # remains above gross cap
    assert order(g, 1, -3, symbol=ETH[0]).reason == "gross_notional_cap"


def test_stale_portfolio_mark_blocks_new_exposure_but_not_exit():
    g = PreTradeRiskGuard()
    assert order(g, quote_age_ms=499).allowed
    assert order(g, symbol=ETH[0], now_ms=NOW + 1).allowed
    assert order(g, 1, 2, symbol=ETH[0], now_ms=NOW + 2).reason == "stale_quote"
    assert order(g, 1, 0, symbol=ETH[0], now_ms=NOW + 2).allowed


def test_revalued_over_limit_book_blocks_increases_elsewhere():
    g = PreTradeRiskGuard()
    assert order(g, units=3).allowed
    assert order(g, 1, 2, mid_price=2000).allowed
    assert order(g, symbol=ETH[0]).reason == "symbol_notional_cap"
    assert order(g, 2, 0, mid_price=2000).allowed
    assert order(g, symbol=ETH[0]).allowed


def test_drawdown_from_high_latches_even_on_stale_quote_and_clamps_flip():
    g = PreTradeRiskGuard()
    assert order(g, units=2, equity_usd=10_200).allowed
    assert order(g, 1, 0, quote_age_ms=501, equity_usd=9900).reason == "stale_quote"
    assert g.kill_switch_active
    assert order(g, 1, 3).reason == "kill_switch"
    assert order(g, 1, 1).allowed
    flip = order(g, 2, -0.5)
    assert flip.allowed and flip.clamped_to_flatten and flip.approved_units == 0
    assert order(g, 3, -1).reason == "kill_switch"
    with pytest.raises(ValueError):
        g.reset_kill_switch("  ")
    g.reset_kill_switch("operator checked inventory")
    assert order(g, 3, -1).allowed


def test_drawdown_stays_latched_across_midnight_until_operator_reset():
    g = PreTradeRiskGuard()
    g.reconcile_positions({}, equity_usd=10_000, now_ms=NOW)
    assert order(g, equity_usd=9700).reason == "kill_switch"
    assert order(g, now_ms=MIDNIGHT - 1).reason == "kill_switch"
    assert order(g, now_ms=MIDNIGHT, equity_usd=9500).reason == "kill_switch"
    assert g.kill_switch_active
    g.reset_kill_switch("reviewed overnight loss")
    assert order(g, now_ms=MIDNIGHT, equity_usd=9500).allowed
    assert order(g, 1, 2, now_ms=MIDNIGHT, equity_usd=9200).reason == "kill_switch"


def test_unlatched_daily_high_rolls_over_but_mismatch_stays_latched():
    g = PreTradeRiskGuard()
    g.reconcile_positions({}, equity_usd=11_000, now_ms=NOW)
    assert order(g, now_ms=MIDNIGHT).allowed
    g.reconcile_positions({}, equity_usd=10_000, now_ms=MIDNIGHT)
    assert order(g, 1, now_ms=MIDNIGHT + 86_400_000).reason == "kill_switch"
    g.reset_kill_switch("checked journal")
    assert order(g, 1, now_ms=MIDNIGHT + 86_400_000).allowed


@pytest.mark.parametrize("changes", [
    {"symbol": "BAD"}, {"horizon": "!"}, {"target_units": math.nan}, {"close_sec": -1},
    {"attempt": -1}, {"attempt": 10**15}, {"mid_price": math.inf}, {"mid_price": 0},
    {"spread_bps": math.nan}, {"quote_age_ms": math.inf}, {"quote_age_ms": -1},
    {"now_ms": math.inf}, {"now_ms": NOW - 1}, {"equity_usd": math.nan},
])
def test_malformed_next_day_request_cannot_mutate_guard(changes):
    g = PreTradeRiskGuard()
    assert order(g).allowed
    assert order(g, 1, 2, equity_usd=9600).reason == "kill_switch"
    before = deepcopy(vars(g))
    result = order(g, 1, 2, **{"now_ms": MIDNIGHT, "equity_usd": 20_000, **changes})
    assert not result.allowed and result.reason in {"invalid_input", "invalid_quote"}
    assert vars(g) == before
    assert g.kill_switch_active
    assert order(g, 1, 0, now_ms=NOW + 1).allowed


def test_spread_exempts_only_reductions_and_flatten_still_needs_fresh_quote():
    g = PreTradeRiskGuard()
    assert order(g, units=-2, spread_bps=25, quote_age_ms=500).allowed
    for target in (-3, 0.1):
        assert order(g, 1, target, spread_bps=26).reason == "spread_circuit_breaker"
    assert order(g, 1, -1, spread_bps=26).allowed
    assert order(g, 2, 0, quote_age_ms=501).reason == "stale_quote"
    assert order(g, 2, 0, spread_bps=26).allowed


@pytest.mark.parametrize("limit,window", [("max_orders_per_10s", 10_000), ("max_orders_per_60s", 60_000)])
def test_rolling_limit_counts_approvals_including_flatten(limit, window):
    g = PreTradeRiskGuard(RiskLimits(**{limit: 2}))
    assert order(g).allowed
    assert order(g, 1, 2, now_ms=NOW + 123).allowed
    assert order(g, 2, 0, now_ms=NOW + window - 1).reason == "rate_limit"
    assert order(g, 2, 0, now_ms=NOW + window).allowed
    assert order(g, 3, 1, now_ms=NOW + window + 122).reason == "rate_limit"
    assert order(g, 3, 1, now_ms=NOW + window + 123).allowed


def test_reconciliation_syncs_missing_and_new_positions_and_preserves_latch():
    g = PreTradeRiskGuard()
    assert order(g).allowed
    report = g.reconcile_positions({ETH: -2}, equity_usd=10_000, now_ms=NOW)
    assert report["reason"] == "reconciliation_mismatch"
    assert set(report["discrepancies"]) == {BTC, ETH}
    assert g.kill_switch_active
    assert order(g, 1, -1, symbol=ETH[0]).allowed
    assert order(g, 1, 0.1).reason == "kill_switch"
    assert not g.reconcile_positions({ETH: -1}, equity_usd=10_000, now_ms=NOW)["discrepancies"]
    assert g.kill_switch_active


def test_explicit_sync_tolerance_and_missing_marks():
    g = PreTradeRiskGuard()
    g.reconcile_positions({ETH: 1}, equity_usd=10_000, now_ms=NOW, accept_authoritative=True)
    assert not g.kill_switch_active
    assert not order(g).allowed  # no mark for ETH yet
    assert order(g, units=0.5, symbol=ETH[0]).allowed
    g.reconcile_positions({ETH: 0.501}, equity_usd=10_000, now_ms=NOW, tolerance=0.01)
    assert not g.kill_switch_active
    assert order(g).allowed
    with pytest.raises(ValueError):
        g.reconcile_positions({BTC: float("nan")}, equity_usd=10_000, now_ms=NOW)


def test_open_order_reserves_intent_and_blocks_increases():
    g = PreTradeRiskGuard()
    g.reconcile_positions({}, equity_usd=10_000, now_ms=NOW, open_orders=[(*BTC, CLOSE)])
    assert order(g).reason == "duplicate_intent"
    g.reset_kill_switch("pending fill check")
    assert order(g, 1).reason == "kill_switch"
    g.reconcile_positions({}, equity_usd=10_000, now_ms=NOW, open_orders=[])
    assert order(g).reason == "duplicate_intent"
    assert order(g, 1).allowed


def test_prometheus_metrics_count_only_approved_exposure_and_bounded_reasons():
    g = PreTradeRiskGuard()
    assert order(g, units=-2).allowed
    for units in (4, 5):
        assert not order(g, 1, units).allowed
    assert order(g, 1, -3, equity_usd=9700).reason == "kill_switch"
    lines = g.format_risk_metrics().splitlines()
    assert "neucast_stream_risk_kill_switch_active 1" in lines
    assert "neucast_stream_risk_approved_total 1" in lines
    assert 'neucast_stream_risk_rejected_total{reason="symbol_notional_cap"} 2' in lines
    assert 'neucast_stream_risk_rejected_total{reason="kill_switch"} 1' in lines
    assert "neucast_stream_risk_gross_notional_usd 2000.0" in lines


@pytest.mark.parametrize("with_orders", [False, True])
def test_prometheus_headers_and_grouped_samples(with_orders):
    g = PreTradeRiskGuard()
    if with_orders:
        assert order(g).allowed
        assert order(g).reason == "duplicate_intent"
        assert order(g, 1, 4).reason == "symbol_notional_cap"
    else:
        g.reconcile_positions({BTC: -1}, equity_usd=10_000, now_ms=NOW)
    metrics = g.format_risk_metrics()
    assert metrics.endswith("\n")
    expected = {"neucast_stream_risk_kill_switch_active": "gauge",
                "neucast_stream_risk_gross_notional_usd": "gauge",
                "neucast_stream_risk_approved_total": "counter",
                "neucast_stream_risk_rejected_total": "counter"}
    lines = iter(metrics.splitlines())
    samples = set()
    family = None
    for line in lines:
        if line.startswith("# HELP "):
            _, _, family, description = line.split(" ", 3)
            assert description.strip() and family not in samples
            assert next(lines) == f"# TYPE {family} {expected[family]}"
        else:
            name, value = line.split()
            assert name.split("{")[0] == family
            assert math.isfinite(float(value))
            samples.add(family)
    assert samples == expected.keys()


def assert_finite_gross(g, expected=None):
    values = {}
    for line in g.format_risk_metrics().splitlines():
        if not line.startswith("#"):
            key, value = line.split()
            assert math.isfinite(float(value))
            values[key] = float(value)
    gross = values["neucast_stream_risk_gross_notional_usd"]
    if expected is not None:
        assert gross == expected


def test_metrics_omit_unpriced_inventory_and_retain_expired_marks_for_display_only():
    g = PreTradeRiskGuard()
    g.reconcile_positions({BTC: -2, ETH: 1}, equity_usd=10_000, now_ms=NOW, accept_authoritative=True)
    assert_finite_gross(g, 0)
    assert order(g, units=-1.5).allowed
    assert_finite_gross(g, 1500)
    assert order(g, symbol=ETH[0], units=2, now_ms=NOW + 501, mid_price=300).reason == "stale_quote"
    assert_finite_gross(g, 1800)


def test_metrics_stay_finite_on_notional_overflow():
    g = PreTradeRiskGuard()
    assert order(g).allowed
    g.reconcile_positions({BTC: 1e308}, equity_usd=10_000, now_ms=NOW)
    assert_finite_gross(g)
