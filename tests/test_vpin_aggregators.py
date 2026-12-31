"""Causal quote-volume VPIN through the spot and USD-M row pipelines."""

import asyncio
import math

import pytest

from app.highfreq import aggregator
from app.highfreq.futures_aggregator import FuturesAggregator
from app.highfreq.futures_l2_consumer import MarkPriceUpdate
from app.highfreq.l2_consumer import L2Snapshot, Trade


@pytest.mark.parametrize("buy", [True, False])
def test_balanced_sweep_and_full_recovery(buy):
    vpin = aggregator.RollingVPIN(bucket_volume=10)

    def balanced():
        for _ in range(5):
            vpin.add_trade(1, True)
            vpin.add_trade(1, False)

    for _ in range(50):
        balanced()
    assert vpin.value() == 0
    for i in range(1, 51):
        vpin.add_trade(10, buy)
        assert vpin.value() == pytest.approx(i / 50)
    for i in range(1, 51):
        balanced()
        assert vpin.value() == pytest.approx(1 - i / 50)


def test_cold_start_quote_weighting_and_split_across_boundaries():
    vpin = aggregator.RollingVPIN(bucket_volume=100, window_buckets=5, min_buckets=3)
    assert vpin.value() == 0
    vpin.add_trade(2, True, price=30)
    assert vpin.value() == 0
    vpin.add_trade(2, False, price=20)
    assert vpin.value() == pytest.approx(0.2 / 3)
    vpin.add_trade(75, False)
    vpin.add_trade(250, True)  # 25 closes mixed bucket, 200 pure, 25 left
    assert vpin.value() == pytest.approx((0.2 + 0.5 + 2) / 4)
    vpin.add_trade(75, False)
    assert vpin.value() == pytest.approx((0.2 + 0.5 + 2 + 0.5) / 5)


def test_huge_sweep_retains_exact_remainder_and_bounded_history():
    vpin = aggregator.RollingVPIN(bucket_volume=10, window_buckets=5)
    vpin.add_trade(5, False)
    vpin.add_trade(1e18, True)
    assert vpin.value() == 1
    vpin.add_trade(5, False)
    assert vpin.value() == pytest.approx(0.8)
    for _ in range(4):
        vpin.add_trade(5, True)
        vpin.add_trade(5, False)
    assert vpin.value() == 0


@pytest.mark.parametrize("size, qty, count, buckets", [
    (1, 0.1, 10, 1),
    (0.1, 1, 1, 10),
    (250_000, 250_000 / 3, 3, 1),
])
def test_decimal_boundaries_complete_without_an_extra_trade(size, qty, count, buckets):
    vpin = aggregator.RollingVPIN(bucket_volume=size, min_buckets=10)
    for _ in range(count):
        vpin.add_trade(qty, True)
    assert vpin.value() == pytest.approx(buckets / 10)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, 0, -1, True, False])
def test_invalid_trades_do_not_change_partial_bucket_or_ema(bad):
    vpin = aggregator.RollingVPIN(min_buckets=1)
    vpin.add_trade(125_000, True)
    vpin.add_trade(bad, True, price=1e6, second_ms=1000)
    vpin.add_trade(1e6, True, price=bad, second_ms=1000)
    vpin.add_trade(1e300, False, price=1e300, second_ms=1000)
    vpin.add_trade(125_000, False)
    assert vpin.value() == 0
    vpin.add_trade(250_000, True)
    assert vpin.value() == 0.5


@pytest.mark.parametrize("kwargs", [
    {"bucket_volume": math.nan}, {"bucket_volume": math.inf}, {"bucket_volume": 0},
    {"bucket_volume": True}, {"window_buckets": 0}, {"window_buckets": 1.5},
    {"min_buckets": False}, {"min_buckets": 0},
])
def test_invalid_configuration(kwargs):
    with pytest.raises(ValueError):
        aggregator.RollingVPIN(**kwargs)


def test_adaptation_uses_only_prior_seconds_and_freezes_open_bucket():
    vpin = aggregator.RollingVPIN(min_buckets=1)
    vpin.add_trade(125_000, True, second_ms=1000)
    # Even after a long gap, the old bucket still needs exactly $125k.
    vpin.add_trade(125_000, False, second_ms=1_000_000)
    assert vpin.value() == 0
    vpin.add_trade(10_000, True, second_ms=1_000_000)
    assert vpin.value() == pytest.approx(0.5)


def _snap(symbol, ms):
    return L2Snapshot(ms, ms, symbol, bids=((99.5, 1.0),), asks=((100.5, 1.0),))


@pytest.mark.parametrize("agg_cls", [aggregator.Aggregator, FuturesAggregator])
def test_rows_use_only_closed_seconds_and_isolate_symbols(agg_cls):
    async def run():
        btc, eth = "BTCUSDT", "ETHUSDT"
        agg = agg_cls("postgres://unused", [btc, eth], flush_batch_size=100)
        if isinstance(agg, FuturesAggregator):
            await agg.on_mark_price(MarkPriceUpdate(
                event_time_ms=1000, local_recv_ms=1000, symbol=btc,
                mark_price=100.25, index_price=100.1, funding_rate=0.0001,
                next_funding_ms=8000,
            ))
        for symbol in (btc, eth):
            await agg.on_snapshot(_snap(symbol, 1000))

        # A future sweep arrives before the snapshot closing second 1, and
        # even before the last trade of second 1. It must not leak backwards.
        await agg.on_trade(Trade(1100, 1100, btc, 50_000, 2.5, False))
        await agg.on_trade(Trade(2001, 2001, btc, 50_000, 25, False))
        await agg.on_trade(Trade(1900, 2002, btc, 50_000, 2.5, True))
        for _ in range(5):
            await agg.on_trade(Trade(1500, 1500, eth, 2_000, 62.5, True))
            await agg.on_trade(Trade(1500, 1500, eth, 2_000, 62.5, False))
        for symbol in (btc, eth):
            await agg.on_snapshot(_snap(symbol, 2100))
        await agg.on_trade(Trade(1900, 2200, btc, 50_000, 1000, True))
        await agg.flush(include_inflight=True)

        rows = {(r.symbol, r.second_ms): r for r in agg._pending_writes}
        assert agg.late_events_dropped == 1
        assert len(rows) == 4
        assert rows[btc, 1000].vpin == rows[eth, 1000].vpin == rows[eth, 2000].vpin == 0
        sweep = rows[btc, 2000]
        # One balanced $250k bucket then four full buys plus a partial
        # (the target has risen with the previous second's volume).
        assert sweep.vpin == pytest.approx(4 / 5)
        assert sweep.trade_imb == 25
        assert sweep.microprice == 100
        assert sweep.ofi == sweep.depth_imb == 0
        assert sweep.spread_bps == pytest.approx(100)
        assert sweep.n_updates == 1
        if isinstance(agg, FuturesAggregator):
            assert sweep.mark_price == 100.25
            assert sweep.funding_rate == 0.0001
            assert sweep.next_funding_ms == 8000

    asyncio.run(run())


@pytest.mark.parametrize("agg_cls", [aggregator.Aggregator, FuturesAggregator])
def test_trade_only_volume_counts_and_bad_trades_are_ignored(agg_cls):
    async def run():
        agg = agg_cls("postgres://unused", ["BTCUSDT"])
        await agg.on_trade(Trade(1000, 1000, "BTCUSDT", 50_000, 20, True))
        await agg.on_snapshot(_snap("BTCUSDT", 2000))
        await agg.on_trade(Trade(2010, 2010, "BTCUSDT", math.nan, 40, False))
        await agg.on_trade(Trade(2020, 2020, "BTCUSDT", 50_000, True, False))
        await agg.on_trade(Trade(2030, 2030, "BTCUSDT", 50_000, 10, True))
        await agg.on_snapshot(_snap("BTCUSDT", 3000))
        assert agg.trade_only_buckets_dropped == 1
        row, = agg._pending_writes
        assert row.vpin == 1
        assert row.trade_imb == -10

    asyncio.run(run())
