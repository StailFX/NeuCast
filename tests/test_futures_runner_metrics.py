from __future__ import annotations

import asyncio

from prometheus_client import REGISTRY

from app.highfreq import metrics as M
from app.highfreq.futures_aggregator import FuturesAggregator
from app.highfreq.futures_l2_consumer import FuturesL2Consumer
from app.highfreq.futures_runner import (
    FuturesMetricsSynchronizer,
    apply_rest_mark_fallback,
    fetch_rest_mark_prices,
)
from app.highfreq.l2_consumer import L2Snapshot


def test_fetch_rest_mark_prices_filters_symbols_and_parses_rates() -> None:
    sample_payload = [
        {
            "symbol": "BTCUSDT",
            "markPrice": "88450.25",
            "indexPrice": "88440.10",
            "lastFundingRate": "0.00012500",
            "nextFundingTime": 1766736000000,
            "time": 1766725200123,
        },
        {
            "symbol": "ETHUSDT",
            "markPrice": "3120.50",
            "indexPrice": "3119.80",
            "lastFundingRate": "-0.00004500",
            "nextFundingTime": 1766736000000,
            "time": 1766725200125,
        },
        {
            "symbol": "DOGEUSDT",
            "markPrice": "0.315",
            "indexPrice": "0.3149",
            "lastFundingRate": "0.0001",
            "nextFundingTime": 1766736000000,
            "time": 1766725200126,
        },
        {
            "symbol": "BNBUSDT",
            "markPrice": "NaN",
            "indexPrice": "690.0",
            "lastFundingRate": "0.0001",
        },
    ]
    updates = fetch_rest_mark_prices(
        ["btcusdt", "ETHUSDT", "BNBUSDT"],
        http_get_json=lambda _url: sample_payload,
    )
    assert [u.symbol for u in updates] == ["BTCUSDT", "ETHUSDT"]
    assert updates[0].mark_price == 88450.25
    assert updates[0].index_price == 88440.10
    assert updates[0].funding_rate == 0.000125
    assert updates[0].next_funding_ms == 1766736000000
    assert updates[1].funding_rate == -0.000045


def test_rest_fallback_stamps_1s_rows_and_exports_prometheus_metrics() -> None:
    M.reset_for_tests()
    symbols = ["BTCUSDT", "ETHUSDT"]
    agg = FuturesAggregator("postgresql://unused", symbols=symbols, flush_batch_size=100)
    consumer = FuturesL2Consumer(symbols=symbols)
    syncer = FuturesMetricsSynchronizer(symbols)

    payload = [
        {
            "symbol": "BTCUSDT",
            "markPrice": "89100.5",
            "indexPrice": "89090.0",
            "lastFundingRate": "0.00010000",
            "nextFundingTime": 1766736000000,
            "time": 1766725200000,
        },
        {
            "symbol": "ETHUSDT",
            "markPrice": "3205.25",
            "indexPrice": "3204.00",
            "lastFundingRate": "0.00005000",
            "nextFundingTime": 1766736000000,
            "time": 1766725200000,
        },
    ]

    async def _scenario() -> None:
        n = await apply_rest_mark_fallback(
            agg, symbols, http_get_json=lambda _u: payload,
        )
        assert n == 2

        # Feed two seconds of BTC depth so second 1000ms is finalized & queued
        s1 = L2Snapshot(
            event_time_ms=1_000_100,
            local_recv_ms=1_000_105,
            symbol="BTCUSDT",
            bids=((89100.0, 1.5),),
            asks=((89101.0, 1.0),),
        )
        s2 = L2Snapshot(
            event_time_ms=1_001_100,
            local_recv_ms=1_001_105,
            symbol="BTCUSDT",
            bids=((89100.0, 1.5),),
            asks=((89101.0, 1.0),),
        )
        await agg.on_snapshot(s1)
        await agg.on_snapshot(s2)

        assert len(agg._pending_writes) == 1
        emitted = agg._pending_writes[0]
        assert emitted.mark_price == 89100.5
        assert emitted.funding_rate == 0.0001
        assert emitted.next_funding_ms == 1766736000000

        # Simulate consumer & writer counters and verify Prometheus sync
        consumer.frames_received = 42
        consumer.reconnect_count = 1
        consumer.snapshots_per_symbol["BTCUSDT"] = 20
        consumer.trades_per_symbol["BTCUSDT"] = 7
        agg.rows_per_symbol["BTCUSDT"] = 5
        agg.flush_failures = 2
        syncer.sync(consumer, agg)

    asyncio.run(_scenario())

    assert REGISTRY.get_sample_value("neucast_hf_futures_ws_frames_total") == 42.0
    assert REGISTRY.get_sample_value("neucast_hf_futures_ws_reconnects_total") == 1.0
    assert REGISTRY.get_sample_value("neucast_hf_futures_flush_failures_total") == 2.0
    assert REGISTRY.get_sample_value(
        "neucast_hf_futures_snapshots_dispatched_total", {"symbol": "BTCUSDT"},
    ) == 20.0
    assert REGISTRY.get_sample_value(
        "neucast_hf_futures_trades_dispatched_total", {"symbol": "BTCUSDT"},
    ) == 7.0
    assert REGISTRY.get_sample_value(
        "neucast_hf_futures_ofi_rows_written_total", {"symbol": "BTCUSDT"},
    ) == 5.0
    assert REGISTRY.get_sample_value(
        "neucast_hf_futures_mark_updates_total", {"symbol": "BTCUSDT", "source": "rest"},
    ) == 1.0
    assert REGISTRY.get_sample_value(
        "neucast_hf_futures_mark_price", {"symbol": "BTCUSDT"},
    ) == 89100.5
    assert REGISTRY.get_sample_value(
        "neucast_hf_futures_funding_rate", {"symbol": "BTCUSDT"},
    ) == 0.0001


def test_oi_s3_and_portfolio_v4_prometheus_formatters() -> None:
    from app.highfreq.db_retention_archiver import format_s3_retention_prometheus_metrics
    from app.highfreq.oi_crowding_collector import format_oi_prometheus_metrics
    from app.highfreq.portfolio_live_runner import PortfolioPaperState, format_prometheus_metrics

    oi_prom = format_oi_prometheus_metrics(
        upserted_rows=188,
        tracked_symbols=47,
        total_oi_usd=31_250_000_000.50,
        null_taker_recent_rows=0,
        latest_bucket_epoch_sec=1766743200,
        now_epoch_sec=1766743380,
    )
    assert "neucast_oi_tracked_symbols 47" in oi_prom
    assert "neucast_oi_settled_null_taker_24h 0" in oi_prom
    assert "neucast_oi_total_usd 31250000000.50" in oi_prom

    s3_prom = format_s3_retention_prometheus_metrics(
        {
            "pg_database_size_mb": 1133.1,
            "offsite_mirrors": {"oi_rows_backed_up": 48645},
            "spot_ofi_1s": {"rows_deleted": 259171, "partitions_uploaded": 3},
            "futures_ofi_1s": {"rows_deleted": 0, "partitions_uploaded": 0},
            "l2_snapshots": {"rows_deleted": 225035, "partitions_uploaded": 3},
        },
        now_epoch_sec=1766716506,
    )
    assert "neucast_s3_retention_pg_database_size_mb 1133.1" in s3_prom
    assert "neucast_s3_retention_oi_mirrored_rows 48645" in s3_prom
    assert 'neucast_s3_retention_rows_deleted_last_run{table="spot_ofi_1s"} 259171' in s3_prom

    st = PortfolioPaperState(
        equity_retail_usd=9995.66,
        equity_maker_usd=10000.92,
        cum_gross_pnl_pct=0.045,
        cum_funding_pnl_pct=0.0139,
        cum_fees_retail_pct=0.088,
        cum_fees_maker_pct=0.035,
        cum_turnover=0.72,
        n_bars_processed=5,
        last_bar_ts="2026-12-26T08:00:00+00:00",
        w_carry={"BTCUSDT": 0.05, "ETHUSDT": 0.05, "SOLUSDT": 0.0},
    )
    p4_prom = format_prometheus_metrics(st)
    assert "neucast_portfolio_cum_funding_pnl_pct 0.013900" in p4_prom
    assert "neucast_portfolio_active_carry_coins 2" in p4_prom
    assert "neucast_portfolio_universe_size 47" in p4_prom
    assert 'neucast_portfolio_cum_fees_pct{tier="vip_maker_2bp"} 0.035000' in p4_prom
