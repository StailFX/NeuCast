"""Tests for USDM Futures mark/funding freshness TTL, 8h settlement rollover
guard, and the 5-second REST ``/fapi/v1/premiumIndex`` fallback polling loop.
"""
from __future__ import annotations

import asyncio
import inspect
import logging
import threading
from pathlib import Path

import pytest

from app.highfreq import metrics as M
from app.highfreq.futures_aggregator import FuturesAggregator, _SecondBucket
from app.highfreq.futures_l2_consumer import FuturesL2Consumer, MarkPriceUpdate
from app.highfreq.futures_runner import (
    _parse_mark_poll_seconds,
    _shutdown_background_tasks,
    apply_rest_mark_fallback,
    run_mark_fallback_loop,
)
from app.highfreq.l2_consumer import L2Snapshot
from app.highfreq.ofi_features import FrameFeatures


def _make_bucket(symbol: str, second_ms: int, microprice: float = 65_000.0) -> _SecondBucket:
    bucket = _SecondBucket(symbol=symbol, second_ms=second_ms)
    bucket.add_frame(
        FrameFeatures(
            event_time_ms=second_ms,
            symbol=symbol,
            ofi=1.0,
            microprice=microprice,
            depth_imb=0.05,
            spread_bps=1.0,
            mid=microprice,
        )
    )
    return bucket


def _make_snap(symbol: str, event_time_ms: int, bid: float = 65_000.0, ask: float = 65_001.0) -> L2Snapshot:
    return L2Snapshot(
        event_time_ms=event_time_ms,
        local_recv_ms=event_time_ms + 5,
        symbol=symbol,
        bids=((bid, 2.0),),
        asks=((ask, 2.0),),
    )


# ─── Constructor validation & defaults ───


def test_futures_aggregator_default_mark_ttl_and_counter() -> None:
    agg = FuturesAggregator(database_url="postgres://stub", symbols=["BTCUSDT"])
    assert agg._mark_ttl_ms == 65_000
    assert agg.stale_marks_expired == 0


@pytest.mark.parametrize("bad_ttl", [0, -1, -65_000, False, True, 1.5, "65000", None])
def test_futures_aggregator_rejects_invalid_mark_ttl_ms(bad_ttl: object) -> None:
    with pytest.raises(ValueError, match="mark_ttl_ms"):
        FuturesAggregator(
            database_url="postgres://stub",
            symbols=["BTCUSDT"],
            mark_ttl_ms=bad_ttl,  # type: ignore[arg-type]
        )


# ─── Mark freshness TTL expiration & recovery ───


def test_mark_ttl_stamps_within_ttl_expires_after_ttl_and_recovers() -> None:
    agg = FuturesAggregator(
        database_url="postgres://stub",
        symbols=["BTCUSDT"],
        mark_ttl_ms=65_000,
    )
    base_ms = 1_700_000_000_000
    next_funding = base_ms + 28_800_000  # 8h ahead

    asyncio.run(
        agg.on_mark_price(
            MarkPriceUpdate(
                event_time_ms=base_ms,
                local_recv_ms=base_ms + 10,
                symbol="BTCUSDT",
                mark_price=65_100.25,
                index_price=65_095.00,
                funding_rate=0.00012,
                next_funding_ms=next_funding,
            )
        )
    )

    # Fresh at t=0 and exact boundary t=+65_000ms.
    row_at_zero = agg._finalize(_make_bucket("BTCUSDT", base_ms), jitter=(0, 2))
    row_at_boundary = agg._finalize(_make_bucket("BTCUSDT", base_ms + 65_000), jitter=(0, 2))
    assert row_at_zero.mark_price == pytest.approx(65_100.25)
    assert row_at_zero.funding_rate == pytest.approx(0.00012)
    assert row_at_zero.next_funding_ms == next_funding
    assert row_at_boundary.mark_price == pytest.approx(65_100.25)
    assert row_at_boundary.funding_rate == pytest.approx(0.00012)
    assert row_at_boundary.next_funding_ms == next_funding
    assert agg.stale_marks_expired == 0

    # Expired at t=+66_000ms (age 66_000 > 65_000).
    row_expired = agg._finalize(_make_bucket("BTCUSDT", base_ms + 66_000), jitter=(0, 2))
    assert row_expired.mark_price is None
    assert row_expired.funding_rate is None
    assert row_expired.next_funding_ms is None
    assert agg.stale_marks_expired == 1

    # Still expired on the next second if no fresh mark arrives.
    row_still_expired = agg._finalize(_make_bucket("BTCUSDT", base_ms + 67_000), jitter=(0, 2))
    assert row_still_expired.mark_price is None
    assert row_still_expired.funding_rate is None
    assert row_still_expired.next_funding_ms is None
    assert agg.stale_marks_expired == 2

    # Fresh mark arrives -> immediate recovery on t=+68_000ms.
    asyncio.run(
        agg.on_mark_price(
            MarkPriceUpdate(
                event_time_ms=base_ms + 67_500,
                local_recv_ms=base_ms + 67_510,
                symbol="BTCUSDT",
                mark_price=65_220.50,
                index_price=65_215.00,
                funding_rate=0.00015,
                next_funding_ms=next_funding,
            )
        )
    )
    row_recovered = agg._finalize(_make_bucket("BTCUSDT", base_ms + 68_000), jitter=(0, 2))
    assert row_recovered.mark_price == pytest.approx(65_220.50)
    assert row_recovered.funding_rate == pytest.approx(0.00015)
    assert row_recovered.next_funding_ms == next_funding
    assert agg.stale_marks_expired == 2


def test_mark_ttl_preserves_historical_fixture_when_second_precedes_mark() -> None:
    agg = FuturesAggregator(
        database_url="postgres://stub",
        symbols=["BTCUSDT"],
        mark_ttl_ms=5_000,
    )
    asyncio.run(
        agg.on_mark_price(
            MarkPriceUpdate(
                event_time_ms=1_700_000_000_000,
                local_recv_ms=1_700_000_000_010,
                symbol="BTCUSDT",
                mark_price=65_000.0,
                index_price=64_995.0,
                funding_rate=0.0001,
                next_funding_ms=1_700_028_800_000,
            )
        )
    )
    # Deterministic fixture where bucket second_ms is earlier than mark_ts_ms.
    row = agg._finalize(_make_bucket("BTCUSDT", 1_000), jitter=(0, 0))
    assert row.mark_price == pytest.approx(65_000.0)
    assert row.funding_rate == pytest.approx(0.0001)
    assert row.next_funding_ms == 1_700_028_800_000
    assert agg.stale_marks_expired == 0


def test_mark_ttl_falls_back_to_local_recv_ms_when_event_time_zero() -> None:
    agg = FuturesAggregator(
        database_url="postgres://stub",
        symbols=["BTCUSDT"],
        mark_ttl_ms=5_000,
    )
    asyncio.run(
        agg.on_mark_price(
            MarkPriceUpdate(
                event_time_ms=0,
                local_recv_ms=100_000,
                symbol="BTCUSDT",
                mark_price=65_000.0,
                index_price=64_995.0,
                funding_rate=0.0001,
                next_funding_ms=0,
            )
        )
    )
    fresh = agg._finalize(_make_bucket("BTCUSDT", 105_000), jitter=(0, 0))
    stale = agg._finalize(_make_bucket("BTCUSDT", 106_000), jitter=(0, 0))
    assert fresh.mark_price == pytest.approx(65_000.0)
    assert stale.mark_price is None
    assert stale.funding_rate is None
    assert stale.next_funding_ms is None
    assert agg.stale_marks_expired == 1


def test_mark_ttl_end_to_end_through_on_snapshot_emission() -> None:
    agg = FuturesAggregator(
        database_url="postgres://stub",
        symbols=["BTCUSDT"],
        flush_batch_size=100,
        mark_ttl_ms=10_000,
    )
    base_ms = 1_700_000_000_000
    next_funding = base_ms + 28_800_000

    async def _run() -> None:
        await agg.on_mark_price(
            MarkPriceUpdate(
                event_time_ms=base_ms,
                local_recv_ms=base_ms + 5,
                symbol="BTCUSDT",
                mark_price=65_000.0,
                index_price=64_990.0,
                funding_rate=0.0001,
                next_funding_ms=next_funding,
            )
        )
        # Second +5s (valid)
        await agg.on_snapshot(_make_snap("BTCUSDT", base_ms + 5_100))
        # Second +11s triggers emit of +5s (valid), then +12s triggers emit of +11s (expired)
        await agg.on_snapshot(_make_snap("BTCUSDT", base_ms + 11_100))
        await agg.on_snapshot(_make_snap("BTCUSDT", base_ms + 12_100))

        # Fresh mark arrives before +12s is finalized by +13s
        await agg.on_mark_price(
            MarkPriceUpdate(
                event_time_ms=base_ms + 12_200,
                local_recv_ms=base_ms + 12_205,
                symbol="BTCUSDT",
                mark_price=65_050.0,
                index_price=65_045.0,
                funding_rate=0.00011,
                next_funding_ms=next_funding,
            )
        )
        await agg.on_snapshot(_make_snap("BTCUSDT", base_ms + 13_100))

    asyncio.run(_run())
    rows = list(agg._pending_writes)
    assert len(rows) == 3
    assert rows[0].second_ms == base_ms + 5_000
    assert rows[0].mark_price == pytest.approx(65_000.0)
    assert rows[0].funding_rate == pytest.approx(0.0001)

    assert rows[1].second_ms == base_ms + 11_000
    assert rows[1].mark_price is None
    assert rows[1].funding_rate is None
    assert rows[1].next_funding_ms is None

    assert rows[2].second_ms == base_ms + 12_000
    assert rows[2].mark_price == pytest.approx(65_050.0)
    assert rows[2].funding_rate == pytest.approx(0.00011)
    assert agg.stale_marks_expired == 1


# ─── 8h funding settlement rollover guard ───


def test_settlement_rollover_clears_stale_funding_while_preserving_fresh_mark() -> None:
    agg = FuturesAggregator(
        database_url="postgres://stub",
        symbols=["BTCUSDT"],
        mark_ttl_ms=65_000,
    )
    settlement_ms = 1_700_006_400_000  # e.g. 08:00:00 UTC

    # Pre-settlement mark arrives 3 seconds before 08:00:00 UTC.
    asyncio.run(
        agg.on_mark_price(
            MarkPriceUpdate(
                event_time_ms=settlement_ms - 3_000,
                local_recv_ms=settlement_ms - 2_990,
                symbol="BTCUSDT",
                mark_price=66_000.0,
                index_price=65_995.0,
                funding_rate=0.00025,
                next_funding_ms=settlement_ms,
            )
        )
    )

    # 1 second before boundary: full mark + funding stamped.
    pre_row = agg._finalize(_make_bucket("BTCUSDT", settlement_ms - 1_000), jitter=(0, 0))
    assert pre_row.mark_price == pytest.approx(66_000.0)
    assert pre_row.funding_rate == pytest.approx(0.00025)
    assert pre_row.next_funding_ms == settlement_ms

    # Exact settlement boundary (second_ms == next_funding_ms): funding cleared, mark preserved.
    at_boundary_row = agg._finalize(_make_bucket("BTCUSDT", settlement_ms), jitter=(0, 0))
    assert at_boundary_row.mark_price == pytest.approx(66_000.0)
    assert at_boundary_row.funding_rate is None
    assert at_boundary_row.next_funding_ms is None
    assert agg.stale_marks_expired == 0

    # Post-boundary (+4s, still within 65s mark_ttl_ms): funding stays None, mark still valid.
    post_row = agg._finalize(_make_bucket("BTCUSDT", settlement_ms + 4_000), jitter=(0, 0))
    assert post_row.mark_price == pytest.approx(66_000.0)
    assert post_row.funding_rate is None
    assert post_row.next_funding_ms is None
    assert agg.stale_marks_expired == 0

    # Once past mark_ttl_ms too (+63s after mark at -3s -> age 66s > 65s): full mark expires.
    fully_stale_row = agg._finalize(_make_bucket("BTCUSDT", settlement_ms + 63_000), jitter=(0, 0))
    assert fully_stale_row.mark_price is None
    assert fully_stale_row.funding_rate is None
    assert fully_stale_row.next_funding_ms is None
    assert agg.stale_marks_expired == 1

    # Post-boundary mark update arrives with new 8h settlement target -> funding resumes.
    next_settlement_ms = settlement_ms + 28_800_000
    asyncio.run(
        agg.on_mark_price(
            MarkPriceUpdate(
                event_time_ms=settlement_ms + 64_000,
                local_recv_ms=settlement_ms + 64_010,
                symbol="BTCUSDT",
                mark_price=66_120.0,
                index_price=66_115.0,
                funding_rate=-0.00005,
                next_funding_ms=next_settlement_ms,
            )
        )
    )
    refreshed_row = agg._finalize(_make_bucket("BTCUSDT", settlement_ms + 64_000), jitter=(0, 0))
    assert refreshed_row.mark_price == pytest.approx(66_120.0)
    assert refreshed_row.funding_rate == pytest.approx(-0.00005)
    assert refreshed_row.next_funding_ms == next_settlement_ms


def test_settlement_rollover_ignores_unset_zero_next_funding_ms() -> None:
    agg = FuturesAggregator(
        database_url="postgres://stub",
        symbols=["BTCUSDT"],
        mark_ttl_ms=65_000,
    )
    asyncio.run(
        agg.on_mark_price(
            MarkPriceUpdate(
                event_time_ms=1_700_000_000_000,
                local_recv_ms=1_700_000_000_010,
                symbol="BTCUSDT",
                mark_price=65_000.0,
                index_price=64_995.0,
                funding_rate=0.0001,
                next_funding_ms=0,
            )
        )
    )
    row = agg._finalize(_make_bucket("BTCUSDT", 1_700_000_005_000), jitter=(0, 0))
    assert row.mark_price == pytest.approx(65_000.0)
    assert row.funding_rate == pytest.approx(0.0001)
    assert row.next_funding_ms == 0


# ─── Out-of-order timestamp regression & in-flight REST vs WS race ───


def test_on_mark_price_ignores_stale_out_of_order_timestamp_regression() -> None:
    agg = FuturesAggregator(
        database_url="postgres://stub",
        symbols=["BTCUSDT"],
        mark_ttl_ms=65_000,
    )
    settlement_ms = 1_700_006_400_000
    next_settlement_ms = settlement_ms + 28_800_000

    async def _run() -> None:
        # Newer live WS post-settlement mark arrives first.
        await agg.on_mark_price(
            MarkPriceUpdate(
                event_time_ms=settlement_ms + 2_000,
                local_recv_ms=settlement_ms + 2_005,
                symbol="BTCUSDT",
                mark_price=102.0,
                index_price=101.9,
                funding_rate=-0.00005,
                next_funding_ms=next_settlement_ms,
            )
        )
        assert agg.mark_frames_seen == 1

        # Delayed pre-settlement mark with older timestamp must be ignored.
        await agg.on_mark_price(
            MarkPriceUpdate(
                event_time_ms=settlement_ms - 1_000,
                local_recv_ms=settlement_ms + 2_500,
                symbol="BTCUSDT",
                mark_price=100.0,
                index_price=99.9,
                funding_rate=0.00025,
                next_funding_ms=settlement_ms,
            )
        )
        assert agg.mark_frames_seen == 1
        assert agg._latest_mark["BTCUSDT"].mark_price == pytest.approx(102.0)
        assert agg._latest_mark["BTCUSDT"].funding_rate == pytest.approx(-0.00005)
        assert agg._latest_mark["BTCUSDT"].next_funding_ms == next_settlement_ms

        # Same-millisecond update (ts_ms == prev_ts_ms) is accepted.
        await agg.on_mark_price(
            MarkPriceUpdate(
                event_time_ms=settlement_ms + 2_000,
                local_recv_ms=settlement_ms + 2_010,
                symbol="BTCUSDT",
                mark_price=102.5,
                index_price=102.4,
                funding_rate=-0.00004,
                next_funding_ms=next_settlement_ms,
            )
        )
        assert agg.mark_frames_seen == 2
        assert agg._latest_mark["BTCUSDT"].mark_price == pytest.approx(102.5)

        # Advancing timestamp (ts_ms > prev_ts_ms) is accepted.
        await agg.on_mark_price(
            MarkPriceUpdate(
                event_time_ms=settlement_ms + 3_000,
                local_recv_ms=settlement_ms + 3_005,
                symbol="BTCUSDT",
                mark_price=103.0,
                index_price=102.9,
                funding_rate=-0.00003,
                next_funding_ms=next_settlement_ms,
            )
        )
        assert agg.mark_frames_seen == 3
        assert agg._latest_mark["BTCUSDT"].mark_price == pytest.approx(103.0)

    asyncio.run(_run())


def test_in_flight_delayed_rest_response_does_not_overwrite_newer_ws_mark() -> None:
    """While REST /fapi/v1/premiumIndex is in flight carrying pre-settlement data,
    a newer live WS @markPrice@1s frame arrives for BTCUSDT. When REST returns,
    BTCUSDT must keep the newer WS mark/funding (even if REST server clock were
    ahead), while ETHUSDT (still missing WS) receives the REST update.
    """
    M.reset_for_tests()
    symbols = ["BTCUSDT", "ETHUSDT"]
    consumer = FuturesL2Consumer(symbols=symbols)
    agg = FuturesAggregator("postgresql://unused", symbols=symbols)
    settlement_ms = 1_700_006_400_000
    next_settlement_ms = settlement_ms + 28_800_000

    rest_started = threading.Event()
    allow_rest_finish = threading.Event()

    def slow_rest_http(_url: str) -> list[dict[str, object]]:
        rest_started.set()
        assert allow_rest_finish.wait(timeout=2.0)
        return [
            {
                "symbol": "BTCUSDT",
                "markPrice": "100.00",
                "indexPrice": "99.95",
                "lastFundingRate": "0.00025000",
                "nextFundingTime": settlement_ms,
                # Deliberately give REST a >= timestamp to prove the in-flight WS
                # counter guard protects BTCUSDT independently of clock skew.
                "time": settlement_ms + 2_500,
            },
            {
                "symbol": "ETHUSDT",
                "markPrice": "3000.00",
                "indexPrice": "2999.00",
                "lastFundingRate": "0.00010000",
                "nextFundingTime": next_settlement_ms,
                "time": settlement_ms + 2_500,
            },
        ]

    async def _scenario() -> int:
        rest_task = asyncio.create_task(
            apply_rest_mark_fallback(
                agg,
                symbols,
                http_get_json=slow_rest_http,
                consumer=consumer,
            )
        )
        # Wait until the worker thread has entered slow_rest_http.
        await asyncio.to_thread(rest_started.wait, 2.0)

        # Live WS post-settlement mark arrives for BTCUSDT while REST is in flight.
        consumer.mark_price_per_symbol["BTCUSDT"] += 1
        await agg.on_mark_price(
            MarkPriceUpdate(
                event_time_ms=settlement_ms + 2_000,
                local_recv_ms=settlement_ms + 2_005,
                symbol="BTCUSDT",
                mark_price=102.0,
                index_price=101.95,
                funding_rate=-0.00005,
                next_funding_ms=next_settlement_ms,
            )
        )

        # Let the delayed REST response complete.
        allow_rest_finish.set()
        return await asyncio.wait_for(rest_task, timeout=2.0)

    applied = asyncio.run(_scenario())
    # Only ETHUSDT should have been applied from REST; BTCUSDT was skipped.
    assert applied == 1
    assert agg._latest_mark["BTCUSDT"].mark_price == pytest.approx(102.0)
    assert agg._latest_mark["BTCUSDT"].funding_rate == pytest.approx(-0.00005)
    assert agg._latest_mark["BTCUSDT"].next_funding_ms == next_settlement_ms
    assert agg._latest_mark["ETHUSDT"].mark_price == pytest.approx(3000.0)

    # Emitted post-settlement 1s row preserves fresh WS mark & funding.
    row = agg._finalize(_make_bucket("BTCUSDT", settlement_ms + 2_000), jitter=(0, 0))
    assert row.mark_price == pytest.approx(102.0)
    assert row.funding_rate == pytest.approx(-0.00005)
    assert row.next_funding_ms == next_settlement_ms


def test_run_mark_fallback_loop_skips_in_flight_ws_override() -> None:
    """End-to-end check through run_mark_fallback_loop: a delayed pre-settlement
    REST response returning after a live WS mark arrived mid-request must not
    overwrite the WS mark/funding.
    """
    M.reset_for_tests()
    symbols = ["BTCUSDT"]
    consumer = FuturesL2Consumer(symbols=symbols)
    agg = FuturesAggregator("postgresql://unused", symbols=symbols)
    stop_event = asyncio.Event()
    settlement_ms = 1_700_006_400_000
    next_settlement_ms = settlement_ms + 28_800_000

    rest_started = threading.Event()
    allow_rest_finish = threading.Event()

    async def _scenario() -> int:
        loop = asyncio.get_running_loop()

        def slow_rest_http(_url: str) -> list[dict[str, object]]:
            rest_started.set()
            assert allow_rest_finish.wait(timeout=2.0)
            loop.call_soon_threadsafe(stop_event.set)
            return [
                {
                    "symbol": "BTCUSDT",
                    "markPrice": "100.00",
                    "indexPrice": "99.90",
                    "lastFundingRate": "0.00025000",
                    "nextFundingTime": settlement_ms,
                    "time": settlement_ms - 1_000,
                }
            ]

        task = asyncio.create_task(
            run_mark_fallback_loop(
                consumer,
                agg,
                symbols,
                stop_event,
                poll_interval_sec=0.01,
                http_get_json=slow_rest_http,
            )
        )
        await asyncio.to_thread(rest_started.wait, 2.0)

        # Live WS mark arrives mid-flight.
        consumer.mark_price_per_symbol["BTCUSDT"] += 1
        await agg.on_mark_price(
            MarkPriceUpdate(
                event_time_ms=settlement_ms + 1_000,
                local_recv_ms=settlement_ms + 1_005,
                symbol="BTCUSDT",
                mark_price=102.0,
                index_price=101.9,
                funding_rate=-0.00005,
                next_funding_ms=next_settlement_ms,
            )
        )
        allow_rest_finish.set()
        return await asyncio.wait_for(task, timeout=2.0)

    applied = asyncio.run(_scenario())
    assert applied == 0
    assert agg._latest_mark["BTCUSDT"].mark_price == pytest.approx(102.0)
    assert agg._latest_mark["BTCUSDT"].funding_rate == pytest.approx(-0.00005)
    assert agg._latest_mark["BTCUSDT"].next_funding_ms == next_settlement_ms


# ─── 5s REST premiumIndex fallback polling loop ───


def test_run_mark_fallback_loop_default_interval_is_five_seconds() -> None:
    sig = inspect.signature(run_mark_fallback_loop)
    assert sig.parameters["poll_interval_sec"].default == 5.0


@pytest.mark.parametrize("bad_interval", [0, 0.0, -5.0, float("nan"), float("inf"), True])
def test_run_mark_fallback_loop_rejects_invalid_poll_interval(bad_interval: object) -> None:
    symbols = ["BTCUSDT"]
    consumer = FuturesL2Consumer(symbols=symbols)
    agg = FuturesAggregator("postgresql://unused", symbols=symbols)
    stop_event = asyncio.Event()

    with pytest.raises(ValueError, match="poll_interval_sec"):
        asyncio.run(
            run_mark_fallback_loop(
                consumer,
                agg,
                symbols,
                stop_event,
                poll_interval_sec=bad_interval,  # type: ignore[arg-type]
            )
        )


@pytest.mark.parametrize("bad_raw", ["0", "0.0", "-1", "nan", "inf", "-inf", "abc", ""])
def test_parse_mark_poll_seconds_rejects_invalid_env_values(
    monkeypatch: pytest.MonkeyPatch,
    bad_raw: str,
) -> None:
    monkeypatch.setenv("HIGHFREQ_FUTURES_MARK_POLL_SECONDS", bad_raw)
    with pytest.raises(ValueError):
        _parse_mark_poll_seconds()


def test_parse_mark_poll_seconds_accepts_valid_values(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HIGHFREQ_FUTURES_MARK_POLL_SECONDS", raising=False)
    assert _parse_mark_poll_seconds() == pytest.approx(5.0)
    monkeypatch.setenv("HIGHFREQ_FUTURES_MARK_POLL_SECONDS", "2.5")
    assert _parse_mark_poll_seconds() == pytest.approx(2.5)


def test_shutdown_background_tasks_surfaces_unexpected_errors(caplog: pytest.LogCaptureFixture) -> None:
    log = logging.getLogger("test.futures_runner.shutdown")

    async def _normal_worker() -> None:
        await asyncio.sleep(60)

    async def _failing_worker() -> None:
        raise RuntimeError("background boom")

    # Cancelled tasks shut down silently without error.
    async def _run_clean() -> None:
        t1 = asyncio.create_task(_normal_worker())
        t2 = asyncio.create_task(_normal_worker())
        await asyncio.sleep(0)
        await _shutdown_background_tasks([("t1", t1), ("t2", t2)], logger=log)

    asyncio.run(_run_clean())

    # An unexpected task exception is logged and re-raised (never swallowed).
    async def _run_failing() -> None:
        t_ok = asyncio.create_task(_normal_worker())
        t_bad = asyncio.create_task(_failing_worker())
        await asyncio.sleep(0)
        await _shutdown_background_tasks(
            [("mark_fallback_task", t_bad), ("health_task", t_ok)],
            logger=log,
        )

    with caplog.at_level(logging.ERROR, logger="test.futures_runner.shutdown"):
        with pytest.raises(RuntimeError, match="background boom"):
            asyncio.run(_run_failing())

    assert "mark_fallback_task" in caplog.text
    assert "background boom" in caplog.text


def test_run_mark_fallback_loop_polls_only_missing_ws_symbols_and_stops_cleanly() -> None:
    M.reset_for_tests()
    symbols = ["BTCUSDT", "ETHUSDT"]
    consumer = FuturesL2Consumer(symbols=symbols)
    agg = FuturesAggregator("postgresql://unused", symbols=symbols)
    stop_event = asyncio.Event()

    poll_calls = 0
    payload_time = 1_700_000_000_000

    async def _scenario() -> int:
        loop = asyncio.get_running_loop()

        orig_on_mark_price = agg.on_mark_price

        async def _tracking_on_mark_price(mp: MarkPriceUpdate) -> None:
            await orig_on_mark_price(mp)
            if poll_calls == 1 and mp.symbol == "ETHUSDT":
                # After poll 1 finishes applying ETHUSDT, simulate ETHUSDT WS
                # recovering before poll 2 while BTCUSDT WS stalls.
                consumer.mark_price_per_symbol["ETHUSDT"] += 1

        agg.on_mark_price = _tracking_on_mark_price  # type: ignore[method-assign]

        def fake_http_get_json(_url: str) -> list[dict[str, object]]:
            nonlocal poll_calls, payload_time
            poll_calls += 1
            payload_time += 5_000
            if poll_calls == 2:
                # Stop cleanly right after poll 2 applies its update.
                loop.call_soon_threadsafe(stop_event.set)
            return [
                {
                    "symbol": "BTCUSDT",
                    "markPrice": f"{88000.0 + poll_calls:.2f}",
                    "indexPrice": "88000.00",
                    "lastFundingRate": "0.00010000",
                    "nextFundingTime": payload_time + 28_800_000,
                    "time": payload_time,
                },
                {
                    "symbol": "ETHUSDT",
                    "markPrice": f"{3200.0 + poll_calls:.2f}",
                    "indexPrice": "3200.00",
                    "lastFundingRate": "-0.00005000",
                    "nextFundingTime": payload_time + 28_800_000,
                    "time": payload_time,
                },
            ]

        # Seed BTCUSDT via live WS path; ETHUSDT has no WS frames.
        ws_btc = MarkPriceUpdate(
            event_time_ms=1_700_000_000_500,
            local_recv_ms=1_700_000_000_505,
            symbol="BTCUSDT",
            mark_price=89_500.0,
            index_price=89_495.0,
            funding_rate=0.0002,
            next_funding_ms=1_700_028_800_000,
        )
        await agg.on_mark_price(ws_btc)

        # Start loop so it snapshots baseline WS mark counts (0), then advance BTCUSDT via live WS.
        task = asyncio.create_task(
            run_mark_fallback_loop(
                consumer,
                agg,
                symbols,
                stop_event,
                poll_interval_sec=0.02,
                http_get_json=fake_http_get_json,
            )
        )
        await asyncio.sleep(0)
        consumer.mark_price_per_symbol["BTCUSDT"] += 1
        applied = await asyncio.wait_for(task, timeout=2.0)
        # Poll 1 updated ONLY ETHUSDT (3201.0); poll 2 updated ONLY BTCUSDT (88002.0).
        assert poll_calls == 2
        assert agg._latest_mark["ETHUSDT"].mark_price == pytest.approx(3201.0)
        assert agg._latest_mark["BTCUSDT"].mark_price == pytest.approx(88002.0)
        return applied

    applied_count = asyncio.run(_scenario())
    assert applied_count == 2


def test_run_mark_fallback_loop_skips_rest_when_all_ws_advance_and_survives_errors() -> None:
    M.reset_for_tests()
    symbols = ["BTCUSDT"]
    consumer = FuturesL2Consumer(symbols=symbols)
    agg = FuturesAggregator("postgresql://unused", symbols=symbols)
    stop_event = asyncio.Event()
    calls = 0

    async def _scenario_skip() -> int:
        # Start loop (snapshots baseline WS count), then advance WS before first poll fires.
        task = asyncio.create_task(
            run_mark_fallback_loop(
                consumer,
                agg,
                symbols,
                stop_event,
                poll_interval_sec=0.04,
                http_get_json=lambda _u: (_ for _ in ()).throw(AssertionError("REST should not be called")),
            )
        )
        await asyncio.sleep(0)
        consumer.mark_price_per_symbol["BTCUSDT"] += 1
        await asyncio.sleep(0.06)
        stop_event.set()
        return await asyncio.wait_for(task, timeout=1.0)

    assert asyncio.run(_scenario_skip()) == 0

    # Transient REST error on poll 1 must not terminate the loop; poll 2 succeeds.
    stop_event_err = asyncio.Event()

    async def _scenario_err() -> int:
        loop = asyncio.get_running_loop()

        def flaky_http(_url: str) -> list[dict[str, object]]:
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("transient network error")
            loop.call_soon_threadsafe(stop_event_err.set)
            return [
                {
                    "symbol": "BTCUSDT",
                    "markPrice": "90123.45",
                    "indexPrice": "90120.00",
                    "lastFundingRate": "0.0001",
                    "nextFundingTime": 1_700_028_800_000,
                    "time": 1_700_000_005_000,
                }
            ]

        return await asyncio.wait_for(
            run_mark_fallback_loop(
                consumer,
                agg,
                symbols,
                stop_event_err,
                poll_interval_sec=0.01,
                http_get_json=flaky_http,
            ),
            timeout=2.0,
        )

    assert asyncio.run(_scenario_err()) == 1
    assert calls == 2
    assert agg._latest_mark["BTCUSDT"].mark_price == pytest.approx(90123.45)


def test_run_mark_fallback_loop_exits_immediately_when_stop_event_preset() -> None:
    symbols = ["BTCUSDT"]
    consumer = FuturesL2Consumer(symbols=symbols)
    agg = FuturesAggregator("postgresql://unused", symbols=symbols)
    stop_event = asyncio.Event()
    stop_event.set()

    called = False

    def fail_if_called(_url: str) -> list[dict[str, object]]:
        nonlocal called
        called = True
        return []

    applied = asyncio.run(
        asyncio.wait_for(
            run_mark_fallback_loop(
                consumer,
                agg,
                symbols,
                stop_event,
                poll_interval_sec=5.0,
                http_get_json=fail_if_called,
            ),
            timeout=0.5,
        )
    )
    assert applied == 0
    assert called is False


def test_futures_runner_wires_5s_fallback_loop_without_duplicate_health_poll() -> None:
    root = Path(__file__).resolve().parents[1]
    src = (root / "app" / "highfreq" / "futures_runner.py").read_text()

    assert "HIGHFREQ_FUTURES_MARK_POLL_SECONDS" in src
    assert "run_mark_fallback_loop(" in src
    # _health_log must no longer invoke apply_rest_mark_fallback directly.
    health_section = src.split("async def _health_log", 1)[1]
    assert "apply_rest_mark_fallback(" not in health_section
