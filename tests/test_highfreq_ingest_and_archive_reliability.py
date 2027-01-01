"""TDD regression suite for NC-004:
- F01: nullable exchange_event_time_ms, last_update_id, trade_id, trade_time_ms,
       per-symbol consumer counters, reconnect hook.
- F02: retain-on-failure pending batch in Aggregator / FuturesAggregator,
       concurrent-append safety during flush, bounded backlog + overflow counters,
       honest committed per-symbol counters on L2SnapshotWriter.
- F03: trade-only microprice=0 exclusion from persisted rows, per-symbol late-event
       watermark, reconnect/gap discontinuity reset, shutdown in-flight drain.
- P0 S3 archive safety: two-run corrupt/truncated object recovery without deleting
       Postgres rows, receipt verification, OFI size verification, and rollback.
"""
from __future__ import annotations

import asyncio
import io
import json
from datetime import date
from unittest.mock import AsyncMock, MagicMock, patch

import pandas as pd
import pytest

from app.highfreq.aggregator import Aggregator
from app.highfreq.futures_aggregator import FuturesAggregator
from app.highfreq.futures_l2_consumer import FuturesL2Consumer
from app.highfreq.l2_consumer import L2Consumer, L2Snapshot, Trade
from app.highfreq.l2_snapshot_writer import L2SnapshotWriter
from tools import archive_l2_to_s3 as l2_arc
from tools import archive_ofi_1s_to_s3 as ofi_arc


def _snap(
    symbol: str = "BTCUSDT",
    event_time_ms: int = 1000,
    bid: float = 100.0,
    ask: float = 101.0,
    bid_qty: float = 2.0,
    ask_qty: float = 2.0,
) -> L2Snapshot:
    return L2Snapshot(
        event_time_ms=event_time_ms,
        local_recv_ms=event_time_ms + 5,
        symbol=symbol,
        bids=((bid, bid_qty),),
        asks=((ask, ask_qty),),
    )


def _mock_asyncpg_pool(executemany_mock: AsyncMock) -> MagicMock:
    conn = MagicMock()
    conn.executemany = executemany_mock
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=conn)
    cm.__aexit__ = AsyncMock(return_value=False)
    pool = MagicMock()
    pool.acquire = MagicMock(return_value=cm)
    pool.close = AsyncMock(return_value=None)
    return pool


# ────────────────────────────────────────────────────────────────────────────
# F01: Exchange timestamps, IDs, price validation & per-symbol counters
# ────────────────────────────────────────────────────────────────────────────


def test_f01_spot_and_futures_preserve_nullable_exchange_time_and_ids():
    partial_no_e = {
        "lastUpdateId": 987654321,
        "bids": [["77000.10", "0.5"]],
        "asks": [["77000.20", "0.6"]],
    }
    snap_spot = L2Consumer._parse_snapshot(
        partial_no_e, "btcusdt@depth20@100ms", 1700000001250,
    )
    assert snap_spot is not None
    assert snap_spot.event_time_ms == 1700000001250
    assert snap_spot.exchange_event_time_ms is None
    assert snap_spot.last_update_id == 987654321

    with_e = {
        "E": 1700000001200,
        "u": 555666,
        "s": "BTCUSDT",
        "b": [["77000.10", "0.5"]],
        "a": [["77000.20", "0.6"]],
    }
    snap_fut = FuturesL2Consumer._parse_snapshot(
        with_e, "btcusdt@depth20@100ms", 1700000001250,
    )
    assert snap_fut is not None
    assert snap_fut.exchange_event_time_ms == 1700000001200
    assert snap_fut.last_update_id == 555666

    trade_payload = {
        "e": "trade",
        "E": 1700000001100,
        "T": 1700000001095,
        "t": 424242,
        "s": "BTCUSDT",
        "p": "77000.50",
        "q": "0.25",
        "m": False,
    }
    t_spot = L2Consumer._parse_trade(trade_payload, 1700000001110)
    t_fut = FuturesL2Consumer._parse_trade(trade_payload, 1700000001110)
    for t in (t_spot, t_fut):
        assert t is not None
        assert t.trade_id == 424242
        assert t.trade_time_ms == 1700000001095


def test_f01_parsers_reject_non_positive_or_non_finite_prices_and_negative_qty():
    bad_snap_zero = {"bids": [["0", "1.0"]], "asks": [["100", "1.0"]]}
    bad_snap_nan = {"bids": [["nan", "1.0"]], "asks": [["100", "1.0"]]}
    bad_snap_neg_qty = {"bids": [["99", "-1.0"]], "asks": [["100", "1.0"]]}
    for payload in (bad_snap_zero, bad_snap_nan, bad_snap_neg_qty):
        assert L2Consumer._parse_snapshot(payload, "btcusdt@depth20@100ms", 1000) is None
        assert FuturesL2Consumer._parse_snapshot(payload, "btcusdt@depth20@100ms", 1000) is None

    bad_trade_zero = {"E": 1000, "s": "BTCUSDT", "p": "0", "q": "1.0", "m": False}
    bad_trade_inf = {"E": 1000, "s": "BTCUSDT", "p": "inf", "q": "1.0", "m": False}
    bad_trade_neg_q = {"E": 1000, "s": "BTCUSDT", "p": "100", "q": "-0.1", "m": False}
    for payload in (bad_trade_zero, bad_trade_inf, bad_trade_neg_q):
        assert L2Consumer._parse_trade(payload, 1000) is None
        assert FuturesL2Consumer._parse_trade(payload, 1000) is None


def test_f01_consumer_tracks_per_symbol_counters_and_invokes_on_reconnect():
    async def run():
        reconnect_hits = 0

        def on_reconn():
            nonlocal reconnect_hits
            reconnect_hits += 1

        c = L2Consumer(["BTCUSDT", "ETHUSDT"], on_reconnect=on_reconn)
        await c._dispatch(json.dumps({
            "stream": "btcusdt@depth20@100ms",
            "data": {"lastUpdateId": 1, "bids": [["100", "1"]], "asks": [["101", "1"]]},
        }))
        await c._dispatch(json.dumps({
            "stream": "ethusdt@trade",
            "data": {"e": "trade", "E": 1000, "T": 999, "t": 7, "s": "ETHUSDT", "p": "200", "q": "0.5", "m": True},
        }))
        assert c.snapshots_per_symbol["BTCUSDT"] == 1
        assert c.snapshots_per_symbol["ETHUSDT"] == 0
        assert c.trades_per_symbol["ETHUSDT"] == 1
        assert c.trades_per_symbol["BTCUSDT"] == 0

        # Simulate one disconnect in run_forever → on_reconnect must be triggered.
        calls = {"n": 0}

        async def fake_connect():
            calls["n"] += 1
            if calls["n"] == 1:
                raise ConnectionError("ws dropped")
            c.stop()

        async def fake_wait_for(coro, timeout):
            coro.close()
            return None

        with patch.object(c, "_connect_and_consume", side_effect=fake_connect), \
             patch("app.highfreq.l2_consumer.asyncio.wait_for", side_effect=fake_wait_for):
            await c.run_forever()
        assert reconnect_hits == 1

    asyncio.run(run())


# ────────────────────────────────────────────────────────────────────────────
# F02: Retain-on-failure, concurrent-append safety, bounded backlog, L2 stats
# ────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("agg_cls", [Aggregator, FuturesAggregator])
def test_f02_failed_flush_retains_batch_and_retries_without_data_loss(agg_cls):
    """If executemany raises on flush 1, rows MUST remain queued and succeed on
    the next flush with zero lost rows and accurate per-symbol committed count."""
    async def run():
        written_batches: list[list[tuple]] = []
        attempts = {"n": 0}

        async def fake_executemany(_sql, records):
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise RuntimeError("transient Postgres outage")
            written_batches.append(list(records))

        agg = agg_cls(
            database_url="postgresql://unused",
            symbols=["BTCUSDT"],
            flush_batch_size=2,
        )
        agg._pool = _mock_asyncpg_pool(AsyncMock(side_effect=fake_executemany))

        # 3 consecutive seconds -> emits seconds 1000 and 2000 -> triggers flush #1 (fails).
        await agg.on_snapshot(_snap("BTCUSDT", 1000))
        await agg.on_snapshot(_snap("BTCUSDT", 2000))
        await agg.on_snapshot(_snap("BTCUSDT", 3000))

        assert agg.flush_failures == 1
        assert agg.rows_written == 0
        assert agg.rows_per_symbol["BTCUSDT"] == 0
        assert [r.second_ms for r in agg._pending_writes] == [1000, 2000]

        # Second 4000 emits 3000 -> triggers flush #2 -> recovers ALL 3 rows!
        await agg.on_snapshot(_snap("BTCUSDT", 4000))
        assert agg.rows_written == 3
        assert agg.rows_per_symbol["BTCUSDT"] == 3
        assert len(agg._pending_writes) == 0
        assert [rec[0] for rec in written_batches[0]] == [1.0, 2.0, 3.0]

    asyncio.run(run())


@pytest.mark.parametrize("agg_cls", [Aggregator, FuturesAggregator])
def test_f02_concurrent_append_during_flush_not_lost(agg_cls):
    """Rows appended to _pending_writes while executemany is awaiting must
    remain queued after the committed prefix is popped."""
    async def run():
        agg = agg_cls(
            database_url="postgresql://unused",
            symbols=["BTCUSDT", "ETHUSDT"],
            flush_batch_size=2,
        )
        in_flush = asyncio.Event()
        release_flush = asyncio.Event()
        committed_ts: list[tuple[str, float]] = []

        async def fake_executemany(_sql, records):
            if not in_flush.is_set():
                in_flush.set()
                await release_flush.wait()
            for rec in records:
                committed_ts.append((rec[1], rec[0]))

        agg._pool = _mock_asyncpg_pool(AsyncMock(side_effect=fake_executemany))

        # Queue 1 BTC row (below batch_size=2) and start explicit flush().
        await agg.on_snapshot(_snap("BTCUSDT", 1000))
        await agg.on_snapshot(_snap("BTCUSDT", 2000))
        flush_task = asyncio.create_task(agg.flush())
        await in_flush.wait()

        # While flush() is paused inside executemany, ETH emits 1 row into _pending_writes.
        await agg.on_snapshot(_snap("ETHUSDT", 1000))
        await agg.on_snapshot(_snap("ETHUSDT", 2000))
        release_flush.set()
        await flush_task

        # ETH row must still be queued and flushed cleanly on the next flush().
        assert ("BTCUSDT", 1.0) in committed_ts
        assert len(agg._pending_writes) == 1
        assert agg._pending_writes[0].symbol == "ETHUSDT"
        await agg.flush()
        assert ("ETHUSDT", 1.0) in committed_ts
        assert len(agg._pending_writes) == 0

    asyncio.run(run())


@pytest.mark.parametrize("agg_cls", [Aggregator, FuturesAggregator])
def test_f02_bounded_backlog_drops_oldest_explicitly(agg_cls):
    """During prolonged DB outage, pending queue must stay bounded by
    max_pending_rows and count dropped overflow rows explicitly."""
    async def run():
        agg = agg_cls(
            database_url="postgresql://unused",
            symbols=["BTCUSDT"],
            flush_batch_size=1,
            max_pending_rows=3,
        )
        agg._pool = _mock_asyncpg_pool(AsyncMock(side_effect=RuntimeError("DB down")))

        for sec in range(1, 7):  # emits 5 rows: 1000..5000
            await agg.on_snapshot(_snap("BTCUSDT", sec * 1000))

        assert len(agg._pending_writes) == 3
        assert [r.second_ms for r in agg._pending_writes] == [3000, 4000, 5000]
        assert agg.rows_dropped_overflow == 2
        assert agg.flush_failures >= 1

    asyncio.run(run())


def test_f02_l2_snapshot_writer_tracks_committed_per_symbol_and_failures():
    """L2SnapshotWriter must NOT count failed batches as written per symbol."""
    async def run():
        w = L2SnapshotWriter(
            database_url="postgresql://unused",
            sample_every_n=1,
            flush_batch_size=2,
        )
        exec_mock = AsyncMock(side_effect=RuntimeError("DB down"))
        w._pool = _mock_asyncpg_pool(exec_mock)

        await w.on_snapshot(_snap("BTCUSDT", 1000))
        await w.on_snapshot(_snap("BTCUSDT", 2000))
        assert w.snapshots_written == 0
        assert w.snapshots_written_per_symbol.get("BTCUSDT", 0) == 0
        assert w.flush_failures == 1
        assert w.snapshots_dropped == 2

        exec_mock.side_effect = None
        await w.on_snapshot(_snap("BTCUSDT", 3000))
        await w.on_snapshot(_snap("ETHUSDT", 3000))
        assert w.snapshots_written == 2
        assert w.snapshots_written_per_symbol["BTCUSDT"] == 1
        assert w.snapshots_written_per_symbol["ETHUSDT"] == 1

    asyncio.run(run())


# ────────────────────────────────────────────────────────────────────────────
# F03: Trade-only microprice=0 guard, watermark, discontinuity reset, shutdown
# ────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("agg_cls", [Aggregator, FuturesAggregator])
def test_f03_trade_only_second_never_emits_zero_microprice_row(agg_cls):
    """A second containing ONLY trades (no L2 snapshot, n_updates=0) must NOT
    be emitted into _pending_writes with microprice=0.0."""
    async def run():
        agg = agg_cls(database_url="postgresql://unused", symbols=["BTCUSDT"])
        await agg.on_trade(Trade(1500, 1505, "BTCUSDT", price=100.0, qty=0.5, is_buyer_maker=False))
        # Next second gets a real snapshot -> closes second 1000.
        await agg.on_snapshot(_snap("BTCUSDT", 2000, bid=100.0, ask=101.0))

        assert agg.rows_emitted == 0
        assert len(agg._pending_writes) == 0
        assert agg.trade_only_buckets_dropped == 1
        assert ("BTCUSDT", 1000) not in agg._buckets

        # Next second 3000 closes valid second 2000 -> emitted with positive microprice!
        await agg.on_snapshot(_snap("BTCUSDT", 3000, bid=100.0, ask=101.0))
        assert agg.rows_emitted == 1
        assert agg._pending_writes[0].second_ms == 2000
        assert agg._pending_writes[0].microprice > 0.0

    asyncio.run(run())


@pytest.mark.parametrize("agg_cls", [Aggregator, FuturesAggregator])
def test_f03_late_trade_and_late_snapshot_dropped_by_watermark(agg_cls):
    """Late events for an already-emitted second must NOT create zombie buckets
    or corrupt _prev_snap."""
    async def run():
        agg = agg_cls(database_url="postgresql://unused", symbols=["BTCUSDT"])
        await agg.on_snapshot(_snap("BTCUSDT", 1000, bid=100.0, ask=101.0))
        await agg.on_snapshot(_snap("BTCUSDT", 2000, bid=101.0, ask=102.0))
        assert agg.rows_emitted == 1  # second 1000 emitted; watermark = 1000

        # Late trade for second 1000:
        await agg.on_trade(Trade(1800, 2100, "BTCUSDT", price=100.5, qty=1.0, is_buyer_maker=False))
        assert ("BTCUSDT", 1000) not in agg._buckets
        assert agg.late_events_dropped == 1

        # Late snapshot for second 1000 must not overwrite _prev_snap or re-open bucket 1000:
        prev_before = agg._prev_snap["BTCUSDT"]
        await agg.on_snapshot(_snap("BTCUSDT", 1900, bid=50.0, ask=51.0))
        assert agg._prev_snap["BTCUSDT"] == prev_before
        assert ("BTCUSDT", 1000) not in agg._buckets
        assert agg.late_events_dropped == 2

    asyncio.run(run())


@pytest.mark.parametrize("agg_cls", [Aggregator, FuturesAggregator])
def test_f03_reconnect_and_large_gap_reset_prev_snap_for_clean_ofi(agg_cls):
    """After on_reconnect() or a gap > max_snapshot_gap_ms, OFI must reset
    (0.0 on the first frame after discontinuity) rather than diffing across gaps."""
    async def run():
        agg = agg_cls(
            database_url="postgresql://unused",
            symbols=["BTCUSDT"],
            max_snapshot_gap_ms=5000,
        )
        # Normal tick at 1000ms.
        await agg.on_snapshot(_snap("BTCUSDT", 1000, bid=100.0, ask=101.0, bid_qty=10.0, ask_qty=10.0))

        # Reconnect happens -> _prev_snap cleared.
        agg.on_reconnect()
        assert agg.discontinuity_resets == 1

        # First frame after reconnect at 2000ms has vastly different price/qty;
        # because prev_snap was reset, its OFI MUST be 0.0 (not a fake jump!).
        await agg.on_snapshot(_snap("BTCUSDT", 2000, bid=120.0, ask=121.0, bid_qty=50.0, ask_qty=5.0))
        # Emit second 2000 via tick at 3000ms with identical book.
        await agg.on_snapshot(_snap("BTCUSDT", 3000, bid=120.0, ask=121.0, bid_qty=50.0, ask_qty=5.0))
        row_2000 = [r for r in agg._pending_writes if r.second_ms == 2000][0]
        assert row_2000.ofi == pytest.approx(0.0)

        # Now jump by 20s (> max_snapshot_gap_ms=5000) with huge book change:
        await agg.on_snapshot(_snap("BTCUSDT", 23000, bid=200.0, ask=201.0, bid_qty=99.0, ask_qty=1.0))
        await agg.on_snapshot(_snap("BTCUSDT", 24000, bid=200.0, ask=201.0, bid_qty=99.0, ask_qty=1.0))
        assert agg.discontinuity_resets == 2
        row_23000 = [r for r in agg._pending_writes if r.second_ms == 23000][0]
        assert row_23000.ofi == pytest.approx(0.0)

    asyncio.run(run())


@pytest.mark.parametrize("agg_cls", [Aggregator, FuturesAggregator])
def test_f03_flush_include_inflight_drains_valid_buckets_only(agg_cls):
    async def run():
        written: list[tuple] = []

        async def fake_exec(_sql, records):
            written.extend(records)

        agg = agg_cls(database_url="postgresql://unused", symbols=["BTCUSDT", "ETHUSDT"])
        agg._pool = _mock_asyncpg_pool(AsyncMock(side_effect=fake_exec))

        await agg.on_snapshot(_snap("BTCUSDT", 5000))
        await agg.on_trade(Trade(5500, 5505, "ETHUSDT", price=200.0, qty=1.0, is_buyer_maker=False))
        await agg.flush(include_inflight=True)

        assert len(written) == 1
        assert written[0][1] == "BTCUSDT"
        assert written[0][0] == pytest.approx(5.0)
        assert agg.trade_only_buckets_dropped == 1

    asyncio.run(run())


# ────────────────────────────────────────────────────────────────────────────
# P0 S3 Archiver Two-Run Safety (L2 & OFI)
# ────────────────────────────────────────────────────────────────────────────


class _StatefulFakeS3:
    """In-memory S3 mock that supports corrupting a PUT, failing DELETE,
    storing ContentLength + Metadata, and enforcing 404 on missing keys."""

    def __init__(self) -> None:
        self.objects: dict[str, dict] = {}
        self.corrupt_next_put_bytes: int | None = None
        self.fail_delete: bool = False
        self.fail_receipt_put: bool = False
        self.put_calls: list[str] = []
        self.delete_calls: list[str] = []

    def head_object(self, Bucket: str, Key: str) -> dict:
        if Key not in self.objects:
            raise Exception("404 NoSuchKey")
        obj = self.objects[Key]
        return {
            "ContentLength": len(obj["body"]),
            "Metadata": dict(obj["metadata"]),
        }

    def get_object(self, Bucket: str, Key: str) -> dict:
        if Key not in self.objects:
            raise Exception("404 NoSuchKey")
        body = self.objects[Key]["body"]
        return {"Body": io.BytesIO(body), "ContentLength": len(body)}

    def put_object(self, Bucket: str, Key: str, Body: bytes, **kwargs) -> dict:
        self.put_calls.append(Key)
        if self.fail_receipt_put and Key.endswith(".verified.json"):
            raise RuntimeError("receipt PUT failed")
        body = bytes(Body)
        if self.corrupt_next_put_bytes is not None and not Key.endswith(".verified.json"):
            body = Body[: self.corrupt_next_put_bytes]
            self.corrupt_next_put_bytes = None
        self.objects[Key] = {
            "body": body,
            "metadata": dict(kwargs.get("Metadata") or {}),
        }
        return {}

    def delete_object(self, Bucket: str, Key: str) -> dict:
        self.delete_calls.append(Key)
        if self.fail_delete:
            raise RuntimeError("s3 delete denied")
        self.objects.pop(Key, None)
        return {}


def _make_pg_mock(
    *,
    rows: int = 0,
    df: pd.DataFrame | None = None,
    fail_delete: bool = False,
):
    if df is not None:
        rows = len(df)
    conn = MagicMock(autocommit=False)
    cur = MagicMock()
    cur.__enter__ = MagicMock(return_value=cur)
    cur.__exit__ = MagicMock(return_value=False)
    cur.fetchone.return_value = (rows,)
    cur.rowcount = rows
    cur.fetchall.return_value = (
        list(df.itertuples(index=False, name=None)) if df is not None else []
    )
    if fail_delete:
        cur.execute.side_effect = RuntimeError("PG delete lock timeout")
    conn.cursor.return_value = cur
    return conn


def _l2_df(n: int = 10) -> pd.DataFrame:
    return pd.DataFrame({
        "ts": pd.date_range("2026-04-19", periods=n, freq="s", tz="UTC"),
        "symbol": ["BTCUSDT"] * n,
        "bids_price": [[100.0]] * n,
        "bids_qty": [[1.0]] * n,
        "asks_price": [[100.5]] * n,
        "asks_qty": [[1.0]] * n,
        "written_at": pd.date_range("2026-04-19", periods=n, freq="s", tz="UTC"),
    })


def _ofi_df(n: int = 10) -> pd.DataFrame:
    return pd.DataFrame({
        "ts": pd.date_range("2026-04-19", periods=n, freq="s", tz="UTC"),
        "symbol": ["BTCUSDT"] * n,
        "ofi": [0.5] * n,
        "microprice": [100.25] * n,
        "depth_imb": [0.1] * n,
        "spread_bps": [0.8] * n,
        "trade_imb": [0.01] * n,
        "vpin": [0.0] * n,
        "n_updates": [5] * n,
        "local_recv_ms": [2] * n,
    })


@pytest.mark.parametrize(
    ("mod", "df_factory"),
    [(l2_arc, _l2_df), (ofi_arc, _ofi_df)],
    ids=["l2", "ofi_1s"],
)
def test_archive_two_runs_corrupt_upload_never_deletes_postgres_on_retry(mod, df_factory):
    """P0 regression: Run 1 uploads truncated bytes and even fails to delete
    the corrupt object from S3. Run 2 MUST detect the unverified/corrupt object,
    re-upload cleanly, write receipt, and ONLY THEN delete from Postgres."""
    s3 = _StatefulFakeS3()
    s3.corrupt_next_put_bytes = 50  # truncated Parquet!
    s3.fail_delete = True           # corrupt object remains stranded in S3!
    df = df_factory(20)
    conn = _make_pg_mock(df=df)
    day = date(2026, 4, 19)
    key = mod.s3_key_for("BTCUSDT", day)

    # Run 1: truncated upload detected -> MUST NOT delete Postgres or write receipt!
    stats1 = mod.ArchiveStats()
    with patch.object(mod, "fetch_day_dataframe", return_value=df):
        mod.archive_one(
            conn, s3, bucket="b", symbol="BTCUSDT", day=day, dry_run=False, stats=stats1,
        )

    assert stats1.days_failed == 1
    assert stats1.days_deleted == 0
    assert stats1.days_uploaded == 0
    conn.commit.assert_not_called()
    assert key in s3.objects  # corrupt 50-byte object is STILL in S3!
    assert len(s3.objects[key]["body"]) == 50
    assert mod.receipt_key_for(key) not in s3.objects

    # Run 2: corrupt object STILL sits in S3 with size=50 > 0, no receipt.
    # MUST NOT blindly delete Postgres! Must re-upload full Parquet, verify, write receipt, THEN delete!
    s3.fail_delete = False
    stats2 = mod.ArchiveStats()
    with patch.object(mod, "fetch_day_dataframe", return_value=df):
        mod.archive_one(
            conn, s3, bucket="b", symbol="BTCUSDT", day=day, dry_run=False, stats=stats2,
        )

    assert stats2.days_failed == 0
    assert stats2.days_already_archived == 0
    assert stats2.days_uploaded == 1
    assert stats2.days_deleted == 1
    assert len(s3.objects[key]["body"]) > 50
    assert mod.receipt_key_for(key) in s3.objects
    conn.commit.assert_called_once()


@pytest.mark.parametrize(
    ("mod", "df_factory"),
    [(l2_arc, _l2_df), (ofi_arc, _ofi_df)],
    ids=["l2", "ofi_1s"],
)
def test_archive_two_runs_resumes_pg_delete_only_with_matching_receipt(mod, df_factory):
    """Run 1 verifies upload + writes receipt, then PG DELETE fails (rolls back).
    Run 2 sees matching data + receipt -> skips re-upload and completes PG DELETE."""
    s3 = _StatefulFakeS3()
    day = date(2026, 4, 19)
    key = mod.s3_key_for("BTCUSDT", day)

    # Run 1: PG delete fails after verified upload + receipt.
    df = df_factory(15)
    conn1 = _make_pg_mock(df=df, fail_delete=True)
    stats1 = mod.ArchiveStats()
    with patch.object(mod, "fetch_day_dataframe", return_value=df):
        mod.archive_one(
            conn1, s3, bucket="b", symbol="BTCUSDT", day=day, dry_run=False, stats=stats1,
        )
    assert stats1.days_uploaded == 1
    assert stats1.days_deleted == 0
    assert stats1.days_failed == 1
    conn1.rollback.assert_called_once()
    assert mod.receipt_key_for(key) in s3.objects

    puts_after_run1 = len(s3.put_calls)

    # Run 2: PG healthy -> takes verified fast path (no new PUT) and deletes PG!
    conn2 = _make_pg_mock(df=df, fail_delete=False)
    stats2 = mod.ArchiveStats()
    with patch.object(mod, "fetch_day_dataframe", return_value=df):
        mod.archive_one(
            conn2, s3, bucket="b", symbol="BTCUSDT", day=day, dry_run=False, stats=stats2,
        )
    assert len(s3.put_calls) == puts_after_run1
    assert stats2.days_already_archived == 1
    assert stats2.days_deleted == 1
    assert stats2.days_failed == 0
    conn2.commit.assert_called_once()


@pytest.mark.parametrize(
    ("mod", "df_factory"),
    [(l2_arc, _l2_df), (ofi_arc, _ofi_df)],
    ids=["l2", "ofi_1s"],
)
def test_archive_mismatched_receipt_or_zero_byte_object_triggers_reupload(mod, df_factory):
    """If data object is truncated vs its receipt's data_bytes (or 0 bytes),
    Run 2 MUST NOT delete Postgres — it must re-upload and re-verify."""
    s3 = _StatefulFakeS3()
    day = date(2026, 4, 19)
    key = mod.s3_key_for("BTCUSDT", day)
    receipt = mod.receipt_key_for(key)

    # Plant a corrupt 10-byte file alongside a receipt expecting 999 bytes.
    s3.objects[key] = {"body": b"0123456789", "metadata": {"bytes": "999"}}
    s3.objects[receipt] = {"body": b"{}", "metadata": {"data_bytes": "999"}}

    df = df_factory(12)
    conn = _make_pg_mock(df=df)
    stats = mod.ArchiveStats()
    with patch.object(mod, "fetch_day_dataframe", return_value=df):
        mod.archive_one(
            conn, s3, bucket="b", symbol="BTCUSDT", day=day, dry_run=False, stats=stats,
        )
    assert stats.days_already_archived == 0
    assert stats.days_uploaded == 1
    assert stats.days_deleted == 1
    assert len(s3.objects[key]["body"]) > 10


@pytest.mark.parametrize(
    ("mod", "df_factory"),
    [(l2_arc, _l2_df), (ofi_arc, _ofi_df)],
    ids=["l2", "ofi_1s"],
)
def test_archive_receipt_put_failure_skips_postgres_delete(mod, df_factory):
    """If writing the .verified.json receipt fails, Postgres must remain untouched."""
    s3 = _StatefulFakeS3()
    s3.fail_receipt_put = True
    conn = _make_pg_mock(rows=10)
    day = date(2026, 4, 19)
    stats = mod.ArchiveStats()
    with patch.object(mod, "fetch_day_dataframe", return_value=df_factory(10)):
        mod.archive_one(
            conn, s3, bucket="b", symbol="BTCUSDT", day=day, dry_run=False, stats=stats,
        )
    assert stats.days_failed == 1
    assert stats.days_deleted == 0
    conn.commit.assert_not_called()


# ────────────────────────────────────────────────────────────────────────────
# Adversarial review regressions (Blockers 1–5 + minor items)
# ────────────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("agg_cls", [Aggregator, FuturesAggregator])
def test_f02_aggregator_rejects_max_pending_below_batch_and_invalid_ints(agg_cls):
    with pytest.raises(ValueError, match="max_pending_rows"):
        agg_cls("postgresql://unused", ["BTCUSDT"], flush_batch_size=5, max_pending_rows=3)
    with pytest.raises(ValueError, match="flush_batch_size"):
        agg_cls("postgresql://unused", ["BTCUSDT"], flush_batch_size=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_pending_rows"):
        agg_cls("postgresql://unused", ["BTCUSDT"], max_pending_rows=0)
    with pytest.raises(ValueError, match="max_snapshot_gap_ms"):
        agg_cls("postgresql://unused", ["BTCUSDT"], max_snapshot_gap_ms=0)


@pytest.mark.parametrize("agg_cls", [Aggregator, FuturesAggregator])
def test_f03_watermark_advances_across_gaps_preventing_late_snap_and_zombie_trade(agg_cls):
    async def run():
        # A) Multi-second gap: 1000 -> 2000 -> 7000 advances closed watermark to 6000.
        agg = agg_cls("postgresql://unused", ["BTCUSDT"], max_snapshot_gap_ms=5000)
        await agg.on_snapshot(_snap("BTCUSDT", 1000, bid=100.0, ask=101.0, bid_qty=10.0, ask_qty=10.0))
        await agg.on_snapshot(_snap("BTCUSDT", 2000, bid=100.0, ask=101.0, bid_qty=10.0, ask_qty=10.0))
        await agg.on_snapshot(_snap("BTCUSDT", 7000, bid=100.0, ask=101.0, bid_qty=10.0, ask_qty=10.0))

        prev_7000 = agg._prev_snap["BTCUSDT"]
        # Late snapshot at 5000 must be dropped by watermark (6000) without touching _prev_snap.
        await agg.on_snapshot(_snap("BTCUSDT", 5000, bid=50.0, ask=51.0, bid_qty=99.0, ask_qty=1.0))
        assert agg.late_events_dropped == 1
        assert agg._prev_snap["BTCUSDT"] == prev_7000
        assert ("BTCUSDT", 5000) not in agg._buckets

        # Next live tick at 7100 computes clean OFI=0.0 against snap(7000), not snap(5000).
        await agg.on_snapshot(_snap("BTCUSDT", 7100, bid=100.0, ask=101.0, bid_qty=10.0, ask_qty=10.0))
        await agg.on_snapshot(_snap("BTCUSDT", 8000, bid=100.0, ask=101.0, bid_qty=10.0, ask_qty=10.0))
        row_7000 = [r for r in agg._pending_writes if r.second_ms == 7000][0]
        assert row_7000.ofi == pytest.approx(0.0)
        assert all(r.second_ms != 5000 for r in agg._pending_writes)

        # B) First snapshot at 5000 advances closed watermark to 4000 -> late trade 3500 dropped.
        agg2 = agg_cls("postgresql://unused", ["BTCUSDT"])
        await agg2.on_snapshot(_snap("BTCUSDT", 5000))
        await agg2.on_trade(Trade(3500, 5050, "BTCUSDT", price=100.0, qty=1.0, is_buyer_maker=False))
        assert agg2.late_events_dropped == 1
        assert agg2.trade_only_buckets_dropped == 0
        assert ("BTCUSDT", 3000) not in agg2._buckets

    asyncio.run(run())


@pytest.mark.parametrize("agg_cls", [Aggregator, FuturesAggregator])
def test_f02_cancelled_flush_retains_pending_rows(agg_cls):
    async def run():
        agg = agg_cls("postgresql://unused", ["BTCUSDT"], flush_batch_size=2)
        agg._pool = _mock_asyncpg_pool(AsyncMock(side_effect=asyncio.CancelledError()))
        await agg.on_snapshot(_snap("BTCUSDT", 1000))
        await agg.on_snapshot(_snap("BTCUSDT", 2000))
        with pytest.raises(asyncio.CancelledError):
            await agg.flush()
        assert [r.second_ms for r in agg._pending_writes] == [1000]

    asyncio.run(run())


def test_f01_parsers_handle_inf_none_symbol_bool_prices_and_invalid_mark_price():
    from app.highfreq.l2_consumer import _opt_int

    assert _opt_int(float("inf")) is None
    assert _opt_int(float("-inf")) is None
    assert _opt_int(123.7) is None
    assert _opt_int(123.0) == 123

    for cls in (L2Consumer, FuturesL2Consumer):
        assert cls._parse_snapshot(
            {"E": float("inf"), "bids": [["100", "1"]], "asks": [["101", "1"]]},
            "btcusdt@depth20@100ms",
            1000,
        ) is None
        assert cls._parse_snapshot(
            {"s": None, "bids": [["100", "1"]], "asks": [["101", "1"]]},
            "",
            1000,
        ) is None
        assert cls._parse_snapshot(
            {"bids": [[True, False]], "asks": [[True, True]]},
            "btcusdt@depth20@100ms",
            1000,
        ) is None
        assert cls._parse_trade(
            {"E": float("inf"), "s": "BTCUSDT", "p": "100", "q": "1"},
            1000,
        ) is None
        assert cls._parse_trade(
            {"E": 1000, "s": False, "p": "100", "q": "1"},
            1000,
        ) is None
        # lastUpdateId=None falls back to u; t=None falls back to a.
        snap_fb = cls._parse_snapshot(
            {"lastUpdateId": None, "u": 777, "bids": [["100", "1"]], "asks": [["101", "1"]]},
            "btcusdt@depth20@100ms",
            1000,
        )
        assert snap_fb is not None and snap_fb.last_update_id == 777
        trade_fb = cls._parse_trade(
            {"E": 1000, "s": "BTCUSDT", "p": "100", "q": "1", "t": None, "a": 888},
            1000,
        )
        assert trade_fb is not None and trade_fb.trade_id == 888

    # _parse_mark_price rejects invalid/corrupt payloads.
    base_mp = {
        "e": "markPriceUpdate",
        "E": 1711234567890,
        "s": "BTCUSDT",
        "p": "65430.10",
        "i": "65420.50",
        "r": "-0.0001",
        "T": 1711238400000,
    }
    for overrides in (
        {"p": "0"},
        {"p": "-50"},
        {"p": "nan"},
        {"p": "inf"},
        {"p": True},
        {"E": True},
        {"E": float("inf")},
        {"s": ""},
        {"s": None},
        {"s": False},
        {"r": "nan"},
        {"r": "inf"},
        {"r": True},
        {"i": "-1"},
        {"i": "nan"},
        {"i": True},
        {"T": True},
        {"T": float("inf")},
    ):
        bad = dict(base_mp, **overrides)
        assert FuturesL2Consumer._parse_mark_price(bad, 1000) is None, f"should reject {overrides}"

    # FuturesL2Consumer per-symbol counters + on_reconnect + stop guard.
    async def run_fut():
        reconn_hits = 0
        c = FuturesL2Consumer(["BTCUSDT"], on_reconnect=lambda: None)
        c.on_reconnect = lambda: None

        def bump():
            nonlocal reconn_hits
            reconn_hits += 1

        c.on_reconnect = bump
        await c._dispatch(json.dumps({"stream": "btcusdt@markPrice@1s", "data": base_mp}))
        assert c.mark_price_per_symbol["BTCUSDT"] == 1

        # If stop() was called before disconnect exception, on_reconnect must NOT fire.
        async def fail_after_stop():
            c.stop()
            raise ConnectionError("closing during shutdown")

        with patch.object(c, "_connect_and_consume", side_effect=fail_after_stop):
            await c.run_forever()
        assert reconn_hits == 0
        assert c.reconnect_count == 0

    asyncio.run(run_fut())


class _StructuredClientError(Exception):
    def __init__(self, code: str, http_status: int, message: str) -> None:
        super().__init__(message)
        self.response = {
            "Error": {"Code": code, "Message": message},
            "ResponseMetadata": {"HTTPStatusCode": http_status},
        }


@pytest.mark.parametrize("mod", [l2_arc, ofi_arc], ids=["l2", "ofi_1s"])
def test_archive_structured_non404_client_error_with_404_in_request_id_reraises(mod):
    s3 = MagicMock()
    s3.head_object.side_effect = _StructuredClientError(
        "403", 403, "Forbidden (RequestId: req-94041-xyz)",
    )
    with pytest.raises(_StructuredClientError):
        mod.s3_object_info(s3, "b", "some/key.parquet")

    # Structured 404 still returns (False, 0, {}).
    s3.head_object.side_effect = _StructuredClientError("404", 404, "Not Found")
    assert mod.s3_object_info(s3, "b", "some/key.parquet") == (False, 0, {})


@pytest.mark.parametrize("mod", [l2_arc, ofi_arc], ids=["l2", "ofi_1s"])
def test_archive_select_failure_calls_rollback(mod):
    s3 = _StatefulFakeS3()
    conn = _make_pg_mock()
    stats = mod.ArchiveStats()
    with patch.object(mod, "fetch_day_dataframe", side_effect=RuntimeError("statement timeout")):
        mod.archive_one(
            conn, s3, bucket="b", symbol="BTCUSDT",
            day=date(2026, 4, 19), dry_run=False, stats=stats,
        )
    assert stats.days_failed == 1
    conn.rollback.assert_called_once()


@pytest.mark.parametrize("mod", [l2_arc, ofi_arc], ids=["l2", "ofi_1s"])
def test_archive_asymmetric_sha256_or_missing_receipt_data_bytes_rejected(mod):
    key = mod.s3_key_for("BTCUSDT", date(2026, 4, 19))
    receipt = mod.receipt_key_for(key)

    # Case 1: data has sha256, receipt omits it -> NOT verified.
    s3 = _StatefulFakeS3()
    s3.objects[key] = {"body": b"x" * 100, "metadata": {"bytes": "100", "sha256": "abc"}}
    s3.objects[receipt] = {"body": b"{}", "metadata": {"data_bytes": "100"}}
    assert mod._is_verified_existing_archive(s3, "b", key, expected_rows=5) is False

    # Case 2: receipt has sha256, data omits it -> NOT verified.
    s3.objects[key] = {"body": b"x" * 100, "metadata": {"bytes": "100"}}
    s3.objects[receipt] = {"body": b"{}", "metadata": {"data_bytes": "100", "sha256": "abc"}}
    assert mod._is_verified_existing_archive(s3, "b", key, expected_rows=5) is False

    # Case 3: data has bytes metadata, receipt omits data_bytes -> NOT verified.
    s3.objects[key] = {"body": b"x" * 100, "metadata": {"bytes": "100"}}
    s3.objects[receipt] = {"body": b"{}", "metadata": {}}
    assert mod._is_verified_existing_archive(s3, "b", key, expected_rows=5) is False

    # Matching metadata without a valid receipt and digest is insufficient.
    s3.objects[key] = {"body": b"x" * 100, "metadata": {"bytes": "100", "sha256": "abc"}}
    s3.objects[receipt] = {"body": b"{}", "metadata": {"data_bytes": "100", "sha256": "abc"}}
    assert mod._is_verified_existing_archive(s3, "b", key, expected_rows=5) is False

    df = _l2_df(5) if mod is l2_arc else _ofi_df(5)
    raw, digest = mod.serialize_dataframe_to_parquet(df)
    content_sha256 = mod.compute_dataframe_content_sha256(df)
    s3.objects[key] = {
        "body": raw,
        "metadata": {
            "bytes": str(len(raw)),
            "rows": "5",
            "sha256": digest,
            "content_sha256": content_sha256,
        },
    }
    mod.write_archive_receipt(
        s3, "b", key,
        data_bytes=len(raw),
        rows=5,
        sha256=digest,
        content_sha256=content_sha256,
    )
    assert mod._is_verified_existing_archive(s3, "b", key, expected_rows=5) is False
    assert mod._is_verified_existing_archive(
        s3, "b", key, expected_rows=5, expected_content_sha256=content_sha256,
    ) is True


def test_runners_wire_include_inflight_shutdown_and_safe_sync_counter():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    runner_src = (root / "app" / "highfreq" / "runner.py").read_text()
    fut_runner_src = (root / "app" / "highfreq" / "futures_runner.py").read_text()

    assert "await aggregator.flush(include_inflight=True)" in runner_src
    assert "await aggregator.flush(include_inflight=True)" in fut_runner_src
    assert "delta = current - bucket" in runner_src
