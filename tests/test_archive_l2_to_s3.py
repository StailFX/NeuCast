"""Tests for ``tools.archive_l2_to_s3`` — verify-before-delete archival.

We test:
* Pure helpers (``s3_key_for``, ``days_to_archive``) — no I/O.
* The ``archive_one`` orchestrator with stateful fake Postgres + S3
  (supporting ``head_object``, ``get_object``, ``put_object``,
  ``delete_object``) — covers SHA-256 read-back verification, receipt
  validation against Postgres row counts, joint two-run fault-injection
  recovery, and post-prune idempotency.
"""
from __future__ import annotations

import hashlib
import io
import json
from datetime import date, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from tools.archive_l2_to_s3 import (
    ArchiveStats,
    archive_one,
    days_to_archive,
    delete_day_from_postgres,
    receipt_key_for,
    s3_key_for,
)


# ───────────────────────── pure helpers ─────────────────────────


def test_s3_key_for_basic():
    assert s3_key_for("BTCUSDT", date(2026, 4, 26)) == \
        "highfreq_l2/btcusdt/2026-04-26.parquet"


def test_s3_key_for_lowercases_symbol():
    assert s3_key_for("ETHUSDT", date(2026, 1, 1)) == \
        "highfreq_l2/ethusdt/2026-01-01.parquet"


def test_days_to_archive_filters_within_retention():
    """Day=today is NOT archived; day=today-7 IS archived (retention=7)."""
    today = date(2026, 4, 26)
    days = [today - timedelta(days=i) for i in range(10)]
    out = days_to_archive(days, today_utc=today, retention_days=7)
    expected = sorted(d for d in days if d < today - timedelta(days=7))
    assert out == expected


def test_days_to_archive_returns_oldest_first():
    today = date(2026, 4, 26)
    days = [date(2026, 4, 18), date(2026, 4, 10), date(2026, 4, 15)]
    out = days_to_archive(days, today_utc=today, retention_days=7)
    assert out == [date(2026, 4, 10), date(2026, 4, 15), date(2026, 4, 18)]


def test_days_to_archive_caps_at_max_days():
    """A 30-day backlog with max_days=5 → only 5 oldest processed."""
    today = date(2026, 4, 26)
    days = [today - timedelta(days=i) for i in range(30, 60)]
    out = days_to_archive(days, today_utc=today, retention_days=7, max_days=5)
    assert len(out) == 5
    assert out[0] < out[-1]


def test_days_to_archive_empty_input_returns_empty():
    assert days_to_archive([], today_utc=date(2026, 4, 26), retention_days=7) == []


# ───────────────────────── stateful test doubles ─────────────────────────


class _FakeS3:
    """In-memory S3 mock implementing head_object, get_object, put_object,
    and delete_object with configurable fault injection."""

    def __init__(self) -> None:
        self.objects: dict[str, dict] = {}
        self.corrupt_put_bytes: int | None = None
        self.corrupt_put_once: bool = False
        self.flip_put_byte: bool = False
        self.flip_put_once: bool = False
        self.fail_put: bool = False
        self.fail_delete: bool = False
        self.fail_receipt_put: bool = False
        self.corrupt_receipt_put: bool = False
        self.fail_get_object: bool = False
        self.fail_receipt_get: bool = False
        self.fail_receipt_get_once: bool = False
        self.flip_data_on_receipt_put: bool = False
        self.head_calls: list[str] = []
        self.get_calls: list[str] = []
        self.put_calls: list[str] = []
        self.delete_calls: list[str] = []

    def head_object(self, Bucket: str, Key: str) -> dict:
        self.head_calls.append(Key)
        if Key not in self.objects:
            raise Exception("404 NoSuchKey")
        obj = self.objects[Key]
        return {
            "ContentLength": len(obj["body"]),
            "Metadata": dict(obj["metadata"]),
        }

    def get_object(self, Bucket: str, Key: str) -> dict:
        self.get_calls.append(Key)
        if self.fail_receipt_get and Key.endswith(".verified.json"):
            if self.fail_receipt_get_once:
                self.fail_receipt_get = False
                self.fail_receipt_get_once = False
            raise RuntimeError("S3 receipt get_object failure")
        if self.fail_get_object and not Key.endswith(".verified.json"):
            raise RuntimeError("S3 get_object read failure")
        if Key not in self.objects:
            raise Exception("404 NoSuchKey")
        obj = self.objects[Key]
        return {
            "Body": io.BytesIO(obj["body"]),
            "ContentLength": len(obj["body"]),
            "Metadata": dict(obj["metadata"]),
        }

    def put_object(self, Bucket: str, Key: str, Body: bytes, **kwargs) -> dict:
        self.put_calls.append(Key)
        if Key.endswith(".verified.json"):
            if self.fail_receipt_put:
                raise RuntimeError("receipt PUT failed")
            receipt_body = b"{corrupt-truncated" if self.corrupt_receipt_put else bytes(Body)
            self.objects[Key] = {
                "body": receipt_body,
                "metadata": dict(kwargs.get("Metadata") or {}),
            }
            if self.flip_data_on_receipt_put:
                data_key = Key[: -len(".verified.json")]
                if data_key in self.objects and len(self.objects[data_key]["body"]) > 0:
                    mutated = bytearray(self.objects[data_key]["body"])
                    mutated[len(mutated) // 2] ^= 0xFF
                    self.objects[data_key]["body"] = bytes(mutated)
            return {}
        if self.fail_put:
            raise RuntimeError("S3 PUT failed")
        body = bytes(Body)
        if self.corrupt_put_bytes is not None:
            body = body[: self.corrupt_put_bytes]
            if self.corrupt_put_once:
                self.corrupt_put_bytes = None
        elif self.flip_put_byte and len(body) > 0:
            mutated = bytearray(body)
            mutated[len(mutated) // 2] ^= 0xFF
            body = bytes(mutated)
            if self.flip_put_once:
                self.flip_put_byte = False
        self.objects[Key] = {
            "body": body,
            "metadata": dict(kwargs.get("Metadata") or {}),
        }
        return {}

    def delete_object(self, Bucket: str, Key: str) -> dict:
        self.delete_calls.append(Key)
        if self.fail_delete:
            raise RuntimeError("S3 delete denied")
        self.objects.pop(Key, None)
        return {}


_UNSET = object()


class _FakePgConn:
    """In-memory Postgres connection mock tracking day rows, counts, and deletes."""

    def __init__(
        self,
        initial_rows: int = 100,
        *,
        df: pd.DataFrame | None = None,
        fail_delete: bool = False,
        extra_rows_on_delete: int = 0,
        replacement_df_on_delete: pd.DataFrame | None = None,
        reverse_returning: bool = False,
        forced_rowcount: object = _UNSET,
        autocommit: bool = False,
    ) -> None:
        if df is not None:
            self.df = df.copy()
        else:
            self.df = _mock_df(initial_rows)
        self.rows_remaining = len(self.df)
        self.fail_delete = fail_delete
        self.extra_rows_on_delete = extra_rows_on_delete
        self.replacement_df_on_delete = (
            replacement_df_on_delete.copy() if replacement_df_on_delete is not None else None
        )
        self.reverse_returning = reverse_returning
        self.forced_rowcount = forced_rowcount
        self.autocommit = autocommit
        self.delete_calls = 0
        self.commits = 0
        self.rollbacks = 0
        self._pending_delete = 0

    def set_df(self, df: pd.DataFrame) -> None:
        self.df = df.copy()
        self.rows_remaining = len(self.df)

    def cursor(self):
        conn = self

        class _Cur:
            def __init__(self) -> None:
                self.rowcount = 0
                self._result = None
                self._rows: list[tuple] = []

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def execute(self, sql: str, params=None) -> None:
                sql_norm = sql.strip().upper()
                if sql_norm.startswith("SELECT COUNT(*)"):
                    self._result = (conn.rows_remaining,)
                elif sql_norm.startswith("DELETE"):
                    conn.delete_calls += 1
                    if conn.fail_delete:
                        raise RuntimeError("PG delete failure")
                    if conn.replacement_df_on_delete is not None:
                        conn.df = conn.replacement_df_on_delete.copy()
                        conn.rows_remaining = len(conn.df)
                        conn.replacement_df_on_delete = None
                    if conn.extra_rows_on_delete:
                        extra = _mock_df(
                            conn.extra_rows_on_delete,
                            start="2026-04-19 03:00:00",
                        )
                        conn.df = pd.concat([conn.df, extra], ignore_index=True)
                        conn.rows_remaining = len(conn.df)
                        conn.extra_rows_on_delete = 0
                    conn._pending_delete = conn.rows_remaining
                    self.rowcount = (
                        conn.forced_rowcount
                        if conn.forced_rowcount is not _UNSET
                        else conn.rows_remaining
                    )
                    rows = list(conn.df.itertuples(index=False, name=None))
                    if conn.reverse_returning:
                        rows = list(reversed(rows))
                    self._rows = rows
                else:
                    raise AssertionError(f"Unexpected SQL: {sql}")

            def fetchone(self):
                return self._result

            def fetchall(self):
                return list(self._rows)

        return _Cur()

    def commit(self) -> None:
        self.commits += 1
        self.rows_remaining -= self._pending_delete
        if self._pending_delete > 0:
            self.df = self.df.iloc[0:0].copy()
        self._pending_delete = 0

    def rollback(self) -> None:
        self.rollbacks += 1
        self._pending_delete = 0


def _mock_df(
    n_rows: int,
    *,
    start: str = "2026-04-19",
    bid_price: float = 100.0,
) -> pd.DataFrame:
    """Minimal L2 DataFrame matching highfreq_l2_snapshots columns."""
    return pd.DataFrame({
        "ts": pd.date_range(start, periods=n_rows, freq="s", tz="UTC"),
        "symbol": ["BTCUSDT"] * n_rows,
        "bids_price": [[bid_price]] * n_rows,
        "bids_qty": [[1.0]] * n_rows,
        "asks_price": [[bid_price + 0.5]] * n_rows,
        "asks_qty": [[1.0]] * n_rows,
        "written_at": pd.date_range(start, periods=n_rows, freq="s", tz="UTC"),
    })


def _seed_verified_s3(
    s3: _FakeS3,
    key: str,
    *,
    body: bytes | None = None,
    df: pd.DataFrame | None = None,
    rows: int = 100,
) -> str:
    if body is None:
        frame = df if df is not None else _mock_df(rows)
        rows = len(frame)
        buf = io.BytesIO()
        frame.to_parquet(buf, engine="pyarrow", compression="snappy", index=False)
        body = buf.getvalue()
    sha = hashlib.sha256(body).hexdigest()
    s3.objects[key] = {
        "body": body,
        "metadata": {
            "bytes": str(len(body)),
            "rows": str(rows),
            "sha256": sha,
        },
    }
    receipt_payload = {
        "key": key,
        "data_bytes": len(body),
        "rows": rows,
        "sha256": sha,
        "verified_at": "2026-04-20T00:00:00+00:00",
    }
    s3.objects[receipt_key_for(key)] = {
        "body": json.dumps(receipt_payload, sort_keys=True).encode("utf-8"),
        "metadata": {
            "data_bytes": str(len(body)),
            "rows": str(rows),
            "sha256": sha,
        },
    }
    return sha


# ───────────────────────── archive_one branches ─────────────────────────


def test_archive_one_already_in_s3_deletes_postgres():
    """Idempotent fast-path: S3 has valid Parquet + matching receipt AND
    matching actual row content → clean up Postgres without re-upload."""
    day = date(2026, 4, 19)
    key = s3_key_for("BTCUSDT", day)
    df = _mock_df(100)
    s3 = _FakeS3()
    _seed_verified_s3(s3, key, df=df)
    conn = _FakePgConn(df=df)
    stats = ArchiveStats()

    with patch("tools.archive_l2_to_s3.fetch_day_dataframe", return_value=df):
        archive_one(
            conn, s3, bucket="b", symbol="BTCUSDT",
            day=day, dry_run=False, stats=stats,
        )

    assert s3.put_calls == []
    assert receipt_key_for(key) in s3.get_calls
    assert conn.delete_calls == 1
    assert conn.commits == 1
    assert conn.rows_remaining == 0
    assert stats.days_already_archived == 1
    assert stats.days_deleted == 1
    assert stats.rows_deleted == 100
    assert stats.days_failed == 0


def test_archive_one_dry_run_skips_postgres_delete():
    """Dry-run with verified S3 hit must NOT touch Postgres."""
    day = date(2026, 4, 19)
    key = s3_key_for("BTCUSDT", day)
    df = _mock_df(100)
    s3 = _FakeS3()
    _seed_verified_s3(s3, key, df=df)
    conn = _FakePgConn(df=df)
    stats = ArchiveStats()

    with patch("tools.archive_l2_to_s3.fetch_day_dataframe", return_value=df):
        archive_one(
            conn, s3, bucket="b", symbol="BTCUSDT",
            day=day, dry_run=True, stats=stats,
        )

    assert s3.put_calls == []
    assert conn.delete_calls == 0
    assert conn.commits == 0
    assert conn.rows_remaining == 100
    assert stats.days_already_archived == 1
    assert stats.days_deleted == 0


def test_archive_one_uploads_verifies_sha256_writes_receipt_then_deletes():
    """Happy path: upload Parquet → verify HEAD + get_object SHA-256 + length
    → write receipt JSON → DELETE from Postgres."""
    day = date(2026, 4, 19)
    key = s3_key_for("BTCUSDT", day)
    s3 = _FakeS3()
    conn = _FakePgConn(initial_rows=50)
    df = _mock_df(50)

    with patch("tools.archive_l2_to_s3.fetch_day_dataframe", return_value=df):
        stats = ArchiveStats()
        archive_one(
            conn, s3, bucket="b", symbol="BTCUSDT",
            day=day, dry_run=False, stats=stats,
        )

    assert stats.days_uploaded == 1
    assert stats.rows_uploaded == 50
    assert stats.bytes_uploaded == len(s3.objects[key]["body"])
    assert stats.days_deleted == 1
    assert stats.rows_deleted == 50
    assert stats.days_failed == 0
    assert conn.rows_remaining == 0
    assert conn.commits == 1
    # get_object MUST have been called on the Parquet key to verify SHA-256!
    assert key in s3.get_calls
    receipt = json.loads(s3.objects[receipt_key_for(key)]["body"].decode("utf-8"))
    expected_sha = hashlib.sha256(s3.objects[key]["body"]).hexdigest()
    assert receipt["key"] == key
    assert receipt["rows"] == 50
    assert receipt["data_bytes"] == len(s3.objects[key]["body"])
    assert receipt["sha256"] == expected_sha
    assert receipt["verified_at"]


def test_archive_one_size_mismatch_skips_delete():
    """Post-upload truncation → clean up unverified S3 object & DO NOT delete PG."""
    day = date(2026, 4, 19)
    key = s3_key_for("BTCUSDT", day)
    s3 = _FakeS3()
    s3.corrupt_put_bytes = 32
    conn = _FakePgConn(initial_rows=10)
    df = _mock_df(10)

    with patch("tools.archive_l2_to_s3.fetch_day_dataframe", return_value=df):
        stats = ArchiveStats()
        archive_one(
            conn, s3, bucket="b", symbol="BTCUSDT",
            day=day, dry_run=False, stats=stats,
        )

    assert stats.days_uploaded == 0
    assert stats.days_deleted == 0
    assert stats.days_failed == 1
    assert conn.delete_calls == 0
    assert conn.rows_remaining == 10
    assert key not in s3.objects
    assert receipt_key_for(key) not in s3.objects


def test_archive_one_same_length_bitflip_caught_by_sha256_skips_delete():
    """Same ContentLength & intact metadata but 1 corrupted byte in S3 body:
    HEAD alone would pass, so get_object SHA-256 read-back MUST catch it,
    clean up, skip receipt, and preserve all Postgres rows."""
    day = date(2026, 4, 19)
    key = s3_key_for("BTCUSDT", day)
    s3 = _FakeS3()
    s3.flip_put_byte = True
    conn = _FakePgConn(initial_rows=12)
    df = _mock_df(12)

    with patch("tools.archive_l2_to_s3.fetch_day_dataframe", return_value=df):
        stats = ArchiveStats()
        archive_one(
            conn, s3, bucket="b", symbol="BTCUSDT",
            day=day, dry_run=False, stats=stats,
        )

    assert key in s3.get_calls
    assert stats.days_uploaded == 0
    assert stats.days_deleted == 0
    assert stats.days_failed == 1
    assert conn.delete_calls == 0
    assert conn.rows_remaining == 12
    assert key not in s3.objects
    assert receipt_key_for(key) not in s3.objects


def test_archive_one_upload_failure_skips_delete():
    """PUT throws → don't even attempt DELETE."""
    day = date(2026, 4, 19)
    s3 = _FakeS3()
    s3.fail_put = True
    conn = _FakePgConn(initial_rows=10)
    df = _mock_df(10)

    with patch("tools.archive_l2_to_s3.fetch_day_dataframe", return_value=df):
        stats = ArchiveStats()
        archive_one(
            conn, s3, bucket="b", symbol="BTCUSDT",
            day=day, dry_run=False, stats=stats,
        )

    assert stats.days_uploaded == 0
    assert stats.days_deleted == 0
    assert stats.days_failed == 1
    assert conn.delete_calls == 0
    assert conn.rows_remaining == 10


def test_archive_one_empty_dataframe_no_op():
    """Day was in distinct_days but SELECT returns 0 rows (race/mismatch)."""
    day = date(2026, 4, 19)
    s3 = _FakeS3()
    conn = _FakePgConn(initial_rows=0)

    with patch("tools.archive_l2_to_s3.fetch_day_dataframe", return_value=pd.DataFrame()):
        stats = ArchiveStats()
        archive_one(
            conn, s3, bucket="b", symbol="BTCUSDT",
            day=day, dry_run=False, stats=stats,
        )

    assert stats.days_uploaded == 0
    assert stats.days_deleted == 0
    assert stats.days_failed == 0
    assert s3.put_calls == []
    assert conn.delete_calls == 0


def test_archive_one_head_check_fails_skips_run():
    """Initial HEAD throws (auth/network) → skip without uploading or deleting."""
    s3 = MagicMock()
    s3.head_object.side_effect = RuntimeError("auth error")
    conn = _FakePgConn(initial_rows=10)

    stats = ArchiveStats()
    archive_one(
        conn, s3, bucket="b", symbol="BTCUSDT",
        day=date(2026, 4, 19), dry_run=False, stats=stats,
    )

    s3.put_object.assert_not_called()
    assert conn.delete_calls == 0
    assert conn.rows_remaining == 10
    assert stats.days_failed == 1


# ───────────── joint two-run fault-injection regression tests ─────────────


def test_two_run_corrupt_upload_stranded_in_s3_recovers_on_run2():
    """Joint 2-run P0 test:
    Run 1 suffers a remote byte-corruption/size mismatch AND S3 cleanup
    delete fails, leaving the bad Parquet object stranded in S3 with no
    receipt -> Run 1 deletes 0 DB rows.
    Run 2 runs immediately after when S3 recovers -> detects missing
    receipt, refuses blind DELETE, re-uploads from Postgres, verifies
    get_object SHA-256 + length, writes receipt, and ONLY THEN deletes DB."""
    day = date(2026, 4, 19)
    key = s3_key_for("BTCUSDT", day)
    s3 = _FakeS3()
    s3.corrupt_put_bytes = 40
    s3.corrupt_put_once = True
    s3.fail_delete = True  # cleanup fails -> corrupt object remains stranded!
    conn = _FakePgConn(initial_rows=25)
    df = _mock_df(25)

    # Run 1
    stats1 = ArchiveStats()
    with patch("tools.archive_l2_to_s3.fetch_day_dataframe", return_value=df):
        archive_one(
            conn, s3, bucket="b", symbol="BTCUSDT",
            day=day, dry_run=False, stats=stats1,
        )

    assert stats1.days_failed == 1
    assert stats1.days_uploaded == 0
    assert stats1.days_deleted == 0
    assert conn.delete_calls == 0
    assert conn.rows_remaining == 25
    assert key in s3.objects and len(s3.objects[key]["body"]) == 40
    assert receipt_key_for(key) not in s3.objects

    # Run 2: S3 recovers
    s3.fail_delete = False
    stats2 = ArchiveStats()
    with patch("tools.archive_l2_to_s3.fetch_day_dataframe", return_value=df):
        archive_one(
            conn, s3, bucket="b", symbol="BTCUSDT",
            day=day, dry_run=False, stats=stats2,
        )

    assert stats2.days_failed == 0
    assert stats2.days_already_archived == 0
    assert stats2.days_uploaded == 1
    assert stats2.days_deleted == 1
    assert conn.rows_remaining == 0
    assert len(s3.objects[key]["body"]) > 40
    receipt = json.loads(s3.objects[receipt_key_for(key)]["body"].decode("utf-8"))
    assert receipt["rows"] == 25
    assert receipt["data_bytes"] == len(s3.objects[key]["body"])
    assert receipt["sha256"] == hashlib.sha256(s3.objects[key]["body"]).hexdigest()


def test_two_run_corrupt_upload_when_s3_stays_broken_keeps_db_intact():
    """Joint 2-run P0 test when S3 stays broken across BOTH runs:
    Run 1 flips a byte (same length!) and cleanup delete fails -> 0 DB rows deleted.
    Run 2 sees stranded object without receipt, refuses blind delete, re-uploads,
    still fails SHA-256 verification -> STILL 0 DB rows deleted."""
    day = date(2026, 4, 19)
    key = s3_key_for("BTCUSDT", day)
    s3 = _FakeS3()
    s3.flip_put_byte = True
    s3.fail_delete = True
    conn = _FakePgConn(initial_rows=30)
    df = _mock_df(30)

    for _ in range(2):
        stats = ArchiveStats()
        with patch("tools.archive_l2_to_s3.fetch_day_dataframe", return_value=df):
            archive_one(
                conn, s3, bucket="b", symbol="BTCUSDT",
                day=day, dry_run=False, stats=stats,
            )
        assert stats.days_failed == 1
        assert stats.days_uploaded == 0
        assert stats.days_deleted == 0
        assert conn.delete_calls == 0
        assert conn.rows_remaining == 30
        assert receipt_key_for(key) not in s3.objects


@pytest.mark.parametrize(
    "case",
    [
        "missing_receipt",
        "malformed_json",
        "missing_sha256",
        "short_sha256",
        "nonhex_sha256",
        "bytes_mismatch",
        "rows_less_than_db",
        "rows_greater_than_db",
        "wrong_key_in_receipt",
        "corrupt_body_without_data_meta_sha256",
    ],
)
def test_refuses_blind_delete_on_missing_or_invalid_receipt(case: str):
    """Any pre-existing S3 object with a missing, malformed, or mismatched
    receipt MUST NOT trigger blind Postgres deletion."""
    day = date(2026, 4, 19)
    key = s3_key_for("BTCUSDT", day)
    rkey = receipt_key_for(key)
    body = b"PAR1stale_payload_bytes"
    valid_sha = hashlib.sha256(body).hexdigest()

    s3 = _FakeS3()
    s3.objects[key] = {
        "body": body,
        "metadata": {"bytes": str(len(body)), "rows": "20", "sha256": valid_sha},
    }
    base_receipt = {
        "key": key,
        "data_bytes": len(body),
        "rows": 20,
        "sha256": valid_sha,
        "verified_at": "2026-04-20T00:00:00+00:00",
    }

    if case == "missing_receipt":
        pass
    elif case == "malformed_json":
        s3.objects[rkey] = {"body": b"{not-json", "metadata": {"data_bytes": str(len(body)), "sha256": valid_sha}}
    elif case == "missing_sha256":
        s3.objects[key]["metadata"].pop("sha256", None)
        bad = dict(base_receipt)
        bad.pop("sha256")
        s3.objects[rkey] = {"body": json.dumps(bad).encode(), "metadata": {"data_bytes": str(len(body)), "rows": "20"}}
    elif case == "short_sha256":
        s3.objects[key]["metadata"]["sha256"] = "abc123"
        bad = dict(base_receipt, sha256="abc123")
        s3.objects[rkey] = {"body": json.dumps(bad).encode(), "metadata": {"data_bytes": str(len(body)), "rows": "20", "sha256": "abc123"}}
    elif case == "nonhex_sha256":
        bad_sha = "z" * 64
        s3.objects[key]["metadata"]["sha256"] = bad_sha
        bad = dict(base_receipt, sha256=bad_sha)
        s3.objects[rkey] = {"body": json.dumps(bad).encode(), "metadata": {"data_bytes": str(len(body)), "rows": "20", "sha256": bad_sha}}
    elif case == "bytes_mismatch":
        bad = dict(base_receipt, data_bytes=len(body) + 10)
        s3.objects[rkey] = {"body": json.dumps(bad).encode(), "metadata": {"data_bytes": str(len(body) + 10), "sha256": valid_sha}}
    elif case == "rows_less_than_db":
        bad = dict(base_receipt, rows=10)
        s3.objects[rkey] = {"body": json.dumps(bad).encode(), "metadata": {"data_bytes": str(len(body)), "rows": "10", "sha256": valid_sha}}
    elif case == "rows_greater_than_db":
        bad = dict(base_receipt, rows=35)
        s3.objects[rkey] = {"body": json.dumps(bad).encode(), "metadata": {"data_bytes": str(len(body)), "rows": "35", "sha256": valid_sha}}
    elif case == "wrong_key_in_receipt":
        bad = dict(base_receipt, key="highfreq_l2/btcusdt/2026-04-18.parquet")
        s3.objects[rkey] = {"body": json.dumps(bad).encode(), "metadata": {"data_bytes": str(len(body)), "sha256": valid_sha}}
    elif case == "corrupt_body_without_data_meta_sha256":
        corrupted = b"X" * len(body)
        s3.objects[key] = {"body": corrupted, "metadata": {}}
        s3.objects[rkey] = {"body": json.dumps(base_receipt).encode(), "metadata": {"data_bytes": str(len(body)), "rows": "20", "sha256": valid_sha}}

    # Part A: if S3 upload fails, 0 DB rows may be deleted!
    s3.fail_put = True
    conn = _FakePgConn(initial_rows=20)
    df = _mock_df(20)
    stats = ArchiveStats()
    with patch("tools.archive_l2_to_s3.fetch_day_dataframe", return_value=df):
        archive_one(
            conn, s3, bucket="b", symbol="BTCUSDT",
            day=day, dry_run=False, stats=stats,
        )
    assert stats.days_already_archived == 0
    assert stats.days_deleted == 0
    assert stats.days_failed == 1
    assert conn.delete_calls == 0
    assert conn.rows_remaining == 20

    # Part B: once S3 is healthy, it re-uploads cleanly, writes valid receipt, then deletes!
    s3.fail_put = False
    stats2 = ArchiveStats()
    with patch("tools.archive_l2_to_s3.fetch_day_dataframe", return_value=df):
        archive_one(
            conn, s3, bucket="b", symbol="BTCUSDT",
            day=day, dry_run=False, stats=stats2,
        )
    assert stats2.days_already_archived == 0
    assert stats2.days_uploaded == 1
    assert stats2.days_deleted == 1
    assert stats2.days_failed == 0
    assert conn.rows_remaining == 0


def test_post_prune_expected_rows_zero_is_idempotent_noop():
    """If Postgres already has 0 rows (pruned on a prior verified run) and S3
    has a valid Parquet + verified receipt (rows > 0), cleanly report
    already-archived no-op without overwriting S3 with an empty Parquet file."""
    day = date(2026, 4, 19)
    key = s3_key_for("BTCUSDT", day)
    s3 = _FakeS3()
    _seed_verified_s3(s3, key, df=_mock_df(42))
    original_body = s3.objects[key]["body"]
    conn = _FakePgConn(initial_rows=0)
    stats = ArchiveStats()

    archive_one(
        conn, s3, bucket="b", symbol="BTCUSDT",
        day=day, dry_run=False, stats=stats,
    )

    assert key in s3.get_calls
    assert s3.put_calls == []
    assert s3.objects[key]["body"] == original_body
    assert conn.delete_calls == 0
    assert conn.commits == 0
    assert stats.days_already_archived == 1
    assert stats.days_uploaded == 0
    assert stats.days_deleted == 0
    assert stats.days_failed == 0


# ───────────── RC2 cross-review fault-injection regressions ─────────────


def test_retry_corrupt_same_length_parquet_with_matching_stale_receipt_never_deletes():
    """RC2 hole #2: S3 holds corrupt same-length Parquet bytes alongside a
    stale receipt whose data_bytes, rows, key, AND data metadata sha256 all
    appear to match. Run 2 MUST hash actual Parquet bytes via get_object,
    detect the mismatch, and refuse blind deletion."""
    day = date(2026, 4, 19)
    key = s3_key_for("BTCUSDT", day)
    df = _mock_df(5)
    s3 = _FakeS3()
    _seed_verified_s3(s3, key, df=df)
    original_body = s3.objects[key]["body"]
    corrupt_same_len = b"X" * len(original_body)
    assert len(corrupt_same_len) == len(original_body)
    s3.objects[key]["body"] = corrupt_same_len

    s3.fail_put = True
    conn = _FakePgConn(df=df)
    stats1 = ArchiveStats()
    with patch("tools.archive_l2_to_s3.fetch_day_dataframe", return_value=df):
        archive_one(
            conn, s3, bucket="b", symbol="BTCUSDT",
            day=day, dry_run=False, stats=stats1,
        )
    assert key in s3.get_calls
    assert stats1.days_already_archived == 0
    assert stats1.days_deleted == 0
    assert stats1.days_failed == 1
    assert conn.delete_calls == 0
    assert conn.rows_remaining == 5

    # Once S3 recovers, re-uploads clean Parquet, verifies SHA-256 + receipt, then deletes.
    s3.fail_put = False
    stats2 = ArchiveStats()
    with patch("tools.archive_l2_to_s3.fetch_day_dataframe", return_value=df):
        archive_one(
            conn, s3, bucket="b", symbol="BTCUSDT",
            day=day, dry_run=False, stats=stats2,
        )
    assert stats2.days_already_archived == 0
    assert stats2.days_uploaded == 1
    assert stats2.days_deleted == 1
    receipt = json.loads(s3.objects[receipt_key_for(key)]["body"])
    assert receipt["sha256"] == hashlib.sha256(s3.objects[key]["body"]).hexdigest()
    assert s3.objects[key]["body"] != corrupt_same_len
    assert stats2.days_failed == 0
    assert conn.rows_remaining == 0


def test_corrupt_receipt_on_put_or_get_or_missing_get_object_refuses_delete():
    """RC2 holes #1 & #2: unreadable receipt after PUT, failed receipt GET, or
    an S3 client without get_object MUST fail verification with 0 DB deletes."""
    day = date(2026, 4, 19)
    key = s3_key_for("BTCUSDT", day)

    # Case A: receipt PUT silently stores corrupt JSON -> post-PUT get_object catches it.
    s3_bad_put = _FakeS3()
    s3_bad_put.corrupt_receipt_put = True
    conn_a = _FakePgConn(initial_rows=5)
    stats_a = ArchiveStats()
    with patch("tools.archive_l2_to_s3.fetch_day_dataframe", return_value=_mock_df(5)):
        archive_one(
            conn_a, s3_bad_put, bucket="b", symbol="BTCUSDT",
            day=day, dry_run=False, stats=stats_a,
        )
    assert receipt_key_for(key) in s3_bad_put.put_calls
    assert stats_a.days_failed == 1
    assert stats_a.days_uploaded == 0
    assert stats_a.days_deleted == 0
    assert conn_a.delete_calls == 0
    assert conn_a.rows_remaining == 5
    assert receipt_key_for(key) in s3_bad_put.get_calls

    # Case B: receipt GET raises on Run 2 -> fails safely, 0 DB deletes.
    s3_bad_get = _FakeS3()
    _seed_verified_s3(s3_bad_get, key, rows=5)
    s3_bad_get.fail_receipt_get = True
    conn_b = _FakePgConn(initial_rows=5)
    stats_b = ArchiveStats()
    with patch("tools.archive_l2_to_s3.fetch_day_dataframe", return_value=_mock_df(5)):
        archive_one(
            conn_b, s3_bad_get, bucket="b", symbol="BTCUSDT",
            day=day, dry_run=False, stats=stats_b,
        )
    assert receipt_key_for(key) in s3_bad_get.get_calls
    assert stats_b.days_failed == 1
    assert stats_b.days_deleted == 0
    assert conn_b.delete_calls == 0
    assert conn_b.rows_remaining == 5

    # Case C: S3 client lacking get_object completely -> NEVER bypasses verification!
    backing = _FakeS3()
    s3_no_get = SimpleNamespace(
        head_object=backing.head_object,
        put_object=backing.put_object,
        delete_object=backing.delete_object,
    )
    conn_c = _FakePgConn(initial_rows=5)
    stats_c = ArchiveStats()
    with patch("tools.archive_l2_to_s3.fetch_day_dataframe", return_value=_mock_df(5)):
        archive_one(
            conn_c, s3_no_get, bucket="b", symbol="BTCUSDT",
            day=day, dry_run=False, stats=stats_c,
        )
    assert stats_c.days_failed == 1
    assert stats_c.days_uploaded == 0
    assert stats_c.days_deleted == 0
    assert conn_c.delete_calls == 0
    assert conn_c.rows_remaining == 5


@pytest.mark.parametrize("retry", [False, True])
def test_late_row_inserted_between_select_and_delete_rolls_back_and_raises(retry):
    """RC2 hole #3: if a 6th row lands between SELECT (5 rows archived) and
    DELETE (6 rows matched), the transaction MUST roll back, commit 0 deletes,
    and raise RuntimeError."""
    day = date(2026, 4, 19)
    s3 = _FakeS3()
    if retry:
        _seed_verified_s3(s3, s3_key_for("BTCUSDT", day), rows=5)
    conn = _FakePgConn(initial_rows=5, extra_rows_on_delete=1)
    stats = ArchiveStats()

    with patch("tools.archive_l2_to_s3.fetch_day_dataframe", return_value=_mock_df(5)):
        with pytest.raises(RuntimeError, match="archived 5 rows but DELETE matched 6"):
            archive_one(
                conn, s3, bucket="b", symbol="BTCUSDT",
                day=day, dry_run=False, stats=stats,
            )

    assert conn.commits == 0
    assert conn.rollbacks == 1
    assert conn.rows_remaining == 6
    assert stats.days_deleted == 0
    assert stats.days_failed == 1


def test_delete_refuses_autocommit_connection():
    """Transactional rollback guard must reject autocommit=True connections."""
    conn = _FakePgConn(initial_rows=5, autocommit=True)
    with pytest.raises(RuntimeError, match="autocommit"):
        delete_day_from_postgres(conn, "BTCUSDT", date(2026, 4, 19), expected_rows=5)
    assert conn.delete_calls == 0
    assert conn.rows_remaining == 5


@pytest.mark.parametrize("count", [None, True, False, -1, 5.0, "5"])
def test_invalid_postgres_count_cannot_authorize_retry(count):
    day = date(2026, 4, 19)
    s3 = _FakeS3()
    _seed_verified_s3(s3, s3_key_for("BTCUSDT", day), rows=5)
    conn = _FakePgConn(initial_rows=5)
    stats = ArchiveStats()
    with (
        patch("tools.archive_l2_to_s3.fetch_day_row_count", return_value=count),
        patch("tools.archive_l2_to_s3.fetch_day_dataframe", return_value=_mock_df(5)),
    ):
        archive_one(
            conn, s3, bucket="b", symbol="BTCUSDT",
            day=day, dry_run=False, stats=stats,
        )
    assert stats.days_failed == 1
    assert not s3.put_calls
    assert conn.delete_calls == 0
    assert conn.rows_remaining == 5


# ───────────── B2 recovery regressions (content identity, divergence, post-receipt, DELETE) ─────────────


def test_after_prune_five_new_rows_one_hour_later_halts_without_deleting_or_overwriting():
    """After a successful 5-row prune, supplying 5 NEW rows one hour later on
    the same day MUST NOT delete the new rows and MUST NOT overwrite the
    existing valid S3 archive or receipt."""
    day = date(2026, 4, 19)
    key = s3_key_for("BTCUSDT", day)
    rkey = receipt_key_for(key)
    s3 = _FakeS3()
    df_first = _mock_df(5, start="2026-04-19 00:00:00")
    conn = _FakePgConn(df=df_first)

    stats1 = ArchiveStats()
    with patch("tools.archive_l2_to_s3.fetch_day_dataframe", return_value=df_first):
        archive_one(
            conn, s3, bucket="b", symbol="BTCUSDT",
            day=day, dry_run=False, stats=stats1,
        )
    assert stats1.days_uploaded == 1
    assert stats1.days_deleted == 1
    assert conn.rows_remaining == 0

    original_data = s3.objects[key]["body"]
    original_receipt = s3.objects[rkey]["body"]
    puts_after_run1 = len(s3.put_calls)
    deletes_after_run1 = len(s3.delete_calls)

    # Supply 5 NEW rows 1 hour later on the same day.
    df_later = _mock_df(5, start="2026-04-19 01:00:00")
    conn.set_df(df_later)
    stats2 = ArchiveStats()
    with patch("tools.archive_l2_to_s3.fetch_day_dataframe", return_value=df_later):
        archive_one(
            conn, s3, bucket="b", symbol="BTCUSDT",
            day=day, dry_run=False, stats=stats2,
        )

    assert stats2.days_failed == 1
    assert stats2.days_already_archived == 0
    assert stats2.days_uploaded == 0
    assert stats2.days_deleted == 0
    assert conn.rows_remaining == 5
    assert conn.delete_calls == 1  # only from Run 1
    assert conn.commits == 1       # only from Run 1
    assert len(s3.put_calls) == puts_after_run1
    assert len(s3.delete_calls) == deletes_after_run1
    assert s3.objects[key]["body"] == original_data
    assert s3.objects[rkey]["body"] == original_receipt


def test_after_prune_single_late_row_halts_without_overwriting_existing_archive():
    """After a successful 5-row prune, a single late row on the same day MUST
    halt safely without overwriting the prior 5-row S3 archive or deleting the
    late row from Postgres."""
    day = date(2026, 4, 19)
    key = s3_key_for("BTCUSDT", day)
    rkey = receipt_key_for(key)
    s3 = _FakeS3()
    df_first = _mock_df(5, start="2026-04-19 00:00:00")
    conn = _FakePgConn(df=df_first)

    stats1 = ArchiveStats()
    with patch("tools.archive_l2_to_s3.fetch_day_dataframe", return_value=df_first):
        archive_one(
            conn, s3, bucket="b", symbol="BTCUSDT",
            day=day, dry_run=False, stats=stats1,
        )
    assert stats1.days_uploaded == 1
    assert stats1.days_deleted == 1
    assert conn.rows_remaining == 0

    original_data = s3.objects[key]["body"]
    original_receipt = s3.objects[rkey]["body"]
    puts_after_run1 = len(s3.put_calls)

    df_late = _mock_df(1, start="2026-04-19 02:00:00")
    conn.set_df(df_late)
    stats2 = ArchiveStats()
    with patch("tools.archive_l2_to_s3.fetch_day_dataframe", return_value=df_late):
        archive_one(
            conn, s3, bucket="b", symbol="BTCUSDT",
            day=day, dry_run=False, stats=stats2,
        )

    assert stats2.days_failed == 1
    assert stats2.days_already_archived == 0
    assert stats2.days_uploaded == 0
    assert stats2.days_deleted == 0
    assert conn.rows_remaining == 1
    assert conn.delete_calls == 1
    assert len(s3.put_calls) == puts_after_run1
    assert s3.objects[key]["body"] == original_data
    assert s3.objects[rkey]["body"] == original_receipt


def test_after_prune_same_timestamps_changed_values_halts_without_deleting_or_overwriting():
    """Five rows under the exact same timestamps with changed column values
    MUST be treated as divergent: preserve both S3 archive and Postgres rows."""
    day = date(2026, 4, 19)
    key = s3_key_for("BTCUSDT", day)
    rkey = receipt_key_for(key)
    s3 = _FakeS3()
    df_orig = _mock_df(5, start="2026-04-19 00:00:00", bid_price=100.0)
    conn = _FakePgConn(df=df_orig)

    stats1 = ArchiveStats()
    with patch("tools.archive_l2_to_s3.fetch_day_dataframe", return_value=df_orig):
        archive_one(
            conn, s3, bucket="b", symbol="BTCUSDT",
            day=day, dry_run=False, stats=stats1,
        )
    assert stats1.days_uploaded == 1
    assert stats1.days_deleted == 1

    original_data = s3.objects[key]["body"]
    original_receipt = s3.objects[rkey]["body"]
    puts_after_run1 = len(s3.put_calls)

    df_changed = _mock_df(5, start="2026-04-19 00:00:00", bid_price=105.0)
    conn.set_df(df_changed)
    stats2 = ArchiveStats()
    with patch("tools.archive_l2_to_s3.fetch_day_dataframe", return_value=df_changed):
        archive_one(
            conn, s3, bucket="b", symbol="BTCUSDT",
            day=day, dry_run=False, stats=stats2,
        )

    assert stats2.days_failed == 1
    assert stats2.days_already_archived == 0
    assert stats2.days_uploaded == 0
    assert stats2.days_deleted == 0
    assert conn.rows_remaining == 5
    assert conn.delete_calls == 1
    assert len(s3.put_calls) == puts_after_run1
    assert s3.objects[key]["body"] == original_data
    assert s3.objects[rkey]["body"] == original_receipt


@pytest.mark.parametrize("retry", [False, True])
@pytest.mark.parametrize("mutation", ["new_timestamps", "changed_values"])
def test_equivalent_count_replacement_at_prune_rolls_back_and_raises(retry: bool, mutation: str):
    """If 5 rows are replaced with 5 DIFFERENT rows between SELECT and DELETE
    (same rowcount=5), transactional DELETE RETURNING comparison MUST roll back
    and raise RuntimeError without committing any deletion."""
    day = date(2026, 4, 19)
    df_orig = _mock_df(5, start="2026-04-19 00:00:00", bid_price=100.0)
    if mutation == "new_timestamps":
        df_replacement = _mock_df(5, start="2026-04-19 01:00:00", bid_price=100.0)
    else:
        df_replacement = _mock_df(5, start="2026-04-19 00:00:00", bid_price=107.0)

    s3 = _FakeS3()
    if retry:
        _seed_verified_s3(s3, s3_key_for("BTCUSDT", day), df=df_orig)
    conn = _FakePgConn(df=df_orig, replacement_df_on_delete=df_replacement)
    stats = ArchiveStats()

    with patch("tools.archive_l2_to_s3.fetch_day_dataframe", return_value=df_orig):
        with pytest.raises(RuntimeError, match="content"):
            archive_one(
                conn, s3, bucket="b", symbol="BTCUSDT",
                day=day, dry_run=False, stats=stats,
            )

    assert conn.commits == 0
    assert conn.rollbacks == 1
    assert conn.rows_remaining == 5
    assert stats.days_deleted == 0
    assert stats.days_failed == 1


@pytest.mark.parametrize("path", ["fresh", "repair"])
def test_data_byte_flipped_during_receipt_put_aborts_before_delete(path: str):
    """Flipping a data byte during receipt PUT on either fresh or repair paths
    MUST be caught by final combined data+receipt revalidation before DELETE."""
    day = date(2026, 4, 19)
    key = s3_key_for("BTCUSDT", day)
    df = _mock_df(5)
    s3 = _FakeS3()
    if path == "repair":
        s3.objects[key] = {"body": b"truncated-incomplete", "metadata": {"bytes": "999"}}
    s3.flip_data_on_receipt_put = True
    conn = _FakePgConn(df=df)
    stats = ArchiveStats()

    with patch("tools.archive_l2_to_s3.fetch_day_dataframe", return_value=df):
        archive_one(
            conn, s3, bucket="b", symbol="BTCUSDT",
            day=day, dry_run=False, stats=stats,
        )

    assert stats.days_failed == 1
    assert stats.days_uploaded == 0
    assert stats.days_deleted == 0
    assert conn.delete_calls == 0
    assert conn.commits == 0
    assert conn.rows_remaining == 5


@pytest.mark.parametrize(
    ("expected_rows", "bad_rowcount"),
    [(1, True), (5, 5.0), (5, None), (5, -1), (5, "5")],
)
def test_delete_rolls_back_on_non_integral_or_bool_rowcount(
    expected_rows: int, bad_rowcount: object,
):
    """DELETE rowcount must pass _valid_count before comparing; True/1 and
    5.0/5 must roll back and raise."""
    conn = _FakePgConn(initial_rows=expected_rows, forced_rowcount=bad_rowcount)
    with pytest.raises(RuntimeError, match="Refusing to commit prune"):
        delete_day_from_postgres(
            conn, "BTCUSDT", date(2026, 4, 19), expected_rows=expected_rows,
        )
    assert conn.commits == 0
    assert conn.rollbacks == 1
    assert conn.rows_remaining == expected_rows


def test_retry_prune_with_reversed_returning_and_transient_get_error_preserves_s3():
    """Retry prune succeeds when RETURNING rows arrive out of order, and a
    transient S3 GET error on an existing valid archive never overwrites S3."""
    day = date(2026, 4, 19)
    key = s3_key_for("BTCUSDT", day)
    df = _mock_df(5)
    s3 = _FakeS3()
    _seed_verified_s3(s3, key, df=df)
    original_data = s3.objects[key]["body"]

    # Transient receipt GET failure must NOT overwrite existing valid S3 object.
    s3.fail_receipt_get = True
    s3.fail_receipt_get_once = True
    conn = _FakePgConn(df=df, reverse_returning=True)
    stats1 = ArchiveStats()
    with patch("tools.archive_l2_to_s3.fetch_day_dataframe", return_value=df):
        archive_one(
            conn, s3, bucket="b", symbol="BTCUSDT",
            day=day, dry_run=False, stats=stats1,
        )
    assert stats1.days_failed == 1
    assert s3.put_calls == []
    assert s3.objects[key]["body"] == original_data
    assert conn.delete_calls == 0

    # Retry once S3 GET recovers: identical content + reversed RETURNING succeeds!
    stats2 = ArchiveStats()
    with patch("tools.archive_l2_to_s3.fetch_day_dataframe", return_value=df):
        archive_one(
            conn, s3, bucket="b", symbol="BTCUSDT",
            day=day, dry_run=False, stats=stats2,
        )
    assert stats2.days_failed == 0
    assert stats2.days_already_archived == 1
    assert stats2.days_deleted == 1
    assert s3.put_calls == []
    assert conn.rows_remaining == 0
