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


class _FakePgConn:
    """In-memory Postgres connection mock tracking day row counts and deletes."""

    def __init__(
        self,
        initial_rows: int = 100,
        *,
        fail_delete: bool = False,
        extra_rows_on_delete: int = 0,
        autocommit: bool = False,
    ) -> None:
        self.rows_remaining = initial_rows
        self.fail_delete = fail_delete
        self.extra_rows_on_delete = extra_rows_on_delete
        self.autocommit = autocommit
        self.delete_calls = 0
        self.commits = 0
        self.rollbacks = 0
        self._pending_delete = 0

    def cursor(self):
        conn = self

        class _Cur:
            def __init__(self) -> None:
                self.rowcount = 0
                self._result = None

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
                    if conn.extra_rows_on_delete:
                        conn.rows_remaining += conn.extra_rows_on_delete
                        conn.extra_rows_on_delete = 0
                    conn._pending_delete = conn.rows_remaining
                    self.rowcount = conn.rows_remaining
                else:
                    raise AssertionError(f"Unexpected SQL: {sql}")

            def fetchone(self):
                return self._result

        return _Cur()

    def commit(self) -> None:
        self.commits += 1
        self.rows_remaining -= self._pending_delete
        self._pending_delete = 0

    def rollback(self) -> None:
        self.rollbacks += 1
        self._pending_delete = 0


def _mock_df(n_rows: int) -> pd.DataFrame:
    """Minimal L2 DataFrame matching highfreq_l2_snapshots columns."""
    return pd.DataFrame({
        "ts": pd.date_range("2026-04-19", periods=n_rows, freq="s", tz="UTC"),
        "symbol": ["BTCUSDT"] * n_rows,
        "bids_price": [[100.0]] * n_rows,
        "bids_qty": [[1.0]] * n_rows,
        "asks_price": [[100.5]] * n_rows,
        "asks_qty": [[1.0]] * n_rows,
        "written_at": pd.date_range("2026-04-19", periods=n_rows, freq="s", tz="UTC"),
    })


def _seed_verified_s3(s3: _FakeS3, key: str, *, body: bytes = b"PAR1validparquet", rows: int = 100) -> str:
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
    """Idempotent fast-path: S3 has valid Parquet + matching receipt (bytes,
    rows == DB count, 64-hex sha256) → clean up Postgres without re-upload."""
    day = date(2026, 4, 19)
    key = s3_key_for("BTCUSDT", day)
    s3 = _FakeS3()
    _seed_verified_s3(s3, key, rows=100)
    conn = _FakePgConn(initial_rows=100)
    stats = ArchiveStats()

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
    s3 = _FakeS3()
    _seed_verified_s3(s3, key, rows=100)
    conn = _FakePgConn(initial_rows=100)
    stats = ArchiveStats()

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
    original_body = b"PAR1original_archive_bytes"
    _seed_verified_s3(s3, key, body=original_body, rows=42)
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
    original_body = b"PAR1original_valid_parquet_bytes"
    corrupt_same_len = b"X" * len(original_body)
    assert len(corrupt_same_len) == len(original_body)
    s3 = _FakeS3()
    _seed_verified_s3(s3, key, body=original_body, rows=5)
    s3.objects[key]["body"] = corrupt_same_len

    s3.fail_put = True
    conn = _FakePgConn(initial_rows=5)
    df = _mock_df(5)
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
