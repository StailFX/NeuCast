"""Archive ``highfreq_l2_snapshots`` rows older than N days to S3.

Atomic per-(symbol, day) workflow with **verify-before-delete** so a
crash mid-run can never lose data. Designed to be invoked as a daily
systemd oneshot (see ``deploy/neucast-l2-archive.{service,timer}``).

Algorithm
---------

For each (symbol, calendar-day-UTC) pair where the day is at least
``--retention-days`` days old AND there are rows in Postgres:

    1. Build the S3 key: ``highfreq_l2/{symbol}/{YYYY-MM-DD}.parquet``
       and receipt key: ``{key}.verified.json``.
    2. Query S3 HEAD on the Parquet key. If it exists, query Postgres for
       ``expected_rows`` and validate the companion ``.verified.json``
       receipt via ``get_object`` + JSON schema (``key``, positive
       ``rows == expected_rows`` when ``expected_rows > 0``,
       ``data_bytes == ContentLength``, valid 64-hex ``sha256``).
       Hash the stored Parquet bytes and compare with the receipt.
       * If already verified and ``expected_rows == 0`` → clean no-op
         (never overwrite S3 with an empty 0-row Parquet).
       * If already verified and ``expected_rows > 0`` → skip to (6).
       * Otherwise → continue (never delete Postgres on an unverified,
         corrupt, or row-mismatched S3 object).
    3. SELECT all rows for (symbol, day) from Postgres → pandas DataFrame.
    4. Serialise to Parquet (snappy), compute exact ``sha256`` + byte length,
       and PUT to S3 with ``rows``, ``bytes``, and ``sha256`` metadata.
    5. Verify the uploaded object via HEAD + ``get_object`` read-back
       (exact byte length AND cryptographic SHA-256 digest match), then PUT
       and read back the receipt. On failure, clean up the unverified
       objects (best effort) and leave Postgres untouched.
    6. ONLY THEN: ``DELETE FROM highfreq_l2_snapshots WHERE day=...
       AND symbol=...`` in a transaction. Roll back if the deleted count
       differs from the verified row count.

If step 4 or 5 fails, data remains in Postgres. Each retry checks the
stored receipt and Parquet bytes before deciding whether to re-upload.

Safety guarantees
-----------------

1. **No data loss**: every row is in S3 (verified by SHA-256 read-back) before being
   deleted from Postgres.
2. **Idempotent**: re-running on the same data is safe (skips already-
   archived days).
3. **Per-symbol-per-day partial progress**: if BTCUSDT day-N succeeds
   but ETHUSDT day-N fails, BTC is deleted from PG, ETH stays in PG
   for next-run retry. Independent.
4. **Bounded memory**: one (symbol, day) at a time → max ~30 MB
   DataFrame × snappy → ~10 MB upload. Tokyo VPS handles it trivially.

CLI
---

    python -m tools.archive_l2_to_s3 \\
        --retention-days 7 \\
        [--dry-run]              # log what we'd do, don't upload/delete
        [--symbol BTCUSDT]       # restrict to one symbol
        [--max-days 30]          # cap how many days to process per run
                                 # (defends against catching up after
                                 # multi-week downtime exploding S3 calls)
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import math
import os
import struct
import sys
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from typing import Optional

logger = logging.getLogger(__name__)


# ──────────────────────────────────────────────────────────────────────
# Pure helpers (testable without S3 / Postgres)
# ──────────────────────────────────────────────────────────────────────


def s3_key_for(symbol: str, day: date) -> str:
    """``s3://bucket/highfreq_l2/btcusdt/2026-04-26.parquet`` style key."""
    return f"highfreq_l2/{symbol.lower()}/{day.isoformat()}.parquet"


def receipt_key_for(data_key: str) -> str:
    """Verification receipt sidecar key written ONLY after post-upload HEAD passes."""
    return f"{data_key}.verified.json"


@dataclass(frozen=True)
class ArchiveTask:
    """One unit of archival work: upload (symbol, day) and delete."""
    symbol: str
    day: date


def days_to_archive(
    distinct_days: list[date],
    *,
    today_utc: date,
    retention_days: int,
    max_days: Optional[int] = None,
) -> list[date]:
    """Filter days older than ``retention_days`` from today.

    Caps to ``max_days`` oldest entries — prevents a multi-week catch-up
    from doing a thundering-herd of S3 calls (each call costs API quota
    on Yandex's grant).
    """
    cutoff = today_utc - timedelta(days=int(retention_days))
    eligible = sorted(d for d in distinct_days if d < cutoff)
    if max_days is not None and max_days > 0:
        eligible = eligible[:max_days]
    return eligible


# ──────────────────────────────────────────────────────────────────────
# DB + S3 layer
# ──────────────────────────────────────────────────────────────────────


def fetch_distinct_days(conn, symbol: str) -> list[date]:
    """Days for which we have at least one row, ASCending."""
    with conn.cursor() as cur:
        cur.execute(
            "SELECT DISTINCT date_trunc('day', ts AT TIME ZONE 'UTC')::date AS d "
            "FROM highfreq_l2_snapshots WHERE symbol = %s ORDER BY d ASC",
            (symbol,),
        )
        return [row[0] for row in cur.fetchall()]


def fetch_day_dataframe(conn, symbol: str, day: date):
    """Return pandas DataFrame for one (symbol, day). Imported lazily so
    pure-helper tests don't need pandas/pyarrow installed."""
    import pandas as pd  # noqa: WPS433

    next_day = day + timedelta(days=1)
    sql = (
        "SELECT ts, symbol, bids_price, bids_qty, asks_price, asks_qty, "
        "       written_at "
        "  FROM highfreq_l2_snapshots "
        " WHERE symbol = %(s)s "
        "   AND ts >= %(d_start)s::timestamptz "
        "   AND ts <  %(d_end)s::timestamptz "
        " ORDER BY ts ASC"
    )
    return pd.read_sql_query(
        sql, conn,
        params={"s": symbol, "d_start": day.isoformat(), "d_end": next_day.isoformat()},
    )


_HEX_DIGITS = frozenset("0123456789abcdefABCDEF")
_UTC_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_L2_COLUMN_TYPES: tuple[tuple[str, str], ...] = (
    ("ts", "ts"),
    ("symbol", "str"),
    ("bids_price", "float_list"),
    ("bids_qty", "float_list"),
    ("asks_price", "float_list"),
    ("asks_qty", "float_list"),
    ("written_at", "ts"),
)
_L2_COLUMNS: tuple[str, ...] = tuple(name for name, _ in _L2_COLUMN_TYPES)


def _encode_float(value: object, *, np_mod) -> bytes:
    if value is None:
        return b"\x00"
    if isinstance(value, (bool, np_mod.bool_)):
        raise TypeError(f"Boolean is not a valid float value: {value!r}")
    f = float(value)
    if math.isnan(f):
        return b"\x00"
    if f == 0.0:
        f = 0.0
    return b"F" + struct.pack("!d", f)


def _encode_field(kind: str, value: object, *, pd_mod, np_mod) -> bytes:
    if value is None or value is pd_mod.NA:
        return b"\x00"
    if kind == "float_list":
        if isinstance(value, (float, np_mod.floating)) and math.isnan(float(value)):
            return b"\x00"
        if not isinstance(value, (list, tuple, np_mod.ndarray)):
            raise TypeError(f"Expected sequence for float_list, got {type(value)!r}")
        encoded_items = [_encode_float(item, np_mod=np_mod) for item in value]
        return b"L" + struct.pack("!I", len(encoded_items)) + b"".join(encoded_items)
    if kind == "ts":
        if isinstance(value, pd_mod.Timestamp):
            if pd_mod.isna(value):
                return b"\x00"
            ts = value.tz_localize("UTC") if value.tzinfo is None else value.tz_convert("UTC")
            ns = int(ts.as_unit("ns").value)
        elif isinstance(value, datetime):
            dt = value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)
            delta = dt - _UTC_EPOCH
            ns = ((delta.days * 86400 + delta.seconds) * 1_000_000 + delta.microseconds) * 1_000
        else:
            ts = pd_mod.Timestamp(value)
            if pd_mod.isna(ts):
                return b"\x00"
            ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
            ns = int(ts.as_unit("ns").value)
        encoded = str(ns).encode("ascii")
        return b"T" + struct.pack("!I", len(encoded)) + encoded
    if kind == "str":
        if isinstance(value, (float, np_mod.floating)) and math.isnan(float(value)):
            return b"\x00"
        if pd_mod.isna(value):
            return b"\x00"
        if not isinstance(value, str):
            raise TypeError(f"Expected str, got {type(value)!r}")
        encoded = value.encode("utf-8")
        return b"S" + struct.pack("!I", len(encoded)) + encoded
    if kind == "float":
        return _encode_float(value, np_mod=np_mod)
    raise ValueError(f"Unsupported column kind: {kind!r}")


def compute_rows_content_sha256(rows) -> str:
    """Compute an order-independent, multiplicity-preserving canonical SHA-256
    over all L2 row fields so any timestamp or value divergence is detected."""
    import numpy as np  # noqa: WPS433
    import pandas as pd  # noqa: WPS433

    row_digests: list[bytes] = []
    expected_width = len(_L2_COLUMN_TYPES)
    for row in rows:
        if len(row) != expected_width:
            raise ValueError(
                f"Expected {expected_width} L2 columns, got {len(row)}"
            )
        row_hasher = hashlib.sha256()
        for (_col, kind), val in zip(_L2_COLUMN_TYPES, row):
            row_hasher.update(_encode_field(kind, val, pd_mod=pd, np_mod=np))
        row_digests.append(row_hasher.digest())
    row_digests.sort()
    total = hashlib.sha256()
    total.update(struct.pack("!Q", len(row_digests)))
    for digest in row_digests:
        total.update(digest)
    return total.hexdigest()


def compute_dataframe_content_sha256(df) -> str:
    """Compute canonical content SHA-256 for an L2 DataFrame."""
    cols = list(df.columns)
    if len(cols) != len(_L2_COLUMNS) or set(cols) != set(_L2_COLUMNS):
        raise ValueError(f"Unexpected L2 DataFrame columns: {cols!r}")
    ordered = df.loc[:, list(_L2_COLUMNS)]
    return compute_rows_content_sha256(ordered.itertuples(index=False, name=None))


def _parse_parquet_content_sha256(raw: bytes, *, expected_rows: int) -> Optional[str]:
    """Deserialize Parquet bytes and return canonical content SHA-256, or None
    if the bytes are not a valid Parquet table matching schema and row count."""
    import pyarrow.parquet as pq  # noqa: WPS433

    try:
        table = pq.read_table(io.BytesIO(raw))
        df = table.to_pandas()
    except Exception:  # noqa: BLE001
        return None
    if len(df) != expected_rows:
        return None
    try:
        return compute_dataframe_content_sha256(df)
    except Exception:  # noqa: BLE001
        return None


def _is_valid_sha256(value: object) -> bool:
    """Return True iff ``value`` is a 64-character hexadecimal SHA-256 digest."""
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in _HEX_DIGITS for ch in value)
    )


def _is_not_found_error(exc: Exception) -> bool:
    """Return True iff ``exc`` represents an S3 404 / NoSuchKey response."""
    resp_err = getattr(exc, "response", None)
    if isinstance(resp_err, dict):
        err_block = resp_err.get("Error")
        code = (
            str(err_block.get("Code") or "").strip().lower()
            if isinstance(err_block, dict)
            else ""
        )
        meta_block = resp_err.get("ResponseMetadata")
        http_status = (
            meta_block.get("HTTPStatusCode")
            if isinstance(meta_block, dict)
            else None
        )
        if code or http_status is not None:
            return code in ("404", "nosuchkey", "notfound") or http_status == 404
    msg = str(exc).lower()
    return "not found" in msg or "404" in msg or "nosuchkey" in msg


def _valid_count(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _read_s3_object_bytes(s3, bucket: str, key: str) -> Optional[bytes]:
    """Read raw object bytes via ``s3.get_object``; return ``None`` on 404."""
    try:
        resp = s3.get_object(Bucket=bucket, Key=key)
    except Exception as exc:
        if _is_not_found_error(exc):
            return None
        raise
    body = resp["Body"]
    if hasattr(body, "read"):
        try:
            raw = body.read()
        finally:
            if hasattr(body, "close"):
                body.close()
        body = raw
    if isinstance(body, (bytes, bytearray)):
        return bytes(body)
    raise TypeError(f"Unexpected S3 get_object Body type: {type(body)!r}")


def fetch_day_row_count(conn, symbol: str, day: date) -> Optional[int]:
    """Return the day count, or None if COUNT did not yield a valid integer."""
    next_day = day + timedelta(days=1)
    with conn.cursor() as cur:
        cur.execute(
            "SELECT COUNT(*) FROM highfreq_l2_snapshots "
            " WHERE symbol = %s "
            "   AND ts >= %s::timestamptz "
            "   AND ts <  %s::timestamptz",
            (symbol, day.isoformat(), next_day.isoformat()),
        )
        row = cur.fetchone()
    if isinstance(row, (tuple, list)) and row and _valid_count(row[0]):
        return row[0]
    return None


def s3_object_info(s3, bucket: str, key: str) -> tuple[bool, int, dict[str, str]]:
    """Return ``(exists, size_bytes, lowercase_metadata)`` for ``key``."""
    try:
        resp = s3.head_object(Bucket=bucket, Key=key)
        size = int(resp.get("ContentLength") or 0)
        raw_meta = resp.get("Metadata") or {}
        meta = {str(k).lower(): str(v) for k, v in raw_meta.items()}
        return True, size, meta
    except Exception as exc:  # boto3 ClientError on 404
        if _is_not_found_error(exc):
            return False, 0, {}
        raise


def s3_object_exists(s3, bucket: str, key: str) -> tuple[bool, int]:
    """Return ``(exists, size_bytes)``. ``size_bytes=0`` if not exists."""
    exists, size, _meta = s3_object_info(s3, bucket, key)
    return exists, size


def _read_receipt(
    s3, bucket: str, key: str, *, expected_size: Optional[int] = None,
) -> Optional[dict]:
    """Validate the stored JSON itself, including the types of its numeric fields."""
    raw = _read_s3_object_bytes(s3, bucket, receipt_key_for(key))
    if not raw or (expected_size is not None and len(raw) != expected_size):
        return None
    try:
        receipt = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(receipt, dict) or receipt.get("key") != key:
        return None
    for attr in ("rows", "data_bytes"):
        value = receipt.get(attr)
        if not _valid_count(value) or value == 0:
            return None
    digest = receipt.get("sha256")
    if not _is_valid_sha256(digest) or digest != digest.lower():
        return None
    if "content_sha256" in receipt:
        content_digest = receipt.get("content_sha256")
        if not _is_valid_sha256(content_digest) or content_digest != content_digest.lower():
            return None
    return receipt


@dataclass(frozen=True)
class _ExistingArchive:
    """Result of inspecting an existing S3 Parquet object + receipt pair."""
    valid: bool
    receipt: Optional[dict] = None
    content_sha256: Optional[str] = None


def _inspect_existing_archive(
    s3,
    bucket: str,
    key: str,
    *,
    _prefetched_data: Optional[tuple[bool, int, dict[str, str]]] = None,
) -> _ExistingArchive:
    """Check whether S3 holds a self-consistent, readable Parquet archive and
    matching receipt. Non-404 S3 I/O errors propagate so callers halt safely."""
    exists, size, meta = s3_object_info(s3, bucket, receipt_key_for(key))
    if not exists or size <= 0:
        return _ExistingArchive(valid=False)
    receipt = _read_receipt(s3, bucket, key, expected_size=size)
    if receipt is None:
        return _ExistingArchive(valid=False)
    for attr in ("data_bytes", "rows", "sha256"):
        if attr in meta and meta[attr] != str(receipt[attr]):
            return _ExistingArchive(valid=False)
    if "content_sha256" in meta:
        if "content_sha256" not in receipt or meta["content_sha256"] != receipt["content_sha256"]:
            return _ExistingArchive(valid=False)
    remote_bytes = _read_verified_object_bytes(
        s3, bucket, key,
        expected_bytes=receipt["data_bytes"],
        expected_rows=receipt["rows"],
        expected_sha256=receipt["sha256"],
        expected_content_sha256=receipt.get("content_sha256"),
        _prefetched_data=_prefetched_data,
    )
    if remote_bytes is None:
        return _ExistingArchive(valid=False)
    remote_content_sha256 = _parse_parquet_content_sha256(
        remote_bytes, expected_rows=receipt["rows"],
    )
    if remote_content_sha256 is None:
        return _ExistingArchive(valid=False)
    if "content_sha256" in receipt and receipt["content_sha256"] != remote_content_sha256:
        return _ExistingArchive(valid=False)
    return _ExistingArchive(
        valid=True,
        receipt=receipt,
        content_sha256=remote_content_sha256,
    )


def _is_verified_existing_archive(
    s3,
    bucket: str,
    key: str,
    *,
    expected_rows: int,
    expected_content_sha256: Optional[str] = None,
    _prefetched_data: Optional[tuple[bool, int, dict[str, str]]] = None,
) -> bool:
    """Verify receipt, actual Parquet bytes, and content identity (not count alone)."""
    if not _valid_count(expected_rows):
        return False
    if expected_rows > 0 and not _is_valid_sha256(expected_content_sha256):
        return False
    existing = _inspect_existing_archive(
        s3, bucket, key, _prefetched_data=_prefetched_data,
    )
    if not existing.valid or existing.receipt is None:
        return False
    if expected_rows == 0:
        return True
    return (
        existing.receipt["rows"] == expected_rows
        and existing.content_sha256 == expected_content_sha256.lower()
    )


def _revalidate_final_archive_before_delete(
    s3,
    bucket: str,
    key: str,
    *,
    expected_bytes: int,
    expected_rows: int,
    expected_sha256: str,
    expected_content_sha256: str,
    require_receipt_content_sha256: bool,
) -> bool:
    """Freshly revalidate BOTH final data and receipt together immediately
    before executing Postgres DELETE (no cached HEAD metadata)."""
    if not _valid_count(expected_rows) or expected_rows == 0:
        return False
    if not _is_valid_sha256(expected_sha256) or not _is_valid_sha256(expected_content_sha256):
        return False
    sha_norm = expected_sha256.lower()
    content_norm = expected_content_sha256.lower()
    existing = _inspect_existing_archive(s3, bucket, key)
    if not existing.valid or existing.receipt is None:
        return False
    receipt = existing.receipt
    if require_receipt_content_sha256 and receipt.get("content_sha256") != content_norm:
        return False
    return (
        receipt["data_bytes"] == expected_bytes
        and receipt["rows"] == expected_rows
        and receipt["sha256"] == sha_norm
        and existing.content_sha256 == content_norm
    )


def write_archive_receipt(
    s3,
    bucket: str,
    key: str,
    *,
    data_bytes: int,
    rows: int,
    sha256: str,
    content_sha256: Optional[str] = None,
) -> None:
    """Persist verification receipt after post-upload integrity check passes."""
    if not isinstance(data_bytes, int) or isinstance(data_bytes, bool) or data_bytes <= 0:
        raise ValueError(f"data_bytes must be a positive int, got {data_bytes!r}")
    if not isinstance(rows, int) or isinstance(rows, bool) or rows <= 0:
        raise ValueError(f"rows must be a positive int, got {rows!r}")
    if not _is_valid_sha256(sha256):
        raise ValueError(f"sha256 must be a 64-char hex digest, got {sha256!r}")
    if content_sha256 is not None and not _is_valid_sha256(content_sha256):
        raise ValueError(
            f"content_sha256 must be a 64-char hex digest, got {content_sha256!r}"
        )
    sha256_norm = sha256.lower()
    payload = {
        "key": key,
        "data_bytes": data_bytes,
        "rows": rows,
        "sha256": sha256_norm,
        "verified_at": datetime.now(tz=timezone.utc).isoformat(),
    }
    meta = {
        "data_bytes": str(data_bytes),
        "rows": str(rows),
        "sha256": sha256_norm,
    }
    if content_sha256 is not None:
        content_norm = content_sha256.lower()
        payload["content_sha256"] = content_norm
        meta["content_sha256"] = content_norm
    s3.put_object(
        Bucket=bucket,
        Key=receipt_key_for(key),
        Body=json.dumps(payload, sort_keys=True).encode("utf-8"),
        ContentType="application/json",
        Metadata=meta,
    )
    if _read_receipt(s3, bucket, key) != payload:
        raise RuntimeError(f"Stored receipt does not match upload for {key}")


def _cleanup_unverified_object(s3, bucket: str, key: str) -> None:
    """Best-effort cleanup of a corrupt/unverified object and any stale receipt."""
    for target_key in (key, receipt_key_for(key)):
        try:
            s3.delete_object(Bucket=bucket, Key=target_key)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Best-effort S3 cleanup failed for s3://%s/%s: %s",
                bucket, target_key, exc,
            )


def serialize_dataframe_to_parquet(df) -> tuple[bytes, str]:
    """Serialise ``df`` to snappy Parquet bytes and return ``(raw_bytes, sha256_hex)``."""
    buf = io.BytesIO()
    df.to_parquet(buf, engine="pyarrow", compression="snappy", index=False)
    raw = buf.getvalue()
    return raw, hashlib.sha256(raw).hexdigest()


def upload_parquet_bytes(
    s3,
    bucket: str,
    key: str,
    raw: bytes,
    *,
    rows: int,
    sha256: str,
    content_sha256: Optional[str] = None,
) -> int:
    """PUT pre-serialised Parquet bytes + integrity metadata to S3."""
    metadata = {
        "rows": str(rows),
        "bytes": str(len(raw)),
        "sha256": sha256,
        "uploaded_at": datetime.now(tz=timezone.utc).isoformat(),
    }
    if content_sha256 is not None:
        metadata["content_sha256"] = content_sha256.lower()
    s3.put_object(
        Bucket=bucket, Key=key, Body=raw,
        ContentType="application/x-parquet",
        Metadata=metadata,
    )
    return len(raw)


def upload_dataframe_as_parquet(s3, bucket: str, key: str, df) -> int:
    """Serialise df → snappy Parquet → PUT to S3. Returns bytes uploaded."""
    raw, sha256 = serialize_dataframe_to_parquet(df)
    return upload_parquet_bytes(s3, bucket, key, raw, rows=len(df), sha256=sha256)


def _read_verified_object_bytes(
    s3,
    bucket: str,
    key: str,
    *,
    expected_bytes: int,
    expected_rows: int,
    expected_sha256: str,
    expected_content_sha256: Optional[str] = None,
    _prefetched_data: Optional[tuple[bool, int, dict[str, str]]] = None,
) -> Optional[bytes]:
    """Check HEAD metadata and hash the full body, returning raw bytes on match."""
    if not _valid_count(expected_rows) or expected_rows == 0:
        return None
    verified_exists, verified_size, verified_meta = (
        _prefetched_data if _prefetched_data is not None else s3_object_info(s3, bucket, key)
    )
    if not verified_exists or verified_size <= 0 or verified_size != expected_bytes:
        return None
    if "bytes" in verified_meta and verified_meta["bytes"] != str(expected_bytes):
        return None
    if "rows" in verified_meta and verified_meta["rows"] != str(expected_rows):
        return None
    if "sha256" in verified_meta and verified_meta["sha256"].lower() != expected_sha256:
        return None
    if "content_sha256" in verified_meta:
        if (
            expected_content_sha256 is None
            or verified_meta["content_sha256"].lower() != expected_content_sha256.lower()
        ):
            return None
    remote_bytes = _read_s3_object_bytes(s3, bucket, key)
    if (
        remote_bytes is not None
        and len(remote_bytes) == expected_bytes
        and hashlib.sha256(remote_bytes).hexdigest() == expected_sha256
    ):
        return remote_bytes
    return None


def _verify_uploaded_object(
    s3,
    bucket: str,
    key: str,
    *,
    expected_bytes: int,
    expected_rows: int,
    expected_sha256: str,
    expected_content_sha256: Optional[str] = None,
    _prefetched_data: Optional[tuple[bool, int, dict[str, str]]] = None,
) -> bool:
    """Check HEAD metadata and hash the full body on both upload and retry."""
    return (
        _read_verified_object_bytes(
            s3, bucket, key,
            expected_bytes=expected_bytes,
            expected_rows=expected_rows,
            expected_sha256=expected_sha256,
            expected_content_sha256=expected_content_sha256,
            _prefetched_data=_prefetched_data,
        )
        is not None
    )


class _PruneCountMismatch(RuntimeError):
    """The day changed after the archive row count or content was established."""


def delete_day_from_postgres(
    conn,
    symbol: str,
    day: date,
    *,
    expected_rows: int,
    expected_content_sha256: Optional[str] = None,
) -> int:
    """Commit a day prune only if DELETE matches both verified row count and
    actual returned row content identity."""
    if not _valid_count(expected_rows) or expected_rows == 0:
        raise ValueError("Pruning requires a positive integer archived row count")
    if expected_content_sha256 is not None and not _is_valid_sha256(expected_content_sha256):
        raise ValueError(
            f"expected_content_sha256 must be a 64-char hex digest, got {expected_content_sha256!r}"
        )
    if conn.autocommit:
        raise RuntimeError("Cannot safely prune with autocommit enabled")
    next_day = day + timedelta(days=1)
    try:
        with conn.cursor() as cur:
            cur.execute(
                "DELETE FROM highfreq_l2_snapshots "
                " WHERE symbol = %s "
                "   AND ts >= %s::timestamptz "
                "   AND ts <  %s::timestamptz "
                "RETURNING ts, symbol, bids_price, bids_qty, asks_price, asks_qty, written_at",
                (symbol, day.isoformat(), next_day.isoformat()),
            )
            deleted = cur.rowcount
            if not _valid_count(deleted) or deleted != expected_rows:
                raise _PruneCountMismatch(
                    f"Refusing to commit prune: archived {expected_rows} rows "
                    f"but DELETE matched {deleted!r}"
                )
            if expected_content_sha256 is not None:
                deleted_rows = cur.fetchall()
                if not isinstance(deleted_rows, (list, tuple)) or len(deleted_rows) != expected_rows:
                    raise _PruneCountMismatch(
                        f"Refusing to commit prune: expected {expected_rows} returned rows "
                        f"for content check, got {len(deleted_rows) if isinstance(deleted_rows, (list, tuple)) else type(deleted_rows).__name__}"
                    )
                deleted_content_sha256 = compute_rows_content_sha256(deleted_rows)
                if deleted_content_sha256 != expected_content_sha256.lower():
                    raise _PruneCountMismatch(
                        "Refusing to commit prune: DELETE content digest mismatch "
                        f"(archived={expected_content_sha256.lower()} deleted={deleted_content_sha256})"
                    )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    return deleted


# ──────────────────────────────────────────────────────────────────────
# Main archival loop
# ──────────────────────────────────────────────────────────────────────


@dataclass
class ArchiveStats:
    days_already_archived: int = 0       # skipped, S3 already had it
    days_uploaded: int = 0
    days_deleted: int = 0                # PG rows successfully deleted post-upload
    days_failed: int = 0
    rows_uploaded: int = 0
    rows_deleted: int = 0
    bytes_uploaded: int = 0


def archive_one(
    conn, s3, *, bucket: str, symbol: str, day: date, dry_run: bool, stats: ArchiveStats,
) -> None:
    """Archive a single (symbol, day). Idempotent. Updates ``stats`` in place."""
    key = s3_key_for(symbol, day)

    # Step 1+2: check if ALREADY verified in S3 (data + matching receipt + DB row count).
    try:
        data_exists, data_size, data_meta = s3_object_info(s3, bucket, key)
    except Exception as exc:
        logger.warning("S3 HEAD failed for %s: %s — skipping this (symbol, day)", key, exc)
        stats.days_failed += 1
        return

    if not callable(getattr(s3, "get_object", None)):
        logger.warning("Cannot verify %s without S3 get_object", key)
        stats.days_failed += 1
        return

    existing = _ExistingArchive(valid=False)
    expected_rows: Optional[int] = None
    if data_exists:
        try:
            expected_rows = fetch_day_row_count(conn, symbol, day)
        except Exception as exc:
            logger.warning("COUNT failed for %s %s: %s", symbol, day, exc)
            conn.rollback()
            stats.days_failed += 1
            return

        if not _valid_count(expected_rows):
            logger.warning("Unknown or invalid Postgres count for %s %s", symbol, day)
            stats.days_failed += 1
            return
        try:
            existing = _inspect_existing_archive(
                s3, bucket, key,
                _prefetched_data=(data_exists, data_size, data_meta),
            )
        except Exception as exc:
            logger.warning(
                "S3 archive verification error for %s: %s — halting without modifying S3 or Postgres",
                key, exc,
            )
            stats.days_failed += 1
            return

    if existing.valid and existing.receipt is not None and existing.content_sha256 is not None:
        if expected_rows == 0:
            # Already archived AND already pruned from Postgres on a prior verified run.
            logger.info(
                "%s %s: already verified in S3 and 0 rows remain in Postgres — no-op",
                symbol, day,
            )
            stats.days_already_archived += 1
            return
        if expected_rows != existing.receipt["rows"]:
            logger.error(
                "%s %s: archive divergence — valid S3 archive has %d rows but Postgres has %d rows; "
                "halting without overwriting S3 or deleting Postgres",
                symbol, day, existing.receipt["rows"], expected_rows,
            )
            stats.days_failed += 1
            return
        # Compare actual Postgres row content against verified S3 Parquet content.
        try:
            df = fetch_day_dataframe(conn, symbol, day)
        except Exception as exc:
            logger.warning("SELECT failed for %s %s: %s", symbol, day, exc)
            conn.rollback()
            stats.days_failed += 1
            return
        if len(df) != existing.receipt["rows"]:
            logger.error(
                "%s %s: archive divergence — valid S3 archive has %d rows but SELECT returned %d rows; "
                "halting without overwriting S3 or deleting Postgres",
                symbol, day, existing.receipt["rows"], len(df),
            )
            stats.days_failed += 1
            return
        try:
            db_content_sha256 = compute_dataframe_content_sha256(df)
        except Exception as exc:
            logger.warning("Content digest failed for %s %s: %s", symbol, day, exc)
            stats.days_failed += 1
            return
        if db_content_sha256 != existing.content_sha256:
            logger.error(
                "%s %s: archive content divergence — S3 content_sha256=%s != Postgres content_sha256=%s; "
                "halting without overwriting S3 or deleting Postgres",
                symbol, day, existing.content_sha256, db_content_sha256,
            )
            stats.days_failed += 1
            return
        # Idempotent fast path: actual content matches verified S3 archive.
        if dry_run:
            logger.info(
                "[dry-run] %s %s: already verified in S3 (content matched), would DELETE from Postgres",
                symbol, day,
            )
            stats.days_already_archived += 1
            return
        try:
            final_ok = _revalidate_final_archive_before_delete(
                s3, bucket, key,
                expected_bytes=existing.receipt["data_bytes"],
                expected_rows=existing.receipt["rows"],
                expected_sha256=existing.receipt["sha256"],
                expected_content_sha256=db_content_sha256,
                require_receipt_content_sha256=False,
            )
        except Exception as exc:
            logger.warning(
                "Final pre-delete archive revalidation error for %s %s: %s — leaving Postgres untouched",
                symbol, day, exc,
            )
            stats.days_failed += 1
            return
        if not final_ok:
            logger.warning(
                "Final pre-delete archive revalidation mismatch for %s %s — leaving Postgres untouched",
                symbol, day,
            )
            stats.days_failed += 1
            return
        try:
            deleted = delete_day_from_postgres(
                conn, symbol, day,
                expected_rows=expected_rows,
                expected_content_sha256=db_content_sha256,
            )
        except _PruneCountMismatch:
            stats.days_failed += 1
            raise
        except Exception as exc:
            logger.warning("DELETE failed for %s %s: %s", symbol, day, exc)
            stats.days_failed += 1
            return
        logger.info(
            "%s %s: already verified in S3, deleted %d Postgres rows",
            symbol, day, deleted,
        )
        stats.days_already_archived += 1
        stats.days_deleted += 1
        stats.rows_deleted += deleted
        return

    if data_exists and expected_rows == 0:
        logger.warning(
            "%s %s: S3 object exists without valid receipt but Postgres has 0 rows — "
            "refusing to overwrite S3 with an empty Parquet",
            symbol, day,
        )
        stats.days_failed += 1
        return

    # Step 3: SELECT data.
    try:
        df = fetch_day_dataframe(conn, symbol, day)
    except Exception as exc:
        logger.warning("SELECT failed for %s %s: %s", symbol, day, exc)
        conn.rollback()
        stats.days_failed += 1
        return

    if df.empty:
        # Day has no rows (shouldn't happen since the day was in
        # distinct_days, but defensive). Nothing to upload, nothing to delete.
        logger.info("%s %s: 0 rows, no-op", symbol, day)
        return

    # Step 4: serialize + upload (or pretend to).
    if dry_run:
        logger.info(
            "[dry-run] %s %s: would upload %d rows to s3://%s/%s",
            symbol, day, len(df), bucket, key,
        )
        return

    expected_rows = len(df)
    try:
        local_content_sha256 = compute_dataframe_content_sha256(df)
        raw, local_sha256 = serialize_dataframe_to_parquet(df)
        if not raw:
            raise ValueError("Serialized Parquet payload is empty")
        bytes_uploaded = upload_parquet_bytes(
            s3, bucket, key, raw,
            rows=expected_rows,
            sha256=local_sha256,
            content_sha256=local_content_sha256,
        )
    except Exception as exc:
        logger.warning("PUT failed for %s %s: %s", symbol, day, exc)
        stats.days_failed += 1
        return

    # Step 5: verify uploaded object (HEAD + get_object SHA-256 & byte length).
    try:
        verified_ok = _verify_uploaded_object(
            s3,
            bucket,
            key,
            expected_bytes=bytes_uploaded,
            expected_rows=expected_rows,
            expected_sha256=local_sha256,
            expected_content_sha256=local_content_sha256,
        )
    except Exception as exc:
        logger.warning(
            "Post-upload verification error for %s %s: %s — "
            "cleaning up unverified S3 object and leaving Postgres untouched",
            symbol, day, exc,
        )
        _cleanup_unverified_object(s3, bucket, key)
        stats.days_failed += 1
        return

    if not verified_ok:
        logger.warning(
            "Post-upload integrity mismatch for %s %s (bytes=%d, sha256=%s) — "
            "cleaning up unverified S3 object and leaving Postgres untouched",
            symbol, day, bytes_uploaded, local_sha256,
        )
        _cleanup_unverified_object(s3, bucket, key)
        stats.days_failed += 1
        return

    # Step 5b: write verification receipt ONLY after SHA-256 + byte length pass.
    try:
        write_archive_receipt(
            s3,
            bucket,
            key,
            data_bytes=bytes_uploaded,
            rows=expected_rows,
            sha256=local_sha256,
            content_sha256=local_content_sha256,
        )
    except Exception as exc:
        logger.warning(
            "Receipt write or read-back failed for %s %s: %s — cleaning up and leaving Postgres untouched",
            symbol, day, exc,
        )
        _cleanup_unverified_object(s3, bucket, key)
        stats.days_failed += 1
        return

    # Step 5c: revalidate final data AND receipt together immediately before DELETE.
    try:
        final_ok = _revalidate_final_archive_before_delete(
            s3,
            bucket,
            key,
            expected_bytes=bytes_uploaded,
            expected_rows=expected_rows,
            expected_sha256=local_sha256,
            expected_content_sha256=local_content_sha256,
            require_receipt_content_sha256=True,
        )
    except Exception as exc:
        logger.warning(
            "Final pre-delete verification error for %s %s: %s — "
            "cleaning up unverified S3 object and leaving Postgres untouched",
            symbol, day, exc,
        )
        _cleanup_unverified_object(s3, bucket, key)
        stats.days_failed += 1
        return

    if not final_ok:
        logger.warning(
            "Final pre-delete data+receipt verification mismatch for %s %s — "
            "cleaning up unverified S3 object and leaving Postgres untouched",
            symbol, day,
        )
        _cleanup_unverified_object(s3, bucket, key)
        stats.days_failed += 1
        return

    stats.days_uploaded += 1
    stats.rows_uploaded += len(df)
    stats.bytes_uploaded += bytes_uploaded

    # Step 6: DELETE from Postgres (only after S3 data + receipt revalidated together).
    try:
        deleted = delete_day_from_postgres(
            conn, symbol, day,
            expected_rows=expected_rows,
            expected_content_sha256=local_content_sha256,
        )
    except _PruneCountMismatch:
        stats.days_failed += 1
        raise
    except Exception as exc:
        # Upload succeeded, delete failed → next run will see verified data + receipt
        # in S3, verify content identity, and complete the delete then.
        logger.warning(
            "DELETE failed for %s %s after successful upload: %s — "
            "next run will retry the DELETE",
            symbol, day, exc,
        )
        stats.days_failed += 1
        return
    stats.days_deleted += 1
    stats.rows_deleted += deleted
    logger.info(
        "%s %s: uploaded %d rows (%d KB), deleted %d Postgres rows",
        symbol, day, len(df), bytes_uploaded // 1024, deleted,
    )


def main(argv: Optional[list[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--retention-days", type=int, default=7,
                   help="archive days older than this (default 7)")
    p.add_argument("--symbol", default=None,
                   help="restrict to one symbol; default: all")
    p.add_argument("--max-days", type=int, default=30,
                   help="max days to process per run (default 30)")
    p.add_argument("--dry-run", action="store_true",
                   help="log what would happen, but don't upload/delete")
    args = p.parse_args(argv)

    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO"),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    # Required env.
    try:
        dsn = os.environ["DATABASE_URL"]
        endpoint = os.environ["YANDEX_S3_ENDPOINT"]
        bucket = os.environ["YANDEX_S3_BUCKET"]
        ak = os.environ["YANDEX_S3_ACCESS_KEY_ID"]
        sk = os.environ["YANDEX_S3_SECRET_ACCESS_KEY"]
        region = os.environ.get("YANDEX_S3_REGION", "ru-central1")
    except KeyError as exc:
        logger.error("missing required env var: %s", exc)
        return 2

    # Lazy imports (pure-helper tests don't need these).
    import boto3  # noqa: WPS433
    import psycopg2  # noqa: WPS433

    conn = psycopg2.connect(dsn)
    s3 = boto3.client(
        "s3", endpoint_url=endpoint, region_name=region,
        aws_access_key_id=ak, aws_secret_access_key=sk,
    )

    today_utc = datetime.now(tz=timezone.utc).date()

    if args.symbol:
        symbols = [args.symbol.upper()]
    else:
        # Discover symbols present in the table.
        with conn.cursor() as cur:
            cur.execute("SELECT DISTINCT symbol FROM highfreq_l2_snapshots ORDER BY symbol")
            symbols = [row[0] for row in cur.fetchall()]

    if not symbols:
        logger.info("no symbols in highfreq_l2_snapshots — nothing to archive")
        return 0

    logger.info(
        "archive run: symbols=%s retention=%d max_days=%d dry_run=%s",
        symbols, args.retention_days, args.max_days, args.dry_run,
    )

    stats = ArchiveStats()
    for symbol in symbols:
        try:
            distinct_days = fetch_distinct_days(conn, symbol)
        except Exception as exc:
            logger.warning("could not list days for %s: %s", symbol, exc)
            conn.rollback()
            stats.days_failed += 1
            continue
        eligible = days_to_archive(
            distinct_days,
            today_utc=today_utc,
            retention_days=args.retention_days,
            max_days=args.max_days,
        )
        logger.info("%s: %d days eligible (of %d total)",
                    symbol, len(eligible), len(distinct_days))
        for day in eligible:
            archive_one(
                conn, s3, bucket=bucket, symbol=symbol, day=day,
                dry_run=args.dry_run, stats=stats,
            )

    conn.close()

    logger.info(
        "DONE: uploaded=%d days (%d rows, %d KB) | "
        "already_in_s3=%d | deleted=%d days (%d rows) | failed=%d",
        stats.days_uploaded, stats.rows_uploaded, stats.bytes_uploaded // 1024,
        stats.days_already_archived,
        stats.days_deleted, stats.rows_deleted,
        stats.days_failed,
    )

    if stats.days_failed > 0:
        # Don't write the heartbeat on partial failure — the alert SHOULD
        # fire so an operator looks at logs. Successful days that did
        # archive don't get rolled back, but the next run will retry the
        # failed ones idempotently.
        return 1

    # Heartbeat for the "L2 archive stale" Grafana alert. Idempotent —
    # rewrites the same metric file on every clean run.
    from app.highfreq.cron_metrics import write_cron_success
    write_cron_success(
        "neucast_hf_l2_archive_last_success_timestamp_seconds",
        file_stem="neucast_hf_l2_archive",
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
