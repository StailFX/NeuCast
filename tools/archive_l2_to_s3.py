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
       the ``.verified.json`` receipt. If verification or receipt write fails,
       clean up the unverified S3 object (best-effort) and leave Postgres
       untouched without writing a receipt.
    6. ONLY THEN: ``DELETE FROM highfreq_l2_snapshots WHERE day=...
       AND symbol=...`` inside a single statement.

If step 4 or 5 fails, we skip 6 — data remains in Postgres and no receipt
is written, so the next run re-uploads and re-verifies rather than deleting
Postgres on a corrupt object. If step 6 fails mid-DELETE, both the verified
object and its receipt are in S3 and the next run completes the delete safely.

Safety guarantees
-----------------

1. **No data loss**: every row is in S3 (verified by HEAD) before being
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
import os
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


def _s3_has_get_object(s3) -> bool:
    return callable(getattr(s3, "get_object", None))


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
        return bytes(raw)
    if isinstance(body, (bytes, bytearray)):
        return bytes(body)
    raise TypeError(f"Unexpected S3 get_object Body type: {type(body)!r}")


def fetch_day_row_count(conn, symbol: str, day: date) -> Optional[int]:
    """Return current Postgres row count for one (symbol, day).

    Returns ``None`` only when ``conn`` is a minimal mock whose cursor
    does not yield a numeric tuple from ``SELECT COUNT(*)``.
    """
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
    if row is None:
        return 0
    if isinstance(row, (tuple, list)) and len(row) >= 1:
        val = row[0]
        if isinstance(val, int) and not isinstance(val, bool):
            return val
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


def _is_verified_existing_archive(
    s3,
    bucket: str,
    key: str,
    *,
    expected_rows: Optional[int] = None,
    _prefetched_data: Optional[tuple[bool, int, dict[str, str]]] = None,
) -> bool:
    """Return True iff BOTH the Parquet object AND its ``.verified.json``
    receipt exist with non-zero size, valid SHA-256, consistent byte length,
    and matching row count against Postgres (when ``expected_rows`` is given)."""
    if _prefetched_data is not None:
        data_exists, data_size, data_meta = _prefetched_data
    else:
        data_exists, data_size, data_meta = s3_object_info(s3, bucket, key)
    if not data_exists or data_size <= 0:
        return False
    if "bytes" in data_meta:
        try:
            if int(data_meta["bytes"]) != data_size:
                return False
        except ValueError:
            return False

    receipt_key = receipt_key_for(key)
    receipt_exists, receipt_size, receipt_meta = s3_object_info(
        s3, bucket, receipt_key,
    )
    if not receipt_exists or receipt_size <= 0:
        return False

    if _s3_has_get_object(s3):
        raw_receipt = _read_s3_object_bytes(s3, bucket, receipt_key)
        if not raw_receipt:
            return False
        try:
            payload = json.loads(raw_receipt.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
            return False
        if not isinstance(payload, dict):
            return False
        if payload.get("key") != key:
            return False
        rec_bytes = payload.get("data_bytes")
        if (
            not isinstance(rec_bytes, int)
            or isinstance(rec_bytes, bool)
            or rec_bytes <= 0
            or rec_bytes != data_size
        ):
            return False
        rec_rows = payload.get("rows")
        if (
            not isinstance(rec_rows, int)
            or isinstance(rec_rows, bool)
            or rec_rows <= 0
        ):
            return False
        rec_sha256 = payload.get("sha256")
        if not _is_valid_sha256(rec_sha256):
            return False
        rec_sha256_norm = rec_sha256.lower()

        if "sha256" in data_meta:
            if data_meta["sha256"].lower() != rec_sha256_norm:
                return False
        else:
            # Data object metadata lacks sha256 (e.g. stripped by gateway or
            # overwritten by an unverified writer) — verify actual bytes!
            raw_data = _read_s3_object_bytes(s3, bucket, key)
            if (
                raw_data is None
                or len(raw_data) != data_size
                or hashlib.sha256(raw_data).hexdigest() != rec_sha256_norm
            ):
                return False
        if "rows" in data_meta:
            try:
                if int(data_meta["rows"]) != rec_rows:
                    return False
            except ValueError:
                return False
        if "data_bytes" in receipt_meta:
            try:
                if int(receipt_meta["data_bytes"]) != data_size:
                    return False
            except ValueError:
                return False
        if "sha256" in receipt_meta and receipt_meta["sha256"].lower() != rec_sha256_norm:
            return False
        if "rows" in receipt_meta:
            try:
                if int(receipt_meta["rows"]) != rec_rows:
                    return False
            except ValueError:
                return False

        if expected_rows is not None:
            if expected_rows < 0:
                return False
            if expected_rows > 0 and rec_rows != expected_rows:
                return False
        return True

    # Fallback for minimal S3 fakes that do not implement get_object.
    if "data_bytes" not in receipt_meta:
        return False
    try:
        if int(receipt_meta["data_bytes"]) != data_size:
            return False
    except ValueError:
        return False
    data_sha = (data_meta.get("sha256") or "").strip().lower()
    receipt_sha = (receipt_meta.get("sha256") or "").strip().lower()
    if not data_sha or not receipt_sha or data_sha != receipt_sha:
        return False
    if expected_rows is not None:
        if expected_rows < 0:
            return False
        if "rows" not in receipt_meta:
            return False
        try:
            rec_rows_meta = int(receipt_meta["rows"])
        except ValueError:
            return False
        if rec_rows_meta <= 0:
            return False
        if expected_rows > 0 and rec_rows_meta != expected_rows:
            return False
    return True


def write_archive_receipt(
    s3,
    bucket: str,
    key: str,
    *,
    data_bytes: int,
    rows: int,
    sha256: str,
) -> None:
    """Persist verification receipt after post-upload integrity check passes."""
    if not isinstance(data_bytes, int) or isinstance(data_bytes, bool) or data_bytes <= 0:
        raise ValueError(f"data_bytes must be a positive int, got {data_bytes!r}")
    if not isinstance(rows, int) or isinstance(rows, bool) or rows <= 0:
        raise ValueError(f"rows must be a positive int, got {rows!r}")
    if not _is_valid_sha256(sha256):
        raise ValueError(f"sha256 must be a 64-char hex digest, got {sha256!r}")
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
    s3.put_object(
        Bucket=bucket,
        Key=receipt_key_for(key),
        Body=json.dumps(payload, sort_keys=True).encode("utf-8"),
        ContentType="application/json",
        Metadata=meta,
    )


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
) -> int:
    """PUT pre-serialised Parquet bytes + integrity metadata to S3."""
    s3.put_object(
        Bucket=bucket, Key=key, Body=raw,
        ContentType="application/x-parquet",
        Metadata={
            "rows": str(rows),
            "bytes": str(len(raw)),
            "sha256": sha256,
            "uploaded_at": datetime.now(tz=timezone.utc).isoformat(),
        },
    )
    return len(raw)


def upload_dataframe_as_parquet(s3, bucket: str, key: str, df) -> int:
    """Serialise df → snappy Parquet → PUT to S3. Returns bytes uploaded."""
    raw, sha256 = serialize_dataframe_to_parquet(df)
    return upload_parquet_bytes(s3, bucket, key, raw, rows=len(df), sha256=sha256)


def _verify_uploaded_object(
    s3,
    bucket: str,
    key: str,
    *,
    expected_bytes: int,
    expected_rows: int,
    expected_sha256: str,
) -> bool:
    """Verify just-uploaded S3 object by HEAD metadata AND get_object SHA-256 read-back."""
    verified_exists, verified_size, verified_meta = s3_object_info(s3, bucket, key)
    if not verified_exists or verified_size <= 0 or verified_size != expected_bytes:
        return False
    if "bytes" in verified_meta and verified_meta["bytes"] != str(expected_bytes):
        return False
    if "rows" in verified_meta and verified_meta["rows"] != str(expected_rows):
        return False
    if "sha256" in verified_meta and verified_meta["sha256"].lower() != expected_sha256:
        return False
    if _s3_has_get_object(s3):
        remote_bytes = _read_s3_object_bytes(s3, bucket, key)
        if remote_bytes is None or len(remote_bytes) != expected_bytes:
            return False
        remote_sha256 = hashlib.sha256(remote_bytes).hexdigest()
        if remote_sha256 != expected_sha256:
            return False
    return True


def delete_day_from_postgres(conn, symbol: str, day: date) -> int:
    """DELETE all rows for (symbol, day). Returns row count deleted."""
    next_day = day + timedelta(days=1)
    with conn.cursor() as cur:
        cur.execute(
            "DELETE FROM highfreq_l2_snapshots "
            " WHERE symbol = %s "
            "   AND ts >= %s::timestamptz "
            "   AND ts <  %s::timestamptz",
            (symbol, day.isoformat(), next_day.isoformat()),
        )
        deleted = cur.rowcount
    conn.commit()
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

    already_verified = False
    expected_rows: Optional[int] = None
    if data_exists:
        try:
            expected_rows = fetch_day_row_count(conn, symbol, day)
        except Exception as exc:
            logger.warning("COUNT failed for %s %s: %s", symbol, day, exc)
            conn.rollback()
            stats.days_failed += 1
            return

        if expected_rows is None and _s3_has_get_object(s3):
            logger.warning(
                "%s %s: could not determine Postgres row count — refusing blind delete",
                symbol, day,
            )
            already_verified = False
        else:
            try:
                already_verified = _is_verified_existing_archive(
                    s3,
                    bucket,
                    key,
                    expected_rows=expected_rows,
                    _prefetched_data=(data_exists, data_size, data_meta),
                )
            except Exception as exc:
                logger.warning(
                    "S3 receipt check failed for %s: %s — skipping this (symbol, day)",
                    key, exc,
                )
                stats.days_failed += 1
                return

    if already_verified:
        if expected_rows == 0:
            # Already archived AND already pruned from Postgres on a prior verified run.
            logger.info(
                "%s %s: already verified in S3 and 0 rows remain in Postgres — no-op",
                symbol, day,
            )
            stats.days_already_archived += 1
            return
        # Idempotent fast path. Just clean up Postgres (might be a re-run
        # after a partial failure where verified upload succeeded but delete didn't).
        if dry_run:
            logger.info(
                "[dry-run] %s %s: already verified in S3, would DELETE from Postgres",
                symbol, day,
            )
            stats.days_already_archived += 1
            return
        try:
            deleted = delete_day_from_postgres(conn, symbol, day)
        except Exception as exc:
            logger.warning("DELETE failed for %s %s: %s", symbol, day, exc)
            conn.rollback()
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

    try:
        raw, local_sha256 = serialize_dataframe_to_parquet(df)
        if not raw:
            raise ValueError("Serialized Parquet payload is empty")
        bytes_uploaded = upload_parquet_bytes(
            s3, bucket, key, raw, rows=len(df), sha256=local_sha256,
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
            expected_rows=len(df),
            expected_sha256=local_sha256,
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
            rows=len(df),
            sha256=local_sha256,
        )
    except Exception as exc:
        logger.warning(
            "Receipt PUT failed for %s %s: %s — cleaning up and leaving Postgres untouched",
            symbol, day, exc,
        )
        _cleanup_unverified_object(s3, bucket, key)
        stats.days_failed += 1
        return

    stats.days_uploaded += 1
    stats.rows_uploaded += len(df)
    stats.bytes_uploaded += bytes_uploaded

    # Step 6: DELETE from Postgres (only after S3 confirmed + receipt written).
    try:
        deleted = delete_day_from_postgres(conn, symbol, day)
    except Exception as exc:
        # Upload succeeded, delete failed → next run will see verified data + receipt
        # in S3, take the verified fast path, and complete the delete then.
        logger.warning(
            "DELETE failed for %s %s after successful upload: %s — "
            "next run will retry the DELETE",
            symbol, day, exc,
        )
        conn.rollback()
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
