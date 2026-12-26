"""Cloud.ru S3 Parquet Archiver, Offsite Backup & PostgreSQL Retention Rotator.

Designed for 6-month unattended operation on Tokyo VPS:
  1. Archives ``highfreq_ofi_1s`` (keep 7d), ``highfreq_futures_ofi_1s`` (keep 7d),
     and ``highfreq_l2_snapshots`` (keep 5d) per ``(symbol, utc_day)`` to compressed
     Parquet in Cloud.ru S3 (``s3://<bucket>/postgres_archive/<table>/<sym>/<day>.parquet``).
  2. Strict **Verify-Before-Delete**: uploads Parquet with SHA-256 + row count metadata,
     verifies remote ``head_object`` ``ContentLength == len(parquet_bytes)``, writes
     ``.verified.json`` receipt, and ONLY THEN deletes that ``(symbol, utc_day)`` from
     PostgreSQL, followed by ``VACUUM (ANALYZE)``.
  3. Mirrors longitudinal ``highfreq_oi_crowding_15m`` (kept 100% in Postgres) and
     live Portfolio V4 forward ledger/state (``/var/lib/neucast-portfolio-paper/``)
     to S3 every night so 6 months of forward OOS track record survive even total VPS loss.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import io
import json
import logging
import os
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import asyncpg
import pandas as pd

logger = logging.getLogger("neucast.s3_retention")

DEFAULT_BUCKET = os.environ.get("NEUCAST_S3_BUCKET", "neucast-tokyo-archive")
DEFAULT_ENDPOINT = os.environ.get("NEUCAST_S3_ENDPOINT", "https://s3.cloud.ru")
DEFAULT_REGION = os.environ.get("NEUCAST_S3_REGION", "ru-central-1")
DEFAULT_PROFILE = os.environ.get("NEUCAST_S3_PROFILE", "neucast-cloudru")
DEFAULT_PREFIX = os.environ.get("NEUCAST_S3_PG_PREFIX", "postgres_archive")
DEFAULT_PAPER_DIR = Path(os.environ.get("NEUCAST_PORTFOLIO_STATE_DIR", "/var/lib/neucast-portfolio-paper"))


def _normalise_dsn(dsn: str) -> str:
    if dsn.startswith("postgres://"):
        return "postgresql://" + dsn[len("postgres://"):]
    return dsn


def build_s3_client(
    *,
    endpoint_url: str = DEFAULT_ENDPOINT,
    region_name: str = DEFAULT_REGION,
    profile_name: str | None = DEFAULT_PROFILE,
) -> Any:
    import boto3
    from botocore.config import Config

    cfg = Config(
        signature_version="s3v4",
        s3={"addressing_style": "path"},
        request_checksum_calculation="when_required",
        response_checksum_validation="when_required",
        connect_timeout=10,
        read_timeout=90,
        retries={"mode": "standard", "total_max_attempts": 3},
    )
    if profile_name and not os.environ.get("AWS_ACCESS_KEY_ID"):
        session = boto3.Session(profile_name=profile_name)
    else:
        session = boto3.Session()
    return session.client("s3", endpoint_url=endpoint_url, region_name=region_name, config=cfg)


def s3_parquet_key(prefix: str, table: str, symbol: str, day: date) -> str:
    return f"{prefix.strip('/')}/{table}/{symbol.lower()}/{day.isoformat()}.parquet"


def s3_receipt_key(parquet_key: str) -> str:
    return f"{parquet_key}.verified.json"


def _is_already_verified_in_s3(s3: Any, bucket: str, p_key: str, expected_min_rows: int) -> bool:
    """Return True iff BOTH the Parquet object and its ``.verified.json`` receipt exist
    in S3 and agree on positive byte size and row count >= expected_min_rows."""
    r_key = s3_receipt_key(p_key)
    try:
        head_p = s3.head_object(Bucket=bucket, Key=p_key)
        obj_rec = s3.get_object(Bucket=bucket, Key=r_key)
        receipt = json.loads(obj_rec["Body"].read().decode("utf-8"))
    except Exception:
        return False

    remote_len = int(head_p.get("ContentLength") or 0)
    rec_len = int(receipt.get("bytes") or -1)
    rec_rows = int(receipt.get("rows") or 0)
    return remote_len > 0 and remote_len == rec_len and rec_rows >= expected_min_rows


def upload_and_verify_parquet_to_s3(
    s3: Any,
    *,
    bucket: str,
    parquet_key: str,
    df: pd.DataFrame,
    table: str,
    symbol: str,
    day: date,
) -> dict[str, Any]:
    """Serialize ``df`` to zstd Parquet in memory, PUT to S3, verify HEAD length, write receipt."""
    if df.empty:
        raise ValueError(f"Refusing empty DataFrame upload for {parquet_key}")

    buf = io.BytesIO()
    df.to_parquet(buf, engine="pyarrow", compression="zstd", index=False)
    payload = buf.getvalue()
    if len(payload) < 32:
        raise RuntimeError(f"Parquet payload unexpectedly small ({len(payload)} bytes) for {parquet_key}")

    sha256_hex = hashlib.sha256(payload).hexdigest()
    n_rows = int(len(df))

    s3.put_object(
        Bucket=bucket,
        Key=parquet_key,
        Body=payload,
        ContentType="application/octet-stream",
        Metadata={
            "rows": str(n_rows),
            "bytes": str(len(payload)),
            "sha256": sha256_hex,
        },
    )

    head = s3.head_object(Bucket=bucket, Key=parquet_key)
    remote_bytes = int(head.get("ContentLength") or 0)
    if remote_bytes != len(payload):
        try:
            s3.delete_object(Bucket=bucket, Key=parquet_key)
        except Exception:
            pass
        raise RuntimeError(
            f"S3 HEAD verification failed for {parquet_key}: remote={remote_bytes} != local={len(payload)}"
        )

    receipt = {
        "schema": "neucast.s3_pg_archive_receipt.v1",
        "table": table,
        "symbol": symbol,
        "utc_day": day.isoformat(),
        "parquet_key": parquet_key,
        "rows": n_rows,
        "bytes": len(payload),
        "sha256": sha256_hex,
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    s3.put_object(
        Bucket=bucket,
        Key=s3_receipt_key(parquet_key),
        Body=(json.dumps(receipt, indent=2) + "\n").encode("utf-8"),
        ContentType="application/json",
    )
    return receipt


async def archive_and_prune_table_to_s3(
    conn: asyncpg.Connection,
    s3: Any,
    *,
    bucket: str,
    prefix: str,
    table: str,
    columns: tuple[str, ...],
    select_sql: str,
    cutoff_date: date,
    max_partitions: int = 120,
) -> dict[str, int]:
    """Archive eligible ``(symbol, utc_day)`` partitions to S3 Parquet and delete after verification."""
    cutoff_ts = datetime(cutoff_date.year, cutoff_date.month, cutoff_date.day, tzinfo=timezone.utc)
    parts = await conn.fetch(
        f"""
        SELECT symbol, (ts AT TIME ZONE 'UTC')::date AS utc_day, count(*)::bigint AS n
        FROM {table}
        WHERE ts < $1::timestamptz
        GROUP BY 1, 2
        ORDER BY 2 ASC, 1 ASC
        LIMIT $2
        """,
        cutoff_ts,
        int(max_partitions),
    )

    uploaded = 0
    reused = 0
    deleted_rows = 0
    bytes_up = 0

    for pr in parts:
        sym = str(pr["symbol"])
        d_utc: date = pr["utc_day"]
        expected_n = int(pr["n"])
        if expected_n <= 0:
            continue

        t_start = datetime(d_utc.year, d_utc.month, d_utc.day, tzinfo=timezone.utc)
        t_end = t_start + timedelta(days=1)
        p_key = s3_parquet_key(prefix, table, sym, d_utc)

        if _is_already_verified_in_s3(s3, bucket, p_key, expected_min_rows=expected_n):
            reused += 1
        else:
            rows = await conn.fetch(
                f"""
                SELECT {select_sql}
                FROM {table}
                WHERE symbol = $1 AND ts >= $2::timestamptz AND ts < $3::timestamptz
                ORDER BY ts ASC
                """,
                sym,
                t_start,
                t_end,
            )
            df = pd.DataFrame([tuple(r) for r in rows], columns=list(columns))
            # Stringify JSONB/dict columns if any so pyarrow writes deterministic Parquet
            for col in df.columns:
                if col in ("bids", "asks"):
                    df[col] = df[col].map(lambda v: v if isinstance(v, str) else json.dumps(v))
            rec = upload_and_verify_parquet_to_s3(
                s3, bucket=bucket, parquet_key=p_key, df=df, table=table, symbol=sym, day=d_utc,
            )
            uploaded += 1
            bytes_up += int(rec["bytes"])

        # Safe to delete ONLY after S3 verification passed
        del_status = await conn.execute(
            f"DELETE FROM {table} WHERE symbol = $1 AND ts >= $2::timestamptz AND ts < $3::timestamptz",
            sym,
            t_start,
            t_end,
        )
        n_del = int(del_status.split()[-1])
        deleted_rows += n_del
        logger.info(
            "S3 archived & pruned %s [%s %s]: deleted=%d rows -> s3://%s/%s",
            table, sym, d_utc.isoformat(), n_del, bucket, p_key,
        )

    if deleted_rows > 0:
        # PARALLEL 0 prevents Postgres from allocating >64MB in Docker's default /dev/shm
        await conn.execute(f"VACUUM (PARALLEL 0, ANALYZE) {table}")

    return {
        "partitions_uploaded": uploaded,
        "partitions_already_verified": reused,
        "rows_deleted": deleted_rows,
        "bytes_uploaded": bytes_up,
    }


async def backup_longitudinal_datasets_to_s3(
    conn: asyncpg.Connection,
    s3: Any,
    *,
    bucket: str,
    prefix: str,
    paper_dir: Path = DEFAULT_PAPER_DIR,
) -> dict[str, Any]:
    """Mirror ``highfreq_oi_crowding_15m`` and Portfolio V4 forward ledger/state to S3 (no deletion!)."""
    out: dict[str, Any] = {"oi_rows_backed_up": 0, "paper_files_backed_up": []}
    today_tag = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    try:
        oi_rows = await conn.fetch(
            """
            SELECT extract(epoch FROM ts)::bigint AS ts_epoch_sec,
                   symbol, open_interest_coins, open_interest_usd,
                   top_ls_ratio, global_ls_ratio,
                   taker_buy_sell_ratio, taker_buy_vol, taker_sell_vol
            FROM highfreq_oi_crowding_15m
            ORDER BY ts ASC, symbol ASC
            """
        )
        if oi_rows:
            cols = [
                "ts_epoch_sec", "symbol", "open_interest_coins", "open_interest_usd",
                "top_ls_ratio", "global_ls_ratio", "taker_buy_sell_ratio", "taker_buy_vol", "taker_sell_vol",
            ]
            df_oi = pd.DataFrame([tuple(r) for r in oi_rows], columns=cols)
            buf = io.BytesIO()
            df_oi.to_parquet(buf, engine="pyarrow", compression="zstd", index=False)
            raw = buf.getvalue()
            for k in (
                f"{prefix.strip('/')}/oi_crowding_15m/latest.parquet",
                f"{prefix.strip('/')}/oi_crowding_15m/snapshots/{today_tag}.parquet",
            ):
                s3.put_object(Bucket=bucket, Key=k, Body=raw, ContentType="application/octet-stream")
            out["oi_rows_backed_up"] = len(df_oi)
    except Exception as exc:
        logger.warning("OI S3 mirror skipped/failed: %s", exc)

    for fname in ("portfolio_paper_state.json", "portfolio_paper_ledger.jsonl"):
        fp = paper_dir / fname
        if fp.exists():
            raw = fp.read_bytes()
            for k in (
                f"{prefix.strip('/')}/portfolio_v4_paper/latest_{fname}",
                f"{prefix.strip('/')}/portfolio_v4_paper/snapshots/{today_tag}_{fname}",
            ):
                s3.put_object(Bucket=bucket, Key=k, Body=raw)
            out["paper_files_backed_up"].append(fname)

    arena_dir = paper_dir / "arena"
    for afname in ("arena_state.json", "arena_ledger.jsonl", "arena_forecasts_settled.jsonl"):
        afp = arena_dir / afname
        if afp.exists():
            raw = afp.read_bytes()
            for k in (
                f"{prefix.strip('/')}/multi_horizon_arena/latest_{afname}",
                f"{prefix.strip('/')}/multi_horizon_arena/snapshots/{today_tag}_{afname}",
            ):
                s3.put_object(Bucket=bucket, Key=k, Body=raw)
            out["paper_files_backed_up"].append(f"arena/{afname}")
    return out


async def run_s3_retention_and_backup(
    dsn: str,
    *,
    s3: Any | None = None,
    bucket: str = DEFAULT_BUCKET,
    prefix: str = DEFAULT_PREFIX,
    ofi_keep_days: int = 7,
    l2_keep_days: int = 5,
    max_partitions: int = 120,
    paper_dir: Path = DEFAULT_PAPER_DIR,
) -> dict[str, Any]:
    s3_client = s3 if s3 is not None else build_s3_client()
    today = datetime.now(timezone.utc).date()
    ofi_cutoff = today - timedelta(days=max(2, int(ofi_keep_days)))
    l2_cutoff = today - timedelta(days=max(2, int(l2_keep_days)))

    conn = await asyncpg.connect(_normalise_dsn(dsn), command_timeout=300)
    try:
        spot_res = await archive_and_prune_table_to_s3(
            conn, s3_client,
            bucket=bucket, prefix=prefix, table="highfreq_ofi_1s",
            columns=("ts_epoch_sec", "symbol", "ofi", "microprice", "depth_imb", "spread_bps", "trade_imb", "vpin", "n_updates", "local_recv_ms"),
            select_sql="extract(epoch FROM ts)::bigint, symbol, ofi, microprice, depth_imb, spread_bps, trade_imb, vpin, n_updates, local_recv_ms",
            cutoff_date=ofi_cutoff,
            max_partitions=max_partitions,
        )
        fut_res = await archive_and_prune_table_to_s3(
            conn, s3_client,
            bucket=bucket, prefix=prefix, table="highfreq_futures_ofi_1s",
            columns=("ts_epoch_sec", "symbol", "ofi", "microprice", "depth_imb", "spread_bps", "trade_imb", "vpin", "n_updates", "local_recv_ms", "mark_price", "funding_rate", "next_funding_ms"),
            select_sql="extract(epoch FROM ts)::bigint, symbol, ofi, microprice, depth_imb, spread_bps, trade_imb, vpin, n_updates, local_recv_ms, mark_price, funding_rate, next_funding_ms",
            cutoff_date=ofi_cutoff,
            max_partitions=max_partitions,
        )
        l2_res = await archive_and_prune_table_to_s3(
            conn, s3_client,
            bucket=bucket, prefix=prefix, table="highfreq_l2_snapshots",
            columns=("ts_epoch_ms", "symbol", "bids_price", "bids_qty", "asks_price", "asks_qty"),
            select_sql="(extract(epoch FROM ts) * 1000)::bigint, symbol, bids_price, bids_qty, asks_price, asks_qty",
            cutoff_date=l2_cutoff,
            max_partitions=max_partitions,
        )
        mirror_res = await backup_longitudinal_datasets_to_s3(
            conn, s3_client, bucket=bucket, prefix=prefix, paper_dir=paper_dir,
        )
        db_bytes = int(await conn.fetchval("SELECT pg_database_size(current_database())"))
    finally:
        await conn.close()

    summary = {
        "ran_at_utc": datetime.now(timezone.utc).isoformat(),
        "s3_bucket": bucket,
        "s3_prefix": prefix,
        "ofi_cutoff_date": ofi_cutoff.isoformat(),
        "l2_cutoff_date": l2_cutoff.isoformat(),
        "spot_ofi_1s": spot_res,
        "futures_ofi_1s": fut_res,
        "l2_snapshots": l2_res,
        "offsite_mirrors": mirror_res,
        "pg_database_size_mb": round(db_bytes / (1024 * 1024), 1),
    }
    logger.info("S3 retention & backup finished: %s", json.dumps(summary))
    return summary


def format_s3_retention_prometheus_metrics(
    summary: dict[str, Any],
    *,
    now_epoch_sec: int | None = None,
) -> str:
    ts_sec = int(now_epoch_sec if now_epoch_sec is not None else datetime.now(timezone.utc).timestamp())
    pg_mb = float(summary.get("pg_database_size_mb") or 0.0)
    oi_rows = int((summary.get("offsite_mirrors") or {}).get("oi_rows_backed_up") or 0)
    lines = [
        "# HELP neucast_s3_retention_pg_database_size_mb Current PostgreSQL database size in MiB after S3 retention",
        "# TYPE neucast_s3_retention_pg_database_size_mb gauge",
        f"neucast_s3_retention_pg_database_size_mb {pg_mb:.1f}",
        "# HELP neucast_s3_retention_oi_mirrored_rows Total 15m OI rows mirrored to Cloud.ru S3 Parquet",
        "# TYPE neucast_s3_retention_oi_mirrored_rows gauge",
        f"neucast_s3_retention_oi_mirrored_rows {oi_rows}",
        "# HELP neucast_s3_retention_rows_deleted_last_run PostgreSQL rows pruned after verified S3 Parquet archive",
        "# TYPE neucast_s3_retention_rows_deleted_last_run gauge",
    ]
    for tbl_key in ("spot_ofi_1s", "futures_ofi_1s", "l2_snapshots"):
        deleted = int((summary.get(tbl_key) or {}).get("rows_deleted") or 0)
        lines.append(f'neucast_s3_retention_rows_deleted_last_run{{table="{tbl_key}"}} {deleted}')
    lines.extend([
        "# HELP neucast_s3_retention_partitions_uploaded_last_run S3 Parquet partitions uploaded on last retention run",
        "# TYPE neucast_s3_retention_partitions_uploaded_last_run gauge",
    ])
    for tbl_key in ("spot_ofi_1s", "futures_ofi_1s", "l2_snapshots"):
        up = int((summary.get(tbl_key) or {}).get("partitions_uploaded") or 0)
        lines.append(f'neucast_s3_retention_partitions_uploaded_last_run{{table="{tbl_key}"}} {up}')
    lines.extend([
        "# HELP neucast_s3_retention_last_success_timestamp_seconds UTC epoch when S3 retention & offsite mirror succeeded",
        "# TYPE neucast_s3_retention_last_success_timestamp_seconds gauge",
        f"neucast_s3_retention_last_success_timestamp_seconds {ts_sec}",
        "",
    ])
    return "\n".join(lines)


def _atomic_write_prom(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(content)
        fh.flush()
        os.fsync(fh.fileno())
    os.chmod(tmp, 0o644)
    os.replace(tmp, path)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="NeuCast Cloud.ru S3 Parquet Archiver & Postgres Rotator")
    parser.add_argument("--bucket", default=DEFAULT_BUCKET)
    parser.add_argument("--prefix", default=DEFAULT_PREFIX)
    parser.add_argument("--ofi-keep-days", type=int, default=7)
    parser.add_argument("--l2-keep-days", type=int, default=5)
    parser.add_argument("--max-partitions", type=int, default=120)
    parser.add_argument("--prom-out", type=Path, default=None, help="Optional Prometheus textfile_collector output path")
    args = parser.parse_args()

    dsn = os.environ.get("DATABASE_URL", "").strip()
    if not dsn:
        raise SystemExit("DATABASE_URL is required")
    summary = asyncio.run(
        run_s3_retention_and_backup(
            dsn,
            bucket=args.bucket,
            prefix=args.prefix,
            ofi_keep_days=args.ofi_keep_days,
            l2_keep_days=args.l2_keep_days,
            max_partitions=args.max_partitions,
        )
    )
    if args.prom_out is not None:
        _atomic_write_prom(args.prom_out, format_s3_retention_prometheus_metrics(summary))


if __name__ == "__main__":
    main()
