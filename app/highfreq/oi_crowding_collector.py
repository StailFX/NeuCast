"""15-Minute Proprietary Open Interest & Crowd-Positioning Collector + Squeeze Radar (47 Pairs).

Binance retains ``openInterestHist``, ``topLongShortPositionRatio``,
``globalLongShortAccountRatio``, and ``takerlongshortRatio`` for ONLY 30 days.
Running this lightweight collector every 15 minutes (plus paginated backfill)
builds a longitudinal Derivatives Crowding & Liquidation Pressure dataset in
PostgreSQL (``highfreq_oi_crowding_15m``) across all 47 liquid pairs and
computes 7-day OI Z-scores and Long/Short Squeeze Risk flags.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

import asyncpg

from app.highfreq.portfolio_live_runner import DEFAULT_UNIVERSE_47

logger = logging.getLogger("neucast.oi_collector")

FAPI_BASE = "https://fapi.binance.com"

DDL_OI_TABLE = """
CREATE TABLE IF NOT EXISTS highfreq_oi_crowding_15m (
    ts                    TIMESTAMPTZ NOT NULL,
    symbol                TEXT NOT NULL,
    open_interest_coins   DOUBLE PRECISION,
    open_interest_usd     DOUBLE PRECISION,
    top_ls_ratio          DOUBLE PRECISION,
    global_ls_ratio       DOUBLE PRECISION,
    taker_buy_sell_ratio  DOUBLE PRECISION,
    taker_buy_vol         DOUBLE PRECISION,
    taker_sell_vol        DOUBLE PRECISION,
    PRIMARY KEY (ts, symbol)
);
CREATE INDEX IF NOT EXISTS idx_hf_oi_crowding_sym_ts
    ON highfreq_oi_crowding_15m (symbol, ts DESC);
"""


def _normalise_dsn(dsn: str) -> str:
    if dsn.startswith("postgres://"):
        return "postgresql://" + dsn[len("postgres://"):]
    return dsn


def _http_get_json(url: str, timeout: float = 15.0) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "NeuCast-OICollector/2.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def classify_squeeze_risk(
    *,
    oi_chg_24h_pct: float,
    oi_zscore: float,
    top_ls_ratio: float,
    global_ls_ratio: float,
    taker_buy_sell_ratio: float,
) -> tuple[str, float]:
    """Compute interpretable Squeeze Risk tag and composite intensity score."""
    # Crowded retail/top longs + expanding OI -> Long Squeeze vulnerability
    long_crowd = max(global_ls_ratio - 1.8, top_ls_ratio - 2.0, 0.0)
    short_crowd = max(0.92 - global_ls_ratio, 0.92 - top_ls_ratio, 0.0)
    oi_heat = max(0.0, oi_zscore) + max(0.0, oi_chg_24h_pct / 6.0)

    if (oi_zscore >= 1.3 or oi_chg_24h_pct >= 5.0) and (global_ls_ratio >= 2.0 or top_ls_ratio >= 2.2):
        score = round(oi_heat + long_crowd * 1.5, 2)
        return "LONG_SQUEEZE_RISK", score
    if (oi_zscore >= 1.3 or oi_chg_24h_pct >= 5.0) and (global_ls_ratio <= 0.88 or top_ls_ratio <= 0.88):
        score = round(oi_heat + short_crowd * 3.0, 2)
        return "SHORT_SQUEEZE_RISK", score
    if oi_zscore >= 1.8 or oi_chg_24h_pct >= 8.0:
        direction = "BULL_FLOW" if taker_buy_sell_ratio >= 1.03 else ("BEAR_FLOW" if taker_buy_sell_ratio <= 0.97 else "OI_SURGE")
        return direction, round(oi_heat, 2)
    return "NORMAL", round(oi_heat, 2)


def fetch_symbol_oi_crowding_15m(
    symbol: str,
    *,
    limit: int = 2,
    end_time_ms: int | None = None,
    http_get_json: Callable[[str], Any] | None = None,
) -> list[tuple[float, str, float, float, float | None, float | None, float | None, float | None, float | None]]:
    """Fetch 15m OI + Long/Short + Taker Buy/Sell rows for one symbol."""
    get = http_get_json or _http_get_json
    params: dict[str, Any] = {"symbol": symbol, "period": "15m", "limit": max(1, min(int(limit), 500))}
    if end_time_ms is not None:
        params["endTime"] = int(end_time_ms)
    q = urllib.parse.urlencode(params)

    oi_rows = get(f"{FAPI_BASE}/futures/data/openInterestHist?{q}") or []
    if not oi_rows:
        return []

    top_map: dict[int, float] = {}
    glob_map: dict[int, float] = {}
    taker_map: dict[int, tuple[float, float, float]] = {}

    try:
        for r in get(f"{FAPI_BASE}/futures/data/topLongShortPositionRatio?{q}") or []:
            top_map[int(r["timestamp"])] = float(r["longShortRatio"])
    except Exception:
        pass
    try:
        for r in get(f"{FAPI_BASE}/futures/data/globalLongShortAccountRatio?{q}") or []:
            glob_map[int(r["timestamp"])] = float(r["longShortRatio"])
    except Exception:
        pass
    try:
        for r in get(f"{FAPI_BASE}/futures/data/takerlongshortRatio?{q}") or []:
            taker_map[int(r["timestamp"])] = (
                float(r["buySellRatio"]),
                float(r.get("buyVol", 0.0)),
                float(r.get("sellVol", 0.0)),
            )
    except Exception:
        pass

    records = []
    for r in oi_rows:
        ts_ms = int(r["timestamp"])
        tk = taker_map.get(ts_ms)
        records.append((
            ts_ms / 1000.0,
            symbol,
            float(r.get("sumOpenInterest", 0.0)),
            float(r.get("sumOpenInterestValue", 0.0)),
            top_map.get(ts_ms),
            glob_map.get(ts_ms),
            tk[0] if tk else None,
            tk[1] if tk else None,
            tk[2] if tk else None,
        ))
    return records


async def collect_and_store_oi(
    dsn: str,
    *,
    symbols: tuple[str, ...] = DEFAULT_UNIVERSE_47,
    limit: int = 4,
    pages: int = 1,
    sleep_sec: float = 0.06,
    prom_out: Path | None = None,
    http_get_json: Callable[[str], Any] | None = None,
) -> int:
    all_records = []
    for sym in symbols:
        end_ms: int | None = None
        for _ in range(max(1, int(pages))):
            try:
                recs = fetch_symbol_oi_crowding_15m(
                    sym, limit=limit, end_time_ms=end_ms, http_get_json=http_get_json,
                )
                if not recs:
                    break
                all_records.extend(recs)
                earliest_sec = min(r[0] for r in recs)
                end_ms = int(earliest_sec * 1000) - 1
            except Exception as exc:
                logger.warning("OI fetch failed for %s: %s", sym, exc)
                break
            if sleep_sec > 0:
                time.sleep(sleep_sec)

    if not all_records:
        return 0

    conn = await asyncpg.connect(_normalise_dsn(dsn), command_timeout=45)
    try:
        await conn.execute(DDL_OI_TABLE)
        await conn.executemany(
            """
            INSERT INTO highfreq_oi_crowding_15m (
                ts, symbol, open_interest_coins, open_interest_usd,
                top_ls_ratio, global_ls_ratio,
                taker_buy_sell_ratio, taker_buy_vol, taker_sell_vol
            ) VALUES (
                to_timestamp($1), $2, $3, $4, $5, $6, $7, $8, $9
            )
            ON CONFLICT (ts, symbol) DO UPDATE SET
                open_interest_coins  = EXCLUDED.open_interest_coins,
                open_interest_usd    = EXCLUDED.open_interest_usd,
                top_ls_ratio         = COALESCE(EXCLUDED.top_ls_ratio, highfreq_oi_crowding_15m.top_ls_ratio),
                global_ls_ratio      = COALESCE(EXCLUDED.global_ls_ratio, highfreq_oi_crowding_15m.global_ls_ratio),
                taker_buy_sell_ratio = COALESCE(EXCLUDED.taker_buy_sell_ratio, highfreq_oi_crowding_15m.taker_buy_sell_ratio),
                taker_buy_vol        = COALESCE(EXCLUDED.taker_buy_vol, highfreq_oi_crowding_15m.taker_buy_vol),
                taker_sell_vol       = COALESCE(EXCLUDED.taker_sell_vol, highfreq_oi_crowding_15m.taker_sell_vol)
            """,
            all_records,
        )
        if prom_out is not None:
            snap = await conn.fetchrow(
                """
                WITH latest AS (
                    SELECT DISTINCT ON (symbol)
                        symbol,
                        extract(epoch FROM ts)::bigint AS ts_sec,
                        COALESCE(open_interest_usd, 0.0) AS oi_usd
                    FROM highfreq_oi_crowding_15m
                    ORDER BY symbol, ts DESC
                )
                SELECT
                    (SELECT count(*)::int FROM latest) AS n_syms,
                    (SELECT COALESCE(sum(oi_usd), 0.0) FROM latest) AS total_oi_usd,
                    (SELECT COALESCE(max(ts_sec), 0)::bigint FROM latest) AS max_ts_sec,
                    (SELECT count(*)::int
                     FROM highfreq_oi_crowding_15m
                     WHERE ts >= now() - interval '24 hours'
                       AND ts <= now() - interval '20 minutes'
                       AND taker_buy_sell_ratio IS NULL) AS settled_null_taker_24h
                """
            )
            prom_text = format_oi_prometheus_metrics(
                upserted_rows=len(all_records),
                tracked_symbols=int(snap["n_syms"] or 0) if snap else 0,
                total_oi_usd=float(snap["total_oi_usd"] or 0.0) if snap else 0.0,
                null_taker_recent_rows=int(snap["settled_null_taker_24h"] or 0) if snap else 0,
                latest_bucket_epoch_sec=int(snap["max_ts_sec"] or 0) if snap else 0,
                now_epoch_sec=int(time.time()),
            )
            _atomic_write_prom(prom_out, prom_text)
    finally:
        await conn.close()
    return len(all_records)


def format_oi_prometheus_metrics(
    *,
    upserted_rows: int,
    tracked_symbols: int,
    total_oi_usd: float,
    null_taker_recent_rows: int,
    latest_bucket_epoch_sec: int,
    now_epoch_sec: int,
) -> str:
    lines = [
        "# HELP neucast_oi_upserted_rows_last_run Number of 15m OI rows upserted on last collector run",
        "# TYPE neucast_oi_upserted_rows_last_run gauge",
        f"neucast_oi_upserted_rows_last_run {int(upserted_rows)}",
        "# HELP neucast_oi_tracked_symbols Number of active symbols in highfreq_oi_crowding_15m",
        "# TYPE neucast_oi_tracked_symbols gauge",
        f"neucast_oi_tracked_symbols {int(tracked_symbols)}",
        "# HELP neucast_oi_total_usd Aggregate Open Interest in USD across all tracked pairs",
        "# TYPE neucast_oi_total_usd gauge",
        f"neucast_oi_total_usd {float(total_oi_usd):.2f}",
        "# HELP neucast_oi_settled_null_taker_24h Settled (>20m old) 15m rows in last 24h missing taker_buy_sell_ratio",
        "# TYPE neucast_oi_settled_null_taker_24h gauge",
        f"neucast_oi_settled_null_taker_24h {int(null_taker_recent_rows)}",
        "# HELP neucast_oi_latest_bucket_timestamp_seconds UTC epoch of latest 15m OI bucket in PostgreSQL",
        "# TYPE neucast_oi_latest_bucket_timestamp_seconds gauge",
        f"neucast_oi_latest_bucket_timestamp_seconds {int(latest_bucket_epoch_sec)}",
        "# HELP neucast_oi_last_success_timestamp_seconds UTC epoch when OI collector last succeeded",
        "# TYPE neucast_oi_last_success_timestamp_seconds gauge",
        f"neucast_oi_last_success_timestamp_seconds {int(now_epoch_sec)}",
        "",
    ]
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


async def query_squeeze_radar_from_pg(conn: asyncpg.Connection) -> list[dict[str, Any]]:
    """Compute 24h OI change %, 7d OI Z-score, and Squeeze Risk flags across all 47 pairs."""
    rows = await conn.fetch(
        """
        WITH stats AS (
            SELECT
                symbol,
                avg(open_interest_usd) AS mu_7d,
                stddev_pop(open_interest_usd) AS sd_7d,
                count(*) AS n_pts
            FROM highfreq_oi_crowding_15m
            WHERE ts >= now() - interval '7 days'
            GROUP BY symbol
        ),
        latest AS (
            SELECT DISTINCT ON (symbol)
                symbol,
                extract(epoch FROM ts)::bigint AS ts_sec,
                open_interest_usd,
                COALESCE(top_ls_ratio, 1.0) AS top_ls_ratio,
                COALESCE(global_ls_ratio, 1.0) AS global_ls_ratio,
                COALESCE(taker_buy_sell_ratio, 1.0) AS taker_buy_sell_ratio
            FROM highfreq_oi_crowding_15m
            ORDER BY symbol, ts DESC
        ),
        prev24 AS (
            SELECT DISTINCT ON (symbol)
                symbol,
                open_interest_usd AS oi_24h_ago
            FROM highfreq_oi_crowding_15m
            WHERE ts <= now() - interval '23 hours'
            ORDER BY symbol, ts DESC
        )
        SELECT
            l.symbol,
            l.ts_sec,
            l.open_interest_usd,
            l.top_ls_ratio,
            l.global_ls_ratio,
            l.taker_buy_sell_ratio,
            COALESCE(s.mu_7d, l.open_interest_usd) AS mu_7d,
            COALESCE(s.sd_7d, 0.0) AS sd_7d,
            COALESCE(s.n_pts, 1) AS n_pts,
            COALESCE(p.oi_24h_ago, l.open_interest_usd) AS oi_24h_ago
        FROM latest l
        LEFT JOIN stats s USING (symbol)
        LEFT JOIN prev24 p USING (symbol)
        """
    )
    radar: list[dict[str, Any]] = []
    for r in rows:
        oi_now = float(r["open_interest_usd"] or 0.0)
        oi_prev = float(r["oi_24h_ago"] or oi_now)
        chg_24h = ((oi_now / oi_prev) - 1.0) * 100.0 if oi_prev > 0 else 0.0
        sd = float(r["sd_7d"] or 0.0)
        mu = float(r["mu_7d"] or oi_now)
        z_oi = ((oi_now - mu) / sd) if sd > 1e-3 else 0.0
        top_ls = float(r["top_ls_ratio"] or 1.0)
        glob_ls = float(r["global_ls_ratio"] or 1.0)
        taker_r = float(r["taker_buy_sell_ratio"] or 1.0)
        tag, score = classify_squeeze_risk(
            oi_chg_24h_pct=chg_24h,
            oi_zscore=z_oi,
            top_ls_ratio=top_ls,
            global_ls_ratio=glob_ls,
            taker_buy_sell_ratio=taker_r,
        )
        radar.append({
            "symbol": str(r["symbol"]),
            "ts_sec": int(r["ts_sec"]),
            "open_interest_usd": round(oi_now, 2),
            "oi_chg_24h_pct": round(chg_24h, 2),
            "oi_zscore_7d": round(z_oi, 2),
            "top_ls_ratio": round(top_ls, 3),
            "global_ls_ratio": round(glob_ls, 3),
            "taker_buy_sell_ratio": round(taker_r, 3),
            "squeeze_status": tag,
            "squeeze_score": score,
            "n_obs_7d": int(r["n_pts"]),
        })
    return radar


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="NeuCast 47-Pair 15m Open Interest & Crowding Collector")
    parser.add_argument("--limit", type=int, default=4, help="15m buckets per page (max 500 = 5.2 days)")
    parser.add_argument("--pages", type=int, default=1, help="Pages to paginate backwards (e.g. --limit 500 --pages 2 = 10.4 days)")
    parser.add_argument("--sleep", type=float, default=0.06, help="Pause between requests in seconds")
    parser.add_argument("--prom-out", type=Path, default=None, help="Optional Prometheus textfile_collector output path")
    args = parser.parse_args()

    dsn = os.environ.get("DATABASE_URL", "").strip()
    if not dsn:
        raise SystemExit("DATABASE_URL is required")
    n = asyncio.run(
        collect_and_store_oi(
            dsn,
            limit=args.limit,
            pages=args.pages,
            sleep_sec=args.sleep,
            prom_out=args.prom_out,
        )
    )
    logger.info("Upserted %d OI/crowding 15m records across %d symbols", n, len(DEFAULT_UNIVERSE_47))


if __name__ == "__main__":
    main()
