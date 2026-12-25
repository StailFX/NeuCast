"""15-Minute Proprietary Open Interest & Crowd-Positioning Collector (47 Pairs).

Binance retains ``openInterestHist``, ``topLongShortPositionRatio``,
``globalLongShortAccountRatio``, and ``takerlongshortRatio`` for ONLY 30 days.
Running this lightweight oneshot collector every 15 minutes on Tokyo VPS builds
a proprietary longitudinal Derivatives Crowding & Liquidation Pressure dataset
in PostgreSQL (``highfreq_oi_crowding_15m``) across all 47 liquid pairs.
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


def _http_get_json(url: str, timeout: float = 12.0) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": "NeuCast-OICollector/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def fetch_symbol_oi_crowding_15m(
    symbol: str,
    *,
    limit: int = 2,
    http_get_json: Callable[[str], Any] | None = None,
) -> list[tuple[float, str, float, float, float | None, float | None, float | None, float | None, float | None]]:
    """Fetch latest 15m OI + Long/Short + Taker Buy/Sell rows for one symbol."""
    get = http_get_json or _http_get_json
    q = urllib.parse.urlencode({"symbol": symbol, "period": "15m", "limit": max(1, int(limit))})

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
    limit: int = 2,
    sleep_sec: float = 0.06,
    http_get_json: Callable[[str], Any] | None = None,
) -> int:
    all_records = []
    for sym in symbols:
        try:
            recs = fetch_symbol_oi_crowding_15m(sym, limit=limit, http_get_json=http_get_json)
            all_records.extend(recs)
        except Exception as exc:
            logger.warning("OI fetch failed for %s: %s", sym, exc)
        if sleep_sec > 0:
            time.sleep(sleep_sec)

    if not all_records:
        return 0

    conn = await asyncpg.connect(_normalise_dsn(dsn), command_timeout=20)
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
    finally:
        await conn.close()
    return len(all_records)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="NeuCast 47-Pair 15m Open Interest & Crowding Collector")
    parser.add_argument("--limit", type=int, default=2, help="Number of recent 15m buckets per symbol (use 96 for 24h backfill)")
    args = parser.parse_args()

    dsn = os.environ.get("DATABASE_URL", "").strip()
    if not dsn:
        raise SystemExit("DATABASE_URL is required")
    n = asyncio.run(collect_and_store_oi(dsn, limit=args.limit))
    logger.info("Upserted %d OI/crowding 15m records across %d symbols", n, len(DEFAULT_UNIVERSE_47))


if __name__ == "__main__":
    main()
