"""Read-only PostgreSQL warm seed for the streaming SIM engine."""
from __future__ import annotations

import math
import time
from typing import Any

import asyncpg

from app.highfreq import multi_horizon_arena as arena
from app.highfreq.oi_crowding_collector import query_squeeze_radar_from_pg

MAJORS = ("BTCUSDT", "ETHUSDT", "BNBUSDT")


def _row_payload(row: Any) -> dict[str, Any] | None:
    try:
        values = {k: row[k] for k in ("ts_sec", "symbol", "ofi", "microprice", "depth_imb", "spread_bps", "trade_imb", "n_updates")}
        if str(values["symbol"]) not in MAJORS or int(values["n_updates"]) <= 0:
            return None
        for key in ("ofi", "microprice", "depth_imb", "spread_bps", "trade_imb"):
            if not isinstance(values[key], (float, int)) or not math.isfinite(float(values[key])):
                return None
        if float(values["microprice"]) <= 0 or not 0 <= float(values["spread_bps"]) < 10_000:
            return None
        return {"op": "seed_spot_1s", **values, "ts_sec": int(values["ts_sec"]), "n_updates": int(values["n_updates"])}
    except (KeyError, TypeError, ValueError, OverflowError):
        return None


async def fetch_spot_seed(dsn: str, *, lookback_hours: int = 25) -> list[dict[str, Any]]:
    """Fetch only causal, valid Spot rows under a read-only transaction."""
    conn = await asyncpg.connect(
        arena._normalise_dsn(dsn), command_timeout=30,
        server_settings={"default_transaction_read_only": "on"},
    )
    try:
        since = int(time.time()) - max(1, int(lookback_hours)) * 3600
        rows = await conn.fetch(
            """SELECT extract(epoch FROM ts)::bigint AS ts_sec, symbol, ofi,
                      microprice, depth_imb, spread_bps, trade_imb, n_updates
                 FROM highfreq_ofi_1s
                WHERE ts >= to_timestamp($1) AND symbol = ANY($2::text[])
                  AND microprice > 0 AND n_updates > 0
                ORDER BY ts, symbol""",
            float(since), list(MAJORS),
        )
        return [payload for row in rows if (payload := _row_payload(row)) is not None]
    finally:
        await conn.close()


async def seed_bridge(bridge: Any, dsn: str, *, lookback_hours: int = 25) -> int:
    """Send the historical Spot rows and switch Rust into live mode."""
    rows = await fetch_spot_seed(dsn, lookback_hours=lookback_hours)
    for row in rows:
        await bridge.send(row)
    await bridge.send({"op": "go_live"})
    return len(rows)


async def fetch_oi_radar(dsn: str) -> list[dict[str, Any]]:
    """Fetch the latest crowding radar once without granting write access."""
    conn = await asyncpg.connect(
        arena._normalise_dsn(dsn), command_timeout=15,
        server_settings={"default_transaction_read_only": "on"},
    )
    try:
        return await query_squeeze_radar_from_pg(conn)
    except Exception:
        return []
    finally:
        await conn.close()
