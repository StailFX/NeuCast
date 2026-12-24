r"""Backfill ``predictions_log.realized_microprice_1m`` and
``realized_correct`` using the exact shared target contract (NC-010 / F14).

Contract parity with :mod:`app.highfreq.feature_pipeline`
=========================================================

* **Single source of truth for bar close:** uses the **last valid observed**
  ``microprice`` (``> 0`` and finite, after 1-second deduplication) of the
  exact target bar — NEVER ``AVG(microprice)`` and NEVER sparse bars with
  fewer than ``MIN_SECONDS_PER_MINUTE * bar_minutes`` distinct seconds.
* **Exact timestamp alignment:** ``predictions_log.ts`` stores the bar-close
  timestamp ``bar_close_ts`` of bar :math:`B_t = [t - bm, t)`. For horizon
  ``horizon`` bars of duration ``bar_minutes`` (total offset
  ``H = horizon * bar_minutes``), the target bar is
  :math:`B_{t+h} = [ts + (h - 1) \cdot bm,\; ts + h \cdot bm)` closing at
  ``label_end = ts + h * bm``.
  (Fixes the prior off-by-one bug where SQL queried ``[ts + 1m, ts + 2m)``
  while inline backfill matched ``current_ts - 1m``.)
* **Multi-horizon & venue isolation:** supports ``venue="spot"``
  (``highfreq_ofi_1s``) and ``venue="futures"`` (``highfreq_futures_ofi_1s``)
  as well as arbitrary positive integer ``bar_minutes`` and ``horizon``.
* **Shared pure computation:** :func:`compute_realized_backfill_from_seconds`
  delegates directly to :func:`app.highfreq.feature_pipeline.aggregate_to_minute`
  so offline research, inline backfill, and window backfill agree identically
  across gaps, sparse bars, duplicate seconds, and invalid prices.
"""
from __future__ import annotations

import logging
import math
from datetime import datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd

from app.highfreq.feature_pipeline import (
    MIN_SECONDS_PER_MINUTE,
    aggregate_to_minute,
)

logger = logging.getLogger(__name__)

_BOOL_TYPES = (bool, np.bool_)
_TABLE_BY_VENUE: dict[str, str] = {
    "spot": "highfreq_ofi_1s",
    "futures": "highfreq_futures_ofi_1s",
}


def _validate_positive_int(name: str, value: Any) -> int:
    if isinstance(value, _BOOL_TYPES) or not isinstance(value, (int, np.integer)) or int(value) < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _is_valid_price(value: Any) -> bool:
    if isinstance(value, _BOOL_TYPES) or not isinstance(value, (int, float, np.integer, np.floating)):
        return False
    val = float(value)
    return math.isfinite(val) and val > 0.0


def evaluate_realized_correct(
    signal: str,
    entry_microprice: float,
    realized_microprice: float,
) -> bool | None:
    """Shared directional accuracy predicate for backfilled predictions.

    Returns ``None`` for ``neutral`` signals or invalid/non-positive prices;
    ``True`` iff realized price strictly moved in the predicted direction
    (ties count as ``False``).
    """
    if signal not in ("up", "down", "neutral"):
        raise ValueError(f"unknown prediction signal: {signal!r}")
    if signal == "neutral":
        return None
    if not _is_valid_price(entry_microprice) or not _is_valid_price(realized_microprice):
        return None
    entry = float(entry_microprice)
    realized = float(realized_microprice)
    if signal == "up":
        return realized > entry
    return realized < entry


def compute_realized_backfill_from_seconds(
    predictions_df: pd.DataFrame,
    seconds_df: pd.DataFrame,
    *,
    bar_minutes: int = 1,
    horizon: int = 1,
    as_of: datetime | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Pure shared-contract backfill matching :func:`feature_pipeline.build_target`.

    Parameters
    ----------
    predictions_df
        DataFrame with columns ``ts`` (bar-close timestamp), ``symbol``,
        ``microprice``, ``signal`` (``'up' | 'down' | 'neutral'``).
    seconds_df
        Raw 1-second rows from ``highfreq_ofi_1s`` or ``highfreq_futures_ofi_1s``.
    bar_minutes, horizon
        Bar width and horizon in bars (target bar is
        ``[ts + (horizon - 1) * bar_minutes, ts + horizon * bar_minutes)``).
    as_of
        Optional evaluation cutoff timestamp; predictions whose target bar
        closes strictly after ``as_of`` remain censored (``NaN`` / ``None``).
    """
    bm = _validate_positive_int("bar_minutes", bar_minutes)
    hz = _validate_positive_int("horizon", horizon)

    out = predictions_df.copy()
    if out.empty:
        out["realized_microprice"] = pd.Series(dtype="float64")
        out["realized_correct"] = pd.Series(dtype="object")
        return out

    bars = aggregate_to_minute(seconds_df, bar_minutes=bm)
    bar_lookup: dict[tuple[str, pd.Timestamp], float] = {}
    if not bars.empty:
        for _, row in bars.iterrows():
            close_obs = bool(row.get("close_observed", True))
            mp = row.get("microprice_close")
            if not close_obs or not _is_valid_price(mp):
                continue
            sym = str(row["symbol"]).upper()
            bar_open = pd.Timestamp(row["minute"])
            if bar_open.tzinfo is None:
                bar_open = bar_open.tz_localize("UTC")
            else:
                bar_open = bar_open.tz_convert("UTC")
            bar_lookup[(sym, bar_open)] = float(mp)

    as_of_ts: pd.Timestamp | None = None
    if as_of is not None:
        as_of_ts = pd.Timestamp(as_of)
        if as_of_ts.tzinfo is None:
            as_of_ts = as_of_ts.tz_localize("UTC")
        else:
            as_of_ts = as_of_ts.tz_convert("UTC")

    realized_prices: list[float] = []
    realized_flags: list[bool | None] = []
    start_delta = pd.Timedelta(minutes=(hz - 1) * bm)
    end_delta = pd.Timedelta(minutes=hz * bm)

    for _, pred in out.iterrows():
        pred_ts = pd.Timestamp(pred["ts"])
        if pred_ts.tzinfo is None:
            pred_ts = pred_ts.tz_localize("UTC")
        else:
            pred_ts = pred_ts.tz_convert("UTC")
        sym = str(pred["symbol"]).upper()
        entry_px = pred["microprice"]
        sig = str(pred["signal"])

        target_open = pred_ts + start_delta
        target_close = pred_ts + end_delta
        if as_of_ts is not None and target_close > as_of_ts:
            realized_prices.append(float("nan"))
            realized_flags.append(None)
            continue

        px = bar_lookup.get((sym, target_open))
        if px is None or not _is_valid_price(entry_px):
            realized_prices.append(float("nan"))
            realized_flags.append(None)
            continue

        realized_prices.append(px)
        realized_flags.append(evaluate_realized_correct(sig, float(entry_px), px))

    out["realized_microprice"] = pd.Series(realized_prices, index=out.index, dtype="float64")
    out["realized_correct"] = pd.Series(realized_flags, index=out.index, dtype="object")
    return out


# ──────────────────────────────────────────────────────────────────────
# SQL — exact last-valid microprice over [ts + (h-1)*bm, ts + h*bm)
# ──────────────────────────────────────────────────────────────────────


def build_backfill_sql(
    *,
    symbol: str | None = None,
    venue: str = "spot",
    bar_minutes: int = 1,
    horizon: int = 1,
    min_seconds: int | None = None,
) -> str:
    """Build exact-target PostgreSQL UPDATE for ``predictions_log`` backfill.

    Mirrors :func:`app.highfreq.feature_pipeline.aggregate_to_minute`:
    * deduplicates seconds per ``date_trunc('second', ts)`` keeping the latest row;
    * enforces coverage ``COUNT(*) >= min_seconds`` (default ``MIN_SECONDS_PER_MINUTE * bar_minutes``);
    * selects the LAST observed tick's ``microprice`` (NEVER ``AVG``) and requires it
      to be non-NULL, finite, and strictly positive;
    * aligns the target bar window to ``[target.ts + (h - 1) * bm, target.ts + h * bm)``
      and only evaluates fully elapsed target bars (``target.ts <= now() - h * bm``);
    * routes spot vs futures to ``highfreq_ofi_1s`` vs ``highfreq_futures_ofi_1s``.
    """
    if venue not in _TABLE_BY_VENUE:
        raise ValueError(f"venue must be 'spot' or 'futures', got {venue!r}")
    table_name = _TABLE_BY_VENUE[venue]
    bm = _validate_positive_int("bar_minutes", bar_minutes)
    hz = _validate_positive_int("horizon", horizon)
    min_sec = (
        MIN_SECONDS_PER_MINUTE * bm
        if min_seconds is None
        else _validate_positive_int("min_seconds", min_seconds)
    )
    start_offset = (hz - 1) * bm
    end_offset = hz * bm
    symbol_filter = "AND target.symbol = :symbol" if symbol else ""

    return f"""
UPDATE predictions_log p
SET
  realized_microprice_1m = next_bar.realized_close,
  realized_correct = CASE
    WHEN next_bar.realized_close IS NULL                                              THEN NULL
    WHEN p.microprice IS NULL OR p.microprice <= 0 OR p.microprice <> p.microprice
      OR p.microprice = 'Infinity'::float8 OR p.microprice = '-Infinity'::float8      THEN NULL
    WHEN p.signal = 'up'   AND next_bar.realized_close > p.microprice                 THEN TRUE
    WHEN p.signal = 'down' AND next_bar.realized_close < p.microprice                 THEN TRUE
    WHEN p.signal = 'neutral'                                                          THEN NULL
    ELSE FALSE
  END
FROM (
  SELECT
    target.id,
    bar_eval.realized_close
  FROM predictions_log target
  CROSS JOIN LATERAL (
    WITH dedup AS (
      SELECT DISTINCT ON (date_trunc('second', s.ts))
        date_trunc('second', s.ts) AS sec_ts,
        s.microprice
      FROM {table_name} s
      WHERE s.symbol = target.symbol
        AND s.ts >= target.ts + interval '{start_offset} minutes'
        AND s.ts <  target.ts + interval '{end_offset} minutes'
      ORDER BY date_trunc('second', s.ts), s.ts DESC
    ),
    stats AS (
      SELECT COUNT(*) AS n_secs FROM dedup
    ),
    last_tick AS (
      SELECT microprice
      FROM dedup
      ORDER BY sec_ts DESC
      LIMIT 1
    )
    SELECT
      CASE
        WHEN stats.n_secs >= {min_sec}
         AND last_tick.microprice IS NOT NULL
         AND last_tick.microprice > 0
         AND last_tick.microprice = last_tick.microprice
         AND last_tick.microprice <> 'Infinity'::float8
         AND last_tick.microprice <> '-Infinity'::float8
        THEN last_tick.microprice
        ELSE NULL
      END AS realized_close
    FROM stats
    LEFT JOIN last_tick ON TRUE
  ) AS bar_eval
  WHERE target.realized_microprice_1m IS NULL
    AND target.ts >= now() - (:lookback_hours * interval '1 hour')
    AND target.ts <= now() - interval '{end_offset} minutes'
    {symbol_filter}
) AS next_bar
WHERE p.id = next_bar.id
  AND next_bar.realized_close IS NOT NULL
"""


# Backward-compatible module constant reflecting the canonical 1m spot SQL.
_BACKFILL_SQL = build_backfill_sql(venue="spot", bar_minutes=1, horizon=1)


# ──────────────────────────────────────────────────────────────────────
# Inline (async) — called by the runner each tick
# ──────────────────────────────────────────────────────────────────────


async def backfill_inline_async(
    pool: Any,  # asyncpg.Pool
    *,
    symbol: str,
    current_ts: datetime,
    current_microprice: float,
    horizon_minutes: int | None = None,
    bar_minutes: int | None = None,
    horizon: int | None = None,
) -> int:
    """Fill the realized columns for the row at ``current_ts - offset``
    using ``current_microprice`` as the realized close of the just-finished
    target bar.

    Validates ``current_microprice`` fail-closed (finite and ``> 0``) so bad
    prices never corrupt ``predictions_log``. Returns rows updated (0 or 1).
    """
    if not isinstance(symbol, str) or not symbol.strip():
        raise ValueError(f"symbol must be a non-empty string, got {symbol!r}")
    sym = symbol.strip().upper()

    if bar_minutes is not None or horizon is not None:
        bm = _validate_positive_int("bar_minutes", 1 if bar_minutes is None else bar_minutes)
        hz = _validate_positive_int("horizon", 1 if horizon is None else horizon)
        offset_minutes = bm * hz
        if horizon_minutes is not None:
            hm = _validate_positive_int("horizon_minutes", horizon_minutes)
            if hm != offset_minutes:
                raise ValueError(
                    f"conflicting backfill offset arguments: horizon_minutes={hm} "
                    f"!= bar_minutes*horizon ({bm}*{hz}={offset_minutes})"
                )
    elif horizon_minutes is not None:
        offset_minutes = _validate_positive_int("horizon_minutes", horizon_minutes)
    else:
        offset_minutes = 1

    if not _is_valid_price(current_microprice):
        logger.warning(
            "predictions_backfill inline skipped: invalid current_microprice=%r (symbol=%s ts=%s)",
            current_microprice, sym, current_ts,
        )
        return 0

    ts_utc = (
        current_ts.replace(tzinfo=timezone.utc)
        if current_ts.tzinfo is None
        else current_ts.astimezone(timezone.utc)
    )
    target_ts = ts_utc - timedelta(minutes=offset_minutes)
    sql = """
        UPDATE predictions_log
           SET realized_microprice_1m = $3,
               realized_correct = CASE
                 WHEN microprice IS NULL OR microprice <= 0 OR microprice <> microprice
                   OR microprice = 'Infinity'::float8 OR microprice = '-Infinity'::float8 THEN NULL
                 WHEN signal = 'up'   AND $3 > microprice THEN TRUE
                 WHEN signal = 'down' AND $3 < microprice THEN TRUE
                 WHEN signal = 'neutral'                  THEN NULL
                 ELSE FALSE
               END
         WHERE symbol = $1
           AND ts = $2
           AND realized_microprice_1m IS NULL
    """
    try:
        async with pool.acquire() as conn:
            res = await conn.execute(
                sql, sym, target_ts, float(current_microprice),
            )
        # asyncpg returns "UPDATE N" — parse the count.
        try:
            n = int(res.split()[-1])
        except (ValueError, IndexError):
            n = 0
        return n
    except Exception as exc:
        logger.warning(
            "predictions_backfill inline failed (symbol=%s ts=%s): %s",
            sym, target_ts, exc,
        )
        return 0


# ──────────────────────────────────────────────────────────────────────
# Window sweeper (sync) — catch-up after runner outage
# ──────────────────────────────────────────────────────────────────────


def backfill_window_sync(
    database_url: str,
    *,
    lookback_hours: int = 6,
    symbol: str | None = None,
    venue: str = "spot",
    bar_minutes: int = 1,
    horizon: int = 1,
    min_seconds: int | None = None,
) -> int:
    """One-shot sweeper. Fills ALL un-backfilled predictions in the
    last ``lookback_hours`` whose exact target bar is now complete in
    ``highfreq_ofi_1s`` (or ``highfreq_futures_ofi_1s`` for futures).
    Returns rows updated.
    """
    from sqlalchemy import create_engine, text

    lh = _validate_positive_int("lookback_hours", lookback_hours)
    sql = build_backfill_sql(
        symbol=symbol,
        venue=venue,
        bar_minutes=bar_minutes,
        horizon=horizon,
        min_seconds=min_seconds,
    )
    eng = create_engine(database_url, future=True)
    params: dict[str, Any] = {"lookback_hours": lh}
    if symbol:
        params["symbol"] = symbol.upper()

    try:
        with eng.begin() as conn:
            result = conn.execute(text(sql), params)
            n = result.rowcount or 0
        logger.info(
            "predictions_backfill window swept: lookback=%dh symbol=%s venue=%s "
            "bar=%dm horizon=%d rows=%d",
            lh, symbol or "all", venue, bar_minutes, horizon, n,
        )
        return n
    except Exception as exc:
        logger.warning("predictions_backfill window failed: %s", exc)
        return 0
    finally:
        eng.dispose()
