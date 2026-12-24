"""Async loop that drives the paper trader once per minute on bar close.

This is the **runtime glue** between the four already-tested layers:

    feature_pipeline.build_latest_feature_row   ← reads highfreq_ofi_1s
                |
                v
    predictor.LivePredictor.predict             ← reads weights/highfreq/*.cbm
                |
                v
    paper_trader.PaperTrader.on_bar_close       ← state machine
                |
                v
    write_paper_trade  → INSERT paper_trades    ← this module's I/O

The runner intentionally has **no business logic** beyond orchestration —
all decisions live in the layers above, which are 100 % unit-tested.
What this module gets right or wrong is timing (when to fire), error
handling (one bad iteration must not kill the loop), and graceful
shutdown (force-close any open position so we don't strand state).

Lifecycle
---------

The loop sleeps until the next minute boundary + a small grace period
(``BAR_GRACE_SECONDS``), then:

1. Fetches the last ~3 minutes of 1-second rows from Postgres.
2. Builds the latest COMPLETE-minute feature row (drops the in-flight
   current minute — see ``feature_pipeline.build_latest_feature_row``).
3. Calls ``predictor.predict`` for ``prob_up``.
4. Calls ``trader.on_bar_close``. If a trade closes on this tick, the
   returned :class:`PaperTrade` is inserted into the ``paper_trades``
   table via :func:`write_paper_trade`.
5. Logs status snapshot every ``STATUS_LOG_EVERY_N_TICKS`` minutes.

Cold-start behaviour
--------------------

The runner is safe to start BEFORE the trainer has produced a model:

* ``predictor.status().has_model == False`` → ``predict`` returns ``None``
  → runner skips the iteration with ``"no model yet — skipping"`` log.
* Even with a model, ``trader.on_bar_close`` will short-circuit on the
  calibration gate (``SKIP_NOT_CALIBRATED``) until the metrics JSON
  shows ``dir_acc_ci_low > 0.50``.

This means we can deploy the runner today on Tokyo and let it sit
quietly until the model arrives. No code change needed when the trainer
finally ships its first ``.cbm`` — the loop will start opening trades
on the next minute boundary.

Graceful shutdown
-----------------

On ``SIGTERM`` (systemd stop) or ``SIGINT`` (Ctrl-C), the loop exits
its sleep, calls ``trader.force_close`` to flatten any open position,
persists the resulting trade, and shuts down the asyncpg pool cleanly.
This avoids stranding open positions in ``trader.state.open_position``
between restarts.
"""
from __future__ import annotations

import asyncio
import logging
import os
import signal
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import asyncpg
import pandas as pd

from app.highfreq.feature_pipeline import (
    build_latest_inference_bar,
    required_lookback_seconds,
)
from app.highfreq.paper_trader import (
    PaperTrade,
    PaperTrader,
    PaperTraderConfig,
    RiskCaps,
)
from app.highfreq.predictor import LivePredictor, weights_path_for_symbol
from app.highfreq.signal_telegram import SignalFlipDetector
from app.highfreq import metrics as M


# Module-level singleton — each runner process is one symbol, so this
# detector holds state for exactly one entry. Survives across
# process_one_tick calls; reset to empty on process restart (which is
# the right semantics: a runner restart shouldn't notify on the
# "first" signal it sees, only on flips it observes within its lifetime).
_SIGNAL_FLIP_DETECTOR = SignalFlipDetector()

logger = logging.getLogger(__name__)


# ────────────────────────────────────────────────────────────────────────────
# Tunables
# ────────────────────────────────────────────────────────────────────────────


# Grace period after the minute boundary before we read the DB. The
# aggregator emits at 1-second cadence and `flush_batch=1` means each
# row is written immediately — but there's still ~50-100 ms between the
# WS frame arriving at Tokyo and Postgres acknowledging the INSERT.
# 1.5 s comfortably covers that without making the runner feel laggy.
BAR_GRACE_SECONDS: float = 1.5

# How far back to read 1-s rows when building the latest feature row.
# We need ≥ 60 s of the last complete minute, plus headroom for the
# in-flight minute that gets dropped. 180 s = three minutes is generous.
LOOKBACK_SECONDS: int = 180

# How often (in ticks ≡ minutes) to log a full status snapshot, on top
# of the per-iteration "decision" log line. Every 5 minutes keeps the
# journal readable but still gives operational visibility.
STATUS_LOG_EVERY_N_TICKS: int = 5

# asyncpg pool sizing.
# Code-review H-7perf (2026-05-04): bumped max_size 2 → 4. Per-tick the
# runner does: 1 spot-seconds fetch + 1 futures-seconds fetch (v3) + 1
# predictions_log INSERT + 1 paper_trades INSERT (on close) + 2
# anti-skill rolling-stat SELECTs. With max=2 a slow query on any one
# starves the runner; max=4 leaves headroom and is still trivial on
# Postgres' default 100-conn server.
POOL_MIN_SIZE: int = 1
POOL_MAX_SIZE: int = 4

# Default symbol — overridable via HIGHFREQ_PAPER_SYMBOL env var.
# Multi-symbol deployment uses templated systemd units passing symbol
# via this env (see deploy/neucast-paper-trader@.service).
DEFAULT_SYMBOL: str = os.getenv("HIGHFREQ_PAPER_SYMBOL", "BTCUSDT")


def _weights_path_for(
    symbol: str,
    *,
    horizon_minutes: int = 1,
    venue: str = "spot",
) -> Path:
    """Per-(symbol × horizon × venue) .cbm path.

    * ``HIGHFREQ_WEIGHTS_PATH`` env override wins (legacy single-file
      contract).
    * Otherwise derives via :func:`weights_path_for_symbol`. Futures
      models live under ``weights/highfreq/futures/`` (sub-directory)
      so the naming convention stays
      ``{symbol.lower()}_{horizon}m.cbm`` while keeping spot vs
      futures weights separate on disk.

    ``horizon_minutes`` set via ``HF_HORIZON_MINUTES`` env var
    (release R).  ``venue`` set via ``HF_VENUE`` env var (release S
    phase 3) — defaults to ``"spot"`` for full backwards compat.
    """
    explicit = os.getenv("HIGHFREQ_WEIGHTS_PATH")
    if explicit:
        return Path(explicit)
    base_path = weights_path_for_symbol(
        symbol, horizon_minutes=horizon_minutes,
    )
    if venue == "futures":
        # Slot futures weights into a sub-directory so the trainer's
        # writes from ``--venue futures`` don't collide with spot
        # weights of the same (symbol, horizon).
        return base_path.parent / "futures" / base_path.name
    return base_path


def _metrics_path_for(weights_path: Path) -> Path:
    """``btcusdt_1m.cbm`` → ``btcusdt_1m_metrics.json`` — same convention
    used by ``predictor._metrics_path_for``."""
    return weights_path.with_suffix("").with_name(weights_path.stem + "_metrics.json")


# ────────────────────────────────────────────────────────────────────────────
# Pure-logic timing helpers (testable without asyncio)
# ────────────────────────────────────────────────────────────────────────────


def next_minute_boundary(now: datetime) -> datetime:
    """Smallest UTC datetime > ``now`` whose seconds and microseconds are 0.

    Used to compute the asyncio.sleep duration between iterations. If
    ``now`` is exactly on the minute (00.000 µs), we still advance to
    the NEXT minute — never zero-sleep, which would burn CPU.
    """
    floored = now.replace(second=0, microsecond=0)
    return floored + timedelta(minutes=1)


def sleep_until_next_tick(now: datetime, grace_seconds: float = BAR_GRACE_SECONDS) -> float:
    """Seconds to sleep until next minute + grace.

    Returns ``float`` so the caller can pass directly to
    ``asyncio.sleep``. Always > 0 (the +grace ensures it).
    """
    target = next_minute_boundary(now) + timedelta(seconds=grace_seconds)
    return max(0.001, (target - now).total_seconds())


def bar_close_ts_for(now: datetime) -> datetime:
    """Conceptual close-time of the bar we're about to score.

    The aggregator labels bars by their START time (e.g. the bar
    starting at 12:34:00 covers 12:34:00 → 12:34:59). It "closes" at
    12:35:00, which is what we pass to ``trader.on_bar_close(ts=…)``
    — that drives the time-stop comparison (elapsed_minutes from
    entry).

    For a runner firing at 12:35:00.5, we want bar_close_ts =
    12:35:00, i.e. ``now`` floored to the minute.
    """
    return now.replace(second=0, microsecond=0)


# ────────────────────────────────────────────────────────────────────────────
# DB I/O
# ────────────────────────────────────────────────────────────────────────────


# SELECT used by the runner to build the latest feature row. Mirrors
# the schema in app/highfreq/migrations/001_initial_schema.sql.
_SELECT_RECENT_ROWS_SQL = """
    SELECT ts, symbol, ofi, microprice, depth_imb,
           spread_bps, trade_imb, n_updates
      FROM highfreq_ofi_1s
     WHERE symbol = $1
       AND ts > now() - make_interval(secs => $2)
     ORDER BY ts ASC
"""

# Futures base-schema SELECT for venue="futures" paper-trading runners (F14 / NC-010).
_SELECT_RECENT_FUTURES_BASE_SQL = """
    SELECT ts, symbol, ofi, microprice, depth_imb,
           spread_bps, trade_imb, n_updates
      FROM highfreq_futures_ofi_1s
     WHERE symbol = $1
       AND ts > now() - make_interval(secs => $2)
     ORDER BY ts ASC
"""

# T.23.b (2026-05-04): futures-side per-second fetch for the
# microstructure_v3 inference path. Carries the two extra columns
# (mark_price + funding_rate) the v3 feature pipeline consumes.
# Backwards compatible — only called when the loaded model's
# feature_set is microstructure_v3, so existing v1/v2 trader behaviour
# is unchanged.
_SELECT_RECENT_FUTURES_ROWS_SQL = """
    SELECT ts, symbol, ofi, microprice, depth_imb,
           spread_bps, trade_imb, n_updates,
           mark_price, funding_rate
      FROM highfreq_futures_ofi_1s
     WHERE symbol = $1
       AND ts > now() - make_interval(secs => $2)
     ORDER BY ts ASC
"""

# Idempotent INSERT for closed paper trades (F13 / NC-010): preserves exact
# 13 positional parameters ($1..$13) while preventing duplicates on crash/retry.
_INSERT_PAPER_TRADE_SQL = """
    WITH ins AS (
        INSERT INTO paper_trades (
            symbol, side, qty,
            entry_ts, entry_price, entry_prob_up,
            exit_ts, exit_price, exit_reason,
            fee_paid_total_usd, pnl_usd, pnl_bps,
            model_version
        )
        SELECT $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13
        WHERE NOT EXISTS (
            SELECT 1 FROM paper_trades
             WHERE symbol = $1
               AND side = $2
               AND entry_ts = $4
               AND exit_ts = $7
               AND exit_reason = $9
        )
        RETURNING id
    )
    SELECT id FROM ins
    UNION ALL
    SELECT id FROM paper_trades
     WHERE symbol = $1
       AND side = $2
       AND entry_ts = $4
       AND exit_ts = $7
       AND exit_reason = $9
    LIMIT 1
"""


async def fetch_recent_seconds(
    pool: asyncpg.Pool,
    symbol: str,
    lookback_seconds: int = LOOKBACK_SECONDS,
    *,
    venue: str = "spot",
) -> pd.DataFrame:
    """Fetch the last ``lookback_seconds`` of 1-s rows for ``symbol`` on ``venue``.

    Routes ``venue="spot"`` to ``highfreq_ofi_1s`` and ``venue="futures"`` to
    ``highfreq_futures_ofi_1s`` so spot and futures runners never mix feeds.
    Returns an empty DataFrame on no rows (NOT None — we want to distinguish
    "DB returned nothing" from "DB unreachable", and the latter raises).
    """
    if venue not in ("spot", "futures"):
        raise ValueError(f"venue must be 'spot' or 'futures', got {venue!r}")
    sql = _SELECT_RECENT_ROWS_SQL if venue == "spot" else _SELECT_RECENT_FUTURES_BASE_SQL
    async with pool.acquire() as conn:
        rows = await conn.fetch(sql, symbol, lookback_seconds)
    if not rows:
        return pd.DataFrame(columns=[
            "ts", "symbol", "ofi", "microprice", "depth_imb",
            "spread_bps", "trade_imb", "n_updates",
        ])
    return pd.DataFrame([dict(r) for r in rows])


async def fetch_recent_futures_seconds(
    pool: asyncpg.Pool, symbol: str, lookback_seconds: int = LOOKBACK_SECONDS,
) -> pd.DataFrame:
    """Fetch the last ``lookback_seconds`` of 1-s rows from the FUTURES
    table for ``symbol`` (T.23.b, 2026-05-04).

    Selects the same per-second columns as the spot helper PLUS
    ``mark_price`` and ``funding_rate`` which are the columns the v3
    feature pipeline consumes (basis_bps, mark_premium, funding_bps).

    Returns an empty DataFrame on no rows (NEVER None) so callers
    have a uniform contract — the v3 inference pipeline is cold-
    start safe and will zero-fill the 5 futures cols when the frame
    is empty.
    """
    async with pool.acquire() as conn:
        try:
            rows = await conn.fetch(
                _SELECT_RECENT_FUTURES_ROWS_SQL, symbol, lookback_seconds,
            )
        except Exception as exc:  # noqa: BLE001
            # Distinguish from spot fetch — futures table may not exist
            # yet on a fresh deploy or the funding poller may be down.
            # Log + return empty so the v3 zero-fill path engages.
            logger.warning(
                "futures recent-rows fetch failed for %s: %s — "
                "v3 will zero-fill the 5 futures cols this tick",
                symbol, exc,
            )
            rows = []
    if not rows:
        return pd.DataFrame(columns=[
            "ts", "symbol", "ofi", "microprice", "depth_imb",
            "spread_bps", "trade_imb", "n_updates",
            "mark_price", "funding_rate",
        ])
    return pd.DataFrame([dict(r) for r in rows])


async def write_paper_trade(pool: asyncpg.Pool, trade: PaperTrade) -> int:
    """INSERT one closed trade. Returns the assigned id."""
    async with pool.acquire() as conn:
        new_id = await conn.fetchval(
            _INSERT_PAPER_TRADE_SQL,
            trade.symbol, trade.side, trade.qty,
            trade.entry_ts, trade.entry_price, trade.entry_prob_up,
            trade.exit_ts, trade.exit_price, trade.exit_reason,
            trade.fee_paid_total_usd, trade.pnl_usd, trade.pnl_bps,
            trade.model_version,
        )
    return int(new_id)


# ────────────────────────────────────────────────────────────────────────────
# One-tick processor (testable in isolation)
# ────────────────────────────────────────────────────────────────────────────


async def process_one_tick(
    *,
    pool: asyncpg.Pool,
    predictor: LivePredictor,
    trader: PaperTrader,
    symbol: str,
    now: datetime,
    max_staleness_bars: int | None = 0,
    state_store: object = None,
) -> Optional[PaperTrade]:
    """Run one minute-tick of the runner. Returns the closed trade if any.

    Branches:
    * ``predictor.status().has_model is False`` → log + return ``None``.
      The runner stays idle until the trainer ships weights.
    * Feature row is None (cold-start, sparse minute, or stale stream) →
      log + return ``None``.
    * ``predict`` returns None → log + return ``None``.
    * Trader returns a trade → stage in durable outbox + INSERT + mark persisted.
    * Trader returns None (no decision / opened position / skipped) → return ``None``.
    """
    bar_close_ts = bar_close_ts_for(now)

    # Drain any previously staged outbox trades before running the next tick.
    if state_store is not None and trader.state.pending_trades:
        from app.highfreq.paper_state_store import flush_pending_trades_async
        await flush_pending_trades_async(pool, trader, state_store=state_store)

    # Enforce manual kill switch if set via env.
    if os.environ.get("HF_PAPER_KILL_SWITCH", "").strip().lower() in ("1", "true", "yes"):
        trader.activate_kill_switch()

    p_status = predictor.status()

    if not p_status.has_model:
        logger.info(
            "tick %s: no model yet — runner idle (predictor.has_model=False)",
            bar_close_ts.isoformat(),
        )
        return None

    raw_fs = getattr(predictor, "feature_set", lambda: "microstructure")()
    raw_bm = getattr(predictor, "bar_minutes", lambda: 1)()
    fs = raw_fs if isinstance(raw_fs, str) else "microstructure"
    bm = (
        raw_bm
        if isinstance(raw_bm, int) and not isinstance(raw_bm, bool) and raw_bm >= 1
        else 1
    )
    lookback = required_lookback_seconds(fs, bm, min_seconds=LOOKBACK_SECONDS)
    if trader.config.venue != "spot":
        df = await fetch_recent_seconds(
            pool, symbol, lookback_seconds=lookback, venue=trader.config.venue,
        )
    else:
        df = await fetch_recent_seconds(pool, symbol, lookback_seconds=lookback)
    if df.empty:
        logger.info(
            "tick %s: DB returned no rows in the last %ds — ingest down?",
            bar_close_ts.isoformat(), lookback,
        )
        return None

    # Multi-horizon dispatch: use explicit ``as_of=now`` and freshness gate
    # so just-closed bars are kept even before the first tick of the next bar,
    # while stale feeds are skipped instead of relabeled as fresh.
    if fs == "long_horizon":
        from app.highfreq.feature_pipeline_long_horizon import (
            build_latest_inference_bar_long_horizon,
        )
        inference = build_latest_inference_bar_long_horizon(
            df,
            bar_minutes=bm,
            as_of=now,
            max_staleness_bars=max_staleness_bars,
        )
    elif fs == "cross_asset":
        from app.highfreq.feature_pipeline_cross_asset import (
            build_latest_inference_bar_cross_asset,
        )
        sym_upper = symbol.upper()
        ref_symbol = None if sym_upper == "BTCUSDT" else "BTCUSDT"
        ref_df = None
        if ref_symbol is not None:
            ref_df = await fetch_recent_seconds(
                pool, ref_symbol, lookback_seconds=lookback,
            )
            if ref_df.empty:
                ref_df = None
        inference = build_latest_inference_bar_cross_asset(
            df,
            bar_minutes=bm,
            reference_df_seconds=ref_df,
            reference_symbol=ref_symbol,
            as_of=now,
            max_staleness_bars=max_staleness_bars,
        )
    elif fs == "microstructure_v2":
        from app.highfreq.feature_pipeline_microstructure_v2 import (
            build_latest_inference_bar_microstructure_v2,
        )
        inference = build_latest_inference_bar_microstructure_v2(
            df,
            bar_minutes=bm,
            as_of=now,
            max_staleness_bars=max_staleness_bars,
        )
    elif fs == "microstructure_v3":
        from app.highfreq.feature_pipeline_microstructure_v3 import (
            build_latest_inference_bar_microstructure_v3,
        )
        fut_df = await fetch_recent_futures_seconds(
            pool, symbol, lookback_seconds=lookback,
        )
        inference = build_latest_inference_bar_microstructure_v3(
            df,
            fut_df if not fut_df.empty else None,
            bar_minutes=bm,
            as_of=now,
            max_staleness_bars=max_staleness_bars,
        )
    else:
        inference = build_latest_inference_bar(
            df,
            bar_minutes=bm,
            as_of=now,
            max_staleness_bars=max_staleness_bars,
        )
    if inference is None:
        logger.info(
            "tick %s: not enough recent fresh data for a complete bar "
            "(feature_set=%s bar_minutes=%d) — skipping",
            bar_close_ts.isoformat(), fs, bm,
        )
        return None
    feat, microprice_close = inference
    actual_bar_close = feat.attrs.get("bar_close_ts")
    if actual_bar_close is not None:
        bar_close_ts = pd.Timestamp(actual_bar_close).to_pydatetime()

    # Time the prediction for the latency histogram.
    import time as _time
    _t0 = _time.perf_counter()
    prob_up = predictor.predict(feat)
    M.prediction_latency_seconds.labels(symbol=symbol).observe(
        _time.perf_counter() - _t0,
    )
    if prob_up is None:
        logger.warning(
            "tick %s: predictor.predict returned None despite has_model=True",
            bar_close_ts.isoformat(),
        )
        return None

    # Refresh status AFTER predict() so hot-reloaded bundles that landed while
    # DB fetch was in flight attribute prob_up, trades, and gauges to the exact
    # model_id that produced prob_up (F12 / NC-007).
    try:
        p_status = predictor.status()
    except Exception:  # noqa: BLE001
        logger.warning("tick %s: post-predict predictor.status() failed", bar_close_ts.isoformat())

    # Update calibration gauges for this symbol so the dashboard sees
    # the latest values without needing to wait for the next prediction
    # cycle if calibration just changed.
    M.predictor_calibrated.labels(symbol=symbol).set(
        1.0 if p_status.is_calibrated else 0.0,
    )
    if p_status.dir_acc_ci_low is not None:
        M.predictor_dir_acc_ci_low.labels(symbol=symbol).set(p_status.dir_acc_ci_low)
    if p_status.model_age_seconds is not None:
        M.predictor_model_age_seconds.labels(symbol=symbol).set(p_status.model_age_seconds)

    # Tag trades with the stable content-addressed model_id (F12 / NC-007)
    # rather than mutable file age in seconds; preserve the explicit sentinel
    # in uncalibrated demo mode so cohort analyses can filter it out cleanly.
    if not p_status.is_calibrated and not trader.config.require_calibrated:
        model_version = "pre-calibration-demo"
    else:
        raw_model_id = getattr(p_status, "model_id", None)
        if isinstance(raw_model_id, str) and raw_model_id.strip():
            model_version = raw_model_id.strip()
        else:
            mid_fn = getattr(predictor, "model_id", None)
            resolved_id: object = None
            if callable(mid_fn):
                try:
                    resolved_id = mid_fn()
                except Exception:  # noqa: BLE001
                    logger.warning(
                        "tick %s: predictor.model_id() failed; falling back to 'unknown'",
                        bar_close_ts.isoformat(),
                    )
                    resolved_id = None
            if isinstance(resolved_id, str) and resolved_id.strip():
                model_version = resolved_id.strip()
            else:
                model_version = "unknown"

    # Realized intra-bar vol from the feature row drives vol-adjusted
    # sizing inside the trader. Falls back to None (= fixed notional)
    # if the feature isn't present.
    realized_vol_bps: Optional[float] = None
    try:
        v = float(feat["microprice_high_low_bps"])
        if v > 0 and v < 1e6:  # sanity bounds; bps can't be NaN/inf either
            realized_vol_bps = v
    except (KeyError, ValueError, TypeError):
        pass

    # Classify the signal before we hand it to the trader so the metric
    # reflects what the predictor actually said (independent of whether
    # the trader's halt state allowed action).
    if prob_up >= 0.55:
        signal = "up"
    elif prob_up <= 0.45:
        signal = "down"
    else:
        signal = "neutral"
    M.predictions_total.labels(symbol=symbol, signal=signal).inc()

    # Persist every prediction to predictions_log (idempotent on
    # (ts, symbol)) — even when the trader skips. Drives the UI's
    # signal tape, the Telegram bot replay, and future "model skill
    # vs trader skill" cohorts. Fail-soft: a failed log doesn't
    # affect the bar loop.
    try:
        from app.highfreq.predictions_log import log_prediction_async
        await log_prediction_async(
            pool,
            ts=bar_close_ts,
            symbol=symbol,
            prob_up=float(prob_up),
            signal=signal,
            microprice=float(microprice_close),
            model_version=model_version,
        )
    except Exception:
        logger.warning("predictions_log write failed", exc_info=True)

    # Inline backfill: the row at (ts - horizon_minutes) had its realized_*
    # columns NULL when written. Now we know the target bar's close — fill it.
    try:
        from app.highfreq.predictions_backfill import backfill_inline_async
        await backfill_inline_async(
            pool,
            symbol=symbol,
            current_ts=bar_close_ts,
            current_microprice=float(microprice_close),
            horizon_minutes=int(trader.config.horizon_minutes),
        )
    except Exception:
        logger.warning("predictions_backfill inline failed", exc_info=True)

    # Telegram signal-flip alert (Level 3). Fires on direction change;
    # cold start (first observation since restart) does not notify to
    # avoid spam on systemd-driven restarts.
    prev = _SIGNAL_FLIP_DETECTOR.check_flip(symbol, signal)
    if prev is not None:
        from app.highfreq.signal_telegram import (
            SignalAlertConfig,
            format_flip_message,
            send_signal_alert_async,
        )
        cfg = SignalAlertConfig.from_env()
        if cfg.enabled:
            body = format_flip_message(
                symbol=symbol, old_signal=prev, new_signal=signal,
                prob_up=float(prob_up), microprice=float(microprice_close),
                ts=bar_close_ts, model_version=model_version,
            )
            try:
                await send_signal_alert_async(cfg, body_html=body)
            except Exception:
                logger.warning(
                    "signal_telegram send failed", exc_info=True,
                )

    # Event-aware halt (release L, 2026-04-29). Pause new entries
    # during scheduled high-vol events (FOMC, CPI, ETH forks, etc.).
    # Existing positions still close on time-stop normally — we
    # don't strand capital, just don't open NEW exposure into a
    # known coin-flip window. Calendar lives at
    # docs/highfreq/event_calendar.json; reload-per-tick is cheap
    # (~1 ms for hundreds of entries) and lets the operator update
    # without restarting the runner.
    try:
        from app.highfreq.event_calendar import (
            DEFAULT_CALENDAR_PATH,
            load_events_from_json,
            should_halt_for_event,
        )
        events = load_events_from_json(DEFAULT_CALENDAR_PATH)
        event_decision = should_halt_for_event(
            events, symbol=symbol, now=bar_close_ts,
        )
        if event_decision.halted:
            logger.info(
                "event-halt active for %s: %s @ %s (mins_until=%.1f)",
                symbol, event_decision.event_name,
                event_decision.event_ts_iso,
                event_decision.minutes_until_event or 0.0,
            )
            trader.set_halt("event")
        elif "event" in trader.state.active_halts:
            # Clear ONLY our own "event" halt; hard risk caps (loss_streak,
            # daily_loss, manual_kill_switch) are preserved untouched.
            logger.info(
                "event-halt cleared for %s (event window passed)", symbol,
            )
            trader.clear_halt("event")
    except Exception:
        logger.warning("event-calendar check failed", exc_info=True)

    # Anti-skill protection (release I, 2026-04-28). Each tick we
    # query the rolling gross-winrate of the most recent N closed
    # paper trades. If the bootstrap CI's UPPER bound is below 0.5,
    # the model is statistically anti-skilled — meaning it's
    # consistently directional-WRONG and the inverse trade would
    # have been profitable. Three policies via env:
    #   * 'alert'  (default) — Telegram warn, take no action.
    #   * 'halt'   — set the trader's halt flag, block new entries.
    #   * 'invert' — flip prob_up around 0.5 so 'up' becomes 'down'
    #                and vice versa.
    # Fail-soft: any error => default behaviour (no flip, no halt).
    effective_prob_up = float(prob_up)
    try:
        from app.highfreq.anti_skill_detector import (
            fetch_anti_skill_async,
            parse_response_policy,
        )
        anti_skill_report = await fetch_anti_skill_async(pool, symbol=symbol)
        if anti_skill_report.is_anti_skilled:
            policy = parse_response_policy(os.environ.get("HF_ANTI_SKILL_RESPONSE"))
            logger.warning(
                "anti-skill detected for %s (winrate=%.3f, n=%d, policy=%s): %s",
                symbol,
                anti_skill_report.gross_winrate or 0.0,
                anti_skill_report.n_trades_in_window,
                policy,
                anti_skill_report.note,
            )
            if policy == "halt":
                trader.set_halt("anti_skill")
            elif policy == "invert":
                # Flip the probability around 0.5 so the entry-side
                # decision inverts. trader.on_bar_close still applies
                # all other gates (calibration, halt, neutral band).
                effective_prob_up = 1.0 - float(prob_up)
            # 'alert' = pass through; the warning log + future
            # Telegram hook is the only response.
        elif "anti_skill" in trader.state.active_halts:
            # Clear ONLY our own "anti_skill" halt; preserve hard risk caps.
            logger.info(
                "anti-skill halt cleared for %s (detector reports healthy)",
                symbol,
            )
            trader.clear_halt("anti_skill")
    except Exception:
        logger.warning("anti_skill check failed — proceeding without", exc_info=True)

    trade = trader.on_bar_close(
        ts=bar_close_ts,
        microprice=microprice_close,
        prob_up=effective_prob_up,
        calibrated=p_status.is_calibrated,
        model_version=model_version,
        realized_vol_bps=realized_vol_bps,
    )

    # Sync trader state → gauges (simple snapshot, no historical tracking).
    M.paper_consecutive_losses.labels(symbol=symbol).set(
        trader.state.consecutive_losses,
    )
    halt_reason = trader.state.halted_reason or "none"
    # Two-step: clear all halt-state combos for this symbol, then set the
    # current one. Keeps the gauge unambiguous (only one label combination
    # is 1 at a time).
    for r in ("manual_kill_switch", "loss_streak", "daily_loss", "anti_skill", "event", "none"):
        M.paper_trader_halted.labels(symbol=symbol, reason=r).set(
            1.0 if r == halt_reason else 0.0,
        )

    logger.info(
        "tick %s: prob_up=%.4f calibrated=%s last_no_op=%s",
        bar_close_ts.isoformat(),
        prob_up,
        p_status.is_calibrated,
        trader.state.last_no_op.value if trader.state.last_no_op else None,
    )

    # If the trader OPENED a position this tick, track it. The only
    # observable signal is open_position becoming non-None — but that
    # state could also come from a previous tick. To avoid double-count,
    # check last_no_op == OK_OPENED.
    from app.highfreq.paper_trader import _NoOpReason
    if trader.state.last_no_op == _NoOpReason.OK_OPENED \
            and trader.state.open_position is not None:
        M.paper_trades_opened_total.labels(
            symbol=symbol, side=trader.state.open_position.side,
        ).inc()

    if trade is not None:
        # Stage in durable outbox BEFORE attempting DB write so a transient
        # DB failure or crash never loses a closed trade (F13 / NC-010).
        if state_store is not None:
            trader.stage_pending_trade(trade)
            state_store.save(trader, now=bar_close_ts)

        # Counters BEFORE the DB write — even if the write fails, the
        # trader's accounting already counted this trade. The metric
        # should reflect that.
        M.paper_trades_closed_total.labels(
            symbol=symbol, exit_reason=trade.exit_reason,
        ).inc()
        if trade.pnl_usd >= 0:
            M.paper_pnl_usd_total.labels(symbol=symbol).inc(trade.pnl_usd)
        else:
            M.paper_loss_usd_total.labels(symbol=symbol).inc(abs(trade.pnl_usd))

        try:
            new_id = await write_paper_trade(pool, trade)
            if state_store is not None:
                trader.mark_trade_persisted(trade)
                state_store.save(trader, now=bar_close_ts)
            logger.info(
                "PaperTrade #%d written: %s side=%s entry=%.2f exit=%.2f pnl_usd=%.4f reason=%s",
                new_id, trade.symbol, trade.side, trade.entry_price,
                trade.exit_price, trade.pnl_usd, trade.exit_reason,
            )
        except Exception:
            # Trade remains safely staged in state_store.pending_trades for
            # idempotent retry on next tick or startup recovery.
            logger.exception("write_paper_trade failed for trade=%s", trade)
            raise

        # Refresh the rolling realized-accuracy gauge for both windows.
        # Tiny query (LIMIT 100, indexed (symbol, exit_ts DESC)) — runs
        # every time a trade closes, well under 1 ms. Failures are
        # NEVER fatal for the trader: this is observability, not state.
        from app.highfreq.realized_accuracy import (
            DEFAULT_WINDOW_SIZES,
            fetch_rolling_accuracy,
        )
        for window in DEFAULT_WINDOW_SIZES:
            try:
                snap = await fetch_rolling_accuracy(
                    pool, symbol=symbol, window=window,
                )
                if snap.accuracy is not None:
                    M.paper_realized_accuracy_rolling.labels(
                        symbol=symbol, window=str(window),
                    ).set(snap.accuracy)
                M.paper_realized_trades_in_window.labels(
                    symbol=symbol, window=str(window),
                ).set(snap.n_eligible)
            except Exception:
                logger.warning(
                    "realized_accuracy update failed (symbol=%s window=%d) — "
                    "metric stays at last value", symbol, window,
                    exc_info=True,
                )

        # Telegram trade-close notification. Skips silently when the
        # signal-bot env vars aren't set (config.enabled=False).
        try:
            from app.highfreq.signal_telegram import (
                SignalAlertConfig,
                format_trade_closed_message,
                send_signal_alert_async,
            )
            cfg = SignalAlertConfig.from_env()
            if cfg.enabled:
                body = format_trade_closed_message(
                    symbol=trade.symbol, side=trade.side,
                    entry_price=trade.entry_price,
                    exit_price=trade.exit_price,
                    qty=trade.qty,
                    pnl_usd=trade.pnl_usd, pnl_bps=trade.pnl_bps,
                    exit_reason=trade.exit_reason,
                    entry_ts=trade.entry_ts, exit_ts=trade.exit_ts,
                    model_version=trade.model_version,
                )
                await send_signal_alert_async(cfg, body_html=body)
        except Exception:
            logger.warning(
                "telegram trade-close notification failed", exc_info=True,
            )
    elif state_store is not None:
        state_store.save(trader, now=bar_close_ts)

    return trade


# ────────────────────────────────────────────────────────────────────────────
# Main loop
# ────────────────────────────────────────────────────────────────────────────


class _ShutdownFlag:
    """Tiny helper that asyncio.Event would also do — kept explicit for tests."""

    def __init__(self) -> None:
        self._set = False

    def set(self) -> None:
        self._set = True

    def is_set(self) -> bool:
        return self._set


def install_signal_handlers(flag: _ShutdownFlag, loop: asyncio.AbstractEventLoop) -> None:
    """Wire SIGTERM / SIGINT to flip the shutdown flag.

    Uses the loop's add_signal_handler to ensure the flag is flipped
    from the asyncio thread (signal-safe). Falls back to a no-op on
    Windows where add_signal_handler isn't available — irrelevant for
    our Linux-only deployment but keeps the import safe in tests.
    """
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, flag.set)
        except (NotImplementedError, AttributeError):
            # Windows / unusual env — runner will only stop on natural exit.
            logger.debug("signal handler for %s not installable; skipping", sig)


async def run_loop(
    *,
    pool: asyncpg.Pool,
    predictor: LivePredictor,
    trader: PaperTrader,
    symbol: str,
    shutdown: _ShutdownFlag,
    sleep_fn=asyncio.sleep,
    now_fn=lambda: datetime.now(tz=timezone.utc),
    state_store: object = None,
) -> None:
    """Main minute-cadence loop.

    ``sleep_fn`` and ``now_fn`` are injectable for tests — pass a
    fast-forward fake to drive N iterations without waiting real wall
    clock time.
    """
    tick_count = 0
    logger.info(
        "paper_trader_runner started: symbol=%s lookback=%ds grace=%.1fs",
        symbol, LOOKBACK_SECONDS, BAR_GRACE_SECONDS,
    )

    if state_store is not None:
        from app.highfreq.paper_state_store import reconcile_trader_on_startup
        rec = await reconcile_trader_on_startup(
            pool, trader, state_store=state_store, now=now_fn(),
        )
        logger.info("startup reconciliation for %s: %s", symbol, rec)

    while not shutdown.is_set():
        # Sleep until next bar boundary (+ grace).
        sleep_for = sleep_until_next_tick(now_fn())
        await sleep_fn(sleep_for)
        if shutdown.is_set():
            break

        try:
            await process_one_tick(
                pool=pool, predictor=predictor, trader=trader,
                symbol=symbol, now=now_fn(),
                state_store=state_store,
            )
        except Exception:
            # One bad tick must not kill the loop. systemd will restart
            # us only on hard process death. Log + continue.
            logger.exception("tick failed (will retry next minute)")

        tick_count += 1
        if tick_count % STATUS_LOG_EVERY_N_TICKS == 0:
            logger.info("status snapshot: %s", trader.status())

    # Graceful shutdown: flatten open position ONLY when a real, valid live
    # price is available. Never fabricate an exit at entry_price if DB fails
    # (preserve open_position in state_store for clean recovery on restart).
    logger.info("shutdown requested — checking for open position to force-close")
    if trader.state.open_position is not None:
        import math as _math
        last_price: Optional[float] = None
        try:
            if trader.config.venue != "spot":
                df = await fetch_recent_seconds(
                    pool, symbol, lookback_seconds=10, venue=trader.config.venue,
                )
            else:
                df = await fetch_recent_seconds(pool, symbol, lookback_seconds=10)
            if not df.empty:
                raw_vals = df["microprice"].tolist()
                valid_vals = [
                    float(v)
                    for v in raw_vals
                    if not isinstance(v, bool)
                    and isinstance(v, (int, float))
                    and _math.isfinite(float(v))
                    and float(v) > 0.0
                ]
                if valid_vals:
                    last_price = valid_vals[-1]
        except Exception:
            logger.exception(
                "could not fetch live price for force_close; preserving open position durably"
            )
            last_price = None

        if last_price is not None:
            forced_trade = None
            try:
                forced_trade = trader.force_close(
                    ts=now_fn(), microprice=last_price, reason="halt_close",
                )
            except ValueError as exc:
                logger.warning(
                    "shutdown force_close skipped (%s); preserving open position durably",
                    exc,
                )
            if forced_trade is not None:
                if state_store is not None:
                    trader.stage_pending_trade(forced_trade)
                    state_store.save(trader, now=now_fn())
                try:
                    new_id = await write_paper_trade(pool, forced_trade)
                    if state_store is not None:
                        trader.mark_trade_persisted(forced_trade)
                        state_store.save(trader, now=now_fn())
                    logger.info("force-closed trade #%d on shutdown: %s", new_id, forced_trade)
                except Exception:
                    logger.exception("write_paper_trade for force_close failed")
            elif state_store is not None:
                state_store.save(trader, now=now_fn())
        else:
            logger.warning(
                "shutdown without valid live microprice for %s — skipping fabricated "
                "force_close and persisting open_position for startup recovery",
                symbol,
            )
            if state_store is not None:
                state_store.save(trader, now=now_fn())
    elif state_store is not None:
        state_store.save(trader, now=now_fn())

    logger.info("paper_trader_runner exited cleanly")


# ────────────────────────────────────────────────────────────────────────────
# Entrypoint
# ────────────────────────────────────────────────────────────────────────────


async def main() -> None:
    logging.basicConfig(
        level=os.getenv("LOG_LEVEL", "INFO"),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    database_url = os.environ["DATABASE_URL"]
    symbol = DEFAULT_SYMBOL.upper()

    # Start a Prometheus /metrics HTTP server. Each templated systemd
    # instance (btcusdt/ethusdt/bnbusdt) gets a different port via env;
    # default 9091 + symbol-index offset. Bound to 127.0.0.1 since
    # Prometheus runs locally on Tokyo and scrapes localhost.
    metrics_port = int(os.getenv("HIGHFREQ_PAPER_METRICS_PORT", "9091"))
    try:
        from prometheus_client import start_http_server
        start_http_server(metrics_port, addr="127.0.0.1")
        logger.info("prometheus metrics server on 127.0.0.1:%d", metrics_port)
    except Exception:
        logger.exception(
            "failed to start prometheus /metrics on :%d — continuing without",
            metrics_port,
        )

    # Multi-horizon support (release R, 2026-04-29). HF_HORIZON_MINUTES
    # selects which trained .cbm to load (default 1 → 1m model);
    # PaperTraderConfig.horizon_minutes mirrors so the time-stop fires
    # at the same horizon the model was trained on.
    horizon_minutes = int(os.environ.get("HF_HORIZON_MINUTES", "1"))
    if horizon_minutes <= 0:
        raise ValueError(
            f"HF_HORIZON_MINUTES must be positive, got {horizon_minutes}"
        )
    # Venue support (release S phase 3, 2026-04-29). HF_VENUE selects
    # spot (default, preserves legacy contract) vs futures. Futures
    # gets weights from weights/highfreq/futures/ and the
    # PaperTraderConfig auto-tunes maker_fee_bps_per_side to 2.0.
    venue = os.environ.get("HF_VENUE", "spot").lower()
    if venue not in ("spot", "futures"):
        raise ValueError(
            f"HF_VENUE must be 'spot' or 'futures', got {venue!r}"
        )
    weights_path = _weights_path_for(
        symbol, horizon_minutes=horizon_minutes, venue=venue,
    )
    metrics_path = _metrics_path_for(weights_path)
    logger.info(
        "predictor weights=%s metrics=%s symbol=%s horizon=%dm venue=%s",
        weights_path, metrics_path, symbol, horizon_minutes, venue,
    )
    predictor = LivePredictor(
        weights_path=weights_path, metrics_path=metrics_path,
    )
    # Demo mode: when ``HF_PAPER_DEMO_MODE=1``, the trader bypasses the
    # ``is_calibrated`` gate and trades on raw P(UP) thresholds even
    # before the model has produced its first walk-forward fold. Trades
    # opened in this mode are tagged ``model_version="pre-calibration-demo"``
    # so they're EXCLUDED from realized-accuracy stats — visible
    # in the UI for activity/visualization, but not counted as
    # evidence of skill. Default off (preserves the original sim-only
    # contract). Document the toggle in /etc/neucast/env.
    demo_mode = os.environ.get("HF_PAPER_DEMO_MODE", "").strip() in ("1", "true", "yes")
    if demo_mode:
        logger.warning(
            "DEMO MODE ENABLED — trader will open positions without "
            "calibration gate. Trades tagged 'pre-calibration-demo' "
            "and excluded from realized-accuracy reports."
        )

    # Tunable entry thresholds via env. Tighter thresholds = fewer
    # trades but stronger signals — cuts the fee-burden noise that
    # dominates retail-tier 1-min directional ML. Defaults preserve
    # the original 0.55 / 0.45 contract; demo mode operators raise
    # to 0.60 / 0.40 to filter out marginal signals.
    entry_long = float(os.environ.get("HF_ENTRY_LONG_THRESHOLD", "0.55"))
    entry_short = float(os.environ.get("HF_ENTRY_SHORT_THRESHOLD", "0.45"))
    if entry_long != 0.55 or entry_short != 0.45:
        logger.info(
            "entry thresholds overridden via env: long >= %.4f, short <= %.4f",
            entry_long, entry_short,
        )

    trader = PaperTrader(
        symbol,
        config=PaperTraderConfig(
            require_calibrated=not demo_mode,
            entry_long_threshold=entry_long,
            entry_short_threshold=entry_short,
            horizon_minutes=horizon_minutes,
            venue=venue,
        ),
        risk_caps=RiskCaps(),
    )

    from app.highfreq.paper_state_store import PaperStateStore, default_state_path
    state_dir_raw = (os.environ.get("HF_PAPER_STATE_DIR") or "").strip()
    state_dir = Path(state_dir_raw) if state_dir_raw else (weights_path.parent / "state")
    state_store = PaperStateStore(
        default_state_path(
            state_dir,
            symbol=symbol,
            venue=venue,
            horizon_minutes=horizon_minutes,
        )
    )

    pool = await asyncpg.create_pool(
        dsn=database_url, min_size=POOL_MIN_SIZE, max_size=POOL_MAX_SIZE,
        command_timeout=10.0,
    )

    shutdown = _ShutdownFlag()
    install_signal_handlers(shutdown, asyncio.get_running_loop())

    try:
        await run_loop(
            pool=pool, predictor=predictor, trader=trader,
            symbol=symbol, shutdown=shutdown,
            state_store=state_store,
        )
    finally:
        await pool.close()


if __name__ == "__main__":
    asyncio.run(main())
