"""TDD regression suite for NC-010 / Audit F13 + F14:

F13 — Durable paper trading state, idempotency, risk-cap integrity & crash recovery:
- Duplicate or out-of-order bar ticks never open a second order or double-close
- Atomic SHA-256 checksummed RFC-7159 JSON state store (`PaperStateStore`)
  preserves open position, daily PnL, consecutive losses, total trades,
  `last_processed_bar_ts`, pending outbox, and active halts across restarts
  (exact replay equivalence vs continuous execution)
- Fail-closed rejection of corrupt, tampered, symlinked, NaN, or mismatched
  state files (never silently resets risk caps)
- Pending-trade outbox fault injection: DB insert failure keeps closed trade
  durably staged and flushes idempotently on next tick or startup recovery
- Startup DB reconciliation recovers daily loss & loss-streak halts from
  `paper_trades` even without a local state snapshot
- Overlapping multi-halt semantics: temporary `event` / `anti_skill` pause
  never overwrites or clears hard `loss_streak`, `daily_loss`, or
  `manual_kill_switch` risk caps
- Shutdown with missing/invalid live price never fabricates an exit at
  `entry_price`; preserves open position durably for next restart

F14 — Exact shared target contract in `predictions_backfill`, runner venue/horizon
parity, and `order_executor` `FeePolicy` synchronization:
- `predictions_backfill` agrees identically with `feature_pipeline.build_target`
  across 1m/5m/15m horizons, gaps, sparse minutes (<30s), duplicate seconds,
  and invalid/zero/NaN microprices
- `build_backfill_sql` uses last valid microprice (never `AVG`), exact
  `[target.ts + (h-1)*bm, target.ts + h*bm)` bar interval (fixing +1m shift),
  `MIN_SECONDS_PER_MINUTE * bm` coverage floor, and spot vs futures routing
- `paper_trader_runner` routes futures runs to `highfreq_futures_ofi_1s` and
  passes exact `horizon_minutes` to `backfill_inline_async`
- `SimulatedExecutor` and `make_executor` synchronize with `app.highfreq.fee_policy`
"""
from __future__ import annotations

import asyncio
import json
import os
from datetime import datetime, timedelta, timezone
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pandas as pd
import pytest

from app.highfreq.feature_pipeline import (
    aggregate_to_minute,
    build_target,
)
from app.highfreq.fee_policy import default_fee_policy, get_fee_policy
from app.highfreq.order_executor import SimulatedExecutor, make_executor
from app.highfreq.paper_trader import (
    PaperTrade,
    PaperTrader,
    PaperTraderConfig,
    RiskCaps,
    _NoOpReason,
)
from app.highfreq.paper_trader_runner import (
    _ShutdownFlag,
    fetch_recent_seconds,
    process_one_tick,
    run_loop,
    write_paper_trade,
)

UTC = timezone.utc


def _ts(minute: int = 0, *, hour: int = 12, day: int = 24, second: int = 0) -> datetime:
    return datetime(2026, 5, day, hour, minute, second, tzinfo=UTC)


def _seconds_frame(
    *,
    start: str = "2026-05-24 12:00:00",
    n_minutes: int = 4,
    seconds_per_minute: int = 60,
    symbol: str = "BTCUSDT",
    base_price: float = 80_000.0,
    step_per_minute: float = 10.0,
    skip_minutes: set[int] | None = None,
    sparse_minutes: dict[int, int] | None = None,
    duplicate_last_sec: bool = False,
) -> pd.DataFrame:
    skip = skip_minutes or set()
    sparse = sparse_minutes or {}
    t0 = pd.Timestamp(start, tz="UTC")
    rows: list[dict[str, Any]] = []
    for m in range(n_minutes):
        if m in skip:
            continue
        n_sec = sparse.get(m, seconds_per_minute)
        for s in range(n_sec):
            ts = t0 + pd.Timedelta(minutes=m, seconds=s)
            # Ramp inside each minute so AVG != LAST (exposes AVG vs close bug!)
            price = base_price + m * step_per_minute + (s / 60.0) * 5.0
            row = {
                "ts": ts,
                "symbol": symbol,
                "ofi": 0.25,
                "microprice": float(price),
                "depth_imb": 0.1,
                "spread_bps": 1.0,
                "trade_imb": 0.01,
                "n_updates": 5,
            }
            rows.append(row)
            if duplicate_last_sec and s == n_sec - 1:
                dup = dict(row)
                dup["microprice"] = float(price + 1.25)
                rows.append(dup)
    return pd.DataFrame(rows)


class _StubPredictor:
    def __init__(
        self,
        *,
        prob_up: float = 0.75,
        calibrated: bool = True,
        bar_minutes: int = 1,
        feature_set: str = "microstructure",
        model_id: str = "btcusdt_1m_0123456789abcdef",
    ) -> None:
        self._prob_up = prob_up
        self._calibrated = calibrated
        self._bar_minutes = bar_minutes
        self._feature_set = feature_set
        self._model_id = model_id

    def status(self) -> Any:
        s = MagicMock()
        s.has_model = True
        s.is_calibrated = self._calibrated
        s.dir_acc_ci_low = 0.55 if self._calibrated else 0.48
        s.model_age_seconds = 10.0
        s.model_id = self._model_id
        return s

    def model_id(self) -> str:
        return self._model_id

    def feature_set(self) -> str:
        return self._feature_set

    def bar_minutes(self) -> int:
        return self._bar_minutes

    def predict(self, _feat: Any) -> float:
        return self._prob_up


# ────────────────────────────────────────────────────────────────────────────
# 1. F13: Idempotency & multi-halt risk-cap preservation
# ────────────────────────────────────────────────────────────────────────────


def test_f13_duplicate_and_out_of_order_ticks_are_idempotent():
    """Replaying the same bar timestamp (or an older bar) must NEVER open a
    second position, double-close, or mutate counters."""
    trader = PaperTrader("BTCUSDT", config=PaperTraderConfig(vol_adjusted_sizing=False))
    out1 = trader.on_bar_close(
        ts=_ts(0), microprice=100.0, prob_up=0.80, calibrated=True, model_version="m1",
    )
    assert out1 is None
    assert trader.state.open_position is not None
    orig_pos = trader.state.open_position

    # Exact duplicate tick (e.g. runner restart re-scoring the same bar)
    dup = trader.on_bar_close(
        ts=_ts(0), microprice=105.0, prob_up=0.20, calibrated=True, model_version="m1",
    )
    assert dup is None
    assert trader.state.open_position == orig_pos
    assert trader.state.last_no_op == _NoOpReason.SKIP_DUPLICATE_TICK

    # Older out-of-order tick
    stale = trader.on_bar_close(
        ts=_ts(0) - timedelta(minutes=1),
        microprice=105.0,
        prob_up=0.20,
        calibrated=True,
        model_version="m1",
    )
    assert stale is None
    assert trader.state.open_position == orig_pos
    assert trader.state.last_no_op == _NoOpReason.SKIP_DUPLICATE_TICK

    # Legitimate close at T+1, followed by duplicate T+1 replay
    closed = trader.on_bar_close(
        ts=_ts(1), microprice=101.0, prob_up=0.50, calibrated=True, model_version="m1",
    )
    assert closed is not None
    assert trader.state.total_trades == 1

    dup_close = trader.on_bar_close(
        ts=_ts(1), microprice=101.0, prob_up=0.85, calibrated=True, model_version="m1",
    )
    assert dup_close is None
    assert trader.state.total_trades == 1
    assert trader.state.open_position is None
    assert trader.state.last_no_op == _NoOpReason.SKIP_DUPLICATE_TICK


def test_f13_temporary_event_or_anti_skill_pause_never_clears_hard_risk_caps():
    """Audit regression: entering and leaving an event or anti-skill window
    must NEVER clobber or clear hard loss_streak / daily_loss / manual_kill_switch."""
    trader = PaperTrader(
        "BTCUSDT",
        risk_caps=RiskCaps(max_consecutive_losses=2, max_daily_loss_usd=1e9),
    )
    # Trigger hard loss_streak halt
    trader.on_bar_close(ts=_ts(0), microprice=100.0, prob_up=0.8, calibrated=True)
    trader.on_bar_close(ts=_ts(1), microprice=99.0, prob_up=0.8, calibrated=True)
    trader.on_bar_close(ts=_ts(2), microprice=98.0, prob_up=0.5, calibrated=True)
    assert trader.state.halted_reason == "loss_streak"

    # Event window activates then clears
    trader.set_halt("event")
    assert trader.state.halted_reason == "loss_streak"
    assert "event" in trader.state.active_halts
    trader.clear_halt("event")
    assert trader.state.halted_reason == "loss_streak"
    assert "loss_streak" in trader.state.active_halts

    # Anti-skill activates then clears
    trader.set_halt("anti_skill")
    assert trader.state.halted_reason == "loss_streak"
    trader.clear_halt("anti_skill")
    assert trader.state.halted_reason == "loss_streak"

    # Manual kill switch takes highest priority and survives day rollover
    trader.activate_kill_switch()
    assert trader.state.halted_reason == "manual_kill_switch"
    trader.on_bar_close(ts=_ts(0, day=25), microprice=100.0, prob_up=0.9, calibrated=True)
    assert trader.state.halted_reason == "manual_kill_switch"
    assert trader.state.open_position is None


def test_f13_runner_event_pause_does_not_reset_loss_streak_halt():
    """End-to-end process_one_tick: an active event window followed by a calm
    window must preserve a pre-existing hard loss_streak halt."""
    from app.highfreq.event_calendar import EventHaltDecision

    rows1 = _seconds_frame(start="2026-05-24 12:00:00", n_minutes=3).to_dict("records")
    rows2 = _seconds_frame(start="2026-05-24 12:01:00", n_minutes=3).to_dict("records")

    async def _fetch_rows(rows):
        conn = MagicMock()
        conn.fetch = AsyncMock(side_effect=[rows, []])
        conn.fetchval = AsyncMock(return_value=1)
        cm = MagicMock()
        cm.__aenter__ = AsyncMock(return_value=conn)
        cm.__aexit__ = AsyncMock(return_value=False)
        pool = MagicMock()
        pool.acquire = MagicMock(return_value=cm)
        return pool

    trader = PaperTrader("BTCUSDT")
    trader.set_halt("loss_streak")
    pred = _StubPredictor(prob_up=0.9)

    ev_active = EventHaltDecision(
        halted=True,
        event_name="FOMC",
        event_ts_iso="2026-05-24T12:05:00Z",
        minutes_until_event=2.0,
        halt_window_end_iso="2026-05-24T13:05:00Z",
        category="macro",
    )
    ev_clear = EventHaltDecision(
        halted=False,
        event_name=None,
        event_ts_iso=None,
        minutes_until_event=None,
        halt_window_end_iso=None,
        category=None,
    )

    with patch("app.highfreq.predictions_log.log_prediction_async", new=AsyncMock()), \
         patch("app.highfreq.predictions_backfill.backfill_inline_async", new=AsyncMock()), \
         patch("app.highfreq.event_calendar.load_events_from_json", return_value=[]):
        with patch("app.highfreq.event_calendar.should_halt_for_event", return_value=ev_active):
            pool1 = asyncio.run(_fetch_rows(rows1))
            asyncio.run(process_one_tick(
                pool=pool1, symbol="BTCUSDT", predictor=pred, trader=trader,
                now=_ts(minute=3, second=1),
            ))
        assert trader.state.halted_reason == "loss_streak"

        with patch("app.highfreq.event_calendar.should_halt_for_event", return_value=ev_clear):
            pool2 = asyncio.run(_fetch_rows(rows2))
            asyncio.run(process_one_tick(
                pool=pool2, symbol="BTCUSDT", predictor=pred, trader=trader,
                now=_ts(minute=4, second=1),
            ))
        # Must STILL be halted by loss_streak and must NOT open a position!
        assert trader.state.halted_reason == "loss_streak"
        assert trader.state.open_position is None


# ────────────────────────────────────────────────────────────────────────────
# 2. F13: Durable state store — crash/restart replay equivalence & fail-closed
# ────────────────────────────────────────────────────────────────────────────


def test_f13_state_store_crash_restart_replay_equivalence(tmp_path):
    """Continuous execution across 6 bars must produce bit-identical final state
    and closed trades as an execution that crashes & restarts mid-position and
    mid-loss-streak."""
    from app.highfreq.paper_state_store import PaperStateStore, default_state_path

    cfg = PaperTraderConfig(vol_adjusted_sizing=False)
    caps = RiskCaps(max_consecutive_losses=3, max_daily_loss_usd=100.0)

    bars = [
        (_ts(0), 100.0, 0.80),  # open long @ 100
        (_ts(1), 99.0, 0.80),   # close loss #1 @ 99, open long @ 99
        (_ts(2), 98.0, 0.80),   # close loss #2 @ 98, open long @ 98
        (_ts(3), 97.5, 0.80),   # close loss #3 @ 97.5 -> HALT loss_streak!
        (_ts(4), 105.0, 0.90),  # halted -> must skip!
    ]

    # Reference continuous run
    ref = PaperTrader("BTCUSDT", config=cfg, risk_caps=caps)
    ref_trades = []
    for ts, px, p in bars:
        t = ref.on_bar_close(ts=ts, microprice=px, prob_up=p, calibrated=True, model_version="m1")
        if t is not None:
            ref_trades.append(t)

    # Crash-and-restart run after EVERY single bar!
    state_path = default_state_path(tmp_path, symbol="BTCUSDT", venue="spot", horizon_minutes=1)
    store = PaperStateStore(state_path)
    res_trades = []
    last_trader: PaperTrader | None = None
    for ts, px, p in bars:
        tr = PaperTrader("BTCUSDT", config=cfg, risk_caps=caps)
        store.load(tr)
        t = tr.on_bar_close(ts=ts, microprice=px, prob_up=p, calibrated=True, model_version="m1")
        if t is not None:
            res_trades.append(t)
        store.save(tr)
        last_trader = tr

    assert last_trader is not None
    assert res_trades == ref_trades
    assert last_trader.state.open_position == ref.state.open_position
    assert last_trader.state.daily_pnl_usd == pytest.approx(ref.state.daily_pnl_usd)
    assert last_trader.state.consecutive_losses == ref.state.consecutive_losses
    assert last_trader.state.total_trades == ref.state.total_trades
    assert last_trader.state.halted_reason == ref.state.halted_reason == "loss_streak"
    assert last_trader.state.last_processed_bar_ts == ref.state.last_processed_bar_ts


def test_f13_state_store_fails_closed_on_tampered_corrupt_symlink_or_mismatch(tmp_path):
    """Corrupt/tampered/symlinked/NaN/mismatched state files MUST raise
    PaperStateError rather than silently zeroing risk caps."""
    from app.highfreq.paper_state_store import (
        PaperStateError,
        PaperStateStore,
        default_state_path,
    )

    state_path = default_state_path(tmp_path, symbol="BTCUSDT", venue="spot", horizon_minutes=1)
    store = PaperStateStore(state_path)

    tr = PaperTrader("BTCUSDT")
    tr.set_halt("loss_streak")
    store.save(tr)
    orig_text = state_path.read_text(encoding="utf-8")

    # 1. Tampered payload (checksum mismatch)
    raw = json.loads(orig_text)
    raw["payload"]["active_halts"] = []
    state_path.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(PaperStateError, match="sha256|checksum|tamper"):
        store.load(PaperTrader("BTCUSDT"))

    # 2. Non-RFC-7159 NaN JSON
    state_path.write_text('{"schema_version": "2026-12-24.v1", "extra": NaN}', encoding="utf-8")
    with pytest.raises(PaperStateError, match="JSON|finite|NaN"):
        store.load(PaperTrader("BTCUSDT"))

    # 3. Symlinked state file rejected
    state_path.write_text(orig_text, encoding="utf-8")
    moved = tmp_path / "elsewhere.json"
    os.replace(state_path, moved)
    os.symlink(moved, state_path)
    with pytest.raises(PaperStateError, match="symlink"):
        store.load(PaperTrader("BTCUSDT"))
    state_path.unlink()
    os.replace(moved, state_path)

    # 4. Symbol / venue / horizon mismatch rejected
    with pytest.raises(PaperStateError, match="symbol"):
        store.load(PaperTrader("ETHUSDT"))
    with pytest.raises(PaperStateError, match="venue"):
        store.load(PaperTrader("BTCUSDT", config=PaperTraderConfig(venue="futures")))
    with pytest.raises(PaperStateError, match="horizon"):
        store.load(PaperTrader("BTCUSDT", config=PaperTraderConfig(horizon_minutes=5)))


# ────────────────────────────────────────────────────────────────────────────
# 3. F13: Transactional outbox, idempotent DB writes, startup recovery & shutdown
# ────────────────────────────────────────────────────────────────────────────


def test_f13_db_failure_stages_outbox_and_recovers_without_loss_or_duplication(tmp_path):
    """If write_paper_trade fails on close, the trade remains in durable
    pending_trades on disk; startup recovery flushes it idempotently once DB
    recovers — zero lost trades and zero duplicate inserts."""
    from app.highfreq.paper_state_store import (
        PaperStateStore,
        default_state_path,
        reconcile_trader_on_startup,
    )

    state_path = default_state_path(tmp_path, symbol="BTCUSDT", venue="spot", horizon_minutes=1)
    store = PaperStateStore(state_path)

    rows_t1 = _seconds_frame(start="2026-05-24 12:00:00", n_minutes=3).to_dict("records")
    rows_t2 = _seconds_frame(start="2026-05-24 12:01:00", n_minutes=3).to_dict("records")

    pred = _StubPredictor(prob_up=0.85)
    trader = PaperTrader("BTCUSDT", config=PaperTraderConfig(vol_adjusted_sizing=False))

    # Tick 1: opens position, saved to durable state store
    conn1 = MagicMock()
    conn1.fetch = AsyncMock(side_effect=[rows_t1, []])
    conn1.fetchval = AsyncMock(return_value=101)
    cm1 = MagicMock()
    cm1.__aenter__ = AsyncMock(return_value=conn1)
    cm1.__aexit__ = AsyncMock(return_value=False)
    pool1 = MagicMock()
    pool1.acquire = MagicMock(return_value=cm1)

    with patch("app.highfreq.predictions_log.log_prediction_async", new=AsyncMock()), \
         patch("app.highfreq.predictions_backfill.backfill_inline_async", new=AsyncMock()):
        asyncio.run(process_one_tick(
            pool=pool1, symbol="BTCUSDT", predictor=pred, trader=trader,
            now=_ts(minute=3, second=1), state_store=store,
        ))
    assert trader.state.open_position is not None

    # Tick 2: closes position, DB write FAILS!
    conn2 = MagicMock()
    conn2.fetch = AsyncMock(side_effect=[rows_t2, []])
    conn2.fetchval = AsyncMock(side_effect=RuntimeError("DB connection dropped"))
    cm2 = MagicMock()
    cm2.__aenter__ = AsyncMock(return_value=conn2)
    cm2.__aexit__ = AsyncMock(return_value=False)
    pool2 = MagicMock()
    pool2.acquire = MagicMock(return_value=cm2)

    with patch("app.highfreq.predictions_log.log_prediction_async", new=AsyncMock()), \
         patch("app.highfreq.predictions_backfill.backfill_inline_async", new=AsyncMock()):
        with pytest.raises(RuntimeError, match="DB connection dropped"):
            asyncio.run(process_one_tick(
                pool=pool2, symbol="BTCUSDT", predictor=pred, trader=trader,
                now=_ts(minute=4, second=1), state_store=store,
            ))

    # Restart into a brand-new PaperTrader instance: outbox MUST hold the trade!
    restarted = PaperTrader("BTCUSDT", config=PaperTraderConfig(vol_adjusted_sizing=False))
    flushed_sqls: list[tuple[Any, ...]] = []

    async def _ok_fetchval(*args):
        flushed_sqls.append(args)
        return 202

    conn3 = MagicMock()
    conn3.fetch = AsyncMock(return_value=[])
    conn3.fetchval = AsyncMock(side_effect=_ok_fetchval)
    cm3 = MagicMock()
    cm3.__aenter__ = AsyncMock(return_value=conn3)
    cm3.__aexit__ = AsyncMock(return_value=False)
    pool3 = MagicMock()
    pool3.acquire = MagicMock(return_value=cm3)

    report = asyncio.run(reconcile_trader_on_startup(
        pool3, restarted, state_store=store, now=_ts(minute=4, second=30),
    ))
    assert report.loaded_from_store is True
    assert report.pending_trades_flushed == 1
    assert len(flushed_sqls) == 1
    assert "WHERE NOT EXISTS" in flushed_sqls[0][0]
    assert restarted.state.pending_trades == []
    assert restarted.state.total_trades == 1

    # Second restart must NOT re-flush the already-committed trade!
    restarted2 = PaperTrader("BTCUSDT", config=PaperTraderConfig(vol_adjusted_sizing=False))
    conn3.fetchval.reset_mock()
    report2 = asyncio.run(reconcile_trader_on_startup(
        pool3, restarted2, state_store=store, now=_ts(minute=4, second=45),
    ))
    assert report2.pending_trades_flushed == 0
    assert conn3.fetchval.await_count == 0


def test_f13_startup_reconciliation_recovers_risk_caps_from_db_without_state_file(tmp_path):
    """Even on a fresh host with no local state file, startup reconciliation
    reads today's closed trades from Postgres and restores daily_pnl_usd,
    consecutive_losses, and loss_streak / daily_loss halts."""
    from app.highfreq.paper_state_store import (
        PaperStateStore,
        default_state_path,
        reconcile_trader_on_startup,
    )

    state_path = default_state_path(tmp_path, symbol="BTCUSDT", venue="spot", horizon_minutes=1)
    store = PaperStateStore(state_path)

    db_rows = [
        {
            "symbol": "BTCUSDT", "side": "long", "qty": 0.001,
            "entry_ts": _ts(0), "entry_price": 100.0, "entry_prob_up": 0.7,
            "exit_ts": _ts(1), "exit_price": 98.0, "exit_reason": "time_stop",
            "fee_paid_total_usd": 0.15, "pnl_usd": -2.15, "pnl_bps": -215.0,
            "model_version": "m1",
        },
        {
            "symbol": "BTCUSDT", "side": "long", "qty": 0.001,
            "entry_ts": _ts(2), "entry_price": 98.0, "entry_prob_up": 0.7,
            "exit_ts": _ts(3), "exit_price": 95.0, "exit_reason": "time_stop",
            "fee_paid_total_usd": 0.15, "pnl_usd": -3.15, "pnl_bps": -321.4,
            "model_version": "m1",
        },
    ]
    conn = MagicMock()
    conn.fetch = AsyncMock(return_value=db_rows)
    conn.fetchval = AsyncMock(return_value=2)
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=conn)
    cm.__aexit__ = AsyncMock(return_value=False)
    pool = MagicMock()
    pool.acquire = MagicMock(return_value=cm)

    trader = PaperTrader(
        "BTCUSDT",
        risk_caps=RiskCaps(max_consecutive_losses=2, max_daily_loss_usd=5.0),
    )
    report = asyncio.run(reconcile_trader_on_startup(
        pool, trader, state_store=store, now=_ts(5),
    ))
    assert report.loaded_from_store is False
    assert report.db_trades_reconciled == 2
    assert trader.state.daily_pnl_usd == pytest.approx(-5.30)
    assert trader.state.consecutive_losses == 2
    assert trader.state.halted_reason == "loss_streak"
    assert "daily_loss" in trader.state.active_halts
    assert state_path.exists()


def test_f13_shutdown_does_not_fabricate_exit_when_db_price_unavailable(tmp_path):
    """When DB fails during graceful shutdown, run_loop MUST NOT fabricate an
    exit at entry_price; it must keep the open position persisted in state_store."""
    from app.highfreq.paper_state_store import PaperStateStore, default_state_path

    state_path = default_state_path(tmp_path, symbol="BTCUSDT", venue="spot", horizon_minutes=1)
    store = PaperStateStore(state_path)

    conn = MagicMock()
    conn.fetch = AsyncMock(side_effect=RuntimeError("DB unreachable on shutdown"))
    conn.fetchval = AsyncMock(return_value=1)
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=conn)
    cm.__aexit__ = AsyncMock(return_value=False)
    pool = MagicMock()
    pool.acquire = MagicMock(return_value=cm)

    trader = PaperTrader("BTCUSDT")
    trader.on_bar_close(ts=_ts(0), microprice=80_000.0, prob_up=0.85, calibrated=True)
    assert trader.state.open_position is not None
    store.save(trader)

    shutdown = _ShutdownFlag()

    async def _sleep(_s):
        shutdown.set()

    asyncio.run(run_loop(
        pool=pool,
        predictor=_StubPredictor(),
        trader=trader,
        symbol="BTCUSDT",
        shutdown=shutdown,
        sleep_fn=_sleep,
        now_fn=lambda: _ts(1),
        state_store=store,
    ))

    # Position must NOT be fabricated-closed at entry_price; no DB insert occurred
    assert trader.state.open_position is not None
    assert conn.fetchval.await_count == 0
    # Reloaded trader still holds the exact open position
    reloaded = PaperTrader("BTCUSDT")
    assert store.load(reloaded) is True
    assert reloaded.state.open_position == trader.state.open_position


def test_f13_write_paper_trade_is_idempotent_sql():
    """write_paper_trade keeps exact 13 positional params and uses idempotent
    INSERT ... WHERE NOT EXISTS guard."""
    trade = PaperTrade(
        symbol="BTCUSDT", side="long", qty=0.001,
        entry_ts=_ts(0), entry_price=80_000.0, entry_prob_up=0.75,
        exit_ts=_ts(1), exit_price=80_050.0, exit_reason="time_stop",
        fee_paid_total_usd=0.12, pnl_usd=-0.07, pnl_bps=-8.75,
        model_version="btcusdt_1m_0123456789abcdef",
    )
    conn = MagicMock()
    conn.fetchval = AsyncMock(return_value=77)
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=conn)
    cm.__aexit__ = AsyncMock(return_value=False)
    pool = MagicMock()
    pool.acquire = MagicMock(return_value=cm)

    tid = asyncio.run(write_paper_trade(pool, trade))
    assert tid == 77
    sql = conn.fetchval.await_args.args[0]
    assert "INSERT INTO paper_trades" in sql
    assert "WHERE NOT EXISTS" in sql


# ────────────────────────────────────────────────────────────────────────────
# 4. F14: Exact shared target contract in predictions_backfill & venue/horizon parity
# ────────────────────────────────────────────────────────────────────────────


def test_f14_backfill_matches_build_target_across_gaps_duplicates_and_horizons():
    """compute_realized_backfill_from_seconds MUST match feature_pipeline.build_target
    bit-for-bit across 1m & 5m bars, gaps, sparse minutes (<30s), duplicate
    seconds, and non-elapsed bars (never using AVG or +1m shift)."""
    from app.highfreq.predictions_backfill import (
        backfill_inline_async,
        build_backfill_sql,
        compute_realized_backfill_from_seconds,
    )

    # 1m bars with:
    # - minute 0 [12:00, 12:01) valid (bar_close_ts = 12:01)
    # - minute 1 [12:01, 12:02) valid with duplicate last second (bar_close_ts = 12:02)
    # - minute 2 [12:02, 12:03) GAP (missing!)
    # - minute 3 [12:03, 12:04) SPARSE (only 10s < 30s -> must be censored!)
    # - minute 4 [12:04, 12:05) valid (bar_close_ts = 12:05)
    # - minute 5 [12:05, 12:06) valid (bar_close_ts = 12:06)
    secs = _seconds_frame(
        start="2026-05-24 12:00:00",
        n_minutes=6,
        skip_minutes={2},
        sparse_minutes={3: 10},
        duplicate_last_sec=True,
    )

    bars = aggregate_to_minute(secs, bar_minutes=1)
    targeted = build_target(bars, horizon=1, neutral_band_bps=0.0, bar_minutes=1)

    # Predictions logged at bar_close_ts = minute + 1m for every valid bar
    preds = pd.DataFrame({
        "ts": bars["minute"] + pd.Timedelta(minutes=1),
        "symbol": bars["symbol"],
        "microprice": bars["microprice_close"],
        "signal": ["up", "down", "up", "neutral"],
    })

    bf = compute_realized_backfill_from_seconds(
        preds, secs, bar_minutes=1, horizon=1,
        as_of=pd.Timestamp("2026-05-24 12:06:00Z"),
    )

    # Row 0 (logged 12:01, bar [12:00,12:01)): target bar is [12:01,12:02) ->
    # MUST equal bars.loc[1, "microprice_close"] (LAST valid tick, NOT AVG, NOT 12:02..12:03!)
    expected_m1_close = float(bars.loc[bars["minute"] == pd.Timestamp("2026-05-24 12:01:00Z"), "microprice_close"].iloc[0])
    m1_avg = float(secs[(secs["ts"] >= pd.Timestamp("2026-05-24 12:01:00Z")) & (secs["ts"] < pd.Timestamp("2026-05-24 12:02:00Z"))]["microprice"].mean())
    assert expected_m1_close != pytest.approx(m1_avg)  # proves AVG would differ!
    assert bf.loc[0, "realized_microprice"] == pytest.approx(expected_m1_close)
    assert bool(bf.loc[0, "realized_correct"]) is True  # signal=up and price increased

    # Row 1 (logged 12:02): target bar [12:02,12:03) is MISSING (gap) -> MUST be NaN/None!
    assert pd.isna(bf.loc[1, "realized_microprice"])
    assert pd.isna(bf.loc[1, "realized_correct"])

    # Row 2 (logged 12:05): target bar [12:05,12:06) is valid
    expected_m5_close = float(bars.loc[bars["minute"] == pd.Timestamp("2026-05-24 12:05:00Z"), "microprice_close"].iloc[0])
    assert bf.loc[2, "realized_microprice"] == pytest.approx(expected_m5_close)
    assert bool(bf.loc[2, "realized_correct"]) is True

    # Row 3 (logged 12:06): target bar [12:06,12:07) doesn't exist yet -> NaN
    assert pd.isna(bf.loc[3, "realized_microprice"])

    # Cross-check with build_target return_bps on every observable row
    for idx in (0, 2):
        expected_ret = (bf.loc[idx, "realized_microprice"] / preds.loc[idx, "microprice"] - 1.0) * 1e4
        assert expected_ret == pytest.approx(float(targeted.loc[idx, "return_bps"]), rel=1e-9)

    # 5-minute horizon check: bars [12:00,12:05) and [12:05,12:10)
    secs_5m = _seconds_frame(start="2026-05-24 12:00:00", n_minutes=10)
    bars_5m = aggregate_to_minute(secs_5m, bar_minutes=5)
    preds_5m = pd.DataFrame({
        "ts": bars_5m["minute"] + pd.Timedelta(minutes=5),
        "symbol": bars_5m["symbol"],
        "microprice": bars_5m["microprice_close"],
        "signal": ["up", "up"],
    })
    bf_5m = compute_realized_backfill_from_seconds(
        preds_5m, secs_5m, bar_minutes=5, horizon=1,
        as_of=pd.Timestamp("2026-05-24 12:10:00Z"),
    )
    assert bf_5m.loc[0, "realized_microprice"] == pytest.approx(float(bars_5m.loc[1, "microprice_close"]))
    assert pd.isna(bf_5m.loc[1, "realized_microprice"])

    # Inline backfill must match window backfill offset for 5m horizon & reject invalid prices
    conn = MagicMock()
    conn.execute = AsyncMock(return_value="UPDATE 1")
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=conn)
    cm.__aexit__ = AsyncMock(return_value=False)
    pool = MagicMock()
    pool.acquire = MagicMock(return_value=cm)

    n_ok = asyncio.run(backfill_inline_async(
        pool,
        symbol="BTCUSDT",
        current_ts=_ts(10),
        current_microprice=80_100.0,
        horizon_minutes=5,
    ))
    assert n_ok == 1
    assert conn.execute.await_args.args[2] == _ts(5)  # 12:10 - 5m = 12:05!

    # Invalid/zero/NaN microprice rejected fail-closed without executing SQL
    conn.execute.reset_mock()
    assert asyncio.run(backfill_inline_async(
        pool, symbol="BTCUSDT", current_ts=_ts(10), current_microprice=0.0,
    )) == 0
    assert asyncio.run(backfill_inline_async(
        pool, symbol="BTCUSDT", current_ts=_ts(10), current_microprice=float("nan"),
    )) == 0
    assert conn.execute.await_count == 0

    # SQL contract checks: NO AVG, exact interval [target.ts + 0m, target.ts + 1m),
    # coverage check, and venue table routing
    sql_spot_1m = build_backfill_sql(venue="spot", bar_minutes=1, horizon=1)
    assert "AVG(" not in sql_spot_1m.upper()
    assert "highfreq_ofi_1s" in sql_spot_1m
    assert "interval '0 minutes'" in sql_spot_1m
    assert "interval '1 minutes'" in sql_spot_1m
    assert "ORDER BY" in sql_spot_1m.upper()

    sql_fut_5m = build_backfill_sql(venue="futures", bar_minutes=5, horizon=1)
    assert "highfreq_futures_ofi_1s" in sql_fut_5m
    assert "interval '5 minutes'" in sql_fut_5m


def test_f14_runner_routes_futures_table_and_multi_horizon_backfill():
    """Futures paper trader must query highfreq_futures_ofi_1s (never spot
    highfreq_ofi_1s) and pass horizon_minutes to backfill_inline_async."""
    # Direct fetch_recent_seconds venue routing
    seen_sql: list[str] = []

    async def _cap_fetch(sql, *args):
        seen_sql.append(sql)
        return []

    conn = MagicMock()
    conn.fetch = AsyncMock(side_effect=_cap_fetch)
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=conn)
    cm.__aexit__ = AsyncMock(return_value=False)
    pool = MagicMock()
    pool.acquire = MagicMock(return_value=cm)

    asyncio.run(fetch_recent_seconds(pool, "BTCUSDT", venue="futures"))
    assert len(seen_sql) == 1
    assert "highfreq_futures_ofi_1s" in seen_sql[0]

    # End-to-end 5m futures tick passes venue="futures" and horizon_minutes=5
    rows_5m = _seconds_frame(start="2026-05-24 12:00:00", n_minutes=6).to_dict("records")
    tick_sql: list[str] = []

    async def _tick_fetch(sql, *args):
        tick_sql.append(sql)
        return rows_5m if len(tick_sql) == 1 else []

    conn2 = MagicMock()
    conn2.fetch = AsyncMock(side_effect=_tick_fetch)
    conn2.fetchval = AsyncMock(return_value=1)
    cm2 = MagicMock()
    cm2.__aenter__ = AsyncMock(return_value=conn2)
    cm2.__aexit__ = AsyncMock(return_value=False)
    pool2 = MagicMock()
    pool2.acquire = MagicMock(return_value=cm2)

    trader_fut_5m = PaperTrader(
        "BTCUSDT",
        config=PaperTraderConfig(venue="futures", horizon_minutes=5),
    )
    pred_5m = _StubPredictor(bar_minutes=5, prob_up=0.75)
    bf_mock = AsyncMock(return_value=1)

    with patch("app.highfreq.predictions_log.log_prediction_async", new=AsyncMock()), \
         patch("app.highfreq.predictions_backfill.backfill_inline_async", new=bf_mock):
        asyncio.run(process_one_tick(
            pool=pool2,
            symbol="BTCUSDT",
            predictor=pred_5m,
            trader=trader_fut_5m,
            now=_ts(minute=5, second=1),
        ))

    assert "highfreq_futures_ofi_1s" in tick_sql[0]
    assert bf_mock.await_count == 1
    assert bf_mock.await_args.kwargs["horizon_minutes"] == 5


# ────────────────────────────────────────────────────────────────────────────
# 5. F14 / F11: order_executor FeePolicy synchronization
# ────────────────────────────────────────────────────────────────────────────


def test_f14_order_executor_syncs_with_canonical_fee_policy():
    """SimulatedExecutor and make_executor resolve fees via app.highfreq.fee_policy,
    matching PaperTraderConfig defaults for spot (7.5 bp) and futures (2.0 bp)."""
    spot_ex = SimulatedExecutor()
    assert spot_ex.venue == "spot"
    assert spot_ex.maker_fee_bps_per_side == pytest.approx(default_fee_policy("spot").maker_fee_bps)
    assert spot_ex.fee_policy() == default_fee_policy("spot")

    fut_ex = SimulatedExecutor(venue="futures")
    assert fut_ex.venue == "futures"
    assert fut_ex.maker_fee_bps_per_side == pytest.approx(default_fee_policy("futures").maker_fee_bps)
    assert fut_ex.fee_policy() == default_fee_policy("futures")

    vip_ex = make_executor(venue="spot", fee_policy_id="binance_spot_vip5")
    assert isinstance(vip_ex, SimulatedExecutor)
    assert vip_ex.maker_fee_bps_per_side == pytest.approx(get_fee_policy("binance_spot_vip5").maker_fee_bps)

    # Fail-closed validation (mirrors PaperTraderConfig)
    with pytest.raises(ValueError, match="venue"):
        SimulatedExecutor(venue="margin")
    with pytest.raises(ValueError, match="incompatible|venue"):
        SimulatedExecutor(venue="futures", fee_policy_id="binance_spot_vip5")
    with pytest.raises(ValueError, match="negative|rebate"):
        SimulatedExecutor(maker_fee_bps_per_side=-1.0)
    with pytest.raises(ValueError, match="bool|numeric"):
        SimulatedExecutor(maker_fee_bps_per_side=True)  # type: ignore[arg-type]


# ────────────────────────────────────────────────────────────────────────────
# 6. Adversarial regression tests for Pass-1 review blockers #1–#5
# ────────────────────────────────────────────────────────────────────────────


def test_nc010_review_blocker1_post_close_hooks_and_state_store_branch(tmp_path):
    """Blocker #1: realized accuracy & Telegram close hooks MUST fire ONLY when
    a trade actually closes (never when trade is None with state_store set)."""
    from app.highfreq.paper_state_store import PaperStateStore, default_state_path

    store = PaperStateStore(
        default_state_path(tmp_path, symbol="BTCUSDT", venue="spot", horizon_minutes=1)
    )
    rows1 = _seconds_frame(start="2026-05-24 12:00:00", n_minutes=3).to_dict("records")
    rows2 = _seconds_frame(start="2026-05-24 12:01:00", n_minutes=3).to_dict("records")

    pred = _StubPredictor(prob_up=0.85)
    trader = PaperTrader("BTCUSDT", config=PaperTraderConfig(vol_adjusted_sizing=False))

    def _make_pool(rows):
        conn = MagicMock()
        conn.fetch = AsyncMock(side_effect=[rows, []])
        conn.fetchval = AsyncMock(return_value=11)
        cm = MagicMock()
        cm.__aenter__ = AsyncMock(return_value=conn)
        cm.__aexit__ = AsyncMock(return_value=False)
        pool = MagicMock()
        pool.acquire = MagicMock(return_value=cm)
        return pool

    acc_mock = AsyncMock(return_value=MagicMock(accuracy=0.6, n_eligible=10))
    tg_cfg_mock = MagicMock(enabled=True)
    tg_send_mock = AsyncMock()
    tg_fmt_mock = MagicMock(return_value="<b>closed</b>")

    with patch("app.highfreq.predictions_log.log_prediction_async", new=AsyncMock()), \
         patch("app.highfreq.predictions_backfill.backfill_inline_async", new=AsyncMock()), \
         patch("app.highfreq.realized_accuracy.fetch_rolling_accuracy", new=acc_mock), \
         patch("app.highfreq.signal_telegram.SignalAlertConfig.from_env", return_value=tg_cfg_mock), \
         patch("app.highfreq.signal_telegram.format_trade_closed_message", new=tg_fmt_mock), \
         patch("app.highfreq.signal_telegram.send_signal_alert_async", new=tg_send_mock):
        # Tick 1: opens position only (trade=None) -> close hooks MUST NOT run!
        out1 = asyncio.run(process_one_tick(
            pool=_make_pool(rows1), symbol="BTCUSDT", predictor=pred, trader=trader,
            now=_ts(minute=3, second=1), state_store=store,
        ))
        assert out1 is None
        assert acc_mock.await_count == 0
        assert tg_fmt_mock.call_count == 0
        assert tg_send_mock.await_count == 0

        # Tick 2: closes position (trade!=None) -> close hooks MUST run!
        out2 = asyncio.run(process_one_tick(
            pool=_make_pool(rows2), symbol="BTCUSDT", predictor=pred, trader=trader,
            now=_ts(minute=4, second=1), state_store=store,
        ))
        assert out2 is not None
        assert acc_mock.await_count == 2  # DEFAULT_WINDOW_SIZES = (50, 100)
        assert tg_fmt_mock.call_count == 1
        assert tg_send_mock.await_count == 1


def test_nc010_review_blocker2_reconciliation_dedup_validation_caps_and_total_trades(tmp_path):
    """Blocker #2: duplicate DB rows never double-count daily_pnl_usd, invalid/NaN
    DB rows never poison state, tightened RiskCaps engage on startup, pool=None
    with pending_trades does not crash, invalid db_lookback_limit raises ValueError,
    and total_trades increments accurately above lookback window."""
    from app.highfreq.paper_state_store import (
        PaperStateStore,
        default_state_path,
        reconcile_trader_on_startup,
    )

    store = PaperStateStore(
        default_state_path(tmp_path, symbol="BTCUSDT", venue="spot", horizon_minutes=1)
    )
    dup_row = {
        "symbol": "BTCUSDT", "side": "long", "qty": 0.001,
        "entry_ts": _ts(0), "entry_price": 100.0, "entry_prob_up": 0.7,
        "exit_ts": _ts(1), "exit_price": 97.0, "exit_reason": "time_stop",
        "fee_paid_total_usd": 0.15, "pnl_usd": -3.15, "pnl_bps": -315.0,
        "model_version": "m1",
    }
    bad_nan_row = dict(dup_row, entry_ts=_ts(2), exit_ts=_ts(3), pnl_usd=float("nan"))
    bad_zero_row = dict(dup_row, entry_ts=_ts(4), exit_ts=_ts(5), exit_price=0.0, model_version="")

    conn = MagicMock()
    conn.fetch = AsyncMock(return_value=[dup_row, dict(dup_row), bad_nan_row, bad_zero_row])
    cm = MagicMock()
    cm.__aenter__ = AsyncMock(return_value=conn)
    cm.__aexit__ = AsyncMock(return_value=False)
    pool = MagicMock()
    pool.acquire = MagicMock(return_value=cm)

    # Duplicate rows must be counted ONCE, invalid/NaN rows ignored cleanly
    tr = PaperTrader("BTCUSDT", risk_caps=RiskCaps(max_consecutive_losses=5, max_daily_loss_usd=5.0))
    asyncio.run(reconcile_trader_on_startup(pool, tr, state_store=store, now=_ts(6)))
    assert tr.state.daily_pnl_usd == pytest.approx(-3.15)
    assert len(tr.state.closed_today) == 1
    assert tr.state.halted_reason is None  # -3.15 > -5.0 (would be -6.30 if double-counted!)

    # Re-load with tightened RiskCaps (cap=3.0) and NO new DB rows -> MUST halt!
    conn.fetch = AsyncMock(return_value=[])
    tr_tight = PaperTrader("BTCUSDT", risk_caps=RiskCaps(max_consecutive_losses=1, max_daily_loss_usd=3.0))
    asyncio.run(reconcile_trader_on_startup(pool, tr_tight, state_store=store, now=_ts(7)))
    assert tr_tight.state.halted_reason == "loss_streak"
    assert "daily_loss" in tr_tight.state.active_halts

    # total_trades >= db_lookback_limit increments on 1 new today DB row
    tr_hist = PaperTrader("BTCUSDT")
    tr_hist.state.total_trades = 250
    tr_hist.state.current_day_utc = _ts(0).replace(hour=0, minute=0)
    store_hist = PaperStateStore(tmp_path / "hist_state.json")
    store_hist.save(tr_hist, now=_ts(0))
    conn.fetch = AsyncMock(return_value=[dup_row])
    tr_hist_re = PaperTrader("BTCUSDT")
    asyncio.run(reconcile_trader_on_startup(pool, tr_hist_re, state_store=store_hist, now=_ts(8)))
    assert tr_hist_re.state.total_trades == 251

    # pool=None with pending_trades must not crash
    tr_pend = PaperTrader("BTCUSDT")
    tr_pend.stage_pending_trade(PaperTrade(**dup_row))
    store_pend = PaperStateStore(tmp_path / "pend_state.json")
    store_pend.save(tr_pend, now=_ts(1))
    rep_none = asyncio.run(reconcile_trader_on_startup(None, PaperTrader("BTCUSDT"), state_store=store_pend, now=_ts(2)))
    assert rep_none.pending_trades_flushed == 0

    # Invalid db_lookback_limit rejected loudly (never swallowed)
    with pytest.raises(ValueError, match="db_lookback_limit"):
        asyncio.run(reconcile_trader_on_startup(pool, PaperTrader("BTCUSDT"), db_lookback_limit=True))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="db_lookback_limit"):
        asyncio.run(reconcile_trader_on_startup(pool, PaperTrader("BTCUSDT"), db_lookback_limit="bad"))  # type: ignore[arg-type]


def test_nc010_review_blocker3_4_5_symlinks_dup_json_bools_and_backfill_guards(tmp_path):
    """Blockers #3, #4, #5: symlinked ancestor dir, duplicate JSON keys, incomplete
    load_state_dict payload, bool coercion in SimulatedExecutor & decide_entry_side,
    Infinity SQL guard, and conflicting backfill_inline_async args."""
    from app.highfreq.paper_state_store import PaperStateError, PaperStateStore
    from app.highfreq.paper_trader import decide_entry_side
    from app.highfreq.predictions_backfill import backfill_inline_async, build_backfill_sql

    # Blocker #3a: symlinked ancestor directory rejected on both save and load
    real_dir = tmp_path / "real_root"
    (real_dir / "nested").mkdir(parents=True)
    sym_dir = tmp_path / "sym_root"
    os.symlink(real_dir, sym_dir)
    sym_store = PaperStateStore(sym_dir / "nested" / "btcusdt_spot_1m_state.json")
    with pytest.raises(PaperStateError, match="symlink"):
        sym_store.save(PaperTrader("BTCUSDT"))

    real_store = PaperStateStore(real_dir / "nested" / "btcusdt_spot_1m_state.json")
    real_store.save(PaperTrader("BTCUSDT"))
    with pytest.raises(PaperStateError, match="symlink"):
        sym_store.load(PaperTrader("BTCUSDT"))

    # Blocker #3b: NUL byte & directory target in save() raise PaperStateError
    with pytest.raises(PaperStateError):
        PaperStateStore(tmp_path / "bad\x00state.json").save(PaperTrader("BTCUSDT"))
    dir_target = tmp_path / "a_dir"
    dir_target.mkdir()
    with pytest.raises(PaperStateError):
        PaperStateStore(dir_target).save(PaperTrader("BTCUSDT"))

    # Blocker #3c: duplicate JSON keys rejected
    dup_json_path = tmp_path / "dup.json"
    dup_json_path.write_text(
        '{"schema_version": "2026-12-24.v1", "schema_version": "2026-12-24.v1"}',
        encoding="utf-8",
    )
    with pytest.raises(PaperStateError, match="duplicate"):
        PaperStateStore(dup_json_path).load(PaperTrader("BTCUSDT"))

    # Blocker #3d: incomplete load_state_dict payload rejected (never zeroes risk caps)
    with pytest.raises(ValueError, match="missing required"):
        PaperTrader("BTCUSDT").load_state_dict(
            {"symbol": "BTCUSDT", "venue": "spot", "horizon_minutes": 1}
        )

    # Blocker #4: bool coercion rejected in SimulatedExecutor & decide_entry_side
    ex = SimulatedExecutor()
    with pytest.raises(ValueError, match="qty|bool|numeric"):
        asyncio.run(ex.open_long(symbol="BTCUSDT", qty=True, ts=_ts(0), microprice=100.0))  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="microprice|bool|numeric"):
        asyncio.run(ex.open_long(symbol="BTCUSDT", qty=1.0, ts=_ts(0), microprice=True))  # type: ignore[arg-type]
    assert decide_entry_side(True, PaperTraderConfig()) is None  # type: ignore[arg-type]
    assert decide_entry_side(False, PaperTraderConfig()) is None  # type: ignore[arg-type]

    # Blocker #5: Infinity guard in SQL & conflicting backfill_inline_async args
    sql = build_backfill_sql(venue="spot", bar_minutes=1, horizon=1)
    assert "p.microprice = 'Infinity'::float8" in sql
    assert "p.microprice = '-Infinity'::float8" in sql

    pool = MagicMock()
    with pytest.raises(ValueError, match="conflict|horizon"):
        asyncio.run(backfill_inline_async(
            pool,
            symbol="BTCUSDT",
            current_ts=_ts(15),
            current_microprice=80_000.0,
            horizon_minutes=15,
            bar_minutes=5,
        ))
