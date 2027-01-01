"""Always-on SIM-only streaming forward daemon."""
from __future__ import annotations

import argparse
import asyncio
import logging
import math
import os
import sqlite3
import time
import urllib.parse
from pathlib import Path
from typing import Any, NamedTuple

from app.highfreq import forward_runner, multi_horizon_arena as arena
from app.highfreq.forward_hft import CAPITAL, hft_constraints
from app.highfreq.futures_runner import fetch_rest_mark_prices
from app.highfreq.stream.book_seeder import BookReseedController
from app.highfreq.stream.bridge import StreamBridge
from app.highfreq.stream.bundle_cache import MAJORS, BundleCache
from app.highfreq.stream.execution import ExecutionJournal
from app.highfreq.stream.metrics import format_stream_metrics, write_prom_atomic
from app.highfreq.stream.perp_overlay import (
    _FUNDING_STEP_MS,
    PerpHistoryCache,
    fetch_1h_perp_signals,
    fetch_15m_perp_overlay,
)
from app.highfreq.stream.perp_ws_klines import consume_usdm_kline_feed, record_settled_funding
from app.highfreq.stream.risk_guard import PreTradeRiskGuard, RiskLimits
from app.highfreq.stream.seed import fetch_oi_radar, seed_bridge
from app.highfreq.stream.store import (
    DEFAULT_ROOT,
    _check as _check_state,
    load_state,
    open_db,
    record_decisions,
    record_quotes,
)
from app.highfreq.stream.ws_feeds import run_feeds

LOG = logging.getLogger(__name__)
# Allow for the one-second USDM bucket, arrival grace and bar evaluation.
_MAX_QUOTE_AGE_MS = 2500


class _RiskQuote(NamedTuple):
    microprice: float
    spread_bps: float
    ts_sec: int
    recv_ms: int
    funding_rate: float | None
    next_funding_ms: int | None


def _finite_number(value: Any) -> bool:
    return type(value) in (float, int) and math.isfinite(value)


def _raw_quote(message: dict[str, Any], recv_ms: int) -> _RiskQuote | None:
    ts, mid, spread = message.get("ts_sec"), message.get("microprice"), message.get("spread_bps")
    rate, due = message.get("funding_rate"), message.get("next_funding_ms")
    if (
        message.get("symbol") not in MAJORS
        or type(ts) is not int or not 0 < ts <= recv_ms // 1000 + 5
        or not _finite_number(mid) or mid <= 0
        or not _finite_number(spread) or not 0 < spread < 10_000
        or (rate is not None and not _finite_number(rate))
        or (due is not None and (type(due) is not int or due < 0))
    ):
        return None
    return _RiskQuote(mid, spread, ts, recv_ms, rate, due)


def _parse_auto_watermark_ms(raw: str | None) -> int | None:
    if raw is None or not raw.strip():
        return None
    val = int(raw.strip())
    if not 10 <= val <= 1000:
        raise ValueError(f"NEUCAST_AUTO_WATERMARK_MS must be in [10, 1000], got {val}")
    return val


def _env_options() -> dict[str, Any]:
    return dict(
        hft_profile=os.getenv("NEUCAST_HFT_PROFILE", "legacy"),
        native_ws=os.getenv("NEUCAST_NATIVE_WS") == "1",
        sim_execution=os.getenv("NEUCAST_SIM_EXECUTION") == "1",
        sim_variant=os.getenv("NEUCAST_SIM_VARIANT", "books"),
        compact_bars=os.getenv("NEUCAST_COMPACT_BARS") == "1",
        rust_models=os.getenv("NEUCAST_RUST_MODELS") == "1",
        fast_feeds=os.getenv("NEUCAST_FAST_FEEDS") == "1",
        fast_spot=os.getenv("NEUCAST_FAST_SPOT") == "1",
        book_ticker_standalone=os.getenv("NEUCAST_BOOK_TICKER_STANDALONE") == "1",
        auto_watermark_ms=_parse_auto_watermark_ms(os.getenv("NEUCAST_AUTO_WATERMARK_MS")),
        perp_ws_klines=os.getenv("NEUCAST_PERP_WS_KLINES") == "1",
        risk_guard=os.getenv("NEUCAST_RISK_GUARD") == "1",
        rust_risk_guard=os.getenv("NEUCAST_RUST_RISK_GUARD") == "1",
    )


class StreamingDaemon:
    @classmethod
    def from_env(cls, dsn: str | None = None, **overrides: Any) -> StreamingDaemon:
        options = {**_env_options(), **overrides}
        hft_constraints(options["hft_profile"])
        return cls(dsn if dsn is not None else os.environ["DATABASE_URL"], **options)

    def __init__(self, dsn: str, *, root: Path = DEFAULT_ROOT, prom_out: Path | None = None, binary: Path | str | None = None,
                 native_ws: bool = False, sim_execution: bool = False, compact_bars: bool = False,
                 rust_models: bool = False, fast_feeds: bool = False, fast_spot: bool = False,
                 book_ticker_standalone: bool = False, auto_watermark_ms: int | None = None,
                 perp_ws_klines: bool = False, risk_guard: bool = False, rust_risk_guard: bool = False,
                 hft_profile: str = "legacy",
                 oi_refresh_sec: float = 300.0, sim_variant: str = "books",
                 hft_weights_root: Path = arena.DEFAULT_HFT_WEIGHTS, perp_weights_root: Path = arena.DEFAULT_PERP_WEIGHTS) -> None:
        if auto_watermark_ms is not None and (
            isinstance(auto_watermark_ms, bool) or not isinstance(auto_watermark_ms, int) or not 10 <= auto_watermark_ms <= 1000
        ):
            raise ValueError(f"auto_watermark_ms must be an int in [10, 1000], got {auto_watermark_ms!r}")
        if not _finite_number(oi_refresh_sec) or oi_refresh_sec <= 0:
            raise ValueError("oi_refresh_sec must be positive and finite")
        if sim_variant not in ("books", "gated"):
            raise ValueError("sim_variant must be 'books' or 'gated'")
        self.constraints = hft_constraints(hft_profile)
        self.hft_profile = hft_profile
        self.oi_refresh_sec, self.sim_variant = oi_refresh_sec, sim_variant
        self.dsn, self.root, self.prom_out, self.binary = dsn, Path(root), prom_out, binary
        self.native_ws, self.sim_execution, self.compact_bars = native_ws, sim_execution, compact_bars
        self.rust_models = rust_models and hft_profile != "retail"
        self.fast_feeds, self.fast_spot = fast_feeds, fast_spot
        self.book_ticker_standalone = book_ticker_standalone
        self.auto_watermark_ms, self.perp_ws_klines, self.risk_guard = auto_watermark_ms, perp_ws_klines, risk_guard
        self.rust_risk_guard = rust_risk_guard
        self._rust_risk_active = False
        self._send_timeout_sec = 1.0
        self._rust_risk_batch_marks_ms = 0
        self._rust_risk_batch_seq = 0
        self._rust_risk_batch_ops: list[dict[str, Any]] = []
        self._rust_risk_inflight: dict[tuple[str, str, int], dict[str, Any]] = {}
        self._rust_risk_reject_inflight: dict[tuple[str, str, int], dict[str, Any]] = {}
        self._rust_risk_denied_batches: set[int] = set()
        self._rust_risk_mirror_queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
        self._rust_risk_mirror_task: asyncio.Task[None] | None = None
        self.bridge: StreamBridge | None = None
        self.journal: ExecutionJournal | None = None
        self.risk: PreTradeRiskGuard | None = None
        if risk_guard:
            limits = RiskLimits(max_quote_age_ms=_MAX_QUOTE_AGE_MS)
            if hft_profile != "legacy":
                limits = RiskLimits(
                    max_quote_age_ms=_MAX_QUOTE_AGE_MS,
                    max_spread_bps=self.constraints.max_spread_bps,
                    max_daily_drawdown_usd=CAPITAL * self.constraints.daily_dd_kill_pct / 100,
                    max_daily_turnover_usd=CAPITAL * self.constraints.max_daily_turnover_x,
                )
            self.risk = PreTradeRiskGuard(limits, is_dry_run_only=True)
        self.book_seeder: BookReseedController | None = None
        self.perp_history_cache: PerpHistoryCache | None = PerpHistoryCache() if perp_ws_klines else None
        self.cache = BundleCache(hft_weights_root, perp_weights_root, hft_profile=hft_profile)
        self.stop = asyncio.Event()
        self._state_lock = asyncio.Lock()
        self._bar_tasks: set[asyncio.Task[None]] = set()
        self._risk_quotes: dict[str, _RiskQuote] = {}
        self._risk_now_ms = 0
        self._risk_pending_units: dict[tuple[str, str], float] = {}
        self._hft_sig: tuple[tuple[str, int, str], ...] = ()
        self._pending_hft_sig: tuple[tuple[str, int, str], ...] = ()
        self._staged_hft_bundles: dict[str, Any] | None = None
        self._models_reload_inflight = False
        self._auto_wm_ready: asyncio.Future[int] | None = None
        self.db: sqlite3.Connection | None = None
        self.state: dict[str, Any] | None = None
        self.oi_radar: list[dict[str, Any]] = []

    def _metrics(self) -> None:
        if self.prom_out is not None and self.state is not None:
            extra = self.journal.metrics() if self.journal is not None else ""
            if self.risk is not None:
                extra += self.risk.format_risk_metrics()
            write_prom_atomic(self.prom_out, format_stream_metrics(self.state) + extra)

    def _sim_equity_usd(self) -> float:
        if self.state is None:
            return 10_000.0
        variant = "books" if self.hft_profile == "legacy" else self.sim_variant
        tier = "taker" if self.hft_profile == "legacy" else self.constraints.fee_tier
        books = self.state.get("hft", {}).get(variant, {})
        # Idle books stay at starting capital and would mask a higher daily peak.
        active = {"retail": "15m", "fund_mm": "1m"}.get(self.hft_profile)
        equities = [
            float(b["equity_usd"][tier])
            for horizon, b in books.items()
            if (active is None or horizon == active)
            and isinstance(b, dict)
            and isinstance(b.get("equity_usd"), dict)
            and isinstance(b["equity_usd"].get(tier), (int, float))
            and not isinstance(b["equity_usd"].get(tier), bool)
            and math.isfinite(b["equity_usd"][tier])
        ]
        return min(equities) if equities else 10_000.0

    def _monotonic_risk_ms(self, wall_ms: int) -> int:
        self._risk_now_ms = max(self._risk_now_ms, int(wall_ms))
        return self._risk_now_ms

    def _quote_for_risk(self, sym: str, risk_now_ms: int) -> tuple[float, float, int] | None:
        if self.state is None:
            return None
        live = self._risk_quotes.get(sym)
        if live is not None:
            ref_ms = min(live.recv_ms, (live.ts_sec + 1) * 1000)
            return live.microprice, live.spread_bps, max(0, risk_now_ms - ref_ms)

        # step_hft persists only mid and the second bucket, without a spread or receipt time.
        quotes = self.state.get("hft", {}).get("quotes", {})
        q = quotes.get(sym) if isinstance(quotes, dict) else None
        if not isinstance(q, dict):
            return None
        mid, ts = q.get("mid"), q.get("ts_sec")
        if not _finite_number(mid) or mid <= 0 or type(ts) is not int or ts <= 0:
            return None
        return float(mid), 0.0, max(0, risk_now_ms - (ts + 1) * 1000)

    def _refresh_risk_marks(self, risk_now_ms: int) -> None:
        if self.risk is None:
            return
        for sym in MAJORS:
            q = self._quote_for_risk(sym, risk_now_ms)
            if q is not None:
                self.risk.update_mark(sym, mid_price=q[0], quote_age_ms=q[2], now_ms=risk_now_ms)

    def _risk_limits_payload(self) -> dict[str, Any]:
        assert self.risk is not None
        lim = self.risk.limits
        return {
            "max_symbol_notional_usd": lim.max_symbol_notional_usd,
            "max_total_symbol_notional_usd": lim.max_total_symbol_notional_usd,
            "max_gross_notional_usd": lim.max_gross_notional_usd,
            "max_daily_drawdown_usd": lim.max_daily_drawdown_usd,
            "max_orders_per_10s": lim.max_orders_per_10s,
            "max_orders_per_60s": lim.max_orders_per_60s,
            "max_quote_age_ms": lim.max_quote_age_ms,
            "max_spread_bps": lim.max_spread_bps,
            "max_daily_turnover_usd": lim.max_daily_turnover_usd,
        }

    def _risk_reconcile_payload(
        self,
        positions: dict[tuple[str, str], float],
        now_ms: int,
        equity_usd: float | None = None,
    ) -> dict[str, Any]:
        return {
            "op": "risk_reconcile",
            "venue_positions": [
                {"symbol": sym, "horizon": hz, "units": float(units)}
                for (sym, hz), units in positions.items()
            ],
            "equity_usd": self._sim_equity_usd() if equity_usd is None else float(equity_usd),
            "now_ms": int(now_ms),
            "accept_authoritative": True,
        }

    async def _send_bounded(self, payload: dict[str, Any], timeout: float | None = None) -> None:
        """Send one command with Python 3.10-safe cancellation and strict deadline."""
        limit = self._send_timeout_sec if timeout is None else timeout
        send = asyncio.create_task(self._send_target(payload))
        try:
            done, _ = await asyncio.wait({send}, timeout=max(0.0, limit))
            if not done:
                raise asyncio.TimeoutError(f"{payload.get('op', 'bridge')} send timed out")
            send.result()
        except BaseException:
            send.cancel()
            await asyncio.gather(send, return_exceptions=True)
            raise

    def _clear_mirror_queue(self) -> None:
        while True:
            try:
                self._rust_risk_mirror_queue.get_nowait()
            except asyncio.QueueEmpty:
                break

    def _enqueue_rust_risk_mirror(self, payload: dict[str, Any]) -> None:
        if not self._rust_risk_active or self.bridge is None or self.stop.is_set():
            return
        try:
            self._rust_risk_mirror_queue.put_nowait(payload)
        except asyncio.QueueFull:
            LOG.warning("Rust risk mirror queue full, falling back to Python")
            self._rust_risk_active = False
            self._clear_mirror_queue()
            return
        if self._rust_risk_mirror_task is None or self._rust_risk_mirror_task.done():
            self._rust_risk_mirror_task = asyncio.create_task(self._drain_rust_risk_mirrors())

    def _enqueue_rust_risk_marks(self, risk_now_ms: int) -> None:
        if not self._rust_risk_active or self.bridge is None or self.stop.is_set():
            return
        for sym in MAJORS:
            q = self._quote_for_risk(sym, risk_now_ms)
            if q is not None:
                self._enqueue_rust_risk_mirror({
                    "op": "risk_update_mark",
                    "symbol": sym,
                    "mid_price": q[0],
                    "quote_age_ms": q[2],
                    "now_ms": risk_now_ms,
                })

    async def _drain_rust_risk_mirrors(self) -> None:
        """Drain queued mirror writes outside _state_lock so stdout stays non-blocking."""
        try:
            while self._rust_risk_active and not self.stop.is_set():
                try:
                    payload = self._rust_risk_mirror_queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                try:
                    await self._send_bounded(payload)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    LOG.warning("Rust risk mirror send failed, falling back to Python: %s", exc)
                    self._rust_risk_active = False
                    self._clear_mirror_queue()
                    return
        except asyncio.CancelledError:
            raise

    async def _flush_rust_risk_mirrors_before_bar(self, deadline: float) -> bool:
        """Preserve strict FIFO ordering between queued mirrors and a bar batch within deadline."""
        task = self._rust_risk_mirror_task
        if task is not None and not task.done():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                self._rust_risk_active = False
                self._clear_mirror_queue()
                return False
            done, _ = await asyncio.wait({task}, timeout=remaining)
            if not done:
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
                self._rust_risk_active = False
                self._clear_mirror_queue()
                return False
            task.result()
        while self._rust_risk_active and not self.stop.is_set():
            try:
                payload = self._rust_risk_mirror_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._rust_risk_active = False
                self._clear_mirror_queue()
                return False
            await self._send_bounded(payload, timeout=remaining)
        return self._rust_risk_active

    def _rollback_risk_approval(
        self,
        undo: dict[str, Any],
        *,
        reason: str | None = None,
        kill_switch_active: bool | None = None,
    ) -> None:
        """Release journal reservation and revert a speculative Python approval cleanly."""
        key = undo["key"]
        close_sec = undo["close_sec"]
        if self.journal is not None:
            pending = self.journal._pending.get(key)
            if pending is not None and pending.get("close_sec") == close_sec:
                self.journal._pending.pop(key, None)
        self._risk_pending_units.pop(key, None)
        self._rust_risk_inflight.pop((key[0], key[1], close_sec), None)
        if self.risk is not None:
            if undo["had_prev_pos"]:
                self.risk._positions[key] = undo["prev_pos"]
            else:
                self.risk._positions.pop(key, None)
            if undo["had_prev_close"]:
                self.risk._last_close[key] = undo["prev_close"]
            else:
                self.risk._last_close.pop(key, None)
            if self.risk._approved > 0:
                self.risk._approved -= 1
            if self.risk._now >= 0 and self.risk._now // 86_400_000 == undo["day_bucket"]:
                self.risk._daily_turnover_usd = max(
                    0.0, self.risk._daily_turnover_usd - undo["turnover_delta"],
                )
            ts = undo["order_ts"]
            for idx in range(len(self.risk._orders) - 1, -1, -1):
                if self.risk._orders[idx] == ts:
                    del self.risk._orders[idx]
                    break
            if reason and reason in self.risk._rejected:
                self.risk._rejected[reason] += 1
            if kill_switch_active is True:
                self.risk._drawdown = True

    def _gated_signal(self, signal: dict[str, Any], decision_ms: int) -> dict[str, Any]:
        """Mirror forward_hft._fill using this journal's actual SIM inventory."""
        assert self.journal is not None
        sym = signal["symbol"]
        old = self.journal.position_weight(sym, signal["horizon"])
        target = signal.get("gated_weight", signal["weight"])
        if old * target < 0 or abs(target) > abs(old):
            quote = self._quote_for_risk(sym, self._monotonic_risk_ms(decision_ms))
            max_age_ms = self.risk.limits.max_quote_age_ms if self.risk is not None else _MAX_QUOTE_AGE_MS
            # Missing or stale spreads permit only reductions, including the closing leg of a flip.
            spread = quote[1] if quote and quote[1] > 0 and quote[2] <= max_age_ms else math.inf
            limit = self.constraints.max_spread_bps
            if ((limit is not None and spread > limit)
                    or signal["pred_bps"] * (1 if target > 0 else -1) <= self.constraints.cost_bps(spread)):
                target = 0.0 if old * target < 0 else old
        return dict(signal, weight=target)

    def _risk_filter_signals(
        self, fresh: list[dict[str, Any]], decision_ms: int,
    ) -> tuple[list[dict[str, Any]], dict[tuple[str, str], float]]:
        self._rust_risk_batch_ops = []
        if self.risk is None or self.journal is None or self.state is None:
            return fresh, {}
        equity = self._sim_equity_usd()
        risk_now_ms = self._monotonic_risk_ms(decision_ms)
        self._rust_risk_batch_marks_ms = risk_now_ms
        self._rust_risk_batch_seq += 1
        batch_id = self._rust_risk_batch_seq
        self._refresh_risk_marks(risk_now_ms)
        approved: list[dict[str, Any]] = []
        approved_units: dict[tuple[str, str], float] = {}
        for signal in fresh:
            if not self.journal.would_target(signal, decision_ms):
                continue
            sym, hz = str(signal["symbol"]), str(signal["horizon"])
            key = (sym, hz)
            q = self._quote_for_risk(sym, risk_now_ms)
            if q is None:
                mid_price, spread_bps = 1.0, 0.0
                quote_age_ms = self.risk.limits.max_quote_age_ms + 1
            else:
                mid_price, spread_bps, quote_age_ms = q
            orig_weight = float(signal["weight"])
            target_units = orig_weight * 10_000.0 / mid_price
            close_sec = int(signal["close_sec"])
            had_prev_pos = key in self.risk._positions
            prev_pos = self.risk._positions.get(key, 0.0)
            had_prev_close = key in self.risk._last_close
            prev_close = self.risk._last_close.get(key, -1)
            decision = self.risk.evaluate(
                symbol=sym,
                horizon=hz,
                close_sec=close_sec,
                target_units=target_units,
                mid_price=mid_price,
                quote_age_ms=quote_age_ms,
                spread_bps=spread_bps,
                now_ms=risk_now_ms,
                equity_usd=equity,
            )
            if decision.allowed:
                eff_units = float(decision.approved_units) if decision.approved_units is not None else target_units
                if decision.approved_units is not None:
                    approved_units[key] = eff_units
                if self._rust_risk_active:
                    self._rust_risk_batch_ops.append({
                        "kind": "target",
                        "key": key,
                        "close_sec": close_sec,
                        "orig_weight": orig_weight,
                        "clamped_to_flatten": decision.clamped_to_flatten,
                        "risk": {
                            "mid_price": mid_price,
                            "quote_age_ms": quote_age_ms,
                            "spread_bps": spread_bps,
                            "equity_usd": equity,
                            "now_ms": risk_now_ms,
                            "attempt": 0,
                        },
                        "undo": {
                            "batch_id": batch_id,
                            "key": key,
                            "close_sec": close_sec,
                            "had_prev_pos": had_prev_pos,
                            "prev_pos": prev_pos,
                            "had_prev_close": had_prev_close,
                            "prev_close": prev_close,
                            "order_ts": risk_now_ms,
                            "turnover_delta": abs(eff_units - prev_pos) * mid_price,
                            "day_bucket": risk_now_ms // 86_400_000,
                        },
                    })
                approved.append(dict(signal, weight=0.0) if decision.clamped_to_flatten else signal)
            else:
                if self._rust_risk_active:
                    self._rust_risk_batch_ops.append({
                        "kind": "reject",
                        "batch_id": batch_id,
                        "key": key,
                        "close_sec": close_sec,
                        "py_reason": decision.reason,
                        "payload": {
                            "op": "risk_evaluate",
                            "reject_only": True,
                            "symbol": sym,
                            "horizon": hz,
                            "close_sec": close_sec,
                            "target_units": target_units,
                            "mid_price": mid_price,
                            "quote_age_ms": quote_age_ms,
                            "spread_bps": spread_bps,
                            "now_ms": risk_now_ms,
                            "equity_usd": equity,
                            "attempt": 0,
                        },
                    })
                LOG.warning("Risk guard rejected SIM target %s/%s: %s", sym, hz, decision.reason)
        return approved, approved_units

    def _load_models_command(self) -> dict[str, Any]:
        cmd: dict[str, Any] = {"op": "load_models", "root": str(self.cache.hft_weights_root)}
        if self.hft_profile == "fund_mm":
            cmd["require_gate_passed"] = True
        return cmd

    async def _maybe_reload_rust_models(self) -> None:
        if not self.rust_models or self.bridge is None or self._models_reload_inflight or self.stop.is_set():
            return
        sig = self.cache.hft_active_signature()
        if not sig or sig == self._hft_sig:
            return
        self._models_reload_inflight = True
        self._pending_hft_sig = sig
        try:
            staged = await asyncio.to_thread(self.cache.stage_hft_bundles)
            if not self.stop.is_set() and self.bridge is not None:
                self._staged_hft_bundles = staged
                await self.bridge.send(self._load_models_command())
            else:
                self._models_reload_inflight = False
                self._staged_hft_bundles = None
        except asyncio.CancelledError:
            self._models_reload_inflight = False
            self._staged_hft_bundles = None
            raise
        except Exception as exc:  # noqa: BLE001
            self._models_reload_inflight = False
            self._staged_hft_bundles = None
            LOG.warning("Rust model hot-reload failed: %s", exc)

    def _prepare_fresh_signals(
        self,
        rows: list[dict[str, Any]],
        decision_wall_ms: int,
        infer_ms: float,
        *,
        oi_radar: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        assert self.db is not None and self.state is not None
        _check_state(self.state)
        if (
            isinstance(decision_wall_ms, bool)
            or isinstance(infer_ms, bool)
            or not (math.isfinite(decision_wall_ms) and math.isfinite(infer_ms))
        ):
            raise ValueError("Decision timing must be finite numbers")
        tox_cache = dict(self.state.get("tox_15m", {}))
        for r in rows:
            if r.get("horizon") == "15m" and {"symbol", "close_sec", "tox"} <= r.keys():
                key = f"{r['symbol']}:{int(r['close_sec'])}"
                tox_cache.pop(key, None)
                tox_cache[key] = bool(r["tox"])
        while len(tox_cache) > 64:
            tox_cache.pop(next(iter(tox_cache)))
        patched = [
            dict(r, tox=bool(tox_cache.get(f"{r['symbol']}:{int(r['close_sec'])}", False)))
            if r.get("horizon") == "1h" and {"symbol", "close_sec"} <= r.keys()
            else dict(r)
            for r in rows
        ]
        decision_sec = max(
            int(decision_wall_ms // 1000),
            max((int(r["close_sec"]) for r in rows), default=0),
        )
        if oi_radar is None:
            oi_radar = list(self.oi_radar)
        candidates = forward_runner.decisions(patched, oi_radar, decision_sec)
        for s in candidates:
            if s["horizon"] == "1h":
                s["tox"] = bool(tox_cache.get(f"{s['symbol']}:{int(s['close_sec'])}", False))
        decision_ms = decision_wall_ms if type(decision_wall_ms) is int else round(float(decision_wall_ms), 3)
        infer_val = max(0.0, round(float(infer_ms), 3))
        fresh: list[dict[str, Any]] = []
        seen: set[tuple[str, str, int]] = set()
        for signal in candidates:
            # Mirror store.record_decisions: every accepted candidate (including duplicates)
            # must serialize cleanly before any sim_target is dispatched.
            forward_runner.encode(dict(signal, decision_ms=decision_ms, infer_ms=infer_val))
            key = (signal["symbol"], signal["horizon"], int(signal["close_sec"]))
            if key in seen:
                continue
            if self.db.execute(
                "SELECT 1 FROM signals WHERE symbol=? AND hz=? AND close_sec=?",
                key,
            ).fetchone():
                continue
            # Only fresh rows reach forward_hft._queue, where JSON null is not numeric.
            gated_weight = signal.get("gated_weight", signal["weight"])
            if (
                isinstance(gated_weight, bool)
                or not isinstance(gated_weight, (int, float))
                or not math.isfinite(gated_weight)
            ):
                raise ValueError("gated_weight must be a finite number")
            seen.add(key)
            fresh.append(signal)
        return fresh

    async def _send_target(self, target: dict[str, Any]) -> None:
        # Stop may have been requested between scheduling this task and running it.
        if not self.stop.is_set():
            assert self.bridge is not None
            await self.bridge.send(target)

    async def _on_bar(self, event: dict[str, Any], *, reload_pending: bool = False) -> None:
        try:
            assert self.db is not None and self.state is not None
            started = time.perf_counter_ns()
            overlay = None
            ws_deadline = None
            hourly_close = None
            if event.get("horizon") == "15m":
                close = int(event["close_sec"])
                if close % 3600 == 0:
                    hourly_close = close
                if self.perp_history_cache is not None:
                    # Both intervals close together on the hour. Share one wait budget.
                    ws_deadline = time.monotonic() + 0.35
                    await self.perp_history_cache.wait_for_ws_close("15m", MAJORS, close - 900, close * 1000)
                    overlay = await fetch_15m_perp_overlay(
                        self.cache, event.get("bars", {}), close,
                        history_cache=self.perp_history_cache,
                    )
                else:
                    overlay = await fetch_15m_perp_overlay(self.cache, event.get("bars", {}), close)
            # Refresh can replace the radar while this bar waits for the state lock.
            oi_radar = list(self.oi_radar)
            # The cache rechecks gated pointers on every bar. Do not mix its
            # new bundle with scores from a previous or rejected registry.
            if self.hft_profile == "fund_mm" and "predictions" in event and (
                reload_pending or self._models_reload_inflight or not self._hft_sig
                or self.cache.hft_active_signature() != self._hft_sig
            ):
                event = {k: v for k, v in event.items() if k not in ("predictions", "model_ns")}
            evaluate_start = time.perf_counter_ns()
            rows = self.cache.evaluate_hft_bar_close(event, self.state["hft"], oi_radar, perp_15m_data=overlay)
            elapsed = time.perf_counter_ns() - evaluate_start
            timing_hz = rows[0]["horizon"] if rows else None
            timing_path = "rust_model" if "predictions" in event else ("rust" if "features" in event else "legacy")
            if not rows and hourly_close is None:
                return
            async with self._state_lock:
                if self.stop.is_set():
                    return
                if timing_hz is not None:
                    self.state.setdefault("evaluation_ns", {}).setdefault(timing_hz, {})[timing_path] = elapsed
                    if "features" in event:
                        self.state.setdefault("feature_ns", {})[timing_hz] = event["feature_ns"]
                    if "model_ns" in event:
                        self.state.setdefault("model_ns", {})[timing_hz] = event["model_ns"]
                decision_ms = int(time.time() * 1000)
                infer_ms = (time.perf_counter_ns() - started) / 1_000_000.0
                dispatched_any = False
                if rows and self.journal is not None and self.bridge is not None:
                    fresh = self._prepare_fresh_signals(rows, decision_ms, infer_ms, oi_radar=oi_radar)
                    if self.sim_variant == "gated":
                        fresh = [self._gated_signal(signal, decision_ms) for signal in fresh]
                    target_signals, approved_units = self._risk_filter_signals(fresh, decision_ms)
                    targets = self.journal.targets(target_signals, decision_ms)
                    batch_ops = list(self._rust_risk_batch_ops)
                    self._rust_risk_batch_ops = []
                    for target in targets:
                        key = (str(target["symbol"]), str(target["horizon"]))
                        if key in approved_units:
                            self._risk_pending_units[key] = approved_units[key]
                    if self._rust_risk_active and batch_ops:
                        targets_by_key = {
                            (str(t["symbol"]), str(t["horizon"])): t for t in targets
                        }
                        # Preserve exact chronological order: queued mirrors -> bar marks -> signals in fresh order.
                        deadline = time.monotonic() + self._send_timeout_sec
                        unsent_undos = [
                            op["undo"] for op in batch_ops if op["kind"] == "target"
                        ]
                        try:
                            if not await self._flush_rust_risk_mirrors_before_bar(deadline):
                                raise asyncio.TimeoutError("rust risk mirror flush timed out")
                            for sym in MAJORS:
                                q = self._quote_for_risk(sym, self._rust_risk_batch_marks_ms)
                                if q is not None:
                                    remaining = deadline - time.monotonic()
                                    if remaining <= 0:
                                        raise asyncio.TimeoutError("risk_update_mark send timed out")
                                    await self._send_bounded({
                                        "op": "risk_update_mark",
                                        "symbol": sym,
                                        "mid_price": q[0],
                                        "quote_age_ms": q[2],
                                        "now_ms": self._rust_risk_batch_marks_ms,
                                    }, timeout=remaining)
                            for op in batch_ops:
                                if self.stop.is_set():
                                    for undo in unsent_undos:
                                        self._rollback_risk_approval(undo)
                                    return
                                if op["kind"] == "reject":
                                    rej_key = (op["key"][0], op["key"][1], op["close_sec"])
                                    self._rust_risk_reject_inflight[rej_key] = {
                                        "batch_id": op["batch_id"],
                                        "py_reason": op["py_reason"],
                                    }
                                    await self._send_bounded(op["payload"])
                                    continue
                                key = op["key"]
                                undo = op["undo"]
                                target = targets_by_key.get(key)
                                if target is None:
                                    unsent_undos.remove(undo)
                                    continue
                                wire_target = dict(target)
                                if op["clamped_to_flatten"]:
                                    wire_target["weight"] = op["orig_weight"]
                                wire_target["risk"] = op["risk"]
                                inflight_key = (key[0], key[1], op["close_sec"])
                                self._rust_risk_inflight[inflight_key] = undo
                                dispatched_any = True
                                await self._send_bounded(wire_target)
                                unsent_undos.remove(undo)
                        except BaseException:
                            self._rust_risk_active = False
                            self._clear_mirror_queue()
                            for undo in unsent_undos:
                                self._rollback_risk_approval(undo)
                            self.stop.set()  # No replay of uncertain in-flight targets.
                            raise
                    else:
                        for idx, target in enumerate(targets):
                            if self.stop.is_set():
                                return
                            dispatched_any = True
                            try:
                                await self._send_bounded(target)
                            except BaseException:
                                self.stop.set()  # No replay of uncertain in-flight targets.
                                # Release journal reservations for this failed target and any unsent targets.
                                for rem in targets[idx:]:
                                    rem_key = (str(rem["symbol"]), str(rem["horizon"]))
                                    pend = self.journal._pending.get(rem_key)
                                    if pend is not None and pend.get("close_sec") == rem["close_sec"]:
                                        self.journal._pending.pop(rem_key, None)
                                    self._risk_pending_units.pop(rem_key, None)
                                raise
                if self.stop.is_set():
                    return
                if rows:
                    try:
                        record_decisions(self.db, self.state, rows, oi_radar, hft_profile=self.hft_profile,
                                         decision_wall_ms=decision_ms, infer_ms=infer_ms)
                    except BaseException:
                        if dispatched_any:
                            self.stop.set()
                        raise
                # Publish tox_15m before scheduling the independent hourly decision.
                if hourly_close is not None:
                    self._track_bar(asyncio.create_task(self._on_1h_bar_close(hourly_close, ws_deadline)))
                if rows:
                    self._metrics()
            await self._maybe_reload_rust_models()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            LOG.exception("stream bar handling failed: %s", exc)

    async def _on_1h_bar_close(self, close_sec: int, ws_deadline: float | None) -> None:
        try:
            if self.stop.is_set():
                return
            started = time.perf_counter_ns()
            if self.perp_history_cache is not None:
                assert ws_deadline is not None
                await self.perp_history_cache.wait_for_ws_close(
                    "1h", arena.DEFAULT_UNIVERSE_15, close_sec - 3600, close_sec * 1000,
                    timeout_sec=ws_deadline - time.monotonic(),
                )
                rows = await fetch_1h_perp_signals(self.cache, close_sec, history_cache=self.perp_history_cache)
            else:
                rows = await fetch_1h_perp_signals(self.cache, close_sec)
            if not rows:
                return
            async with self._state_lock:
                if self.stop.is_set():
                    return
                assert self.db is not None and self.state is not None
                record_decisions(self.db, self.state, rows, list(self.oi_radar), hft_profile=self.hft_profile,
                                 decision_wall_ms=int(time.time() * 1000),
                                 infer_ms=(time.perf_counter_ns() - started) / 1_000_000.0)
                self._metrics()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            LOG.exception("stream 1h bar handling failed: %s", exc)

    def _track_bar(self, task: asyncio.Task[None]) -> None:
        self._bar_tasks.add(task)
        task.add_done_callback(self._bar_tasks.discard)

    def _schedule_bar(self, event: dict[str, Any]) -> None:
        # A models_ready message can arrive before this task starts.
        self._track_bar(asyncio.create_task(self._on_bar(event, reload_pending=self._models_reload_inflight)))

    async def _on_message(self, message: dict[str, Any]) -> None:
        mtype = message.get("type")
        if mtype == "book_desync":
            if self.book_seeder is not None:
                self.book_seeder.request_seed(str(message.get("venue", "")), str(message.get("symbol", "")))
            return
        if mtype == "book_seeded":
            if message.get("synced") is not True and self.book_seeder is not None:
                LOG.warning("Rust book seed unsynced, scheduling retry: %s", message)
                self.book_seeder.request_seed(str(message.get("venue", "")), str(message.get("symbol", "")))
            else:
                LOG.debug("Rust book seeded: %s", message)
            return
        if mtype == "auto_watermark_ready":
            if self._auto_wm_ready is not None and not self._auto_wm_ready.done():
                ms = message.get("interval_ms")
                if type(ms) is int:
                    self._auto_wm_ready.set_result(ms)
                else:
                    self._auto_wm_ready.set_exception(RuntimeError(f"Invalid auto_watermark_ready: {message}"))
            return
        if mtype == "models_ready":
            self._models_reload_inflight = False
            if self._staged_hft_bundles is not None:
                self.cache.commit_staged_hft_bundles(self._staged_hft_bundles)
                self._staged_hft_bundles = None
            if self._pending_hft_sig:
                self._hft_sig = self._pending_hft_sig
            LOG.info("Rust models loaded: %s", message.get("loaded"))
            return
        if mtype == "models_error":
            self._models_reload_inflight = False
            self._staged_hft_bundles = None
            LOG.warning("Rust model reload rejected (preserving prior models): %s", message.get("error"))
            return
        if mtype == "risk_guard_error":
            LOG.warning("Rust risk guard error, falling back to Python: %s", message.get("error"))
            self._rust_risk_active = False
            self._clear_mirror_queue()
            self._rust_risk_reject_inflight.clear()
            async with self._state_lock:
                if self._rust_risk_inflight:
                    for undo in list(self._rust_risk_inflight.values()):
                        self._rollback_risk_approval(undo)
                    self._rust_risk_inflight.clear()
                    self._metrics()
            return
        if mtype == "risk_decision":
            sym = message.get("symbol")
            hz = message.get("horizon")
            close_sec = message.get("close_sec")
            allowed = message.get("allowed")
            diverged = message.get("diverged") is True
            reason = message.get("reason") if isinstance(message.get("reason"), str) else None
            if isinstance(sym, str) and isinstance(hz, str) and type(close_sec) is int:
                inflight_key = (sym, hz, close_sec)
                if diverged:
                    LOG.warning(
                        "Rust reject_only replay diverged on %s/%s@%s (unbooked in Rust): %s",
                        sym, hz, close_sec, reason,
                    )
                    async with self._state_lock:
                        rej_meta = self._rust_risk_reject_inflight.pop(inflight_key, None)
                        if rej_meta is not None and self.risk is not None:
                            py_reason = rej_meta["py_reason"]
                            if py_reason in self.risk._rejected and self.risk._rejected[py_reason] > 0:
                                self.risk._rejected[py_reason] -= 1
                            if rej_meta["batch_id"] not in self._rust_risk_denied_batches:
                                LOG.warning("Unexplained Rust risk divergence, falling back to Python")
                                self._rust_risk_active = False
                                self._clear_mirror_queue()
                            self._metrics()
                elif allowed is True:
                    if inflight_key in self._rust_risk_reject_inflight:
                        self._rust_risk_reject_inflight.pop(inflight_key, None)
                        LOG.warning(
                            "Unexpected Rust approval on denied replay %s/%s@%s, falling back to Python",
                            sym, hz, close_sec,
                        )
                        self._rust_risk_active = False
                        self._clear_mirror_queue()
                    else:
                        self._rust_risk_inflight.pop(inflight_key, None)
                elif allowed is False:
                    async with self._state_lock:
                        rej_meta = self._rust_risk_reject_inflight.pop(inflight_key, None)
                        if rej_meta is not None:
                            if (
                                self.risk is not None
                                and reason is not None
                                and reason != rej_meta["py_reason"]
                            ):
                                py_reason = rej_meta["py_reason"]
                                if py_reason in self.risk._rejected and self.risk._rejected[py_reason] > 0:
                                    self.risk._rejected[py_reason] -= 1
                                if reason in self.risk._rejected:
                                    self.risk._rejected[reason] += 1
                                self._metrics()
                            return
                        LOG.warning("Rust risk guard rejected target %s/%s@%s: %s", sym, hz, close_sec, reason)
                        undo = self._rust_risk_inflight.pop(inflight_key, None)
                        if undo is not None:
                            batch_id = undo.get("batch_id")
                            if type(batch_id) is int:
                                self._rust_risk_denied_batches.add(batch_id)
                                if len(self._rust_risk_denied_batches) > 32:
                                    self._rust_risk_denied_batches.discard(min(self._rust_risk_denied_batches))
                            self._rollback_risk_approval(
                                undo,
                                reason=reason,
                                kill_switch_active=(
                                    message.get("kill_switch_active")
                                    if isinstance(message.get("kill_switch_active"), bool)
                                    else None
                                ),
                            )
                            self._metrics()
            elif allowed is False:
                LOG.warning("Rust risk guard rejected target: %s", reason)
            return
        if mtype in ("risk_mark_result", "risk_reconcile_result", "risk_metrics", "risk_kill_switch_reset"):
            return
        if mtype == "sim_execution" and self.journal is not None:
            observed_ms = int(time.time() * 1000)
            async with self._state_lock:
                if self.stop.is_set():
                    return
                self.journal.record(message, observed_ms)
                if self.risk is not None:
                    key = (str(message.get("symbol", "")), str(message.get("horizon", "")))
                    close_sec = message.get("close_sec")
                    if type(close_sec) is int:
                        self._rust_risk_inflight.pop((key[0], key[1], close_sec), None)
                    self._risk_pending_units.pop(key, None)
                    merged = {**self.journal.positions_units(), **self._risk_pending_units}
                    merged = {k: v for k, v in merged.items() if v != 0.0}
                    risk_now_ms = self._monotonic_risk_ms(observed_ms)
                    equity = self._sim_equity_usd()
                    self._refresh_risk_marks(risk_now_ms)
                    self.risk.reconcile_positions(
                        merged,
                        equity_usd=equity,
                        now_ms=risk_now_ms,
                        accept_authoritative=True,
                    )
                    if self._rust_risk_active:
                        self._enqueue_rust_risk_marks(risk_now_ms)
                        self._enqueue_rust_risk_mirror(self._risk_reconcile_payload(merged, risk_now_ms, equity))
                self._metrics()
            return
        if mtype == "bar_closed":
            if not self.stop.is_set():
                self._schedule_bar(message)
            return
        if mtype != "usdm_quote" or self.db is None or self.state is None:
            return
        recv_ms = int(time.time() * 1000)
        async with self._state_lock:
            if self.stop.is_set():
                return
            quote = _raw_quote(message, recv_ms)
            if quote is None:
                return
            sym = message["symbol"]
            previous = self._risk_quotes.get(sym)
            if previous is not None and quote.ts_sec <= previous.ts_sec:
                return
            saved = self.state.get("hft", {}).get("quotes", {}).get(sym, {})
            if quote.ts_sec < saved.get("ts_sec", 0):
                return
            record_quotes(self.db, self.state, [message], now_sec=quote.ts_sec, flush_snapshot=True,
                          hft_profile=self.hft_profile)
            self._risk_quotes[sym] = quote
            if self.risk is not None:
                risk_now_ms = self._monotonic_risk_ms(recv_ms)
                self._refresh_risk_marks(risk_now_ms)
                if self._rust_risk_active:
                    self._enqueue_rust_risk_marks(risk_now_ms)
            self._metrics()

    async def _reader(self, bridge: StreamBridge) -> None:
        while not self.stop.is_set():
            msg = await bridge.recv()
            if msg is None:
                raise RuntimeError("stream-core closed stdout")
            await self._on_message(msg)

    async def _start_native(self, bridge: StreamBridge) -> None:
        # seed_bridge ends with go_live. There are no producers until ready.
        commands: list[tuple[dict[str, Any] | None, str]] = [(None, "ready")]
        if self.compact_bars and self.hft_profile == "fund_mm":
            LOG.info("Keeping full 1m bars in fund_mm for causal EWMA volatility scaling")
            self.compact_bars = False
        if self.compact_bars:
            commands.append(({"op": "compact_bars"}, "compact_ready"))
        if self.rust_models and self.hft_profile == "legacy" and not self.cache.supports_native_scoring():
            LOG.info("Skipping native HFT scoring for %s", self.hft_profile)
            self.rust_models = False
        if self.rust_models:
            await asyncio.to_thread(self.cache.ensure_trees_json)
            self._hft_sig = self.cache.hft_active_signature()
            commands.append((self._load_models_command(), "models_ready"))
        if self.sim_execution:
            commands.append(({"op": "start_execution"}, "sim_ready"))
        feed_commands: list[tuple[dict[str, Any], str]] = []
        if self.fast_feeds:
            feed_commands.append(
                ({
                    "op": "start_fast_feeds",
                    "spot_fast": self.fast_spot,
                    "book_ticker_standalone": self.book_ticker_standalone,
                }, "fast_feeds_ready")
            )
        elif self.native_ws:
            feed_commands.append(({"op": "start_feeds"}, "native_ready"))
        for payload, expected in commands:
            if payload is not None:
                await bridge.send(payload)
            result = await asyncio.wait_for(bridge.recv(), timeout=10)
            if not result or result.get("type") != expected:
                raise RuntimeError(f"stream-core missing {expected}: {result}")
            if expected == "models_ready":
                loaded = result.get("loaded")
                if type(loaded) is not int or loaded <= 0:
                    raise RuntimeError(f"stream-core loaded zero models from {self.cache.hft_weights_root}")
        self._rust_risk_active = False
        if self.risk_guard and self.rust_risk_guard and self.risk is not None:
            try:
                await asyncio.wait_for(bridge.send({
                    "op": "start_risk_guard",
                    "is_dry_run_only": True,
                    "limits": self._risk_limits_payload(),
                }), timeout=10)
                rg_res = await asyncio.wait_for(bridge.recv(), timeout=10)
                if rg_res and rg_res.get("type") == "risk_guard_ready":
                    positions = self.journal.positions_units() if self.journal is not None else {}
                    init_now = self._risk_now_ms if self._risk_now_ms > 0 else self._monotonic_risk_ms(int(time.time() * 1000))
                    await asyncio.wait_for(bridge.send(self._risk_reconcile_payload(positions, init_now)), timeout=10)
                    rec_res = await asyncio.wait_for(bridge.recv(), timeout=10)
                    if rec_res and rec_res.get("type") == "risk_reconcile_result":
                        self._rust_risk_active = True
                    else:
                        LOG.warning("Rust risk guard initial reconcile rejected (%s), falling back to Python", rec_res)
                else:
                    LOG.warning("Rust risk guard startup rejected (%s), falling back to Python", rg_res)
            except Exception as exc:  # noqa: BLE001
                LOG.warning("Rust risk guard startup failed, falling back to Python: %s", exc)
                self._rust_risk_active = False
        for payload, expected in feed_commands:
            await bridge.send(payload)
            result = await asyncio.wait_for(bridge.recv(), timeout=10)
            if not result or result.get("type") != expected:
                raise RuntimeError(f"stream-core missing {expected}: {result}")

    async def _arm_auto_watermark(self, bridge: StreamBridge) -> None:
        assert self.auto_watermark_ms is not None
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[int] = loop.create_future()
        self._auto_wm_ready = fut
        try:
            await bridge.send({"op": "auto_watermark", "interval_ms": self.auto_watermark_ms})
            ms = await asyncio.wait_for(fut, timeout=10)
            if ms != self.auto_watermark_ms:
                raise RuntimeError(f"stream-core auto_watermark mismatch: expected {self.auto_watermark_ms}, got {ms}")
        finally:
            self._auto_wm_ready = None

    async def _serve(self, bridge: StreamBridge) -> None:
        tasks = [asyncio.create_task(self._reader(bridge)), asyncio.create_task(self._mark_fallback(bridge))]
        if self.dsn:
            tasks.append(asyncio.create_task(self._oi_refresh_loop()))
        auto_wm_task: asyncio.Task[None] | None = None
        if self.auto_watermark_ms is None:
            tasks.append(asyncio.create_task(self._watermarks(bridge)))
        else:
            auto_wm_task = asyncio.create_task(self._arm_auto_watermark(bridge))
            tasks.append(auto_wm_task)
        if not (self.native_ws or self.fast_feeds):
            tasks.append(asyncio.create_task(run_feeds(bridge.send_raw_ws, self.stop)))
        if self.perp_ws_klines and self.perp_history_cache is not None:
            tasks.append(asyncio.create_task(consume_usdm_kline_feed(self.perp_history_cache, self.stop)))
            tasks.append(asyncio.create_task(self._funding_refresh_loop()))
        if self.fast_feeds:
            self.book_seeder = BookReseedController(bridge.send, self.stop)
            self.book_seeder.request_all(MAJORS, venues=("spot", "usdm") if self.fast_spot else ("usdm",))
        tasks.append(asyncio.create_task(self.stop.wait()))
        try:
            while not self.stop.is_set():
                done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
                for task in done:
                    tasks.remove(task)
                    task.result()
                if self.stop.is_set():
                    break
                if auto_wm_task is not None and done == {auto_wm_task}:
                    auto_wm_task = None
                    continue
                raise RuntimeError("stream-core task stopped unexpectedly")
        finally:
            self.stop.set()
            if self.book_seeder is not None:
                await self.book_seeder.cancel_all()
                self.book_seeder = None
            extra_tasks = list(self._bar_tasks)
            if self._rust_risk_mirror_task is not None:
                extra_tasks.append(self._rust_risk_mirror_task)
                self._rust_risk_mirror_task = None
            for task in tasks + extra_tasks:
                task.cancel()
            await asyncio.gather(*tasks, *extra_tasks, return_exceptions=True)

    async def _refresh_oi_radar(self) -> None:
        try:
            radar = await fetch_oi_radar(self.dsn)
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            LOG.warning("OI radar refresh failed, retaining previous data: %s", exc)
            return
        # The seed helper also returns [] on query errors. Consumers enforce the TTL.
        if not radar:
            LOG.warning("OI radar refresh returned no rows, retaining previous data")
            return
        self.oi_radar = radar

    async def _oi_refresh_loop(self) -> None:
        while not self.stop.is_set():
            try:
                await asyncio.wait_for(self.stop.wait(), timeout=self.oi_refresh_sec)
            except asyncio.TimeoutError:
                if not self.stop.is_set():
                    await self._refresh_oi_radar()

    async def _watermarks(self, bridge: StreamBridge) -> None:
        while not self.stop.is_set():
            await asyncio.sleep(0.25)
            await bridge.send({"op": "watermark", "now_ms": int(time.time() * 1000)})

    async def _refresh_settled_funding(self, boundary_ms: int) -> None:
        # markPrice and premiumIndex describe the next payment, never a settlement.
        cache = self.perp_history_cache
        if cache is None or boundary_ms % _FUNDING_STEP_MS or boundary_ms > int(time.time() * 1000):
            return
        sem = asyncio.Semaphore(4)

        async def refresh(sym: str) -> None:
            query = urllib.parse.urlencode({"symbol": sym, "limit": 1})
            url = f"{arena.FAPI_BASE}/fapi/v1/fundingRate?{query}"
            try:
                async with sem:
                    rows = await asyncio.to_thread(arena._default_http_get_json, url, timeout=4.0)
                if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
                    return
                row = rows[0]
                if row.get("symbol") == sym and row.get("fundingTime") == boundary_ms:
                    record_settled_funding(cache, sym, row["fundingTime"], row.get("fundingRate"))
            except Exception as exc:
                LOG.warning("Settled funding unavailable for %s: %s", sym, exc)

        await asyncio.gather(*(refresh(sym) for sym in arena.DEFAULT_UNIVERSE_15))

    async def _funding_refresh_loop(self) -> None:
        # Seed on startup and refresh five seconds after each UTC 8h boundary.
        # Missing or late settlements retain the existing per-symbol REST fallback.
        while not self.stop.is_set():
            now = int(time.time() * 1000)
            boundary = now - now % _FUNDING_STEP_MS
            if now < boundary + 5000:
                await asyncio.sleep((boundary + 5000 - now) / 1000)
            await self._refresh_settled_funding(boundary)
            await asyncio.sleep(max(0.0, (boundary + _FUNDING_STEP_MS + 5000) / 1000 - time.time()))

    async def _mark_fallback(self, bridge: StreamBridge) -> None:
        symbols = ("BTCUSDT", "ETHUSDT", "BNBUSDT")
        while not self.stop.is_set():
            try:
                updates = await asyncio.to_thread(fetch_rest_mark_prices, symbols)
                recv_ms = int(time.time() * 1000)
                for update in updates:
                    await bridge.send({
                        "op": "mark", "symbol": update.symbol, "recv_ms": recv_ms,
                        "mark_price": update.mark_price, "funding_rate": update.funding_rate,
                        "next_funding_ms": update.next_funding_ms,
                    })
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                LOG.warning("premiumIndex fallback failed: %s", exc)
            await asyncio.sleep(5.0)

    async def run(self, stop_event: asyncio.Event | None = None) -> None:
        if stop_event is not None:
            self.stop = stop_event
        self.root.mkdir(parents=True, exist_ok=True)
        self.cache.preload()
        self.db = open_db(self.root / "stream.sqlite3")
        try:
            self.state = load_state(self.db, hft_profile=self.hft_profile)
            if self.sim_execution:
                if self.sim_variant == "gated":
                    self.journal = ExecutionJournal(self.root, filename="sim_execution_gated.jsonl")
                else:
                    self.journal = ExecutionJournal(self.root)
            if self.risk_guard:
                if not self.sim_execution:
                    LOG.warning("NEUCAST_RISK_GUARD=1 enabled without NEUCAST_SIM_EXECUTION=1; risk guard will only export metrics")
                assert self.risk is not None
                self.risk.reconcile_positions(
                    self.journal.positions_units() if self.journal is not None else {},
                    equity_usd=self._sim_equity_usd(),
                    now_ms=self._monotonic_risk_ms(int(time.time() * 1000)),
                    accept_authoritative=True,
                )
            async with StreamBridge(self.binary) as bridge:
                self.bridge = bridge
                if self.dsn:
                    await self._refresh_oi_radar()
                await seed_bridge(bridge, self.dsn)
                await self._start_native(bridge)
                await self._serve(bridge)
        finally:
            self.bridge = None
            try:
                self._metrics()
            finally:
                if self.journal is not None:
                    self.journal.close()
                    self.journal = None
                self.db.close()
                self.db = None


ForwardStreamDaemon = StreamingDaemon


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dsn", default=None)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--prom-out", type=Path, default=Path("/var/lib/node_exporter/textfile_collector/neucast_forward_stream.prom"))
    parser.add_argument("--binary", type=Path)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    dsn = args.dsn or os.environ["DATABASE_URL"]
    try:
        asyncio.run(StreamingDaemon(
            dsn, root=args.root, prom_out=args.prom_out, binary=args.binary,
            **_env_options(),
        ).run())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
