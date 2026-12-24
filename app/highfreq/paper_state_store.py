"""Atomic durable state persistence & startup reconciliation for PaperTrader (NC-010 / F13).

Provides:
* :class:`PaperStateStore`: atomic ``tmp + fsync + os.replace`` storage with
  RFC-7159 strict JSON and SHA-256 payload checksum verification. Corrupt,
  tampered, symlinked, or identity-mismatched state files fail closed with
  :class:`PaperStateError` rather than silently resetting risk caps.
* :func:`flush_pending_trades_async`: idempotently drains closed trades staged
  in the trader's durable outbox (``pending_trades``) to Postgres.
* :func:`reconcile_trader_on_startup`: restores durable state, flushes pending
  outbox trades, reconciles recent ``paper_trades`` DB rows (recovering daily
  PnL, consecutive loss streaks, and hard risk-cap halts even without a local
  state snapshot), and enforces ``HF_PAPER_KILL_SWITCH``.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from app.highfreq.paper_trader import (
    PaperTrade,
    PaperTrader,
    _ensure_utc,
    trade_idempotency_key,
)

logger = logging.getLogger(__name__)

PAPER_STATE_SCHEMA_VERSION: str = "2026-12-24.v1"

_SAFE_TOKEN_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]{0,63}\Z")
_SHA256_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_BOOL_TYPES = (bool, np.bool_)
_OS_ROOT_SYMLINKS = frozenset({"/var", "/tmp", "/etc"})


class PaperStateError(ValueError):
    """Raised when durable paper-trader state is corrupt, tampered, or mismatched."""


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in value)


def _reject_non_finite_json(token: str) -> Any:
    raise PaperStateError(f"non-finite JSON constant not allowed in paper state: {token!r}")


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise PaperStateError(f"duplicate JSON key not allowed in paper state: {k!r}")
        out[k] = v
    return out


def _validate_no_symlinks(path: Path) -> None:
    raw = str(path)
    if _has_control_chars(raw):
        raise PaperStateError(f"state path contains control characters: {raw!r}")
    try:
        for comp in (path, *path.parents):
            if str(comp) in _OS_ROOT_SYMLINKS:
                continue
            if comp.is_symlink():
                raise PaperStateError(
                    f"state path or ancestor directory must not be a symlink: {comp}"
                )
    except PaperStateError:
        raise
    except (OSError, ValueError) as exc:
        raise PaperStateError(f"invalid state path {path!r}: {exc}") from exc


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _payload_sha256(payload: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    _validate_no_symlinks(path)
    try:
        if path.exists() and not path.is_file():
            raise PaperStateError(f"state target exists and is not a regular file: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
    except PaperStateError:
        raise
    except (OSError, ValueError) as exc:
        raise PaperStateError(f"failed to prepare state directory for {path}: {exc}") from exc

    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception as exc:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        if isinstance(exc, PaperStateError):
            raise
        raise PaperStateError(f"failed to atomically write state file {path}: {exc}") from exc


def default_state_path(
    base_dir: Path,
    *,
    symbol: str,
    venue: str = "spot",
    horizon_minutes: int = 1,
) -> Path:
    """Deterministic per-`(symbol, venue, horizon_minutes)` state file path."""
    if not isinstance(symbol, str) or not _SAFE_TOKEN_RE.match(symbol) or ".." in symbol:
        raise PaperStateError(f"invalid symbol for state path: {symbol!r}")
    if venue not in ("spot", "futures"):
        raise PaperStateError(f"invalid venue for state path: {venue!r}")
    if (
        isinstance(horizon_minutes, _BOOL_TYPES)
        or not isinstance(horizon_minutes, (int, np.integer))
        or int(horizon_minutes) < 1
    ):
        raise PaperStateError(f"horizon_minutes must be positive int, got {horizon_minutes!r}")
    return base_dir / f"{symbol.lower()}_{venue}_{int(horizon_minutes)}m_state.json"


class PaperStateStore:
    """Atomic, checksummed local durable state store for a single :class:`PaperTrader`."""

    def __init__(self, state_path: Path) -> None:
        self.state_path = Path(state_path)

    def save(self, trader: PaperTrader, *, now: datetime | None = None) -> Path:
        """Atomically persist ``trader`` state with SHA-256 integrity envelope."""
        payload = trader.to_state_dict()
        digest = _payload_sha256(payload)
        envelope = {
            "schema_version": PAPER_STATE_SCHEMA_VERSION,
            "saved_at": _ensure_utc(now or datetime.now(tz=timezone.utc)).isoformat(),
            "payload_sha256": digest,
            "payload": payload,
        }
        raw_bytes = json.dumps(envelope, indent=2, sort_keys=True, allow_nan=False).encode("utf-8")
        _atomic_write_bytes(self.state_path, raw_bytes)
        return self.state_path

    def load(self, trader: PaperTrader) -> bool:
        """Load & verify persisted state into ``trader``.

        Returns ``False`` if no state file exists yet (cold start).
        Raises :class:`PaperStateError` if the file exists (or is a symlink)
        but fails integrity, JSON, schema, or identity verification.
        """
        _validate_no_symlinks(self.state_path)
        try:
            if not self.state_path.exists() and not self.state_path.is_symlink():
                return False
            if self.state_path.is_symlink() or not self.state_path.is_file():
                raise PaperStateError(
                    f"state path is a symlink or non-regular file: {self.state_path}"
                )
            raw_text = self.state_path.read_text(encoding="utf-8")
        except PaperStateError:
            raise
        except (OSError, UnicodeDecodeError, ValueError) as exc:
            raise PaperStateError(f"failed to read paper state file: {exc}") from exc

        try:
            envelope = json.loads(
                raw_text,
                parse_constant=_reject_non_finite_json,
                object_pairs_hook=_reject_duplicate_json_keys,
            )
        except PaperStateError:
            raise
        except (json.JSONDecodeError, ValueError) as exc:
            raise PaperStateError(f"invalid JSON in paper state file: {exc}") from exc

        if not isinstance(envelope, dict):
            raise PaperStateError("paper state file must contain a JSON object")
        if envelope.get("schema_version") != PAPER_STATE_SCHEMA_VERSION:
            raise PaperStateError(
                f"unsupported paper state schema_version: {envelope.get('schema_version')!r}"
            )
        declared_sha = envelope.get("payload_sha256")
        if not isinstance(declared_sha, str) or not _SHA256_RE.match(declared_sha):
            raise PaperStateError(f"invalid payload_sha256 checksum: {declared_sha!r}")
        payload = envelope.get("payload")
        if not isinstance(payload, dict):
            raise PaperStateError("paper state payload must be a JSON object")
        actual_sha = _payload_sha256(payload)
        if actual_sha != declared_sha:
            raise PaperStateError(
                f"paper state sha256 checksum mismatch (tampered or truncated): "
                f"expected {declared_sha}, got {actual_sha}"
            )

        try:
            trader.load_state_dict(payload)
        except ValueError as exc:
            raise PaperStateError(f"invalid paper state payload: {exc}") from exc
        return True


# ────────────────────────────────────────────────────────────────────────────
# Outbox flush & DB startup reconciliation
# ────────────────────────────────────────────────────────────────────────────


_SELECT_RECENT_DB_TRADES_SQL = """
    SELECT symbol, side, qty,
           entry_ts, entry_price, entry_prob_up,
           exit_ts, exit_price, exit_reason,
           fee_paid_total_usd, pnl_usd, pnl_bps,
           model_version
      FROM paper_trades
     WHERE symbol = $1
     ORDER BY exit_ts DESC
     LIMIT $2
"""


@dataclass(frozen=True)
class StartupReconciliationReport:
    """Summary of startup state load, outbox flush, and DB reconciliation."""

    loaded_from_store: bool
    pending_trades_flushed: int
    db_trades_reconciled: int
    kill_switch_engaged: bool
    active_halts: tuple[str, ...]


async def flush_pending_trades_async(
    pool: Any,
    trader: PaperTrader,
    *,
    state_store: PaperStateStore | None = None,
) -> int:
    """Idempotently flush all trades in ``trader.state.pending_trades`` to Postgres.

    Persists ``state_store`` after each successfully committed trade so a crash
    mid-flush cannot cause re-processing of already confirmed rows.
    """
    if not trader.state.pending_trades:
        return 0
    from app.highfreq.paper_trader_runner import write_paper_trade

    flushed = 0
    for trade in list(trader.state.pending_trades):
        await write_paper_trade(pool, trade)
        trader.mark_trade_persisted(trade)
        flushed += 1
        if state_store is not None:
            state_store.save(trader)
    return flushed


def _row_to_paper_trade(row: Any) -> PaperTrade:
    d = dict(row)
    entry_ts = d.get("entry_ts")
    exit_ts = d.get("exit_ts")
    if isinstance(entry_ts, datetime):
        d["entry_ts"] = _ensure_utc(entry_ts).isoformat()
    if isinstance(exit_ts, datetime):
        d["exit_ts"] = _ensure_utc(exit_ts).isoformat()
    return PaperTrade.from_dict(d)


async def reconcile_trader_on_startup(
    pool: Any,
    trader: PaperTrader,
    *,
    state_store: PaperStateStore | None = None,
    now: datetime | None = None,
    db_lookback_limit: int = 200,
) -> StartupReconciliationReport:
    """Restore durable state, flush pending outbox, and reconcile against DB history.

    Guarantees that restarts NEVER silently reset risk caps (``daily_pnl_usd``,
    ``consecutive_losses``, ``loss_streak``, ``daily_loss``, ``manual_kill_switch``)
    and NEVER drop or duplicate trades closed right before a crash.
    """
    if (
        isinstance(db_lookback_limit, _BOOL_TYPES)
        or not isinstance(db_lookback_limit, (int, np.integer))
        or int(db_lookback_limit) < 1
    ):
        raise ValueError(
            f"db_lookback_limit must be a positive integer, got {db_lookback_limit!r}"
        )
    lookback_lim = int(db_lookback_limit)

    now_utc = _ensure_utc(now or datetime.now(tz=timezone.utc))
    today_midnight = now_utc.replace(hour=0, minute=0, second=0, microsecond=0)

    loaded_from_store = False
    if state_store is not None:
        loaded_from_store = state_store.load(trader)

    halts_before = set(trader.state.active_halts)

    # Flush any closed trades that were durably staged before a prior crash.
    flushed = 0
    if pool is not None:
        flushed = await flush_pending_trades_async(pool, trader, state_store=state_store)

    # Apply UTC day rollover if persisted state is from an earlier day.
    if trader.state.current_day_utc is not None:
        trader._maybe_rollover_day(now_utc)

    # Query recent closed trades from Postgres to reconcile any rows missing
    # from local state (or to bootstrap risk caps when starting without a state file).
    db_reconciled = 0
    rows: list[Any] = []
    if pool is not None:
        try:
            async with pool.acquire() as conn:
                rows = list(
                    await conn.fetch(
                        _SELECT_RECENT_DB_TRADES_SQL,
                        trader.symbol,
                        lookback_lim,
                    )
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "startup DB reconciliation query failed for %s: %s",
                trader.symbol, exc,
            )
            rows = []

    valid_db_trades: list[PaperTrade] = []
    if rows:
        seen_db_keys: set[str] = set()
        for r in rows:
            try:
                tr = _row_to_paper_trade(r)
            except (ValueError, TypeError, KeyError) as exc:
                logger.warning(
                    "startup DB reconciliation skipped malformed paper_trades row for %s: %s",
                    trader.symbol, exc,
                )
                continue
            if tr.symbol != trader.symbol:
                logger.warning(
                    "startup DB reconciliation skipped cross-symbol row (%s != %s)",
                    tr.symbol, trader.symbol,
                )
                continue
            k = trade_idempotency_key(tr)
            if k in seen_db_keys:
                continue
            seen_db_keys.add(k)
            valid_db_trades.append(tr)

    if valid_db_trades:
        valid_db_trades.sort(key=lambda t: (t.exit_ts, t.entry_ts))
        known_keys = {trade_idempotency_key(t) for t in trader.state.closed_today}
        new_db_trades = [
            t for t in valid_db_trades
            if trade_idempotency_key(t) not in known_keys
        ]
        if new_db_trades:
            if trader.state.current_day_utc is None:
                trader.state.current_day_utc = today_midnight
            today_new = [t for t in new_db_trades if t.exit_ts >= today_midnight]
            for tr in today_new:
                trader.state.closed_today.append(tr)
                trader.state.daily_pnl_usd += tr.pnl_usd
            db_reconciled = len(today_new) if loaded_from_store else len(valid_db_trades)

            # Recompute trailing consecutive loss streak from chronological DB + local trades
            all_chron: dict[str, PaperTrade] = {
                trade_idempotency_key(t): t for t in valid_db_trades
            }
            for t in trader.state.closed_today:
                all_chron[trade_idempotency_key(t)] = t
            ordered = sorted(all_chron.values(), key=lambda t: (t.exit_ts, t.entry_ts))
            streak = 0
            for t in ordered:
                if t.pnl_usd < 0:
                    streak += 1
                else:
                    streak = 0
            if not loaded_from_store or streak > trader.state.consecutive_losses:
                trader.state.consecutive_losses = streak

            if loaded_from_store:
                trader.state.total_trades = max(
                    trader.state.total_trades + len(today_new),
                    len(ordered),
                )
            else:
                trader.state.total_trades = max(trader.state.total_trades, len(ordered))

            latest_exit = ordered[-1].exit_ts
            if (
                trader.state.last_processed_bar_ts is None
                or latest_exit > _ensure_utc(trader.state.last_processed_bar_ts)
            ):
                trader.state.last_processed_bar_ts = latest_exit

    # Reconcile open_position against all known closed trades (local + DB)
    if trader.state.open_position is not None:
        op_entry = _ensure_utc(trader.state.open_position.entry_ts)
        all_known_closed = list(trader.state.closed_today) + valid_db_trades
        if any(
            t.entry_ts == op_entry and t.side == trader.state.open_position.side
            for t in all_known_closed
        ):
            trader.state.open_position = None

    # Always re-evaluate risk caps on startup (catches tightened caps even with 0 new DB rows).
    trader._maybe_engage_risk_caps()

    # Manual kill-switch env guard
    kill_env = os.environ.get("HF_PAPER_KILL_SWITCH", "").strip().lower() in ("1", "true", "yes")
    if kill_env:
        trader.activate_kill_switch()

    halts_changed = trader.state.active_halts != halts_before
    if state_store is not None and (
        loaded_from_store or db_reconciled > 0 or kill_env or flushed > 0 or halts_changed
    ):
        state_store.save(trader, now=now_utc)

    return StartupReconciliationReport(
        loaded_from_store=loaded_from_store,
        pending_trades_flushed=flushed,
        db_trades_reconciled=db_reconciled,
        kill_switch_engaged="manual_kill_switch" in trader.state.active_halts,
        active_halts=tuple(sorted(trader.state.active_halts)),
    )
