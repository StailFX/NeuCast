"""Paper-trading state machine for the 1-minute directional model (Phase B).

Phase B is **sim-only** by ADR-005 — no real orders are ever placed. This
module measures what would happen if we *did* trade on the predictor's
output, with realistic Binance Spot maker fees and explicit risk caps.
The output (a stream of :class:`PaperTrade` rows persisted to
``paper_trades``) drives:

* the live UI block on ``/highfreq`` ("paper P&L last 24h: -3.2 bps");
* the post-Tier-2 gate decision (Phase B graduates to Tier 3 only if
  cumulative paper P&L is positive after 30+ days, see ADR-005);
* threshold tuning (the ``entry_long_threshold`` / ``maker_fee_bps``
  defaults below are best guesses — once we have a few hundred trades
  we'll grid-search them on historical sims).

Why every piece is decoupled from data quantity
-----------------------------------------------

We're writing this BEFORE the trainer ships its first ``.cbm``. The code
below is pure logic + a state machine; it operates on
``(prob_up, microprice, calibrated)`` tuples that the runner produces.
At ramp-up, the runner sees ``has_model=False`` and never calls
:meth:`PaperTrader.on_bar_close` — the trader stays at zero state. When
the trainer lands, the runner starts feeding bars and the trader begins
emitting :class:`PaperTrade` rows without any code change here.

Trading semantics (sim-only)
----------------------------

* **Long/short symmetry.** Binance Spot doesn't allow shorting without
  margin, but for measuring *directional accuracy* we treat shorts as
  symbolic (compute P&L as if we sold high and bought back lower). This
  is documented prominently in the UI — it's not lying about what the
  model would do under margin.
* **Fixed-notional sizing.** Every entry uses ``max_qty_usd / microprice``
  base units (e.g. $100 / $77k ≈ 0.0013 BTC). Keeps P&L math
  interpretable across price regimes.
* **Time-stop only on first iteration.** Open at bar :math:`t`, close at
  bar :math:`t + H` where :math:`H = \\text{HORIZON\\_MIN}`. We do NOT
  exit on prob-flip mid-horizon — the trainer fits exactly the
  ``signal at t → return at t+H`` map, so flipping out early throws
  away the predictive content the model was fit on.
* **Realistic fees.** Binance Spot Standard tier with BNB is 0.075 % per
  side (7.5 bp). Round-trip cost ≈ 15 bp — meaning the model has to
  call moves of at least that magnitude correctly to be net-positive.
  This is the **bar** Tier 3 has to clear.

Risk caps (circuit breakers)
----------------------------

Three hard kill switches, all reset at UTC midnight:

1. **Max consecutive losses.** Five red trades in a row → halt. Catches
   regime shifts (the model was fit on 7d, market is now 8d in).
2. **Max daily loss.** Cumulative net P&L drops below ``-max_daily_loss_usd``
   → halt. Bounds worst-case in any 24-hour window.
3. **One position at a time.** Doubles as a position cap; a runaway loop
   can never accumulate exposure.

When halted, :meth:`on_bar_close` returns ``None`` for any new entry but
will still close an open position on time-stop (we never strand
positions in the middle of a bar).
"""
from __future__ import annotations

import hashlib
import logging
import math
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal, Optional

import numpy as np

from app.highfreq.fee_policy import (
    FeePolicy,
    default_fee_policy,
    get_fee_policy,
)

logger = logging.getLogger(__name__)

_BOOL_TYPES = (bool, np.bool_)
_HALT_PRIORITY: tuple[str, ...] = (
    "manual_kill_switch",
    "loss_streak",
    "daily_loss",
    "anti_skill",
    "event",
)


def _ensure_utc(ts: datetime) -> datetime:
    if ts.tzinfo is None:
        return ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc)


def _parse_iso_utc(raw: Any, *, field_name: str) -> datetime:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{field_name} must be a non-empty ISO-8601 timestamp string")
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"{field_name} invalid ISO-8601 timestamp: {raw!r}") from exc
    return _ensure_utc(dt)


def _require_finite_float(raw: Any, *, field_name: str, positive: bool = False, non_negative: bool = False) -> float:
    if isinstance(raw, _BOOL_TYPES) or not isinstance(raw, (int, float, np.integer, np.floating)):
        raise ValueError(f"{field_name} must be a finite number, got {raw!r}")
    val = float(raw)
    if not math.isfinite(val):
        raise ValueError(f"{field_name} must be finite, got {raw!r}")
    if positive and val <= 0.0:
        raise ValueError(f"{field_name} must be positive, got {val!r}")
    if non_negative and val < 0.0:
        raise ValueError(f"{field_name} must be non-negative, got {val!r}")
    return val


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in value)


def _require_non_negative_int(raw: Any, *, field_name: str) -> int:
    if isinstance(raw, _BOOL_TYPES) or not isinstance(raw, (int, np.integer)) or int(raw) < 0:
        raise ValueError(f"{field_name} must be a non-negative integer, got {raw!r}")
    return int(raw)


# ────────────────────────────────────────────────────────────────────────────
# Configuration constants
# ────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class PaperTraderConfig:
    """Tunable knobs for the paper trader.

    Defaults are chosen to be **conservative** — better to under-trade
    than to inflate paper P&L with optimistic fee assumptions. All
    fields will be tuned via grid-search after Tier 2 unlocks.
    """

    #: Open long if ``prob_up >= entry_long_threshold``.
    entry_long_threshold: float = 0.55

    #: Open short if ``prob_up <= entry_short_threshold``.
    entry_short_threshold: float = 0.45

    #: Forecast horizon in minutes (must match
    #: :data:`feature_pipeline.HORIZON_MIN`). Time-stop fires after this
    #: many minutes from entry.
    horizon_minutes: int = 1

    #: Per-trade notional in USD. $100 keeps round-trip fee at $0.15
    #: even at 7.5 bp/side — comfortably below micro-noise on a fast
    #: dev VPS where every cent of latency would otherwise eat the edge.
    #:
    #: This is the BASE notional. When ``vol_adjusted_sizing`` is enabled
    #: (default, see below), the actual per-trade qty scales by
    #: ``target_vol_bps / realized_vol_bps`` so position size shrinks
    #: in volatile regimes and expands in calm ones — Sharpe-improving
    #: on most strategies, including ours.
    max_qty_usd: float = 100.0

    #: Enable inverse-volatility scaling of position size. When True,
    #: ``compute_qty_for_notional`` uses the most recent
    #: ``microprice_high_low_bps`` of the bar as the realized-vol proxy
    #: and scales notional by ``target_vol_bps / realized_vol_bps``,
    #: clipped to ``[vol_scale_min, vol_scale_max]``.
    vol_adjusted_sizing: bool = True

    #: Target intra-bar volatility (in bps of microprice). Trades sized
    #: so that ``qty × realized_vol == target_vol_bps × max_qty_usd /
    #: 1e4``. 5 bps ≈ $39 on BTC at $77k — a typical 1-minute high-low
    #: range during normal market hours.
    target_vol_bps: float = 5.0

    #: Hard clip on the volatility-adjustment factor. Without this, a
    #: dead-flat bar with realized_vol_bps → 0 would produce infinite
    #: notional (and a runaway trade). 0.25× → 4× spans most regimes.
    vol_scale_min: float = 0.25
    vol_scale_max: float = 4.0

    #: Maker fee per side in basis points. ``None`` resolves from
    #: ``fee_policy_id`` or :func:`app.highfreq.fee_policy.default_fee_policy`
    #: (7.5 bp for spot, 2.0 bp for futures).
    maker_fee_bps_per_side: float = None  # type: ignore[assignment]

    #: Trading venue (release S phase 3). ``"spot"`` = Binance Spot
    #: (default, preserves backward compat); ``"futures"`` = Binance
    #: USDM Perpetual Futures.
    venue: str = "spot"

    #: Optional named :class:`~app.highfreq.fee_policy.FeePolicy` id
    #: (e.g. ``"binance_spot_vip5"``). When supplied, synchronises
    #: ``maker_fee_bps_per_side`` with the canonical policy registry.
    fee_policy_id: Optional[str] = None

    #: Refuse to open new positions when the model isn't statistically
    #: calibrated (``dir_acc_ci_low <= 0.5``). UX wise this is the
    #: difference between "model is making suggestions" and "model is
    #: making suggestions backed by a positive bootstrap CI". An
    #: overridable knob in case we want to backtest the uncalibrated
    #: regime separately.
    require_calibrated: bool = True

    def __post_init__(self) -> None:  # noqa: D401
        """Validate ``venue`` / ``fee_policy_id`` and auto-tune
        ``maker_fee_bps_per_side`` from :mod:`app.highfreq.fee_policy`
        when the caller hasn't passed an explicit override.
        """
        if self.venue not in ("spot", "futures"):
            raise ValueError(
                f"venue must be 'spot' or 'futures', got {self.venue!r}"
            )
        policy: FeePolicy
        if self.fee_policy_id is not None:
            policy = get_fee_policy(self.fee_policy_id)
            if policy.venue != self.venue and policy.policy_id != "frictionless_reference":
                raise ValueError(
                    f"fee_policy_id={self.fee_policy_id!r} targets venue "
                    f"{policy.venue!r}, incompatible with venue={self.venue!r}"
                )
        else:
            policy = default_fee_policy(self.venue)

        if self.maker_fee_bps_per_side is None:
            fee_val = float(policy.maker_fee_bps)
        else:
            if isinstance(self.maker_fee_bps_per_side, (bool, np.bool_)):
                raise ValueError(
                    f"maker_fee_bps_per_side must be numeric, got bool {self.maker_fee_bps_per_side!r}"
                )
            try:
                fee_val = float(self.maker_fee_bps_per_side)
            except (TypeError, ValueError) as exc:
                raise ValueError(
                    f"maker_fee_bps_per_side must be numeric, got {self.maker_fee_bps_per_side!r}"
                ) from exc
            if not math.isfinite(fee_val):
                raise ValueError(
                    f"maker_fee_bps_per_side must be finite, got {self.maker_fee_bps_per_side!r}"
                )

        if fee_val < 0.0:
            raise ValueError(
                f"maker_fee_bps_per_side={fee_val!r} is negative (rebate); PaperTrader "
                "does not model negative maker rebates (fee_per_side floors negative fees "
                "at 0.0). Use app.highfreq.fee_tiers or app.highfreq.execution_simulator "
                "for rebate analysis."
            )
        object.__setattr__(self, "maker_fee_bps_per_side", fee_val)

    def fee_policy(self) -> FeePolicy:
        """Return the active versioned :class:`FeePolicy` for this config."""
        if self.fee_policy_id is not None:
            base = get_fee_policy(self.fee_policy_id)
            if self.maker_fee_bps_per_side == base.maker_fee_bps and base.venue == self.venue:
                return base
            if self.maker_fee_bps_per_side == base.maker_fee_bps:
                return FeePolicy(
                    policy_id=base.policy_id,
                    venue=self.venue,  # type: ignore[arg-type]
                    maker_fee_bps=float(base.maker_fee_bps),
                    taker_fee_bps=float(base.taker_fee_bps),
                    version=base.version,
                    description=base.description,
                    is_historical_assumption=base.is_historical_assumption,
                )
            return FeePolicy(
                policy_id=f"{base.policy_id}_override",
                venue=self.venue,  # type: ignore[arg-type]
                maker_fee_bps=float(self.maker_fee_bps_per_side),
                taker_fee_bps=float(base.taker_fee_bps),
                description=f"Custom maker override on {base.policy_id}.",
            )
        base = default_fee_policy(self.venue)
        if self.maker_fee_bps_per_side == base.maker_fee_bps:
            return base
        return FeePolicy(
            policy_id=f"custom_{self.venue}",
            venue=self.venue,  # type: ignore[arg-type]
            maker_fee_bps=float(self.maker_fee_bps_per_side),
            taker_fee_bps=float(base.taker_fee_bps),
            description=f"Custom maker override on default {self.venue} policy.",
        )


@dataclass(frozen=True)
class RiskCaps:
    """Hard kill-switches resettable only at UTC midnight."""

    #: Halt after this many consecutive losing trades.
    max_consecutive_losses: int = 5

    #: Halt when cumulative daily net P&L drops below ``-max_daily_loss_usd``.
    max_daily_loss_usd: float = 5.0


# ────────────────────────────────────────────────────────────────────────────
# Pure-function helpers (testable in isolation)
# ────────────────────────────────────────────────────────────────────────────


def fee_per_side(qty: float, price: float, maker_fee_bps: float) -> float:
    """Maker fee for one fill, in USD.

    ``qty * price`` is the notional; we charge ``maker_fee_bps / 10_000``
    of that. Returns ``0.0`` if any input is non-positive — defensive,
    matches the predictor's NaN-scrub philosophy.
    """
    if qty <= 0 or price <= 0 or maker_fee_bps < 0:
        return 0.0
    return qty * price * (maker_fee_bps / 1e4)


def compute_qty_for_notional(notional_usd: float, price: float) -> float:
    """``notional_usd / price``, with safety on bad price input."""
    if price <= 0 or notional_usd <= 0:
        return 0.0
    return notional_usd / price


def vol_adjusted_notional(
    *,
    base_notional_usd: float,
    realized_vol_bps: float,
    target_vol_bps: float,
    scale_min: float,
    scale_max: float,
) -> float:
    """Inverse-volatility scaling of notional.

    Returns ``base_notional_usd * scale``, where
    ``scale = clip(target_vol_bps / realized_vol_bps, [scale_min, scale_max])``.

    Calm bar (realized < target) → scale > 1 → bigger notional.
    Volatile bar (realized > target) → scale < 1 → smaller notional.
    Clip prevents both blow-ups (realized ≈ 0 → infinite scale) and
    over-shrinking (realized >> target → near-zero trades that get
    eaten by fees).

    Pure function — testable without a trader instance.
    """
    if base_notional_usd <= 0 or target_vol_bps <= 0:
        return 0.0
    if realized_vol_bps <= 0:
        # Dead bar — fall back to base notional rather than divide-by-zero.
        # Conservative choice: don't trade an unusual signal aggressively.
        return float(base_notional_usd)
    raw_scale = target_vol_bps / realized_vol_bps
    scale = max(scale_min, min(scale_max, raw_scale))
    return float(base_notional_usd) * scale


def compute_pnl(
    side: Literal["long", "short"],
    entry_price: float,
    exit_price: float,
    qty: float,
    maker_fee_bps_per_side: float,
) -> tuple[float, float]:
    """Net P&L for a closed paper trade.

    Returns ``(net_pnl_usd, pnl_bps)`` where:

    * ``net_pnl_usd`` is gross P&L (price move × qty, sign-corrected for
      side) minus both legs' maker fees;
    * ``pnl_bps`` normalises by the entry notional so trades across
      different price regimes are comparable. Equivalently the
      "post-fee return on the position over the bar".
    """
    if entry_price <= 0 or exit_price <= 0 or qty <= 0:
        return 0.0, 0.0

    if side == "long":
        gross_pnl_usd = qty * (exit_price - entry_price)
    elif side == "short":
        gross_pnl_usd = qty * (entry_price - exit_price)
    else:  # pragma: no cover — Literal type prevents this at type-check
        raise ValueError(f"unknown side: {side!r}")

    fee_entry = fee_per_side(qty, entry_price, maker_fee_bps_per_side)
    fee_exit = fee_per_side(qty, exit_price, maker_fee_bps_per_side)
    net_pnl_usd = gross_pnl_usd - fee_entry - fee_exit

    pnl_bps = (net_pnl_usd / (qty * entry_price)) * 1e4
    return net_pnl_usd, pnl_bps


def decide_entry_side(
    prob_up: float, config: PaperTraderConfig,
) -> Optional[Literal["long", "short"]]:
    """Pure decision: which side (if any) does this signal call for?

    * ``prob_up >= entry_long_threshold`` → ``"long"``
    * ``prob_up <= entry_short_threshold`` → ``"short"``
    * else → ``None`` (skip this bar; the model is not confident enough
      either way to overcome 15 bp of round-trip fees).

    The thresholds being symmetric around 0.5 by default
    (``0.45 / 0.55``) reflects that we have no prior on which direction
    the model will be more accurate at — a single bias term applied
    here would silently bake one in.
    """
    if (
        isinstance(prob_up, _BOOL_TYPES)
        or not isinstance(prob_up, (int, float, np.integer, np.floating))
    ):
        return None
    p = float(prob_up)
    if not math.isfinite(p) or not (0.0 <= p <= 1.0):
        return None  # garbage input; bail
    if p >= config.entry_long_threshold:
        return "long"
    if p <= config.entry_short_threshold:
        return "short"
    return None


# ────────────────────────────────────────────────────────────────────────────
# State objects
# ────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class PaperPosition:
    """Open paper position — one at a time; replaced on close."""

    symbol: str
    side: Literal["long", "short"]
    qty: float
    entry_ts: datetime
    entry_price: float
    entry_prob_up: float
    fee_paid_entry: float
    model_version: str          # e.g. mtime as ISO string

    def elapsed_minutes(self, now: datetime) -> float:
        """Minutes since entry — drives the time-stop check."""
        now_utc = _ensure_utc(now)
        entry_utc = _ensure_utc(self.entry_ts)
        return max(0.0, (now_utc - entry_utc).total_seconds() / 60.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "symbol": self.symbol,
            "side": self.side,
            "qty": float(self.qty),
            "entry_ts": _ensure_utc(self.entry_ts).isoformat(),
            "entry_price": float(self.entry_price),
            "entry_prob_up": float(self.entry_prob_up),
            "fee_paid_entry": float(self.fee_paid_entry),
            "model_version": self.model_version,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PaperPosition":
        if not isinstance(data, dict):
            raise ValueError("open_position must be a dict")
        sym = data.get("symbol")
        if not isinstance(sym, str) or not sym.strip() or _has_control_chars(sym):
            raise ValueError("open_position.symbol must be non-empty string without control chars")
        side = data.get("side")
        if side not in ("long", "short"):
            raise ValueError(f"open_position.side invalid: {side!r}")
        prob = _require_finite_float(data.get("entry_prob_up"), field_name="open_position.entry_prob_up")
        if not (0.0 <= prob <= 1.0):
            raise ValueError(f"open_position.entry_prob_up out of [0,1]: {prob!r}")
        mv = data.get("model_version")
        if not isinstance(mv, str) or not mv.strip() or _has_control_chars(mv):
            raise ValueError("open_position.model_version must be non-empty string without control chars")
        return cls(
            symbol=sym.strip().upper(),
            side=side,
            qty=_require_finite_float(data.get("qty"), field_name="open_position.qty", positive=True),
            entry_ts=_parse_iso_utc(data.get("entry_ts"), field_name="open_position.entry_ts"),
            entry_price=_require_finite_float(data.get("entry_price"), field_name="open_position.entry_price", positive=True),
            entry_prob_up=prob,
            fee_paid_entry=_require_finite_float(data.get("fee_paid_entry"), field_name="open_position.fee_paid_entry", non_negative=True),
            model_version=mv,
        )


ExitReason = Literal[
    "time_stop",        # most common; we held for `horizon_minutes`
    "halt_close",       # risk caps engaged after entry — close immediately
    # Future: "stop_loss" once we add price-based stops in Tier 3
]


@dataclass(frozen=True)
class PaperTrade:
    """Closed trade — one row destined for the ``paper_trades`` table.

    Designed to be JSON-serialisable for the ``/api/highfreq/paper_trades``
    endpoint and for direct insertion via :func:`asyncpg`. ``datetime``s
    are aware UTC (the schema uses ``TIMESTAMPTZ``).
    """

    symbol: str
    side: Literal["long", "short"]
    qty: float
    entry_ts: datetime
    entry_price: float
    entry_prob_up: float
    exit_ts: datetime
    exit_price: float
    exit_reason: ExitReason
    fee_paid_total_usd: float
    pnl_usd: float
    pnl_bps: float
    model_version: str

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        # Serialize datetimes for JSON; the DB writer keeps them aware.
        d["entry_ts"] = _ensure_utc(self.entry_ts).isoformat()
        d["exit_ts"] = _ensure_utc(self.exit_ts).isoformat()
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PaperTrade":
        if not isinstance(data, dict):
            raise ValueError("PaperTrade payload must be a dict")
        sym = data.get("symbol")
        if not isinstance(sym, str) or not sym.strip() or _has_control_chars(sym):
            raise ValueError("trade.symbol must be non-empty string without control chars")
        side = data.get("side")
        if side not in ("long", "short"):
            raise ValueError(f"trade.side invalid: {side!r}")
        reason = data.get("exit_reason")
        if reason not in ("time_stop", "halt_close"):
            raise ValueError(f"trade.exit_reason invalid: {reason!r}")
        entry_ts = _parse_iso_utc(data.get("entry_ts"), field_name="trade.entry_ts")
        exit_ts = _parse_iso_utc(data.get("exit_ts"), field_name="trade.exit_ts")
        if exit_ts < entry_ts:
            raise ValueError("trade.exit_ts precedes trade.entry_ts")
        prob = _require_finite_float(data.get("entry_prob_up"), field_name="trade.entry_prob_up")
        if not (0.0 <= prob <= 1.0):
            raise ValueError(f"trade.entry_prob_up out of [0,1]: {prob!r}")
        mv = data.get("model_version")
        if not isinstance(mv, str) or not mv.strip() or _has_control_chars(mv):
            raise ValueError("trade.model_version must be non-empty string without control chars")
        return cls(
            symbol=sym.strip().upper(),
            side=side,
            qty=_require_finite_float(data.get("qty"), field_name="trade.qty", positive=True),
            entry_ts=entry_ts,
            entry_price=_require_finite_float(data.get("entry_price"), field_name="trade.entry_price", positive=True),
            entry_prob_up=prob,
            exit_ts=exit_ts,
            exit_price=_require_finite_float(data.get("exit_price"), field_name="trade.exit_price", positive=True),
            exit_reason=reason,
            fee_paid_total_usd=_require_finite_float(data.get("fee_paid_total_usd"), field_name="trade.fee_paid_total_usd", non_negative=True),
            pnl_usd=_require_finite_float(data.get("pnl_usd"), field_name="trade.pnl_usd"),
            pnl_bps=_require_finite_float(data.get("pnl_bps"), field_name="trade.pnl_bps"),
            model_version=mv,
        )


def trade_idempotency_key(trade: PaperTrade) -> str:
    """Deterministic idempotency fingerprint for a closed :class:`PaperTrade`."""
    raw = "|".join([
        trade.symbol.upper(),
        trade.side,
        _ensure_utc(trade.entry_ts).isoformat(),
        _ensure_utc(trade.exit_ts).isoformat(),
        trade.exit_reason,
    ])
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


# ────────────────────────────────────────────────────────────────────────────
# State machine
# ────────────────────────────────────────────────────────────────────────────


class _NoOpReason(Enum):
    """Why ``on_bar_close`` did not open a new trade.

    Internal — the runner just sees ``None`` and moves on; this enum
    is used by :meth:`PaperTrader.last_no_op_reason` for the UI status
    block ("currently halted: max consecutive losses reached") so users
    aren't left wondering why the trader stopped.
    """

    OK_OPENED = "opened_new_position"
    OK_CLOSED = "closed_existing_position"
    SKIP_NOT_CALIBRATED = "skip_not_calibrated"
    SKIP_HALTED_DAILY_LOSS = "skip_halted_daily_loss"
    SKIP_HALTED_LOSS_STREAK = "skip_halted_loss_streak"
    SKIP_HALTED_MANUAL = "skip_halted_manual"
    SKIP_HALTED_ANTI_SKILL = "skip_halted_anti_skill"
    SKIP_HALTED_EVENT = "skip_halted_event"
    SKIP_NEUTRAL_SIGNAL = "skip_neutral_signal"
    SKIP_POSITION_OPEN = "skip_position_already_open"
    SKIP_BAD_PRICE = "skip_bad_microprice"
    SKIP_DUPLICATE_TICK = "skip_duplicate_tick"


@dataclass
class PaperTraderState:
    """Internal counters — exposed via :meth:`status` for the UI."""

    open_position: Optional[PaperPosition] = None
    closed_today: list[PaperTrade] = field(default_factory=list)
    daily_pnl_usd: float = 0.0
    consecutive_losses: int = 0
    active_halts: set[str] = field(default_factory=set)
    current_day_utc: Optional[datetime] = None  # midnight floor of "today"
    last_no_op: Optional[_NoOpReason] = None
    total_trades: int = 0  # lifetime, not reset daily
    last_processed_bar_ts: Optional[datetime] = None
    pending_trades: list[PaperTrade] = field(default_factory=list)

    @property
    def halted_reason(self) -> Optional[str]:
        """Highest-priority active halt reason (or ``None`` if trading is enabled)."""
        if not self.active_halts:
            return None
        for reason in _HALT_PRIORITY:
            if reason in self.active_halts:
                return reason
        return sorted(self.active_halts)[0]

    @halted_reason.setter
    def halted_reason(self, value: Optional[str]) -> None:
        if value is None:
            self.active_halts.clear()
            return
        if not isinstance(value, str) or not value.strip() or _has_control_chars(value):
            raise ValueError(f"halted_reason must be a non-empty string or None, got {value!r}")
        self.active_halts.add(value.strip())


class PaperTrader:
    """Stateful per-symbol paper trader.

    Drive it from the runner once per minute on bar close::

        trader = PaperTrader("BTCUSDT")
        # in the loop:
        trade = trader.on_bar_close(
            ts=bar_close_ts,
            microprice=close_microprice,
            prob_up=predictor_output,
            calibrated=predictor.is_calibrated(),
            model_version=str(predictor._weights_mtime or 0.0),
        )
        if trade is not None:
            await db_writer.write_paper_trade(trade)

    The trader writes nothing itself — it returns a :class:`PaperTrade`
    when a trade closes, and the caller decides where it goes (DB, log,
    in-memory test harness). This keeps the unit-testable surface free
    of I/O.
    """

    def __init__(
        self,
        symbol: str,
        *,
        config: PaperTraderConfig | None = None,
        risk_caps: RiskCaps | None = None,
    ) -> None:
        self.symbol = symbol.upper()
        self.config = config or PaperTraderConfig()
        self.risk_caps = risk_caps or RiskCaps()
        self.state = PaperTraderState()

    # ──────────────────────────────────────────────────────────────────
    # Public API
    # ──────────────────────────────────────────────────────────────────

    def set_halt(self, reason: str) -> None:
        """Engage a named halt without clobbering any other active halt."""
        if not isinstance(reason, str) or not reason.strip() or _has_control_chars(reason):
            raise ValueError(f"halt reason must be a non-empty string without control chars, got {reason!r}")
        self.state.active_halts.add(reason.strip())

    def clear_halt(self, reason: str) -> None:
        """Clear ONLY ``reason`` from active halts, preserving all other halts."""
        if not isinstance(reason, str) or not reason.strip():
            return
        self.state.active_halts.discard(reason.strip())

    def activate_kill_switch(self) -> None:
        """Engage persistent manual kill switch (survives day rollover & restarts)."""
        self.set_halt("manual_kill_switch")

    def deactivate_kill_switch(self) -> None:
        """Disengage manual kill switch (does not clear loss_streak/daily_loss)."""
        self.clear_halt("manual_kill_switch")

    def stage_pending_trade(self, trade: PaperTrade) -> None:
        """Record a closed trade in the durable outbox (deduplicated by key)."""
        key = trade_idempotency_key(trade)
        if any(trade_idempotency_key(t) == key for t in self.state.pending_trades):
            return
        self.state.pending_trades.append(trade)

    def mark_trade_persisted(self, trade: PaperTrade) -> None:
        """Remove a DB-confirmed trade from the durable outbox."""
        key = trade_idempotency_key(trade)
        self.state.pending_trades = [
            t for t in self.state.pending_trades
            if trade_idempotency_key(t) != key
        ]

    def on_bar_close(
        self,
        *,
        ts: datetime,
        microprice: float,
        prob_up: float,
        calibrated: bool,
        model_version: str = "unknown",
        realized_vol_bps: Optional[float] = None,
    ) -> Optional[PaperTrade]:
        """Process one minute-bar close.

        ``realized_vol_bps`` (e.g. the bar's ``microprice_high_low_bps``
        feature) drives inverse-volatility position sizing when
        ``config.vol_adjusted_sizing`` is True. ``None`` (the default)
        falls back to fixed-notional sizing — preserves the old
        behaviour for callers that don't have the feature row handy.

        Returns a :class:`PaperTrade` row IF a position closed on this
        call (caller persists it). ``None`` otherwise — including when
        a new position was opened (we don't generate a trade row until
        it closes).
        """
        ts_utc = _ensure_utc(ts)

        # 0. Strict bar-timestamp idempotency (F13 / NC-010): replaying the
        #    same bar or an older bar after a restart MUST NEVER open a second
        #    position, double-close, or mutate counters.
        if (
            self.state.last_processed_bar_ts is not None
            and ts_utc <= _ensure_utc(self.state.last_processed_bar_ts)
        ):
            self.state.last_no_op = _NoOpReason.SKIP_DUPLICATE_TICK
            return None

        # 1. UTC-midnight rollover — reset daily counters and un-halt
        #    if the only halt cause was a daily-loss cap.
        self._maybe_rollover_day(ts_utc)

        # 2. If we have an open position, check time-stop first. We want
        #    to exit even when halted (cleaner state) — but won't open
        #    a new one this call. Never fabricate an exit on invalid price.
        closed: Optional[PaperTrade] = None
        price_valid = isinstance(microprice, (int, float, np.integer, np.floating)) and not isinstance(microprice, _BOOL_TYPES) and math.isfinite(float(microprice)) and float(microprice) > 0.0
        if self.state.open_position is not None:
            elapsed = self.state.open_position.elapsed_minutes(ts_utc)
            if elapsed >= self.config.horizon_minutes:
                if not price_valid:
                    self.state.last_no_op = _NoOpReason.SKIP_BAD_PRICE
                    self.state.last_processed_bar_ts = ts_utc
                    return None
                closed = self._close_position(
                    ts=ts_utc, exit_price=float(microprice), reason="time_stop",
                )
                self.state.last_no_op = _NoOpReason.OK_CLOSED

        self.state.last_processed_bar_ts = ts_utc

        # 3. Halted? Don't open new positions but DO emit the close above.
        halt_reason = self.state.halted_reason
        if halt_reason is not None:
            if closed is None:
                if halt_reason == "manual_kill_switch":
                    self.state.last_no_op = _NoOpReason.SKIP_HALTED_MANUAL
                elif halt_reason == "loss_streak":
                    self.state.last_no_op = _NoOpReason.SKIP_HALTED_LOSS_STREAK
                elif halt_reason == "anti_skill":
                    self.state.last_no_op = _NoOpReason.SKIP_HALTED_ANTI_SKILL
                elif halt_reason == "event":
                    self.state.last_no_op = _NoOpReason.SKIP_HALTED_EVENT
                else:
                    self.state.last_no_op = _NoOpReason.SKIP_HALTED_DAILY_LOSS
            return closed

        # 4. Don't open if we already have a (non-time-stopped) position.
        if self.state.open_position is not None:
            if closed is None:
                self.state.last_no_op = _NoOpReason.SKIP_POSITION_OPEN
            return closed

        # 5. Calibration gate.
        if self.config.require_calibrated and not calibrated:
            if closed is None:
                self.state.last_no_op = _NoOpReason.SKIP_NOT_CALIBRATED
            return closed

        # 6. Bad price → bail. asyncpg gives us aware timestamps and
        #    floats; if microprice is 0 / NaN something upstream is
        #    broken and we should not pretend to open a trade.
        if not price_valid:
            if closed is None:
                self.state.last_no_op = _NoOpReason.SKIP_BAD_PRICE
            return closed

        # 7. Entry decision.
        side = decide_entry_side(prob_up, self.config)
        if side is None:
            if closed is None:
                self.state.last_no_op = _NoOpReason.SKIP_NEUTRAL_SIGNAL
            return closed

        self._open_position(
            ts=ts_utc,
            entry_price=float(microprice),
            entry_prob_up=prob_up,
            side=side,
            model_version=model_version,
            realized_vol_bps=realized_vol_bps,
        )
        if closed is None:
            self.state.last_no_op = _NoOpReason.OK_OPENED
        return closed

    def status(self) -> dict[str, Any]:
        """JSON-friendly snapshot for the UI / endpoint.

        Reports current position, today's stats, and any active halt —
        designed to be polled at the same 2-second cadence as
        ``/api/highfreq/status``.
        """
        op = self.state.open_position
        return {
            "symbol": self.symbol,
            "open_position": (
                {
                    "side": op.side,
                    "qty": op.qty,
                    "entry_ts": _ensure_utc(op.entry_ts).isoformat(),
                    "entry_price": op.entry_price,
                    "entry_prob_up": op.entry_prob_up,
                    "model_version": op.model_version,
                }
                if op is not None
                else None
            ),
            "halted": self.state.halted_reason is not None,
            "halted_reason": self.state.halted_reason,
            "active_halts": sorted(self.state.active_halts),
            "daily_pnl_usd": round(self.state.daily_pnl_usd, 4),
            "consecutive_losses": self.state.consecutive_losses,
            "trades_today": len(self.state.closed_today),
            "total_trades": self.state.total_trades,
            "pending_trades": len(self.state.pending_trades),
            "current_day_utc": (
                self.state.current_day_utc.isoformat()
                if self.state.current_day_utc is not None
                else None
            ),
            "last_processed_bar_ts": (
                _ensure_utc(self.state.last_processed_bar_ts).isoformat()
                if self.state.last_processed_bar_ts is not None
                else None
            ),
            "last_no_op": (
                self.state.last_no_op.value
                if self.state.last_no_op is not None
                else None
            ),
        }

    def force_close(
        self, *, ts: datetime, microprice: float, reason: ExitReason = "halt_close",
    ) -> Optional[PaperTrade]:
        """Emergency close — used by runner shutdown to flatten before exit.

        Returns the closing :class:`PaperTrade` (or ``None`` if there
        was no open position or if ``microprice`` is missing/invalid —
        never fabricates an exit price). Does not touch the halt state.
        """
        if self.state.open_position is None:
            return None
        if (
            isinstance(microprice, _BOOL_TYPES)
            or not isinstance(microprice, (int, float, np.integer, np.floating))
            or not math.isfinite(float(microprice))
            or float(microprice) <= 0.0
        ):
            logger.warning(
                "PaperTrader[%s]: refusing force_close with invalid microprice=%r; "
                "keeping open_position intact for durable recovery",
                self.symbol, microprice,
            )
            return None
        ts_utc = _ensure_utc(ts)
        entry_utc = _ensure_utc(self.state.open_position.entry_ts)
        if ts_utc < entry_utc:
            raise ValueError(
                f"force_close ts ({ts_utc.isoformat()}) precedes entry_ts ({entry_utc.isoformat()})"
            )
        return self._close_position(ts=ts_utc, exit_price=float(microprice), reason=reason)

    def to_state_dict(self) -> dict[str, Any]:
        """Serialize complete durable trader state into a plain JSON-safe dict."""
        return {
            "symbol": self.symbol,
            "venue": self.config.venue,
            "horizon_minutes": int(self.config.horizon_minutes),
            "open_position": (
                self.state.open_position.to_dict()
                if self.state.open_position is not None
                else None
            ),
            "closed_today": [t.to_dict() for t in self.state.closed_today],
            "daily_pnl_usd": float(self.state.daily_pnl_usd),
            "consecutive_losses": int(self.state.consecutive_losses),
            "active_halts": sorted(self.state.active_halts),
            "current_day_utc": (
                _ensure_utc(self.state.current_day_utc).isoformat()
                if self.state.current_day_utc is not None
                else None
            ),
            "last_no_op": (
                self.state.last_no_op.value
                if self.state.last_no_op is not None
                else None
            ),
            "total_trades": int(self.state.total_trades),
            "last_processed_bar_ts": (
                _ensure_utc(self.state.last_processed_bar_ts).isoformat()
                if self.state.last_processed_bar_ts is not None
                else None
            ),
            "pending_trades": [t.to_dict() for t in self.state.pending_trades],
        }

    def load_state_dict(self, data: dict[str, Any]) -> None:
        """Validate and restore durable state atomically (fail-closed on mismatch)."""
        if not isinstance(data, dict):
            raise ValueError("state payload must be a dict")
        required_keys = {
            "symbol",
            "venue",
            "horizon_minutes",
            "open_position",
            "closed_today",
            "daily_pnl_usd",
            "consecutive_losses",
            "active_halts",
            "current_day_utc",
            "last_no_op",
            "total_trades",
            "last_processed_bar_ts",
            "pending_trades",
        }
        missing_keys = sorted(required_keys - set(data.keys()))
        if missing_keys:
            raise ValueError(f"state payload missing required keys: {missing_keys!r}")
        sym = data["symbol"]
        if not isinstance(sym, str) or sym.strip().upper() != self.symbol:
            raise ValueError(
                f"state symbol mismatch: expected {self.symbol!r}, got {sym!r}"
            )
        venue = data["venue"]
        if venue != self.config.venue:
            raise ValueError(
                f"state venue mismatch: expected {self.config.venue!r}, got {venue!r}"
            )
        hz = data["horizon_minutes"]
        if isinstance(hz, _BOOL_TYPES) or not isinstance(hz, (int, np.integer)) or int(hz) != self.config.horizon_minutes:
            raise ValueError(
                f"state horizon_minutes mismatch: expected {self.config.horizon_minutes!r}, got {hz!r}"
            )

        raw_pos = data["open_position"]
        open_pos = PaperPosition.from_dict(raw_pos) if raw_pos is not None else None
        if open_pos is not None and open_pos.symbol != self.symbol:
            raise ValueError(
                f"open_position symbol ({open_pos.symbol!r}) != trader symbol ({self.symbol!r})"
            )

        raw_closed = data["closed_today"]
        if not isinstance(raw_closed, list):
            raise ValueError("closed_today must be a list")
        closed_today = [PaperTrade.from_dict(item) for item in raw_closed]
        closed_keys: set[str] = set()
        for tr in closed_today:
            if tr.symbol != self.symbol:
                raise ValueError(f"closed_today trade symbol ({tr.symbol!r}) != {self.symbol!r}")
            tk = trade_idempotency_key(tr)
            if tk in closed_keys:
                raise ValueError(f"closed_today contains duplicate trade key: {tk}")
            closed_keys.add(tk)

        raw_pending = data["pending_trades"]
        if not isinstance(raw_pending, list):
            raise ValueError("pending_trades must be a list")
        pending_trades = [PaperTrade.from_dict(item) for item in raw_pending]
        pending_keys: set[str] = set()
        for tr in pending_trades:
            if tr.symbol != self.symbol:
                raise ValueError(f"pending_trades trade symbol ({tr.symbol!r}) != {self.symbol!r}")
            tk = trade_idempotency_key(tr)
            if tk in pending_keys:
                raise ValueError(f"pending_trades contains duplicate trade key: {tk}")
            pending_keys.add(tk)

        daily_pnl = _require_finite_float(data["daily_pnl_usd"], field_name="daily_pnl_usd")
        consec_losses = _require_non_negative_int(data["consecutive_losses"], field_name="consecutive_losses")
        total_trades = _require_non_negative_int(data["total_trades"], field_name="total_trades")
        if total_trades < len(closed_today):
            raise ValueError(
                f"total_trades ({total_trades}) cannot be less than len(closed_today) ({len(closed_today)})"
            )

        raw_halts = data["active_halts"]
        if not isinstance(raw_halts, list) or any(
            not isinstance(h, str) or not h.strip() or _has_control_chars(h)
            for h in raw_halts
        ):
            raise ValueError(f"active_halts must be a list of non-empty strings, got {raw_halts!r}")
        active_halts = {h.strip() for h in raw_halts}

        raw_day = data["current_day_utc"]
        current_day = _parse_iso_utc(raw_day, field_name="current_day_utc") if raw_day is not None else None
        raw_last_ts = data["last_processed_bar_ts"]
        last_bar_ts = _parse_iso_utc(raw_last_ts, field_name="last_processed_bar_ts") if raw_last_ts is not None else None

        raw_noop = data["last_no_op"]
        last_noop: Optional[_NoOpReason] = None
        if raw_noop is not None:
            if not isinstance(raw_noop, str):
                raise ValueError(f"last_no_op must be string or None, got {raw_noop!r}")
            try:
                last_noop = _NoOpReason(raw_noop)
            except ValueError as exc:
                raise ValueError(f"unknown last_no_op value: {raw_noop!r}") from exc

        self.state = PaperTraderState(
            open_position=open_pos,
            closed_today=closed_today,
            daily_pnl_usd=daily_pnl,
            consecutive_losses=consec_losses,
            active_halts=active_halts,
            current_day_utc=current_day,
            last_no_op=last_noop,
            total_trades=total_trades,
            last_processed_bar_ts=last_bar_ts,
            pending_trades=pending_trades,
        )
        self._maybe_engage_risk_caps()

    # ──────────────────────────────────────────────────────────────────
    # Internals
    # ──────────────────────────────────────────────────────────────────

    def _open_position(
        self,
        *,
        ts: datetime,
        entry_price: float,
        entry_prob_up: float,
        side: Literal["long", "short"],
        model_version: str,
        realized_vol_bps: Optional[float] = None,
    ) -> None:
        # Determine notional: vol-adjusted if enabled and we have a
        # realized-vol input, else fixed.
        if self.config.vol_adjusted_sizing and realized_vol_bps is not None:
            notional_usd = vol_adjusted_notional(
                base_notional_usd=self.config.max_qty_usd,
                realized_vol_bps=float(realized_vol_bps),
                target_vol_bps=self.config.target_vol_bps,
                scale_min=self.config.vol_scale_min,
                scale_max=self.config.vol_scale_max,
            )
        else:
            notional_usd = self.config.max_qty_usd

        qty = compute_qty_for_notional(notional_usd, entry_price)
        if qty <= 0:
            # Defensive — `microprice > 0` was checked but float rounding
            # could land here for crazy small prices.
            self.state.last_no_op = _NoOpReason.SKIP_BAD_PRICE
            return
        fee_entry = fee_per_side(qty, entry_price, self.config.maker_fee_bps_per_side)
        self.state.open_position = PaperPosition(
            symbol=self.symbol,
            side=side,
            qty=qty,
            entry_ts=ts,
            entry_price=entry_price,
            entry_prob_up=entry_prob_up,
            fee_paid_entry=fee_entry,
            model_version=model_version,
        )
        logger.info(
            "PaperTrader[%s]: opened %s @ %s (qty=%.6f, notional=$%.2f, "
            "vol_bps=%s, prob_up=%.3f, fee=%.4f)",
            self.symbol, side, entry_price, qty, notional_usd,
            f"{realized_vol_bps:.2f}" if realized_vol_bps is not None else "n/a",
            entry_prob_up, fee_entry,
        )

    def _close_position(
        self,
        *,
        ts: datetime,
        exit_price: float,
        reason: ExitReason,
    ) -> PaperTrade:
        op = self.state.open_position
        assert op is not None, "_close_position called with no open position"

        if exit_price <= 0:
            # Garbage exit price — don't pretend to compute P&L. Re-use
            # the entry price so the trade is recorded with zero gross
            # P&L and the operator sees the bad-data fingerprint.
            logger.warning(
                "PaperTrader[%s]: bad exit_price=%s, falling back to entry_price",
                self.symbol, exit_price,
            )
            exit_price = op.entry_price

        net_pnl_usd, pnl_bps = compute_pnl(
            side=op.side,
            entry_price=op.entry_price,
            exit_price=exit_price,
            qty=op.qty,
            maker_fee_bps_per_side=self.config.maker_fee_bps_per_side,
        )
        fee_exit = fee_per_side(op.qty, exit_price, self.config.maker_fee_bps_per_side)

        trade = PaperTrade(
            symbol=op.symbol,
            side=op.side,
            qty=op.qty,
            entry_ts=op.entry_ts,
            entry_price=op.entry_price,
            entry_prob_up=op.entry_prob_up,
            exit_ts=ts,
            exit_price=exit_price,
            exit_reason=reason,
            fee_paid_total_usd=op.fee_paid_entry + fee_exit,
            pnl_usd=net_pnl_usd,
            pnl_bps=pnl_bps,
            model_version=op.model_version,
        )

        # Update counters BEFORE clearing open_position so risk-cap
        # checks see consistent state.
        self.state.daily_pnl_usd += net_pnl_usd
        self.state.closed_today.append(trade)
        self.state.total_trades += 1

        if net_pnl_usd < 0:
            self.state.consecutive_losses += 1
        else:
            self.state.consecutive_losses = 0

        self._maybe_engage_risk_caps()

        self.state.open_position = None
        logger.info(
            "PaperTrader[%s]: closed %s reason=%s pnl_usd=%.4f pnl_bps=%.2f",
            self.symbol, op.side, reason, net_pnl_usd, pnl_bps,
        )
        return trade

    def _maybe_engage_risk_caps(self) -> None:
        """Evaluate kill switches; record all breached caps in ``active_halts``."""
        if self.state.consecutive_losses >= self.risk_caps.max_consecutive_losses:
            if "loss_streak" not in self.state.active_halts:
                self.state.active_halts.add("loss_streak")
                logger.warning(
                    "PaperTrader[%s]: HALTED on consecutive_losses=%d (cap=%d)",
                    self.symbol,
                    self.state.consecutive_losses,
                    self.risk_caps.max_consecutive_losses,
                )
        if self.state.daily_pnl_usd <= -self.risk_caps.max_daily_loss_usd:
            if "daily_loss" not in self.state.active_halts:
                self.state.active_halts.add("daily_loss")
                logger.warning(
                    "PaperTrader[%s]: HALTED on daily_pnl_usd=%.4f (cap=-%.2f)",
                    self.symbol,
                    self.state.daily_pnl_usd,
                    self.risk_caps.max_daily_loss_usd,
                )

    def _maybe_rollover_day(self, ts: datetime) -> None:
        """Reset daily counters when the UTC date changes.

        We compare ``ts.date()`` (UTC) to the previously-stored day; on
        change, zero the counters and clear ONLY ``daily_loss`` halt
        (``loss_streak`` and ``manual_kill_switch`` persist across days).
        """
        ts_utc = _ensure_utc(ts)
        midnight = ts_utc.replace(hour=0, minute=0, second=0, microsecond=0)

        if self.state.current_day_utc is None:
            self.state.current_day_utc = midnight
            return

        if midnight > _ensure_utc(self.state.current_day_utc):
            logger.info(
                "PaperTrader[%s]: day rollover %s → %s, resetting daily counters",
                self.symbol, self.state.current_day_utc, midnight,
            )
            self.state.current_day_utc = midnight
            self.state.daily_pnl_usd = 0.0
            self.state.closed_today = []
            # Loss-streak and manual kill switch persist; only daily-loss clears.
            self.state.active_halts.discard("daily_loss")
