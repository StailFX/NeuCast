"""Causal economic execution simulator & periodic portfolio risk metrics.

Addresses audit findings F10 (P0) and F16 (P1):

* **No time travel:** every entry and exit quote satisfies
  ``fill_ts >= decision_ts + decision_latency_ms``.
* **Explicit scenarios:** compares ``frictionless_reference`` vs
  ``realistic_taker`` vs ``conservative_maker`` on identical signals/quotes.
* **No double-counting of spread:** ``realistic_taker`` buys asks and sells
  bids with multi-level depth walking; ``extra_slippage_bps`` defaults to 0.
* **Honest partial-L2 maker limitation:** ``conservative_maker`` never assumes
  touch == guaranteed fill; it requires strict price trade-through during the
  fill window and carries an explicit ``maker_queue_caveat``.
* **Position & capital accounting:** Spot defaults to ``spot_long_flat``
  (hypothetical shorting requires explicit ``position_mode="synthetic_long_short"``);
  non-overlapping positions by default; unclosed end-of-stream entries are
  excluded from realized PnL rather than given fabricated exits.
* **Periodic risk metrics:** Sharpe and max drawdown are computed on a regular
  UTC period grid including all inactive (0.0-return) periods, anchored to
  ``initial_capital_usd``.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from typing import Any, Literal

import numpy as np
import pandas as pd

from app.highfreq.feature_pipeline import _to_utc_datetime
from app.highfreq.fee_policy import (
    FEE_POLICIES,
    FeePolicy,
    default_fee_policy,
)

MINUTES_PER_YEAR: int = 60 * 24 * 365

ExecutionMode = Literal[
    "frictionless_reference",
    "realistic_taker",
    "conservative_maker",
]
PositionMode = Literal["spot_long_flat", "synthetic_long_short"]

MAKER_QUEUE_CAVEAT: str = (
    "Partial top-N L2 snapshots cannot observe queue priority; conservative_maker "
    "requires strict price trade-through rather than touch=fill, but remains a "
    "bounded approximation rather than exchange matching-engine replay."
)


_BOOL_TYPES = (bool, np.bool_)


def _check_positive_int(name: str, value: object) -> int:
    if isinstance(value, _BOOL_TYPES) or not isinstance(value, (int, np.integer)) or int(value) < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _check_non_negative_int(name: str, value: object) -> int:
    if isinstance(value, _BOOL_TYPES) or not isinstance(value, (int, np.integer)) or int(value) < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return int(value)


def _check_finite_float(
    name: str, value: object, *, strictly_positive: bool = False, non_negative: bool = False,
) -> float:
    if isinstance(value, _BOOL_TYPES):
        raise ValueError(f"{name} must be numeric, got bool {value!r}")
    try:
        v = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be numeric, got {value!r}") from exc
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if strictly_positive and v <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    if non_negative and v < 0.0:
        raise ValueError(f"{name} must be >= 0, got {value!r}")
    return v


def _valid_positive_price(value: Any) -> float | None:
    if value is None or isinstance(value, _BOOL_TYPES):
        return None
    try:
        if pd.isna(value):
            return None
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if (math.isfinite(v) and v > 0.0) else None


def _has_bool_values(series: pd.Series) -> bool:
    if pd.api.types.is_bool_dtype(series):
        return True
    if series.dtype == object:
        return bool(series.map(lambda v: isinstance(v, _BOOL_TYPES)).any())
    return False


def _to_utc_ns(series: pd.Series) -> pd.Series:
    """Parse timestamps to UTC with guaranteed nanosecond resolution."""
    if len(series) == 0:
        return pd.Series(dtype="datetime64[ns, UTC]", index=series.index)
    return _to_utc_datetime(series).dt.as_unit("ns")


def _ts_to_utc_ns(value: Any) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if pd.isna(ts):
        return ts
    ts = ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")
    return ts.as_unit("ns")


# ────────────────────────────────────────────────────────────────────────────
# Periodic portfolio risk metrics (shared by backtest.py & execution_simulator)
# ────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class PeriodicRiskMetrics:
    """Portfolio risk & activity metrics computed over a regular UTC grid."""

    initial_capital_usd: float
    period_minutes: int
    n_total_periods: int
    n_active_periods: int
    activity_rate: float
    turnover_multiple: float
    sharpe_periodic_per_bar: float
    sharpe_periodic_annualised: float
    max_drawdown_capital_pct: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_periodic_risk_metrics(
    *,
    eval_start: pd.Timestamp | None,
    eval_end: pd.Timestamp | None,
    trade_ts: pd.Series | list[pd.Timestamp] | np.ndarray,
    trade_net_pnl_usd: pd.Series | list[float] | np.ndarray,
    total_traded_notional_usd: float,
    initial_capital_usd: float,
    period_minutes: int = 1,
) -> PeriodicRiskMetrics:
    """Compute honest periodic portfolio Sharpe, capital-anchored drawdown,
    activity rate, and turnover over the full evaluation timeline (including
    all inactive 0.0-return periods)."""
    cap = _check_finite_float(
        "initial_capital_usd", initial_capital_usd, strictly_positive=True,
    )
    pm = _check_positive_int("period_minutes", period_minutes)
    traded_notional = _check_finite_float(
        "total_traded_notional_usd", total_traded_notional_usd, non_negative=True,
    )

    pnl_series = pd.Series(list(trade_net_pnl_usd))
    if _has_bool_values(pnl_series):
        raise ValueError("trade_net_pnl_usd must contain numeric values, got bool")
    pnl_arr = pnl_series.to_numpy(dtype=float) if len(pnl_series) > 0 else np.array([], dtype=float)
    ts_list = list(trade_ts)
    if len(ts_list) != len(pnl_arr):
        raise ValueError(
            f"trade_ts ({len(ts_list)}) and trade_net_pnl_usd ({len(pnl_arr)}) "
            "must have equal length"
        )
    ts_series = (
        _to_utc_ns(pd.Series(ts_list))
        if len(pnl_arr) > 0
        else pd.Series(dtype="datetime64[ns, UTC]")
    )

    has_start = eval_start is not None and not pd.isna(eval_start)
    has_end = eval_end is not None and not pd.isna(eval_end)
    if (eval_start is not None and not has_start) or (eval_end is not None and not has_end):
        raise ValueError("eval_start and eval_end must not be NaT")

    valid_ts = ts_series.dropna()
    if not has_start and not has_end:
        if valid_ts.empty:
            return PeriodicRiskMetrics(
                initial_capital_usd=cap,
                period_minutes=pm,
                n_total_periods=0,
                n_active_periods=0,
                activity_rate=0.0,
                turnover_multiple=traded_notional / cap,
                sharpe_periodic_per_bar=float("nan"),
                sharpe_periodic_annualised=float("nan"),
                max_drawdown_capital_pct=0.0,
            )
        start_ts = valid_ts.min().as_unit("ns")
        end_ts = valid_ts.max().as_unit("ns")
    elif has_start and not has_end:
        start_ts = _ts_to_utc_ns(eval_start)
        end_ts = valid_ts.max().as_unit("ns") if not valid_ts.empty else start_ts
        if not valid_ts.empty:
            start_ts = min(start_ts, valid_ts.min().as_unit("ns"))
            end_ts = max(end_ts, start_ts)
    elif has_end and not has_start:
        end_ts = _ts_to_utc_ns(eval_end)
        start_ts = valid_ts.min().as_unit("ns") if not valid_ts.empty else end_ts
        if not valid_ts.empty:
            end_ts = max(end_ts, valid_ts.max().as_unit("ns"))
            start_ts = min(start_ts, end_ts)
    else:
        start_ts = _ts_to_utc_ns(eval_start)
        end_ts = _ts_to_utc_ns(eval_end)
        if start_ts > end_ts:
            raise ValueError(f"eval_start ({start_ts}) must be <= eval_end ({end_ts})")
        if not valid_ts.empty:
            start_ts = min(start_ts, valid_ts.min().as_unit("ns"))
            end_ts = max(end_ts, valid_ts.max().as_unit("ns"))

    freq = f"{pm}min"
    grid = pd.date_range(start_ts.floor(freq), end_ts.floor(freq), freq=freq, tz="UTC", unit="ns")
    n_total = len(grid)
    if n_total == 0:
        return PeriodicRiskMetrics(
            initial_capital_usd=cap,
            period_minutes=pm,
            n_total_periods=0,
            n_active_periods=0,
            activity_rate=0.0,
            turnover_multiple=traded_notional / cap,
            sharpe_periodic_per_bar=float("nan"),
            sharpe_periodic_annualised=float("nan"),
            max_drawdown_capital_pct=0.0,
        )

    if len(pnl_arr) > 0:
        floored = ts_series.dt.floor(freq)
        valid_mask = (~floored.isna()).to_numpy() & np.isfinite(pnl_arr)
        if valid_mask.any():
            grouped = (
                pd.Series(pnl_arr[valid_mask], index=floored.loc[valid_mask])
                .groupby(level=0)
                .sum()
            )
            period_pnl = grouped.reindex(grid, fill_value=0.0).astype(float)
            n_active = int(len(grouped.index.intersection(grid)))
        else:
            period_pnl = pd.Series(0.0, index=grid, dtype=float)
            n_active = 0
    else:
        period_pnl = pd.Series(0.0, index=grid, dtype=float)
        n_active = 0

    returns = period_pnl.to_numpy(dtype=float) / cap
    if len(returns) > 1:
        std_r = float(returns.std(ddof=1))
        if math.isfinite(std_r) and std_r > 0.0:
            sharpe_bar = float(returns.mean()) / std_r
            periods_per_year = MINUTES_PER_YEAR / float(pm)
            sharpe_ann = sharpe_bar * math.sqrt(periods_per_year)
        else:
            sharpe_bar = float("nan")
            sharpe_ann = float("nan")
    else:
        sharpe_bar = float("nan")
        sharpe_ann = float("nan")

    equity = cap + np.cumsum(period_pnl.to_numpy(dtype=float))
    full_eq = np.concatenate([[cap], equity])
    running_peak = np.maximum.accumulate(full_eq)
    dd = (full_eq - running_peak) / running_peak
    max_dd = float(dd.min())

    return PeriodicRiskMetrics(
        initial_capital_usd=cap,
        period_minutes=pm,
        n_total_periods=int(n_total),
        n_active_periods=n_active,
        activity_rate=float(n_active / n_total),
        turnover_multiple=float(traded_notional / cap),
        sharpe_periodic_per_bar=sharpe_bar,
        sharpe_periodic_annualised=sharpe_ann,
        max_drawdown_capital_pct=max_dd,
    )


# ────────────────────────────────────────────────────────────────────────────
# Execution configuration & report
# ────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class ExecutionConfig:
    """Parameters governing causal post-latency quote-based replay."""

    mode: ExecutionMode = "realistic_taker"
    position_mode: PositionMode = "spot_long_flat"
    fee_policy: FeePolicy = field(default_factory=lambda: default_fee_policy("spot"))
    initial_capital_usd: float = 10_000.0
    notional_per_trade_usd: float = 1_000.0
    confidence_threshold: float = 0.55
    horizon_seconds: int = 60
    decision_latency_ms: int = 250
    max_quote_staleness_ms: int = 5_000
    maker_timeout_ms: int = 15_000
    qty_step: float = 1e-5
    min_qty: float = 1e-5
    min_notional_usd: float = 10.0
    allow_partial_fills: bool = True
    extra_slippage_bps: float = 0.0
    allow_overlapping_positions: bool = False
    period_minutes: int = 1

    def __post_init__(self) -> None:
        if self.mode not in (
            "frictionless_reference",
            "realistic_taker",
            "conservative_maker",
        ):
            raise ValueError(f"unsupported mode: {self.mode!r}")
        if self.position_mode not in ("spot_long_flat", "synthetic_long_short"):
            raise ValueError(f"unsupported position_mode: {self.position_mode!r}")
        if not isinstance(self.fee_policy, FeePolicy):
            raise ValueError("fee_policy must be a FeePolicy instance")
        _check_finite_float(
            "initial_capital_usd", self.initial_capital_usd, strictly_positive=True,
        )
        _check_finite_float(
            "notional_per_trade_usd", self.notional_per_trade_usd, strictly_positive=True,
        )
        thr = _check_finite_float("confidence_threshold", self.confidence_threshold)
        if not (0.5 <= thr <= 1.0):
            raise ValueError(f"confidence_threshold must be in [0.5, 1.0], got {thr!r}")
        _check_positive_int("horizon_seconds", self.horizon_seconds)
        _check_non_negative_int("decision_latency_ms", self.decision_latency_ms)
        _check_positive_int("max_quote_staleness_ms", self.max_quote_staleness_ms)
        _check_positive_int("maker_timeout_ms", self.maker_timeout_ms)
        _check_finite_float("qty_step", self.qty_step, strictly_positive=True)
        _check_finite_float("min_qty", self.min_qty, non_negative=True)
        _check_finite_float("min_notional_usd", self.min_notional_usd, non_negative=True)
        slip = _check_finite_float("extra_slippage_bps", self.extra_slippage_bps, non_negative=True)
        if slip >= 10_000.0:
            raise ValueError(f"extra_slippage_bps must be < 10_000.0, got {slip!r}")
        _check_positive_int("period_minutes", self.period_minutes)


@dataclass
class ExecutionReport:
    """Summary of a causal economic execution simulation run."""

    mode: ExecutionMode
    position_mode: PositionMode
    is_synthetic_shorting: bool
    fee_policy_id: str
    fee_policy_version: str
    decision_latency_ms: int
    horizon_seconds: int
    initial_capital_usd: float
    final_capital_usd: float
    n_signals: int
    n_trades: int
    n_wins: int
    n_losses: int
    win_rate: float
    n_partial_fills: int
    n_unfilled_maker: int
    n_rejected_insufficient_liquidity: int
    n_rejected_min_size: int
    n_rejected_stale_quote: int
    n_skipped_short_disallowed: int
    n_skipped_position_open: int
    n_unclosed_positions: int
    gross_pnl_usd: float
    fees_usd: float
    net_pnl_usd: float
    avg_net_bps: float
    n_total_periods: int
    activity_rate: float
    turnover_multiple: float
    sharpe_periodic_per_bar: float
    sharpe_periodic_annualised: float
    max_drawdown_capital_pct: float
    maker_queue_caveat: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ────────────────────────────────────────────────────────────────────────────
# Quote book helpers
# ────────────────────────────────────────────────────────────────────────────


def _round_down_step(qty: float, step: float) -> float:
    if qty <= 0.0:
        return 0.0
    ratio = qty / step
    units = math.floor(ratio * (1.0 + 1e-12) + 1e-12)
    if units <= 0:
        return 0.0
    return float(Decimal(units) * Decimal(str(step)))


def _is_null_scalar(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, (list, tuple, np.ndarray)):
        return False
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _extract_book_levels(
    quote_row: pd.Series, *, side: Literal["buy", "sell"],
) -> list[tuple[float, float]]:
    """Return sorted ``[(price, qty), ...]`` for the crossed side of the book."""
    if side == "buy":
        p_col, q_col, top_p, top_q, opp_p = (
            "asks_price", "asks_qty", "ask_price", "ask_qty", "bid_price",
        )
    else:
        p_col, q_col, top_p, top_q, opp_p = (
            "bids_price", "bids_qty", "bid_price", "bid_qty", "ask_price",
        )

    prices_raw = quote_row.get(p_col)
    qtys_raw = quote_row.get(q_col)
    has_p = isinstance(prices_raw, (list, tuple, np.ndarray))
    has_q = isinstance(qtys_raw, (list, tuple, np.ndarray))
    if has_p or has_q:
        if not (has_p and has_q):
            raise ValueError(f"mismatched multi-level book columns ({p_col}/{q_col})")
        if len(prices_raw) != len(qtys_raw) or len(prices_raw) == 0:
            raise ValueError(f"malformed multi-level book arrays ({p_col}/{q_col})")
        opp_price = _check_finite_float(opp_p, quote_row[opp_p], strictly_positive=True)
        levels: list[tuple[float, float]] = []
        for p, q in zip(prices_raw, qtys_raw):
            pf = _check_finite_float(p_col, p, strictly_positive=True)
            qf = _check_finite_float(q_col, q, non_negative=True)
            if side == "buy" and pf < opp_price:
                raise ValueError("quotes contains crossed multi-level ask < bid_price")
            if side == "sell" and pf > opp_price:
                raise ValueError("quotes contains crossed multi-level bid > ask_price")
            if qf > 0.0:
                levels.append((pf, qf))
        levels.sort(key=lambda lv: lv[0], reverse=(side == "sell"))
        return levels

    if not _is_null_scalar(prices_raw) or not _is_null_scalar(qtys_raw):
        raise ValueError(f"malformed multi-level book values ({p_col}/{q_col})")

    pf = _check_finite_float(top_p, quote_row[top_p], strictly_positive=True)
    if top_q not in quote_row.index:
        qf = float("inf")
    else:
        raw_q = quote_row[top_q]
        if _is_null_scalar(raw_q):
            raise ValueError(f"quotes contains missing/NaN {top_q} value")
        qf = _check_finite_float(top_q, raw_q, non_negative=True)
    return [(pf, qf)] if qf > 0.0 else []


def _walk_order_book(
    levels: list[tuple[float, float]],
    *,
    requested_qty: float,
    qty_step: float,
    allow_partial_fills: bool,
    side: Literal["buy", "sell"],
    extra_slippage_bps: float,
) -> tuple[float, float]:
    """Walk sorted book levels and return ``(filled_qty, vwap_fill_price)``."""
    if requested_qty <= 0.0 or not levels:
        return 0.0, 0.0

    total_avail = math.fsum(q for _, q in levels)
    tol = max(1e-12, requested_qty * 1e-12)
    if total_avail + tol < requested_qty:
        if not allow_partial_fills:
            return 0.0, 0.0
        target = _round_down_step(total_avail, qty_step)
    else:
        target = requested_qty

    if target <= 0.0:
        return 0.0, 0.0

    remaining = target
    notional = 0.0
    filled = 0.0
    for price, avail in levels:
        take = min(remaining, avail)
        notional += take * price
        filled += take
        remaining -= take
        if remaining <= tol:
            break

    if filled <= 0.0:
        return 0.0, 0.0

    if not allow_partial_fills and filled + tol < requested_qty:
        return 0.0, 0.0

    vwap = notional / filled
    if abs(filled - target) <= tol:
        filled = target
    if extra_slippage_bps > 0.0:
        mult = 1.0 + (extra_slippage_bps / 1e4) if side == "buy" else 1.0 - (extra_slippage_bps / 1e4)
        vwap *= mult
    return float(filled), float(vwap)


def _validate_and_prepare_quotes(quotes: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    required = {"ts", "bid_price", "ask_price"}
    missing = required - set(quotes.columns)
    if missing:
        raise ValueError(f"quotes is missing required columns: {sorted(missing)}")
    if quotes.empty:
        return quotes.copy(), np.array([], dtype=np.int64)

    qdf = quotes.copy()
    if "symbol" in qdf.columns and qdf["symbol"].nunique(dropna=False) > 1:
        raise ValueError(
            f"quotes must contain a single symbol, got {sorted(map(str, qdf['symbol'].unique()))}"
        )

    qdf["ts"] = _to_utc_ns(qdf["ts"])
    if qdf["ts"].isna().any():
        raise ValueError("quotes contains invalid/NaT timestamps")

    if _has_bool_values(qdf["bid_price"]) or _has_bool_values(qdf["ask_price"]):
        raise ValueError("quotes contains boolean bid_price/ask_price values")

    bids = pd.to_numeric(qdf["bid_price"], errors="coerce")
    asks = pd.to_numeric(qdf["ask_price"], errors="coerce")
    if bids.isna().any() or asks.isna().any():
        raise ValueError("quotes contains non-numeric or missing bid_price/ask_price")
    bid_arr = bids.to_numpy(dtype=float)
    ask_arr = asks.to_numpy(dtype=float)
    if (
        not np.all(np.isfinite(bid_arr))
        or not np.all(np.isfinite(ask_arr))
        or np.any(bid_arr <= 0.0)
        or np.any(ask_arr <= 0.0)
    ):
        raise ValueError("quotes contains invalid non-positive or non-finite bid/ask prices")
    if np.any(bid_arr > ask_arr):
        raise ValueError("quotes contains crossed order book (bid_price > ask_price)")

    qdf = qdf.sort_values("ts", kind="mergesort").reset_index(drop=True)
    ts_ns = qdf["ts"].astype("int64").to_numpy()
    return qdf, ts_ns


def _empty_execution_ledger() -> pd.DataFrame:
    return pd.DataFrame(columns=[
        "window_close_ts",
        "decision_ts",
        "order_eligible_ts",
        "entry_fill_ts",
        "exit_decision_ts",
        "exit_order_eligible_ts",
        "exit_fill_ts",
        "direction",
        "proba",
        "requested_qty",
        "filled_qty",
        "fill_ratio",
        "is_partial_fill",
        "entry_role",
        "exit_role",
        "entry_fill_price",
        "exit_fill_price",
        "entry_fee_bps",
        "exit_fee_bps",
        "entry_notional_usd",
        "exit_notional_usd",
        "gross_pnl_usd",
        "fees_usd",
        "net_pnl_usd",
        "net_bps",
        "capital_after_usd",
    ])


# ────────────────────────────────────────────────────────────────────────────
# Core causal simulator
# ────────────────────────────────────────────────────────────────────────────


def simulate_execution(
    signals: pd.DataFrame,
    quotes: pd.DataFrame,
    *,
    config: ExecutionConfig | None = None,
) -> tuple[ExecutionReport, pd.DataFrame]:
    """Run deterministic causal execution replay over ``signals`` and ``quotes``."""
    cfg = config or ExecutionConfig()

    if "proba" not in signals.columns:
        raise ValueError("signals must contain 'proba' column")
    has_wc = "window_close_ts" in signals.columns
    has_bc = "bar_close_ts" in signals.columns
    has_dec = "decision_ts" in signals.columns
    has_min = "minute" in signals.columns
    if not (has_wc or has_bc or has_dec or has_min):
        raise ValueError(
            "signals must contain 'decision_ts', 'window_close_ts', 'bar_close_ts', or 'minute'"
        )

    qdf, quote_ts_ns = _validate_and_prepare_quotes(quotes)

    sdf = signals.copy()
    if "symbol" in sdf.columns and sdf["symbol"].nunique(dropna=False) > 1:
        raise ValueError(
            f"signals must contain a single symbol, got {sorted(map(str, sdf['symbol'].unique()))}"
        )
    if (
        not sdf.empty
        and not qdf.empty
        and "symbol" in sdf.columns
        and "symbol" in qdf.columns
    ):
        sig_sym = str(sdf["symbol"].iloc[0]).upper()
        q_sym = str(qdf["symbol"].iloc[0]).upper()
        if sig_sym != q_sym:
            raise ValueError(f"symbol mismatch between signals ({sig_sym}) and quotes ({q_sym})")

    if not sdf.empty:
        if has_wc or has_bc:
            wc_s = _to_utc_ns(sdf["window_close_ts"]) if has_wc else None
            bc_s = _to_utc_ns(sdf["bar_close_ts"]) if has_bc else None
            if wc_s is not None and wc_s.isna().any():
                raise ValueError("signals contains invalid/NaT timestamps in 'window_close_ts'")
            if bc_s is not None and bc_s.isna().any():
                raise ValueError("signals contains invalid/NaT timestamps in 'bar_close_ts'")
            if wc_s is not None and bc_s is not None and not wc_s.equals(bc_s):
                raise ValueError("signals 'window_close_ts' and 'bar_close_ts' disagree")
            window_close_s = wc_s if wc_s is not None else bc_s
            assert window_close_s is not None
            if has_dec:
                decision_s = _to_utc_ns(sdf["decision_ts"])
                if decision_s.isna().any():
                    raise ValueError("signals contains invalid/NaT timestamps in 'decision_ts'")
                if (decision_s < window_close_s).any():
                    raise ValueError(
                        "signals contains decision_ts < window_close_ts (causal lookahead)"
                    )
            else:
                decision_s = window_close_s
        elif has_min:
            min_s = _to_utc_ns(sdf["minute"])
            if min_s.isna().any():
                raise ValueError("signals contains invalid/NaT timestamps in 'minute'")
            window_close_s = min_s + pd.Timedelta(minutes=cfg.period_minutes)
            if has_dec:
                decision_s = _to_utc_ns(sdf["decision_ts"])
                if decision_s.isna().any():
                    raise ValueError("signals contains invalid/NaT timestamps in 'decision_ts'")
                if (decision_s < window_close_s).any():
                    raise ValueError(
                        "signals contains decision_ts < window_close_ts derived from "
                        "minute + period_minutes (causal lookahead)"
                    )
            else:
                decision_s = window_close_s
        else:
            decision_s = _to_utc_ns(sdf["decision_ts"])
            if decision_s.isna().any():
                raise ValueError("signals contains invalid/NaT timestamps in 'decision_ts'")
            window_close_s = decision_s

        sdf["_window_close_ts"] = window_close_s
        sdf["_decision_ts"] = decision_s
        sdf = sdf.sort_values("_decision_ts", kind="mergesort").reset_index(drop=True)

    latency_ns = cfg.decision_latency_ms * 1_000_000
    stale_ns = cfg.max_quote_staleness_ms * 1_000_000
    horizon_ns = cfg.horizon_seconds * 1_000_000_000
    maker_timeout_ns = cfg.maker_timeout_ms * 1_000_000

    n_partial = 0
    n_unfilled_maker = 0
    n_rej_liq = 0
    n_rej_min = 0
    n_rej_stale = 0
    n_skip_short = 0
    n_skip_open = 0
    n_unclosed = 0

    open_until_ns: int | None = None
    capital = float(cfg.initial_capital_usd)
    trades: list[dict[str, Any]] = []

    for _, srow in sdf.iterrows():
        raw_proba = srow["proba"]
        if isinstance(raw_proba, _BOOL_TYPES):
            raise ValueError(f"signals['proba'] must be numeric in [0, 1], got bool {raw_proba!r}")
        if raw_proba is None or (not isinstance(raw_proba, (list, tuple, np.ndarray)) and pd.isna(raw_proba)):
            continue
        proba = _check_finite_float("signals['proba']", raw_proba)
        if not (0.0 <= proba <= 1.0):
            raise ValueError(f"signals['proba'] must lie in [0, 1], got {proba!r}")
        if cfg.confidence_threshold == 0.5:
            if proba > 0.5:
                direction = 1
            elif proba < 0.5:
                direction = -1
            else:
                continue
        elif proba >= cfg.confidence_threshold:
            direction = 1
        elif proba <= 1.0 - cfg.confidence_threshold:
            direction = -1
        else:
            continue

        if direction == -1 and cfg.position_mode == "spot_long_flat":
            n_skip_short += 1
            continue

        window_close_ts: pd.Timestamp = srow["_window_close_ts"]
        decision_ts: pd.Timestamp = srow["_decision_ts"]
        decision_ns = int(decision_ts.as_unit("ns").value)
        if (
            not cfg.allow_overlapping_positions
            and open_until_ns is not None
            and decision_ns < open_until_ns
        ):
            n_skip_open += 1
            continue

        order_eligible_ns = decision_ns + latency_ns
        order_eligible_ts = pd.Timestamp(order_eligible_ns, tz="UTC")

        # Locate FIRST quote at or after order_eligible_ts (strict causality!).
        idx = int(np.searchsorted(quote_ts_ns, order_eligible_ns, side="left"))
        if idx >= len(quote_ts_ns) or (quote_ts_ns[idx] - order_eligible_ns) > stale_ns:
            n_rej_stale += 1
            continue

        entry_quote = qdf.iloc[idx]
        entry_side: Literal["buy", "sell"] = "buy" if direction == 1 else "sell"
        exit_side: Literal["buy", "sell"] = "sell" if direction == 1 else "buy"

        # Reference price for quantity sizing.
        if cfg.mode == "frictionless_reference":
            mp_val = _valid_positive_price(entry_quote.get("microprice"))
            ref_price = (
                mp_val
                if mp_val is not None
                else 0.5 * (float(entry_quote["bid_price"]) + float(entry_quote["ask_price"]))
            )
        elif cfg.mode == "conservative_maker":
            ref_price = float(entry_quote["bid_price"]) if entry_side == "buy" else float(entry_quote["ask_price"])
        else:
            ref_price = float(entry_quote["ask_price"]) if entry_side == "buy" else float(entry_quote["bid_price"])

        requested_qty = _round_down_step(cfg.notional_per_trade_usd / ref_price, cfg.qty_step)
        if requested_qty < cfg.min_qty or requested_qty * ref_price < cfg.min_notional_usd:
            n_rej_min += 1
            continue

        # Entry fill by mode.
        if cfg.mode == "frictionless_reference":
            entry_fill_ts = entry_quote["ts"]
            entry_fill_ns = int(quote_ts_ns[idx])
            filled_qty = requested_qty
            entry_fill_price = ref_price
            entry_role: Literal["maker", "taker"] = "taker"
            entry_fee_bps = 0.0
        elif cfg.mode == "realistic_taker":
            levels = _extract_book_levels(entry_quote, side=entry_side)
            filled_qty, entry_fill_price = _walk_order_book(
                levels,
                requested_qty=requested_qty,
                qty_step=cfg.qty_step,
                allow_partial_fills=cfg.allow_partial_fills,
                side=entry_side,
                extra_slippage_bps=cfg.extra_slippage_bps,
            )
            if filled_qty <= 0.0:
                n_rej_liq += 1
                continue
            if filled_qty < cfg.min_qty or filled_qty * entry_fill_price < cfg.min_notional_usd:
                n_rej_min += 1
                continue
            entry_fill_ts = entry_quote["ts"]
            entry_fill_ns = int(quote_ts_ns[idx])
            entry_role = "taker"
            entry_fee_bps = cfg.fee_policy.per_side_bps(role="taker")
        else:
            # conservative_maker: post limit at top-of-book; require strict
            # trade-through on a strictly later quote within maker_timeout_ms.
            limit_price = ref_price
            post_ts_ns = int(quote_ts_ns[idx])
            deadline_ns = post_ts_ns + maker_timeout_ns
            fill_idx: int | None = None
            scan_idx = idx + 1
            while scan_idx < len(quote_ts_ns) and quote_ts_ns[scan_idx] <= deadline_ns:
                if quote_ts_ns[scan_idx] <= post_ts_ns:
                    scan_idx += 1
                    continue
                scan_q = qdf.iloc[scan_idx]
                if entry_side == "buy" and float(scan_q["ask_price"]) < limit_price:
                    fill_idx = scan_idx
                    break
                if entry_side == "sell" and float(scan_q["bid_price"]) > limit_price:
                    fill_idx = scan_idx
                    break
                scan_idx += 1
            if fill_idx is None:
                n_unfilled_maker += 1
                if not cfg.allow_overlapping_positions:
                    open_until_ns = deadline_ns
                continue
            entry_fill_ts = qdf.iloc[fill_idx]["ts"]
            entry_fill_ns = int(quote_ts_ns[fill_idx])
            filled_qty = requested_qty
            entry_fill_price = limit_price
            entry_role = "maker"
            entry_fee_bps = cfg.fee_policy.per_side_bps(role="maker")

        # Exit decision & causal post-latency fill (no fabricated end-of-data or stale-gap exit!).
        exit_decision_ns = entry_fill_ns + horizon_ns
        exit_decision_ts = pd.Timestamp(exit_decision_ns, tz="UTC")
        exit_eligible_ns = exit_decision_ns + latency_ns
        exit_eligible_ts = pd.Timestamp(exit_eligible_ns, tz="UTC")

        exit_idx = int(np.searchsorted(quote_ts_ns, exit_eligible_ns, side="left"))
        if exit_idx >= len(quote_ts_ns) or (quote_ts_ns[exit_idx] - exit_eligible_ns) > stale_ns:
            n_unclosed += 1
            if not cfg.allow_overlapping_positions:
                open_until_ns = exit_eligible_ns + stale_ns
            continue

        exit_quote = qdf.iloc[exit_idx]
        exit_fill_ts = exit_quote["ts"]
        exit_fill_ns = int(quote_ts_ns[exit_idx])

        if cfg.mode == "frictionless_reference":
            exit_mp_val = _valid_positive_price(exit_quote.get("microprice"))
            exit_fill_price = (
                exit_mp_val
                if exit_mp_val is not None
                else 0.5 * (float(exit_quote["bid_price"]) + float(exit_quote["ask_price"]))
            )
            exit_role: Literal["maker", "taker"] = "taker"
            exit_fee_bps = 0.0
        else:
            # Time-stop exit crosses the spread as taker (guaranteed flatten within staleness window).
            rem_qty = filled_qty
            exit_notional_acc = 0.0
            cur_exit_idx = exit_idx
            last_consumed_ts_ns: int | None = None
            while (
                rem_qty > 1e-12
                and cur_exit_idx < len(quote_ts_ns)
                and (quote_ts_ns[cur_exit_idx] - exit_eligible_ns) <= stale_ns
            ):
                cur_ts_ns = int(quote_ts_ns[cur_exit_idx])
                if last_consumed_ts_ns is not None and cur_ts_ns <= last_consumed_ts_ns:
                    cur_exit_idx += 1
                    continue
                cur_q = qdf.iloc[cur_exit_idx]
                exit_levels = _extract_book_levels(cur_q, side=exit_side)
                got_q, got_p = _walk_order_book(
                    exit_levels,
                    requested_qty=rem_qty,
                    qty_step=cfg.qty_step,
                    allow_partial_fills=True,
                    side=exit_side,
                    extra_slippage_bps=cfg.extra_slippage_bps,
                )
                if got_q > 0.0:
                    exit_notional_acc += got_q * got_p
                    rem_qty -= got_q
                    exit_fill_ts = cur_q["ts"]
                    exit_fill_ns = cur_ts_ns
                    last_consumed_ts_ns = cur_ts_ns
                cur_exit_idx += 1
            if rem_qty > 1e-9:
                n_unclosed += 1
                if not cfg.allow_overlapping_positions:
                    open_until_ns = exit_eligible_ns + stale_ns
                continue
            exit_fill_price = exit_notional_acc / filled_qty
            exit_role = "taker"
            exit_fee_bps = cfg.fee_policy.per_side_bps(role="taker")

        fill_ratio = float(filled_qty / requested_qty)
        is_partial = fill_ratio < 1.0 - 1e-9
        if is_partial:
            n_partial += 1

        entry_notional = filled_qty * entry_fill_price
        exit_notional = filled_qty * exit_fill_price
        gross_pnl_usd = float(direction) * filled_qty * (exit_fill_price - entry_fill_price)
        fees_usd = (
            entry_notional * (entry_fee_bps / 1e4)
            + exit_notional * (exit_fee_bps / 1e4)
        )
        net_pnl_usd = gross_pnl_usd - fees_usd
        net_bps = (net_pnl_usd / entry_notional) * 1e4
        capital += net_pnl_usd

        if not cfg.allow_overlapping_positions:
            open_until_ns = exit_fill_ns

        trades.append({
            "window_close_ts": window_close_ts,
            "decision_ts": decision_ts,
            "order_eligible_ts": order_eligible_ts,
            "entry_fill_ts": entry_fill_ts,
            "exit_decision_ts": exit_decision_ts,
            "exit_order_eligible_ts": exit_eligible_ts,
            "exit_fill_ts": exit_fill_ts,
            "direction": int(direction),
            "proba": proba,
            "requested_qty": float(requested_qty),
            "filled_qty": float(filled_qty),
            "fill_ratio": fill_ratio,
            "is_partial_fill": is_partial,
            "entry_role": entry_role,
            "exit_role": exit_role,
            "entry_fill_price": float(entry_fill_price),
            "exit_fill_price": float(exit_fill_price),
            "entry_fee_bps": float(entry_fee_bps),
            "exit_fee_bps": float(exit_fee_bps),
            "entry_notional_usd": float(entry_notional),
            "exit_notional_usd": float(exit_notional),
            "gross_pnl_usd": float(gross_pnl_usd),
            "fees_usd": float(fees_usd),
            "net_pnl_usd": float(net_pnl_usd),
            "net_bps": float(net_bps),
            "capital_after_usd": float(capital),
        })

    ledger = pd.DataFrame(trades) if trades else _empty_execution_ledger()

    # Evaluation span covers the union of observed signals and quotes.
    span_starts = []
    span_ends = []
    if not sdf.empty:
        span_starts.append(sdf["_decision_ts"].min())
        span_ends.append(sdf["_decision_ts"].max())
    if not qdf.empty:
        span_starts.append(qdf["ts"].min())
        span_ends.append(qdf["ts"].max())
    eval_start = min(span_starts) if span_starts else None
    eval_end = max(span_ends) if span_ends else None

    total_notional = (
        float((ledger["entry_notional_usd"] + ledger["exit_notional_usd"]).sum())
        if not ledger.empty
        else 0.0
    )
    risk = compute_periodic_risk_metrics(
        eval_start=eval_start,
        eval_end=eval_end,
        trade_ts=ledger["exit_fill_ts"] if not ledger.empty else [],
        trade_net_pnl_usd=ledger["net_pnl_usd"] if not ledger.empty else [],
        total_traded_notional_usd=total_notional,
        initial_capital_usd=cfg.initial_capital_usd,
        period_minutes=cfg.period_minutes,
    )

    n_trades = int(len(ledger))
    n_wins = int((ledger["net_pnl_usd"] > 0.0).sum()) if n_trades else 0
    n_losses = int((ledger["net_pnl_usd"] <= 0.0).sum()) if n_trades else 0
    win_rate = float(n_wins / n_trades) if n_trades else float("nan")
    gross_total = float(ledger["gross_pnl_usd"].sum()) if n_trades else 0.0
    fees_total = float(ledger["fees_usd"].sum()) if n_trades else 0.0
    net_total = float(ledger["net_pnl_usd"].sum()) if n_trades else 0.0
    avg_net_bps = float(ledger["net_bps"].mean()) if n_trades else float("nan")

    report = ExecutionReport(
        mode=cfg.mode,
        position_mode=cfg.position_mode,
        is_synthetic_shorting=(cfg.position_mode == "synthetic_long_short"),
        fee_policy_id=cfg.fee_policy.policy_id,
        fee_policy_version=cfg.fee_policy.version,
        decision_latency_ms=cfg.decision_latency_ms,
        horizon_seconds=cfg.horizon_seconds,
        initial_capital_usd=cfg.initial_capital_usd,
        final_capital_usd=float(cfg.initial_capital_usd + net_total),
        n_signals=int(len(signals)),
        n_trades=n_trades,
        n_wins=n_wins,
        n_losses=n_losses,
        win_rate=win_rate,
        n_partial_fills=n_partial,
        n_unfilled_maker=n_unfilled_maker,
        n_rejected_insufficient_liquidity=n_rej_liq,
        n_rejected_min_size=n_rej_min,
        n_rejected_stale_quote=n_rej_stale,
        n_skipped_short_disallowed=n_skip_short,
        n_skipped_position_open=n_skip_open,
        n_unclosed_positions=n_unclosed,
        gross_pnl_usd=gross_total,
        fees_usd=fees_total,
        net_pnl_usd=net_total,
        avg_net_bps=avg_net_bps,
        n_total_periods=risk.n_total_periods,
        activity_rate=risk.activity_rate,
        turnover_multiple=risk.turnover_multiple,
        sharpe_periodic_per_bar=risk.sharpe_periodic_per_bar,
        sharpe_periodic_annualised=risk.sharpe_periodic_annualised,
        max_drawdown_capital_pct=risk.max_drawdown_capital_pct,
        maker_queue_caveat=(MAKER_QUEUE_CAVEAT if cfg.mode == "conservative_maker" else ""),
    )
    return report, ledger


def compare_execution_scenarios(
    signals: pd.DataFrame,
    quotes: pd.DataFrame,
    *,
    fee_policy: FeePolicy | None = None,
    position_mode: PositionMode = "spot_long_flat",
    initial_capital_usd: float = 10_000.0,
    notional_per_trade_usd: float = 1_000.0,
    confidence_threshold: float = 0.55,
    horizon_seconds: int = 60,
    decision_latency_ms: int = 250,
    max_quote_staleness_ms: int = 5_000,
    maker_timeout_ms: int = 15_000,
    qty_step: float = 1e-5,
    allow_partial_fills: bool = True,
    allow_overlapping_positions: bool = False,
    period_minutes: int = 1,
) -> dict[str, dict[str, Any]]:
    """Run frictionless_reference, realistic_taker, and conservative_maker side
    by side on the exact same signal and quote stream."""
    policy = fee_policy or default_fee_policy("spot")
    out: dict[str, dict[str, Any]] = {}
    for mode in ("frictionless_reference", "realistic_taker", "conservative_maker"):
        mode_policy = (
            FEE_POLICIES["frictionless_reference"]
            if mode == "frictionless_reference"
            else policy
        )
        cfg = ExecutionConfig(
            mode=mode,  # type: ignore[arg-type]
            position_mode=position_mode,
            fee_policy=mode_policy,
            initial_capital_usd=initial_capital_usd,
            notional_per_trade_usd=notional_per_trade_usd,
            confidence_threshold=confidence_threshold,
            horizon_seconds=horizon_seconds,
            decision_latency_ms=decision_latency_ms,
            max_quote_staleness_ms=max_quote_staleness_ms,
            maker_timeout_ms=maker_timeout_ms,
            qty_step=qty_step,
            allow_partial_fills=allow_partial_fills,
            allow_overlapping_positions=allow_overlapping_positions,
            period_minutes=period_minutes,
        )
        rep, _ = simulate_execution(signals, quotes, config=cfg)
        out[mode] = rep.to_dict()
    return out


def simulate_hysteresis_positions(
    proba: pd.Series | np.ndarray | list[float],
    next_return_bps: pd.Series | np.ndarray | list[float],
    *,
    bar_minutes: int = 1,
    enter_threshold: float = 0.56,
    exit_threshold: float = 0.48,
    fee_bps_per_side: float = 2.0,
    spread_bps_half: float = 0.0,
    allow_short: bool = True,
    notional_usd: float = 1_000.0,
    initial_capital_usd: float = 10_000.0,
) -> dict[str, Any]:
    """Causal Garleanu-Pedersen hysteresis position-persistence replay.

    Unlike 1-bar forced-close execution (which pays round-trip fees on every
    consecutive bar even when directional conviction persists), positions stay
    open until ``proba`` crosses ``exit_threshold`` (or flips across
    ``1 - enter_threshold``), slashing turnover and lifting break-even bps.
    """
    pm = _check_positive_int("bar_minutes", bar_minutes)
    enter_th = _check_finite_float("enter_threshold", enter_threshold)
    exit_th = _check_finite_float("exit_threshold", exit_threshold)
    fee_bps = _check_finite_float("fee_bps_per_side", fee_bps_per_side)
    spr_half = _check_finite_float("spread_bps_half", spread_bps_half, non_negative=True)
    notional = _check_finite_float("notional_usd", notional_usd, strictly_positive=True)
    cap = _check_finite_float("initial_capital_usd", initial_capital_usd, strictly_positive=True)

    if not (0.5 <= enter_th <= 1.0):
        raise ValueError(f"enter_threshold must be in [0.5, 1.0], got {enter_th!r}")
    if not (0.0 <= exit_th <= enter_th):
        raise ValueError(f"exit_threshold ({exit_th}) must lie in [0.0, enter_threshold ({enter_th})]")

    p_arr = np.asarray(proba, dtype=float)
    r_arr = np.asarray(next_return_bps, dtype=float)
    if p_arr.shape != r_arr.shape:
        raise ValueError(f"proba shape {p_arr.shape} != next_return_bps shape {r_arr.shape}")
    n = len(p_arr)
    if n == 0:
        return {
            "n_bars": 0,
            "n_entries": 0,
            "turnover_units": 0.0,
            "active_rate": 0.0,
            "gross_pnl_usd": 0.0,
            "fees_usd": 0.0,
            "net_pnl_usd": 0.0,
            "breakeven_bps_per_side": 0.0,
            "sharpe_periodic_annualised": float("nan"),
            "max_drawdown_capital_pct": 0.0,
        }

    pos = np.zeros(n, dtype=float)
    cur = 0.0
    for i in range(n):
        p = float(p_arr[i])
        if not math.isfinite(p):
            pos[i] = cur
            continue
        if cur == 0.0:
            if p >= enter_th:
                cur = 1.0
            elif allow_short and p <= 1.0 - enter_th:
                cur = -1.0
        elif cur > 0.0:
            if allow_short and p <= 1.0 - enter_th:
                cur = -1.0
            elif p < exit_th:
                cur = 0.0
        else:
            if p >= enter_th:
                cur = 1.0
            elif p > 1.0 - exit_th:
                cur = 0.0
        pos[i] = cur

    prev_pos = np.concatenate([[0.0], pos[:-1]])
    delta = np.abs(pos - prev_pos)
    one_way_bps = fee_bps + spr_half
    clean_r = np.where(np.isfinite(r_arr), r_arr, 0.0)

    gross_bps = pos * clean_r
    cost_bps = delta * one_way_bps
    net_bps = gross_bps - cost_bps

    usd_per_bp = notional / 1e4
    gross_usd = float(np.sum(gross_bps) * usd_per_bp)
    fees_usd = float(np.sum(cost_bps) * usd_per_bp)
    net_usd = float(np.sum(net_bps) * usd_per_bp)

    bar_cap_ret = (net_bps * usd_per_bp) / cap
    if n > 1:
        sd = float(np.std(bar_cap_ret, ddof=1))
        sharpe = (
            float((np.mean(bar_cap_ret) / sd) * math.sqrt(MINUTES_PER_YEAR / float(pm)))
            if sd > 1e-12
            else float("nan")
        )
    else:
        sharpe = float("nan")

    eq = cap + np.cumsum(net_bps * usd_per_bp)
    full_eq = np.concatenate([[cap], eq])
    peak = np.maximum.accumulate(full_eq)
    max_dd = float(np.min((full_eq - peak) / peak))

    n_entries = int(np.sum((prev_pos == 0.0) & (pos != 0.0)) + np.sum((prev_pos * pos) < 0.0))
    total_turn = float(np.sum(delta))
    be_bps = float(np.sum(gross_bps) / total_turn) if total_turn > 0.0 else 0.0

    return {
        "n_bars": n,
        "n_entries": n_entries,
        "turnover_units": total_turn,
        "active_rate": float(np.mean(pos != 0.0)),
        "gross_pnl_usd": gross_usd,
        "fees_usd": fees_usd,
        "net_pnl_usd": net_usd,
        "breakeven_bps_per_side": be_bps,
        "sharpe_periodic_annualised": sharpe,
        "max_drawdown_capital_pct": max_dd,
    }
