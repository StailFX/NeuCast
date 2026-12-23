"""Analytical microprice upper-bound & fee-sensitivity backtest engine.

IMPORTANT (Audit F10 / F16)
---------------------------
This module evaluates directional predictions against ``return_bps`` computed
from ``microprice_close`` under blended maker/taker fee assumptions. It is an
**analytical upper-bound / fee-sensitivity study** — NOT proof of live
execution fills. For causal post-latency quote/book execution replay (buying
asks, selling bids, depth walking, lot/notional constraints, and conservative
maker trade-through), use :mod:`app.highfreq.execution_simulator`.
"""
from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from app.highfreq.execution_simulator import compute_periodic_risk_metrics
from app.highfreq.feature_pipeline import _to_utc_datetime
from app.highfreq.fee_policy import FEE_POLICY_VERSION, FeePolicy

logger = logging.getLogger(__name__)

ANALYTICAL_METHODOLOGY: str = "analytical_microprice_upper_bound"


# ────────────────────────────────────────────────────────────────────────────
# Fee model & strategy config
# ────────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class FeeModel:
    """Per-side maker/taker fee assumptions in basis points (1 bp = 0.01 %).

    Default values (``maker=-1.0, taker=10.0``) are preserved for backward
    compatibility with legacy ADR-005 unit tests. For realistic comparative
    evaluation synced with :class:`app.highfreq.paper_trader.PaperTraderConfig`,
    construct via :meth:`from_policy` using :mod:`app.highfreq.fee_policy`.
    """

    maker_fee_bps: float = -1.0
    taker_fee_bps: float = 10.0
    policy_id: str | None = None
    policy_version: str = FEE_POLICY_VERSION

    def __post_init__(self) -> None:
        if isinstance(self.maker_fee_bps, (bool, np.bool_)) or not math.isfinite(float(self.maker_fee_bps)):
            raise ValueError(f"maker_fee_bps must be finite, got {self.maker_fee_bps!r}")
        if isinstance(self.taker_fee_bps, (bool, np.bool_)) or not math.isfinite(float(self.taker_fee_bps)):
            raise ValueError(f"taker_fee_bps must be finite, got {self.taker_fee_bps!r}")

    @classmethod
    def from_policy(cls, policy: FeePolicy) -> "FeeModel":
        return cls(
            maker_fee_bps=float(policy.maker_fee_bps),
            taker_fee_bps=float(policy.taker_fee_bps),
            policy_id=policy.policy_id,
            policy_version=policy.version,
        )

    def per_side_bps(self, maker_fill_rate: float) -> float:
        """Average cost per side given the maker-fill assumption."""
        if isinstance(maker_fill_rate, (bool, np.bool_)) or not math.isfinite(float(maker_fill_rate)):
            raise ValueError(f"maker_fill_rate must be finite, got {maker_fill_rate!r}")
        f = float(np.clip(maker_fill_rate, 0.0, 1.0))
        return f * self.maker_fee_bps + (1.0 - f) * self.taker_fee_bps

    def roundtrip_bps(self, maker_fill_rate: float) -> float:
        """Total cost for entry + exit (2× per-side)."""
        return 2.0 * self.per_side_bps(maker_fill_rate)


@dataclass(frozen=True)
class StrategyConfig:
    """Controls analytical signal → trade conversion."""

    confidence_threshold: float = 0.5  # 0.5 trades every bar; >0.5 filters
    notional_per_trade: float = 10_000.0
    fee: FeeModel = field(default_factory=FeeModel)
    initial_capital_usd: float | None = None
    bar_minutes: int = 1
    horizon_bars: int = 1
    enforce_non_overlapping: bool = False

    def __post_init__(self) -> None:
        if (
            isinstance(self.confidence_threshold, (bool, np.bool_))
            or not math.isfinite(float(self.confidence_threshold))
            or not (0.5 <= float(self.confidence_threshold) <= 1.0)
        ):
            raise ValueError(
                f"confidence_threshold must be in [0.5, 1.0], got {self.confidence_threshold!r}"
            )
        if isinstance(self.notional_per_trade, (bool, np.bool_)) or not math.isfinite(self.notional_per_trade) or self.notional_per_trade <= 0.0:
            raise ValueError(f"notional_per_trade must be > 0, got {self.notional_per_trade!r}")
        if self.initial_capital_usd is not None and (
            isinstance(self.initial_capital_usd, (bool, np.bool_))
            or not math.isfinite(self.initial_capital_usd)
            or self.initial_capital_usd <= 0.0
        ):
            raise ValueError(f"initial_capital_usd must be > 0, got {self.initial_capital_usd!r}")
        if isinstance(self.bar_minutes, (bool, np.bool_)) or not isinstance(self.bar_minutes, (int, np.integer)) or int(self.bar_minutes) < 1:
            raise ValueError(f"bar_minutes must be a positive integer, got {self.bar_minutes!r}")
        if isinstance(self.horizon_bars, (bool, np.bool_)) or not isinstance(self.horizon_bars, (int, np.integer)) or int(self.horizon_bars) < 1:
            raise ValueError(f"horizon_bars must be a positive integer, got {self.horizon_bars!r}")

    @property
    def effective_initial_capital_usd(self) -> float:
        return float(
            self.initial_capital_usd
            if self.initial_capital_usd is not None
            else self.notional_per_trade
        )

    @classmethod
    def from_fee_policy(
        cls,
        policy: FeePolicy,
        *,
        confidence_threshold: float = 0.5,
        notional_per_trade: float = 10_000.0,
        initial_capital_usd: float | None = None,
        bar_minutes: int = 1,
        horizon_bars: int = 1,
        enforce_non_overlapping: bool = False,
    ) -> "StrategyConfig":
        return cls(
            confidence_threshold=confidence_threshold,
            notional_per_trade=notional_per_trade,
            fee=FeeModel.from_policy(policy),
            initial_capital_usd=initial_capital_usd,
            bar_minutes=bar_minutes,
            horizon_bars=horizon_bars,
            enforce_non_overlapping=enforce_non_overlapping,
        )


# ────────────────────────────────────────────────────────────────────────────
# Trade ledger construction
# ────────────────────────────────────────────────────────────────────────────

def _signal_to_direction(
    proba: np.ndarray, threshold: float,
) -> np.ndarray:
    """Map probabilities → {+1, 0, -1}.

    * proba ≥ threshold        → +1 (long)
    * proba ≤ 1 - threshold    → -1 (short)
    * otherwise                →  0 (flat, no trade)

    With ``threshold == 0.5`` every bar gets a non-zero direction.
    With ``threshold == 0.6`` only high-conviction signals trade.
    """
    direction = np.zeros_like(proba, dtype=np.int8)
    direction[proba >= threshold] = 1
    direction[proba <= 1.0 - threshold] = -1
    return direction


def build_trade_ledger(
    predictions: pd.DataFrame,
    *,
    strategy: StrategyConfig,
    maker_fill_rate: float,
) -> pd.DataFrame:
    """Convert a predictions frame into a per-trade ledger.

    Parameters
    ----------
    predictions
        Must contain ``minute, proba, return_bps``. ``y_true`` is
        optional but used for the win/loss column when present.
    strategy
        Confidence threshold + notional + fee model.
    maker_fill_rate
        Fraction of trades filled at the maker price (0–1).

    Returns
    -------
    pd.DataFrame
        Columns:
        ``minute, direction, gross_bps, fee_bps, net_bps, net_dollars,
        is_win, equity_dollars`` — one row per *traded* bar (flat bars
        excluded). Sorted by minute ascending.
    """
    required = {"minute", "proba", "return_bps"}
    missing = required - set(predictions.columns)
    if missing:
        raise ValueError(f"predictions is missing required columns: {missing}")

    df = predictions.copy()
    if df.empty:
        return _empty_ledger()
    df["minute"] = _to_utc_datetime(df["minute"])
    if df["minute"].isna().any():
        raise ValueError("predictions contains invalid/NaT timestamps in 'minute'")
    df = df.sort_values("minute", kind="mergesort").reset_index(drop=True)
    if (
        pd.api.types.is_bool_dtype(df["proba"])
        or (df["proba"].dtype == object and df["proba"].map(lambda v: isinstance(v, (bool, np.bool_))).any())
    ):
        raise ValueError("predictions['proba'] must be numeric, got bool")
    if (
        pd.api.types.is_bool_dtype(df["return_bps"])
        or (df["return_bps"].dtype == object and df["return_bps"].map(lambda v: isinstance(v, (bool, np.bool_))).any())
    ):
        raise ValueError("predictions['return_bps'] must be numeric, got bool")
    proba_arr = pd.to_numeric(df["proba"], errors="coerce").to_numpy(dtype=float)
    direction = _signal_to_direction(
        proba_arr,
        threshold=strategy.confidence_threshold,
    )
    direction[~np.isfinite(proba_arr)] = 0
    traded_mask = direction != 0
    if not traded_mask.any():
        # Empty ledger; return the canonical empty schema.
        return _empty_ledger()

    df = df.loc[traded_mask].reset_index(drop=True)
    direction = direction[traded_mask]

    if strategy.enforce_non_overlapping:
        hold_delta = pd.Timedelta(minutes=strategy.bar_minutes * strategy.horizon_bars)
        keep_indices: list[int] = []
        next_allowed: pd.Timestamp | None = None
        for idx, ts in enumerate(df["minute"]):
            if next_allowed is None or ts >= next_allowed:
                keep_indices.append(idx)
                next_allowed = ts + hold_delta
        df = df.iloc[keep_indices].reset_index(drop=True)
        direction = direction[keep_indices]

    ret_arr = pd.to_numeric(df["return_bps"], errors="coerce").to_numpy(dtype=float)
    if not np.all(np.isfinite(ret_arr)):
        raise ValueError("predictions['return_bps'] contains non-finite values on traded rows")
    gross_bps = direction.astype(float) * ret_arr
    rt_fee_bps = strategy.fee.roundtrip_bps(maker_fill_rate)
    net_bps = gross_bps - rt_fee_bps
    net_dollars = net_bps / 1e4 * strategy.notional_per_trade

    ledger = pd.DataFrame({
        "minute": df["minute"],
        "direction": direction,
        "proba": df["proba"].astype(float).to_numpy(),
        "gross_bps": gross_bps,
        "fee_bps": np.full_like(gross_bps, rt_fee_bps, dtype=float),
        "net_bps": net_bps,
        "net_dollars": net_dollars,
        "is_win": net_bps > 0,
    })
    ledger["equity_dollars"] = ledger["net_dollars"].cumsum()
    return ledger


def _empty_ledger() -> pd.DataFrame:
    return pd.DataFrame(columns=[
        "minute", "direction", "proba", "gross_bps", "fee_bps",
        "net_bps", "net_dollars", "is_win", "equity_dollars",
    ])


# ────────────────────────────────────────────────────────────────────────────
# Summary statistics
# ────────────────────────────────────────────────────────────────────────────

#: Minutes per year — trading is 24/7 on crypto, so 60 × 24 × 365.
#: Used to annualise the per-minute Sharpe ratio.
MINUTES_PER_YEAR: int = 60 * 24 * 365


def max_drawdown_pct(equity: np.ndarray) -> float:
    """Largest peak-to-trough drop in the equity curve, as a fraction.

    Returns 0.0 for an empty / monotonically increasing curve. Computed
    against the running peak — a $100 → $90 drop on a $200 peak is
    reported as -0.5 (50 % drawdown), not -0.1.
    """
    if len(equity) == 0:
        return 0.0
    # Anchor to a virtual zero start so a strategy that loses on the
    # first trade still reports a sensible drawdown relative to that
    # initial "flat" baseline.
    running_peak = np.maximum.accumulate(np.concatenate([[0.0], equity]))
    full = np.concatenate([[0.0], equity])
    # Avoid division by zero when peak is 0 (drawdown then is the
    # signed dollar amount expressed against a $1 base for stability).
    denom = np.where(running_peak > 0, running_peak, 1.0)
    dd = (full - running_peak) / denom
    return float(dd.min())


def _count_overlapping_trades(
    minutes: pd.Series, *, hold_minutes: int,
) -> int:
    if minutes.empty:
        return 0
    hold_delta = pd.Timedelta(minutes=hold_minutes)
    ts_sorted = _to_utc_datetime(minutes).sort_values()
    overlaps = 0
    active_end: pd.Timestamp | None = None
    for ts in ts_sorted:
        if pd.isna(ts):
            continue
        if active_end is not None and ts < active_end:
            overlaps += 1
        end = ts + hold_delta
        if active_end is None or end > active_end:
            active_end = end
    return overlaps


@dataclass
class BacktestReport:
    """Headline statistics for one analytical (strategy, fill-rate) configuration."""

    confidence_threshold: float
    maker_fill_rate: float
    notional_per_trade: float
    fee_roundtrip_bps: float
    n_signals: int
    n_trades: int                 # signals after threshold filter
    n_wins: int
    n_losses: int
    win_rate: float               # n_wins / n_trades
    avg_win_bps: float
    avg_loss_bps: float
    gross_pnl_bps: float
    fees_bps: float
    net_pnl_bps: float
    net_pnl_dollars: float
    sharpe_per_minute: float      # legacy per-selected-trade mean / std
    sharpe_annualised: float      # legacy × sqrt(MINUTES_PER_YEAR)
    max_drawdown_pct: float       # legacy dollar-curve drawdown
    # Honest periodic portfolio risk metrics & provenance (F10 / F11 / F16)
    methodology: str = ANALYTICAL_METHODOLOGY
    fee_policy_id: str | None = None
    fee_policy_version: str = FEE_POLICY_VERSION
    initial_capital_usd: float = 10_000.0
    n_total_periods: int = 0
    activity_rate: float = 0.0
    turnover_multiple: float = 0.0
    n_overlapping_trades: int = 0
    sharpe_periodic_per_bar: float = float("nan")
    sharpe_periodic_annualised: float = float("nan")
    max_drawdown_capital_pct: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def summarise(
    ledger: pd.DataFrame,
    *,
    strategy: StrategyConfig,
    maker_fill_rate: float,
    n_signals: int,
    eval_start: pd.Timestamp | None = None,
    eval_end: pd.Timestamp | None = None,
) -> BacktestReport:
    """Roll a trade ledger into a :class:`BacktestReport`."""
    cap = strategy.effective_initial_capital_usd
    total_notional = float(2.0 * len(ledger) * strategy.notional_per_trade)
    risk = compute_periodic_risk_metrics(
        eval_start=eval_start,
        eval_end=eval_end,
        trade_ts=ledger["minute"] if not ledger.empty else [],
        trade_net_pnl_usd=ledger["net_dollars"] if not ledger.empty else [],
        total_traded_notional_usd=total_notional,
        initial_capital_usd=cap,
        period_minutes=strategy.bar_minutes,
    )
    if ledger.empty:
        return BacktestReport(
            confidence_threshold=strategy.confidence_threshold,
            maker_fill_rate=maker_fill_rate,
            notional_per_trade=strategy.notional_per_trade,
            fee_roundtrip_bps=strategy.fee.roundtrip_bps(maker_fill_rate),
            n_signals=n_signals, n_trades=0,
            n_wins=0, n_losses=0, win_rate=float("nan"),
            avg_win_bps=float("nan"), avg_loss_bps=float("nan"),
            gross_pnl_bps=0.0, fees_bps=0.0, net_pnl_bps=0.0,
            net_pnl_dollars=0.0,
            sharpe_per_minute=float("nan"),
            sharpe_annualised=float("nan"),
            max_drawdown_pct=0.0,
            methodology=ANALYTICAL_METHODOLOGY,
            fee_policy_id=strategy.fee.policy_id,
            fee_policy_version=strategy.fee.policy_version,
            initial_capital_usd=cap,
            n_total_periods=risk.n_total_periods,
            activity_rate=risk.activity_rate,
            turnover_multiple=risk.turnover_multiple,
            n_overlapping_trades=0,
            sharpe_periodic_per_bar=risk.sharpe_periodic_per_bar,
            sharpe_periodic_annualised=risk.sharpe_periodic_annualised,
            max_drawdown_capital_pct=risk.max_drawdown_capital_pct,
        )

    wins = ledger.loc[ledger["is_win"], "net_bps"]
    losses = ledger.loc[~ledger["is_win"], "net_bps"]

    net_arr = ledger["net_bps"].to_numpy()
    net_std = float(net_arr.std(ddof=1)) if len(net_arr) > 1 else float("nan")
    if net_std and not math.isnan(net_std) and net_std > 0:
        sharpe_min = float(net_arr.mean()) / net_std
    else:
        sharpe_min = float("nan")
    sharpe_ann = (
        sharpe_min * math.sqrt(MINUTES_PER_YEAR)
        if not math.isnan(sharpe_min) else float("nan")
    )
    n_overlaps = _count_overlapping_trades(
        ledger["minute"],
        hold_minutes=strategy.bar_minutes * strategy.horizon_bars,
    )

    return BacktestReport(
        confidence_threshold=strategy.confidence_threshold,
        maker_fill_rate=maker_fill_rate,
        notional_per_trade=strategy.notional_per_trade,
        fee_roundtrip_bps=strategy.fee.roundtrip_bps(maker_fill_rate),
        n_signals=n_signals,
        n_trades=int(len(ledger)),
        n_wins=int(len(wins)),
        n_losses=int(len(losses)),
        win_rate=float(len(wins) / len(ledger)),
        avg_win_bps=float(wins.mean()) if len(wins) else float("nan"),
        avg_loss_bps=float(losses.mean()) if len(losses) else float("nan"),
        gross_pnl_bps=float(ledger["gross_bps"].sum()),
        fees_bps=float(ledger["fee_bps"].sum()),
        net_pnl_bps=float(ledger["net_bps"].sum()),
        net_pnl_dollars=float(ledger["net_dollars"].sum()),
        sharpe_per_minute=sharpe_min,
        sharpe_annualised=sharpe_ann,
        max_drawdown_pct=max_drawdown_pct(
            ledger["equity_dollars"].to_numpy()
        ),
        methodology=ANALYTICAL_METHODOLOGY,
        fee_policy_id=strategy.fee.policy_id,
        fee_policy_version=strategy.fee.policy_version,
        initial_capital_usd=cap,
        n_total_periods=risk.n_total_periods,
        activity_rate=risk.activity_rate,
        turnover_multiple=risk.turnover_multiple,
        n_overlapping_trades=n_overlaps,
        sharpe_periodic_per_bar=risk.sharpe_periodic_per_bar,
        sharpe_periodic_annualised=risk.sharpe_periodic_annualised,
        max_drawdown_capital_pct=risk.max_drawdown_capital_pct,
    )


# ────────────────────────────────────────────────────────────────────────────
# Top-level entry
# ────────────────────────────────────────────────────────────────────────────

def simulate(
    predictions: pd.DataFrame,
    *,
    strategy: StrategyConfig | None = None,
    maker_fill_rate: float = 0.5,
) -> tuple[BacktestReport, pd.DataFrame]:
    """Run one analytical back-test configuration. Returns ``(report, ledger)``."""
    cfg = strategy or StrategyConfig()
    ledger = build_trade_ledger(
        predictions, strategy=cfg, maker_fill_rate=maker_fill_rate,
    )
    eval_start: pd.Timestamp | None = None
    eval_end: pd.Timestamp | None = None
    if not predictions.empty and "minute" in predictions.columns:
        ts_all = _to_utc_datetime(predictions["minute"]).dropna()
        if not ts_all.empty:
            eval_start = ts_all.min()
            eval_end = ts_all.max()
    report = summarise(
        ledger,
        strategy=cfg,
        maker_fill_rate=maker_fill_rate,
        n_signals=len(predictions),
        eval_start=eval_start,
        eval_end=eval_end,
    )
    return report, ledger


def fill_rate_sweep(
    predictions: pd.DataFrame,
    *,
    strategy: StrategyConfig | None = None,
    fill_rates: tuple[float, ...] = (0.0, 0.3, 0.5, 0.7, 1.0),
) -> pd.DataFrame:
    """Sensitivity sweep across maker-fill assumptions.

    Returns one DataFrame row per ``fill_rate`` containing the headline
    metrics from :class:`BacktestReport`. Indexed positionally — the
    ``maker_fill_rate`` column holds the parameter value.
    """
    cfg = strategy or StrategyConfig()
    rows: list[dict[str, Any]] = []
    for f in fill_rates:
        rep, _ = simulate(predictions, strategy=cfg, maker_fill_rate=f)
        rows.append(rep.to_dict())
    return pd.DataFrame(rows)


# ────────────────────────────────────────────────────────────────────────────
# JSON-serialisable combined report
# ────────────────────────────────────────────────────────────────────────────

@dataclass
class CombinedReport:
    """Side-by-side maker (configurable) + taker reports + fill-rate sweep.

    This is the JSON artefact the UI consumes. ADR-005 mandates that
    both economic regimes are visible to the reader — there is no
    single "true" P&L for an HFT-style strategy; it depends on what
    fraction of orders rest as makers versus chase as takers.
    """

    confidence_threshold: float
    notional_per_trade: float
    fee_model: dict[str, Any]
    n_signals: int
    taker: dict[str, Any]                 # report at maker_fill_rate=0
    maker_at_50pct: dict[str, Any]        # report at maker_fill_rate=0.5
    maker_at_100pct: dict[str, Any]       # report at maker_fill_rate=1.0
    fill_rate_sweep: list[dict[str, Any]]
    methodology: str = ANALYTICAL_METHODOLOGY
    fee_policy_id: str | None = None
    fee_policy_version: str = FEE_POLICY_VERSION

    def to_json(self) -> str:
        def _scrub(o: Any) -> Any:
            if isinstance(o, float) and (math.isnan(o) or math.isinf(o)):
                return None
            if isinstance(o, dict):
                return {k: _scrub(v) for k, v in o.items()}
            if isinstance(o, (list, tuple)):
                return [_scrub(v) for v in o]
            return o
        return json.dumps(_scrub(asdict(self)), indent=2, default=str)


def run_backtest(
    predictions: pd.DataFrame,
    *,
    strategy: StrategyConfig | None = None,
) -> CombinedReport:
    """Produce the canonical combined analytical sensitivity report.

    Reports both the taker-only economy (maker_fill_rate=0) and two
    optimistic maker scenarios (50 % and 100 %), plus the full sweep.
    """
    cfg = strategy or StrategyConfig()
    taker_rep, _ = simulate(predictions, strategy=cfg, maker_fill_rate=0.0)
    maker50_rep, _ = simulate(predictions, strategy=cfg, maker_fill_rate=0.5)
    maker100_rep, _ = simulate(predictions, strategy=cfg, maker_fill_rate=1.0)
    sweep_df = fill_rate_sweep(predictions, strategy=cfg)
    return CombinedReport(
        confidence_threshold=cfg.confidence_threshold,
        notional_per_trade=cfg.notional_per_trade,
        fee_model={
            "maker_fee_bps": cfg.fee.maker_fee_bps,
            "taker_fee_bps": cfg.fee.taker_fee_bps,
            "policy_id": cfg.fee.policy_id,
            "policy_version": cfg.fee.policy_version,
        },
        n_signals=len(predictions),
        taker=taker_rep.to_dict(),
        maker_at_50pct=maker50_rep.to_dict(),
        maker_at_100pct=maker100_rep.to_dict(),
        fill_rate_sweep=sweep_df.to_dict(orient="records"),
        methodology=ANALYTICAL_METHODOLOGY,
        fee_policy_id=cfg.fee.policy_id,
        fee_policy_version=cfg.fee.policy_version,
    )
