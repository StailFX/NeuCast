"""Shared feature-construction pipeline — single source of truth for both
train-time (``app.highfreq.trainer``) and inference-time
(``app.highfreq.predictor``).

Why a separate module
=====================

The most insidious bug in production ML is **feature drift between train
and serve** — when the trainer aggregates `microprice_close` as the last
value in a 1-min window but the live predictor uses the mean (because
someone reimplemented it slightly differently 6 months later), every
forecast is silently wrong and the only signal is degraded P&L over weeks.

Putting `build_features`, `build_target`, `aggregate_to_minute` and the
column list (``FEATURE_COLUMNS``) here means:

* the trainer fits a CatBoost on output of ``build_features``;
* the live predictor scores rows of ``build_features``;
* refactors that change feature semantics MUST go through this file —
  reviewers see one diff that affects both sides.

Constants live here too (``HORIZON_MIN``, ``NEUTRAL_BAND_BPS``,
``MIN_SECONDS_PER_MINUTE``) — same reasoning. Trainer's neutral band ≠
predictor's neutral band would mean the predictor serves on inputs the
trainer would have dropped.

Pure functions only
-------------------

This module has **zero side effects** — no logging side-effects beyond
INFO messages, no DB, no model loading, no I/O. Easy to unit-test, easy
to reason about. Ingest is in ``aggregator``, training-loop logic is in
``trainer``, model-serving is in ``predictor``.
"""
from __future__ import annotations

from datetime import datetime
import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ────────────────────────────────────────────────────────────────────────────
# Configuration constants (shared across train/serve)
# ────────────────────────────────────────────────────────────────────────────

#: Default horizon in bars (one minute for the base pipeline).
#: We predict ``sign(microprice_close[t+H] -
#: microprice_close[t])``. Sub-minute on Binance Spot is dominated by
#: tick noise; OFI signal-to-noise improves with aggregation
#: (Cont-Kukanov-Stoikov 2014, §5). See ADR-003.
HORIZON_MIN: int = 1

#: Bars where ``|return_bps| < NEUTRAL_BAND_BPS`` are dropped from the
#: training set and from the predictor's "actionable" output. 1 bp ≈
#: $7.7 on BTC at $77k — about the typical Binance Spot spread; below
#: this any "direction" is hard to monetise after fees regardless of
#: model quality. ADR-004.
NEUTRAL_BAND_BPS: float = 1.0

#: A 1-minute bar is kept only if at least this many of its 60 seconds
#: were observed. Coverage gaps usually mean a WS reconnect mid-minute
#: and the partial bar would inject noise (the OFI sum is not a good
#: estimator on a partial window).
MIN_SECONDS_PER_MINUTE: int = 30

#: Feature columns in the order the trainer fits and the predictor
#: serves. Changing this list IS a model-incompatibility break — bump
#: the model version and retrain.
#:
#: Composition:
#: * Microstructure (12) — OFI / depth_imb / spread / trade_imb / microprice.
#:   Capture order-flow signal at 1-minute scale.
#: * Cross-scale (2) — spread + depth_imb "now vs windowed".
#: * Calendar (4, release L 2026-04-29) — hour_of_day / minute_of_hour /
#:   day_of_week / hour_of_week. Captures regime-by-time-of-day:
#:   crypto has strong patterns around US market open (13:30 UTC),
#:   Asia open (00:00 UTC), and weekend low-vol. CatBoost handles
#:   these as numerical features; it will learn step-function thresholds
#:   automatically (no embedding needed).
FEATURE_COLUMNS: list[str] = [
    # 60-second window stats (the bar itself).
    "ofi_sum", "ofi_mean", "ofi_std",
    "depth_imb_mean", "depth_imb_std",
    "spread_bps_mean", "spread_bps_max",
    "trade_imb_sum", "trade_imb_abs_sum",
    "microprice_return_bps", "microprice_high_low_bps",
    "n_updates_sum",
    # Cross-scale / state features (current vs windowed).
    "spread_bps_now_to_mean",
    "depth_imb_now",
    # Calendar features — UTC-anchored time-of-day / day-of-week.
    "hour_of_day",        # 0..23
    "minute_of_hour",     # 0..59
    "day_of_week",        # 0=Mon .. 6=Sun
    "hour_of_week",       # 0..167; fine-grained pattern across the week
]


# ────────────────────────────────────────────────────────────────────────────
# Pure data transforms
# ────────────────────────────────────────────────────────────────────────────


def aggregate_to_minute(df_seconds: pd.DataFrame, *,
                         bar_minutes: int = 1) -> pd.DataFrame:
    """Roll up 1-second rows into bars of ``bar_minutes`` length.

    Parameters
    ----------
    df_seconds
        DataFrame with columns matching ``highfreq_ofi_1s``: ``ts``
        (datetime64[ns, UTC]), ``symbol``, ``ofi``, ``microprice``,
        ``depth_imb``, ``spread_bps``, ``trade_imb``, ``n_updates``.
    bar_minutes
        Bar size in minutes (default 1, preserving the original
        contract). Pass 5 / 15 / 60 to aggregate to longer bars
        — used by the multi-horizon eval tool. The ``minute`` column
        in the output frame still carries the bar-floor timestamp
        (a poor name for 5-minute bars but kept for backward compat
        with build_target / build_features which read it).

    Returns
    -------
    pd.DataFrame
        Indexed by bar-floor ``ts`` with columns sufficient for
        :func:`build_features` and :func:`build_target`. Bars with
        fewer than ``bar_minutes × MIN_SECONDS_PER_MINUTE`` covered
        seconds are dropped (logged at INFO).
    """
    bm = _validate_bar_minutes(bar_minutes)

    if df_seconds.empty:
        return df_seconds.copy()

    df = df_seconds.copy()
    df["ts"] = _to_utc_datetime(df["ts"])
    df = df.dropna(subset=["ts"])
    if df.empty:
        return df_seconds.iloc[0:0].copy()

    # Deduplicate per (symbol, 1-second bucket) before aggregating so repeated
    # timestamps or sub-second ticks in the same second cannot inflate
    # coverage (`seconds_observed`) or double-count sums (`ofi_sum`,
    # `trade_imb_sum`, `n_updates_sum`). Stable sort preserves input order so
    # `keep="last"` selects the latest row for each second.
    df = df.sort_values("ts", kind="mergesort")
    df["_ts_sec"] = df["ts"].dt.floor("1s")
    df = df.drop_duplicates(subset=["symbol", "_ts_sec"], keep="last").drop(
        columns=["_ts_sec"],
    )
    df["minute"] = df["ts"].dt.floor(f"{bm}min")

    # Serving uses the last available price. Labels also require a price
    # on the final observed tick, which GroupBy.last would skip if null.
    df["price_observed"] = df["microprice"].notna()
    grouped = df.groupby(["symbol", "minute"], sort=True)

    out = grouped.agg(
        seconds_observed=("ts", "count"),
        ofi_sum=("ofi", "sum"),
        ofi_mean=("ofi", "mean"),
        ofi_std=("ofi", "std"),
        microprice_open=("microprice", "first"),
        microprice_close=("microprice", "last"),
        close_observed=("price_observed", "last"),
        microprice_high=("microprice", "max"),
        microprice_low=("microprice", "min"),
        depth_imb_mean=("depth_imb", "mean"),
        depth_imb_std=("depth_imb", "std"),
        depth_imb_last=("depth_imb", "last"),
        spread_bps_mean=("spread_bps", "mean"),
        spread_bps_last=("spread_bps", "last"),
        spread_bps_max=("spread_bps", "max"),
        trade_imb_sum=("trade_imb", "sum"),
        trade_imb_abs_sum=("trade_imb", lambda s: float(np.sum(np.abs(s)))),
        n_updates_sum=("n_updates", "sum"),
    ).reset_index()

    # Discard bars with poor coverage (likely WS drop or restart).
    # Scale the floor by bar_minutes — a 5-minute bar with <150s of
    # data is the structural equivalent of a 1-minute bar with <30s.
    min_seconds = MIN_SECONDS_PER_MINUTE * int(bar_minutes)
    keep = out["seconds_observed"] >= min_seconds
    dropped = (~keep).sum()
    if dropped > 0:
        logger.info(
            "aggregate_to_minute: dropped %d bars with <%d seconds coverage "
            "(bar_minutes=%d)",
            dropped, min_seconds, bar_minutes,
        )
    bars = out.loc[keep].reset_index(drop=True)
    # Preserve the declared grid even when coverage filtering removes bars.
    bars.attrs["bar_minutes"] = int(bar_minutes)
    return bars


def build_triple_barrier_labels(
    df_minutes: pd.DataFrame,
    *,
    tp_bps: float = 5.0,
    sl_bps: float = 5.0,
    time_stop_bars: int = 10,
) -> pd.DataFrame:
    """López de Prado triple-barrier labels — "Advances in Financial
    Machine Learning" Ch. 3 (release T.17.a, 2026-05-03).

    For each bar :math:`t` we simulate a long entry at
    ``microprice_close[t]`` and watch the next ``time_stop_bars``
    bars' high/low trajectories. The label is determined by which
    barrier the price hits first:

    * ``1`` — take-profit (price rose to ``entry × (1 + tp_bps/1e4)``)
    * ``0`` — stop-loss   (price fell to ``entry × (1 - sl_bps/1e4)``)
    * ``2`` — time-stop   (neither barrier hit within the horizon)
    * ``-1`` — insufficient lookahead (last ``time_stop_bars`` rows)

    Returns a copy of ``df_minutes`` with these added columns:

    * ``tbl_y`` (int8) ∈ {-1, 0, 1, 2} — the label
    * ``tbl_first_hit_bars`` (int) — bars until first barrier hit
      (``time_stop_bars`` if neither hit; -1 for insufficient lookahead)
    * ``tbl_first_hit`` (str) — "tp" / "sl" / "time_stop" / "insufficient"

    Defence story for using TBL over fixed-horizon direction
    -------------------------------------------------------

    * **Path-dependent**: a binary "up vs down" target ignores the
      shape of the trajectory. TBL credits a model that picks bars
      where the move actually unfolds favorably (path-aware).
    * **Trade-aligned**: the label answers "would a TP-vs-SL bracket
      trade have won?" — directly actionable for the paper-trader,
      not a synthetic score.
    * **Citable**: López de Prado 2018 is the canonical financial-ML
      labeling textbook reference.

    The downstream trainer typically drops ``tbl_y == -1`` (no
    lookahead) and ``tbl_y == 2`` (time-stop = ambiguous), training
    on the binary {0=SL_first, 1=TP_first} subset. That binary
    classifier directly answers "should I take this long entry?".
    """
    if df_minutes.empty:
        out = df_minutes.copy()
        out["tbl_y"] = pd.Series(dtype="int8")
        out["tbl_first_hit_bars"] = pd.Series(dtype="int32")
        out["tbl_first_hit"] = pd.Series(dtype=str)
        return out
    if tp_bps <= 0 or sl_bps <= 0:
        raise ValueError(
            f"tp_bps and sl_bps must be positive (got {tp_bps}, {sl_bps})"
        )
    if time_stop_bars <= 0:
        raise ValueError(
            f"time_stop_bars must be positive (got {time_stop_bars})"
        )

    out = df_minutes.copy().sort_values(["symbol", "minute"]).reset_index(drop=True)

    # Process per-symbol so future-bar lookups don't bleed across
    # tickers (a multi-symbol frame would otherwise treat the next
    # symbol's first bars as the lookahead for this symbol's last).
    tbl_y = np.full(len(out), -1, dtype=np.int8)
    tbl_first_hit_bars = np.full(len(out), -1, dtype=np.int32)
    tbl_first_hit = np.array(["insufficient"] * len(out), dtype=object)

    for sym, group in out.groupby("symbol", sort=False):
        idx = group.index.to_numpy()
        n = len(idx)
        entry_price = group["microprice_close"].to_numpy()
        future_high = group["microprice_high"].to_numpy()
        future_low = group["microprice_low"].to_numpy()
        for i in range(n):
            entry = entry_price[i]
            if not np.isfinite(entry) or entry <= 0:
                continue
            tp_level = entry * (1.0 + tp_bps / 1e4)
            sl_level = entry * (1.0 - sl_bps / 1e4)
            # Look at the NEXT time_stop_bars bars (j = i+1 .. i+time_stop_bars)
            j_end = i + 1 + time_stop_bars
            if j_end > n:
                # Insufficient lookahead — the last `time_stop_bars`
                # bars of each symbol can't be labeled.
                continue
            label = 2  # default: time-stop
            first_hit = "time_stop"
            first_hit_at = time_stop_bars
            for k, j in enumerate(range(i + 1, j_end), start=1):
                # Within bar j, both high and low are observed. If both
                # barriers were within reach during the same bar, we
                # apply the conservative tie-break: SL wins (worst-case
                # for a long trade — reflects realistic execution where
                # you can't know intra-bar order without tick data).
                hit_sl = future_low[j] <= sl_level
                hit_tp = future_high[j] >= tp_level
                if hit_sl and hit_tp:
                    label, first_hit, first_hit_at = 0, "sl", k
                    break
                if hit_sl:
                    label, first_hit, first_hit_at = 0, "sl", k
                    break
                if hit_tp:
                    label, first_hit, first_hit_at = 1, "tp", k
                    break
            tbl_y[idx[i]] = label
            tbl_first_hit_bars[idx[i]] = first_hit_at
            tbl_first_hit[idx[i]] = first_hit

    out["tbl_y"] = tbl_y
    out["tbl_first_hit_bars"] = tbl_first_hit_bars
    out["tbl_first_hit"] = tbl_first_hit
    return out


def build_target(
    df_minutes: pd.DataFrame,
    *,
    horizon: int = HORIZON_MIN,
    neutral_band_bps: float = NEUTRAL_BAND_BPS,
    bar_minutes: int | None = None,
) -> pd.DataFrame:
    """Append ``return_bps`` and binary ``y`` columns to a per-minute frame.

    The target for bar :math:`t` is

    .. math::

        y_t = \\mathbb{1}\\!\\left[
            \\frac{P^{\\text{micro}}_{t+H} - P^{\\text{micro}}_{t}}{P^{\\text{micro}}_{t}}
            \\cdot 10^4 > 0
        \\right]

    where :math:`P^{\\text{micro}}` is the **closing** microprice of the bar.
    Bars with absolute return below ``neutral_band_bps`` are flagged
    ``in_neutral_band = True`` so the caller can drop them.

    ``minute`` denotes the bar open in UTC. ``horizon`` counts whole bars.
    The duration comes from aggregate_to_minute or an explicit bar_minutes
    for pre-aggregated inputs. Unannotated frames default to one minute.

    Returns a copy of ``df_minutes`` with these added columns:

    * ``label_end`` — scheduled close of the target bar, even if missing
    * ``microprice_future`` — price at the exact horizon for this symbol
    * ``return_bps`` (float) — forward return in basis points
    * ``y`` (int8) — 1 if return > 0, 0 otherwise; sentinel ``-1`` if
      the endpoint is missing or the price pair or return is invalid
    * ``in_neutral_band`` (bool)
    """
    if not pd.api.types.is_integer(horizon) or horizon <= 0:
        raise ValueError(f"horizon must be a positive integer, got {horizon}")
    if bar_minutes is None:
        bar_minutes = df_minutes.attrs.get("bar_minutes", 1)
    if not pd.api.types.is_integer(bar_minutes) or bar_minutes <= 0:
        raise ValueError(f"bar_minutes must be a positive integer, got {bar_minutes}")

    out = df_minutes.copy()
    if df_minutes.empty:
        out["label_end"] = pd.Series(dtype="datetime64[ns, UTC]")
        out["microprice_future"] = pd.Series(dtype=float)
        out["return_bps"] = pd.Series(dtype=float)
        out["y"] = pd.Series(dtype="int8")
        out["in_neutral_band"] = pd.Series(dtype=bool)
        return out

    out["minute"] = pd.to_datetime(out["minute"], utc=True)
    keys = ["symbol", "minute"]
    if out[keys].isna().any().any():
        raise ValueError("target requires a symbol and timestamp for each bar")
    if out.duplicated(keys).any():
        raise ValueError("duplicate (symbol, minute) bars")
    out = out.sort_values(keys, ignore_index=True)

    duration = pd.Timedelta(minutes=int(bar_minutes))
    future_open = out["minute"] + int(horizon) * duration
    out["label_end"] = future_open + duration
    close = pd.to_numeric(out["microprice_close"], errors="coerce").astype(float)
    if "close_observed" in out:
        close = close.where(out["close_observed"])
    close = close.where(np.isfinite(close) & (close > 0))
    prices = close.set_axis(pd.MultiIndex.from_frame(out[keys]))
    future_keys = pd.MultiIndex.from_arrays([out["symbol"], future_open])
    out["microprice_future"] = prices.reindex(future_keys).to_numpy()
    with np.errstate(over="ignore"):
        returns = (out["microprice_future"] - close) / close * 1e4
    out["return_bps"] = returns.where(np.isfinite(returns))
    out["in_neutral_band"] = out["return_bps"].abs() < neutral_band_bps
    out["y"] = np.where(
        out["return_bps"].isna(),
        -1,
        (out["return_bps"] > 0).astype(np.int8),
    ).astype(np.int8)
    return out


def build_features(df_minutes: pd.DataFrame) -> pd.DataFrame:
    """Project the per-minute frame into the model's feature matrix.

    Returns a DataFrame with one row per input bar and exactly the
    columns listed in :data:`FEATURE_COLUMNS`. Indexed positionally —
    pair with the input frame's index for joining back to (symbol, minute).
    """
    if df_minutes.empty:
        return pd.DataFrame(columns=FEATURE_COLUMNS)

    df = df_minutes.copy()
    # microprice return inside the bar (open → close), in bps.
    mp_ret_bps = (
        (df["microprice_close"] - df["microprice_open"])
        / df["microprice_open"]
        * 1e4
    )
    mp_hl_bps = (
        (df["microprice_high"] - df["microprice_low"])
        / df["microprice_open"]
        * 1e4
    )
    # Spread stress: how does the most recent spread compare to its
    # 60-s mean within this bar? >1 means liquidity is thinner *now*.
    spread_now_to_mean = np.where(
        df["spread_bps_mean"] > 0,
        df["spread_bps_last"] / df["spread_bps_mean"],
        1.0,
    )

    # Calendar features (release L 2026-04-29). Derived from the
    # bar-floor timestamp in `minute` column. UTC-anchored.
    #   hour_of_day  ∈ [0, 23]   — Asia / EU / US trading regimes
    #   minute_of_hour ∈ [0, 59] — top-of-hour momentum patterns
    #   day_of_week  ∈ [0, 6]    — Monday effect, weekend low-vol
    #   hour_of_week ∈ [0, 167]  — fine-grained week pattern
    minute_ts = pd.to_datetime(df["minute"], utc=True)
    hod = minute_ts.dt.hour.astype(float)
    mof = minute_ts.dt.minute.astype(float)
    dow = minute_ts.dt.dayofweek.astype(float)
    how = (dow * 24 + hod).astype(float)

    feats = pd.DataFrame({
        "ofi_sum": df["ofi_sum"].astype(float),
        "ofi_mean": df["ofi_mean"].astype(float),
        "ofi_std": df["ofi_std"].fillna(0.0).astype(float),
        "depth_imb_mean": df["depth_imb_mean"].astype(float),
        "depth_imb_std": df["depth_imb_std"].fillna(0.0).astype(float),
        "spread_bps_mean": df["spread_bps_mean"].astype(float),
        "spread_bps_max": df["spread_bps_max"].astype(float),
        "trade_imb_sum": df["trade_imb_sum"].astype(float),
        "trade_imb_abs_sum": df["trade_imb_abs_sum"].astype(float),
        "microprice_return_bps": mp_ret_bps.astype(float),
        "microprice_high_low_bps": mp_hl_bps.astype(float),
        "n_updates_sum": df["n_updates_sum"].astype(float),
        "spread_bps_now_to_mean": pd.Series(spread_now_to_mean, index=df.index, dtype=float),
        "depth_imb_now": df["depth_imb_last"].astype(float),
        # Calendar — UTC-anchored, monotonically convertible from `minute`.
        "hour_of_day": hod.values,
        "minute_of_hour": mof.values,
        "day_of_week": dow.values,
        "hour_of_week": how.values,
    }, index=df.index)

    # Replace any residual NaN/inf — CatBoost handles missing but we
    # prefer to be explicit so feature distributions are interpretable.
    return feats.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def make_supervised(
    df_seconds: pd.DataFrame,
    *,
    horizon: int = HORIZON_MIN,
    neutral_band_bps: float = NEUTRAL_BAND_BPS,
    bar_minutes: int = 1,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Convenience: 1-second rows → ``(X, y, meta)`` ready for training.

    ``meta`` carries ``symbol``, ``minute``, ``microprice_close``,
    ``return_bps``, ``label_end`` so the caller can join predictions back for
    sim-backtest P&L computation in :mod:`app.highfreq.backtest`.

    Bars with missing or invalid forward returns and
    bars in the neutral band are dropped — the trainer does not learn
    on noise.

    ``bar_minutes`` lets the multi-horizon eval tool aggregate to
    longer bars (5 / 15 / 60 minutes). The default 1 preserves the
    original 1-minute trainer contract.
    """
    minute_df = aggregate_to_minute(df_seconds, bar_minutes=bar_minutes)
    return select_supervised_rows(
        minute_df, build_features(minute_df), horizon=horizon,
        neutral_band_bps=neutral_band_bps, bar_minutes=bar_minutes,
    )


def select_supervised_rows(
    bars: pd.DataFrame,
    features: pd.DataFrame,
    *,
    horizon: int,
    neutral_band_bps: float,
    bar_minutes: int,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Apply label eligibility once, after computing features on all bars.

    Both frames must follow aggregate_to_minute's (symbol, minute) order.
    A neutral or unobservable label does not invalidate the bar as history.
    """
    targets = build_target(
        bars, horizon=horizon, neutral_band_bps=neutral_band_bps,
        bar_minutes=bar_minutes,
    )
    meta_columns = ["symbol", "minute", "microprice_close", "return_bps", "label_end"]
    if targets.empty:
        if not features.empty:
            raise ValueError("features must have one aligned row per bar")
        return (
            features.reset_index(drop=True),
            targets["y"].reset_index(drop=True),
            targets.reindex(columns=meta_columns).reset_index(drop=True),
        )
    if len(features) != len(targets) or not (
        features.index.equals(bars.index) or features.index.equals(targets.index)
    ):
        raise ValueError("features must have one aligned row per bar")

    # build_target sorts by key. Reject reordered keys before applying its mask.
    if not bars[["symbol", "minute"]].reset_index(drop=True).equals(
        targets[["symbol", "minute"]]
    ):
        raise ValueError("bars must be sorted by symbol and UTC minute")
    keep = (targets["y"] != -1) & ~targets["in_neutral_band"]
    X = features.iloc[keep.to_numpy()].reset_index(drop=True)
    y = targets.loc[keep, "y"].reset_index(drop=True)
    meta = targets.loc[keep, meta_columns].reset_index(drop=True)
    return X, y, meta


# ────────────────────────────────────────────────────────────────────────────
# Live-inference helper (Phase B)
# ────────────────────────────────────────────────────────────────────────────


# Number of COMPLETE bars each feature family needs in live serving so that
# rolling / recursive indicators match offline training parity.
LOOKBACK_COMPLETE_BARS_BY_FEATURE_SET: dict[str, int] = {
    "microstructure": 2,
    "joint": 2,
    "microstructure_v2": 5,   # >=4 complete bars for lag1 + 3-bar rolling
    "microstructure_v3": 3,   # >=2 complete bars for basis_change_bps diff
    "cross_asset": 5,         # >=4 complete bars for lag1/2/3 + cross-asset join
    "long_horizon": 60,       # 51 bars for vol_pct_rank_50 + EMA(20)/RSI(14) convergence
}


def _validate_bar_minutes(bar_minutes: object) -> int:
    if not pd.api.types.is_integer(bar_minutes) or int(bar_minutes) < 1:
        raise ValueError(
            f"bar_minutes must be a positive integer, got {bar_minutes!r}"
        )
    return int(bar_minutes)


def _to_utc_datetime(series: pd.Series) -> pd.Series:
    """Parse datetimes, Timestamps, and mixed ISO-8601 strings into UTC."""
    try:
        return pd.to_datetime(series, utc=True, format="ISO8601")
    except (ValueError, TypeError):
        return pd.to_datetime(series, utc=True)


def _valid_positive_close(raw: object) -> float | None:
    """Coerce a raw microprice_close scalar to a finite positive float, or None."""
    if raw is None or pd.isna(raw):
        return None
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(val) or val <= 0.0:
        return None
    return val


def _ensure_single_symbol(minute_df: pd.DataFrame, *, context: str) -> None:
    """Reject multi-symbol frames in single-symbol live-inference helpers so
    cross-symbol row counts cannot bypass warmup length gates."""
    if "symbol" in minute_df.columns and minute_df["symbol"].nunique(dropna=False) > 1:
        syms = sorted(map(str, minute_df["symbol"].unique()))
        raise ValueError(
            f"{context}: expected single-symbol input, got multiple symbols {syms}"
        )


def required_lookback_seconds(
    feature_set: str,
    bar_minutes: int = 1,
    *,
    min_seconds: int = 180,
) -> int:
    """Minimum seconds lookback to query for live serving of ``feature_set``.

    Adds one full bar of headroom for the in-flight bar that gets clipped at
    ``cutoff_floor``, plus 60 s of boundary / ingest grace margin.
    """
    bm = _validate_bar_minutes(bar_minutes)
    if not pd.api.types.is_integer(min_seconds) or int(min_seconds) < 0:
        raise ValueError(
            f"min_seconds must be a non-negative integer, got {min_seconds!r}"
        )
    fs = str(feature_set or "microstructure").strip().lower()
    complete_bars = LOOKBACK_COMPLETE_BARS_BY_FEATURE_SET.get(fs, 2)
    return max(int(min_seconds), (complete_bars + 1) * bm * 60 + 60)


def _validate_max_staleness_bars(max_staleness_bars: object) -> int | None:
    if max_staleness_bars is None:
        return None
    if not pd.api.types.is_integer(max_staleness_bars) or int(max_staleness_bars) < 0:
        raise ValueError(
            "max_staleness_bars must be a non-negative integer or None, "
            f"got {max_staleness_bars!r}"
        )
    return int(max_staleness_bars)


def resolve_inference_cutoff(
    ts_series: pd.Series,
    *,
    bar_minutes: int = 1,
    as_of: pd.Timestamp | datetime | None = None,
) -> pd.Timestamp | None:
    """Return the UTC bar-start boundary ``cutoff_floor`` for live inference.

    Rows with ``ts < cutoff_floor`` belong to completed bars; rows with
    ``ts >= cutoff_floor`` belong to the in-flight bar and are excluded.

    When ``as_of`` is supplied, ``cutoff_floor = floor(utc(as_of), bar_freq)``
    so a just-closed bar is retained even before the first tick of the new bar
    arrives. When ``as_of`` is ``None`` (legacy call sites), falls back to
    ``ts_series.max().floor(bar_freq)``.
    """
    bm = _validate_bar_minutes(bar_minutes)
    valid_ts = _to_utc_datetime(ts_series).dropna()
    if valid_ts.empty:
        return None

    bar_freq = f"{bm}min"
    if as_of is not None:
        as_of_ts = pd.Timestamp(as_of)
        if pd.isna(as_of_ts):
            raise ValueError(f"as_of must be a valid timestamp, got {as_of!r}")
        if as_of_ts.tzinfo is None:
            as_of_ts = as_of_ts.tz_localize("UTC")
        else:
            as_of_ts = as_of_ts.tz_convert("UTC")
        return as_of_ts.floor(bar_freq)
    return valid_ts.max().floor(bar_freq)


def is_latest_bar_fresh(
    latest_bar_open: pd.Timestamp | datetime,
    *,
    cutoff_floor: pd.Timestamp | datetime,
    bar_minutes: int = 1,
    max_staleness_bars: int | None = 0,
) -> bool:
    """Return True iff ``latest_bar_open`` is a completed bar at or before
    ``cutoff_floor - bar_minutes`` and within ``max_staleness_bars`` of it."""
    bm = _validate_bar_minutes(bar_minutes)
    staleness_limit = _validate_max_staleness_bars(max_staleness_bars)

    cutoff = pd.Timestamp(cutoff_floor)
    if pd.isna(cutoff):
        raise ValueError(
            f"cutoff_floor must be a valid timestamp, got {cutoff_floor!r}"
        )
    cutoff = cutoff.tz_localize("UTC") if cutoff.tzinfo is None else cutoff.tz_convert("UTC")

    bar_open = pd.Timestamp(latest_bar_open)
    if pd.isna(bar_open):
        return False
    bar_open = (
        bar_open.tz_localize("UTC")
        if bar_open.tzinfo is None
        else bar_open.tz_convert("UTC")
    )

    expected_open = cutoff - pd.Timedelta(minutes=bm)
    if bar_open > expected_open:
        return False
    if staleness_limit is None:
        return True
    min_allowed = expected_open - pd.Timedelta(minutes=bm * staleness_limit)
    return bool(bar_open >= min_allowed)


def _attach_bar_metadata(
    row: pd.Series,
    *,
    bar_open: pd.Timestamp | datetime,
    bar_minutes: int,
) -> pd.Series:
    """Copy ``row`` and attach UTC ``bar_open_ts`` / ``bar_close_ts`` / ``bar_minutes``."""
    out = row.copy()
    open_ts = pd.Timestamp(bar_open)
    if open_ts.tzinfo is None:
        open_ts = open_ts.tz_localize("UTC")
    else:
        open_ts = open_ts.tz_convert("UTC")
    out.attrs["bar_open_ts"] = open_ts
    out.attrs["bar_close_ts"] = open_ts + pd.Timedelta(minutes=int(bar_minutes))
    out.attrs["bar_minutes"] = int(bar_minutes)
    return out


def build_latest_feature_row(
    df_seconds: pd.DataFrame,
    *,
    bar_minutes: int = 1,
    as_of: pd.Timestamp | datetime | None = None,
    max_staleness_bars: int | None = 0,
) -> pd.Series | None:
    """Build a single feature row for **live inference** at time of call.

    Delegates to :func:`build_latest_inference_bar` so both helpers share the
    exact same cutoff, deduplication, freshness, and price-validity semantics.
    """
    res = build_latest_inference_bar(
        df_seconds,
        bar_minutes=bar_minutes,
        as_of=as_of,
        max_staleness_bars=max_staleness_bars,
    )
    return res[0] if res is not None else None


def build_latest_inference_bar(
    df_seconds: pd.DataFrame,
    *,
    bar_minutes: int = 1,
    as_of: pd.Timestamp | datetime | None = None,
    max_staleness_bars: int | None = 0,
) -> tuple[pd.Series, float] | None:
    """Build ``(features, close_microprice)`` for the most recent COMPLETE bar.

    When ``as_of`` is provided, uses ``floor(as_of, bar_minutes)`` as the
    in-flight cutoff and rejects stale bars older than ``max_staleness_bars``
    behind the expected just-closed bar. Attaches ``bar_open_ts``,
    ``bar_close_ts``, and ``bar_minutes`` in ``features.attrs``.
    """
    _validate_max_staleness_bars(max_staleness_bars)
    bm = _validate_bar_minutes(bar_minutes)
    if df_seconds.empty:
        return None

    df = df_seconds.copy()
    df["ts"] = _to_utc_datetime(df["ts"])
    cutoff_floor = resolve_inference_cutoff(
        df["ts"], bar_minutes=bm, as_of=as_of,
    )
    if cutoff_floor is None:
        return None

    df = df.loc[df["ts"] < cutoff_floor].copy()
    if df.empty:
        return None

    minute_df = aggregate_to_minute(df, bar_minutes=bm)
    if minute_df.empty:
        return None
    _ensure_single_symbol(minute_df, context="build_latest_inference_bar")

    last_bar_open = minute_df.iloc[-1]["minute"]
    if as_of is not None and not is_latest_bar_fresh(
        last_bar_open,
        cutoff_floor=cutoff_floor,
        bar_minutes=bm,
        max_staleness_bars=max_staleness_bars,
    ):
        return None

    last_close = _valid_positive_close(minute_df.iloc[-1]["microprice_close"])
    if last_close is None:
        return None

    feats = build_features(minute_df)
    if feats.empty:
        return None

    row = _attach_bar_metadata(
        feats.iloc[-1], bar_open=last_bar_open, bar_minutes=bm,
    )
    return row, last_close
