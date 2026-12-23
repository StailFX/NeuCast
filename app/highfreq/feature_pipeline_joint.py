"""Joint multi-symbol feature pipeline — ONE model trained on
BTC + ETH + BNB simultaneously with symbol identity as a feature.

Why this exists
===============

Today we have THREE separate CatBoost models, one per symbol. Each
sees only its own data — ~1500-3000 OOS bars after neutral-band drop.

Joint training gives ONE model trained on the **pooled** data
(~6000-9000 bars). Hypothesis:

* **Regularisation through shared parameters** — the model learns a
  single decision boundary that has to work for all 3 symbols, which
  prevents overfitting to per-symbol idiosyncrasies.
* **Larger training set** — 3× more data per fit.
* **Symbol identity as a feature** lets the model encode per-symbol
  shifts (e.g. "depth_imb mean is +0.05 lower on BNB vs BTC") without
  losing the shared signal.

Honest risks
------------

* **May UNDERPERFORM per-symbol models** if the symbols' dynamics are
  too different. Joint training assumes shared underlying signal.
* **Class balance shifts**: BTC's base rate ≈ 0.50, but if BNB's is
  0.51 in the training window the joint model picks up that bias.

Empirically tested via multi_horizon_eval --feature-sets joint.
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from app.highfreq.feature_pipeline import (
    FEATURE_COLUMNS as BASE_FEATURE_COLUMNS,
    build_features as build_base_features,
)

logger = logging.getLogger(__name__)


# Symbol-id features. CatBoost handles these as numeric (treats them
# like an ordinal lookup table); for the small symbol set we have,
# pure one-hot is equivalently expressive and simpler.
JOINT_SYMBOL_FEATURE_COLUMNS: list[str] = [
    "is_btc",  # 1 if symbol == BTCUSDT, else 0
    "is_eth",
    "is_bnb",
]

JOINT_FEATURE_COLUMNS: list[str] = list(BASE_FEATURE_COLUMNS) + list(JOINT_SYMBOL_FEATURE_COLUMNS)


# Joint + classical-TA features — pooled multi-symbol training with
# OHLC/RSI/Bollinger features (better suited for longer horizons).
# Same symbol-id one-hots appended for per-symbol identity.
def joint_long_horizon_columns() -> list[str]:
    """Build the canonical column order for joint+long_horizon mode.

    Centralised so trainer + predictor + tests can't drift."""
    from app.highfreq.feature_pipeline_long_horizon import (
        LONG_HORIZON_FEATURE_COLUMNS,
    )
    return list(LONG_HORIZON_FEATURE_COLUMNS) + list(JOINT_SYMBOL_FEATURE_COLUMNS)


def build_joint_long_horizon_features(minute_df: pd.DataFrame) -> pd.DataFrame:
    """Long-horizon TA features + symbol-id one-hots for joint training.

    Used at 5m / 15m / 60m horizons where microstructure decays but
    OHLC + EMA + RSI + Bollinger carry signal.
    """
    from app.highfreq.feature_pipeline_long_horizon import (
        build_long_horizon_features,
    )
    cols = joint_long_horizon_columns()
    if minute_df.empty:
        return pd.DataFrame(columns=cols)

    feats = build_long_horizon_features(minute_df)
    sym = minute_df["symbol"].astype(str).str.upper()
    feats["is_btc"] = (sym == "BTCUSDT").astype(float).values
    feats["is_eth"] = (sym == "ETHUSDT").astype(float).values
    feats["is_bnb"] = (sym == "BNBUSDT").astype(float).values
    return feats[cols].replace([np.inf, -np.inf], np.nan).fillna(0.0)


def build_joint_features(minute_df: pd.DataFrame) -> pd.DataFrame:
    """Compute base features + one-hot symbol identity.

    Input: per-bar frame from ``aggregate_to_minute``. The frame may
    contain MULTIPLE symbols — that's the point of joint training.

    Output: feature matrix with the pinned column order in
    :data:`JOINT_FEATURE_COLUMNS`. Same row order as input.
    """
    if minute_df.empty:
        return pd.DataFrame(columns=JOINT_FEATURE_COLUMNS)

    base = build_base_features(minute_df)

    sym = minute_df["symbol"].astype(str).str.upper()
    base["is_btc"] = (sym == "BTCUSDT").astype(float).values
    base["is_eth"] = (sym == "ETHUSDT").astype(float).values
    base["is_bnb"] = (sym == "BNBUSDT").astype(float).values

    return base[JOINT_FEATURE_COLUMNS].replace(
        [np.inf, -np.inf], np.nan,
    ).fillna(0.0)


def make_joint_supervised(
    df_secs_by_symbol: dict[str, pd.DataFrame],
    *,
    horizon: int = 1,
    neutral_band_bps: float = 1.0,
    bar_minutes: int = 1,
    use_long_horizon_features: bool = False,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Pool seconds frames across symbols and build a unified
    (X, y, meta) supervised dataset.

    Build histories per symbol before filtering by the target. Restore
    chronological ordering across symbols for pooled walk-forward splits.
    """
    from app.highfreq.feature_pipeline import aggregate_to_minute, select_supervised_rows

    frames = [df for df in df_secs_by_symbol.values() if not df.empty]
    pooled = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    bars = aggregate_to_minute(pooled, bar_minutes=bar_minutes)
    builder = (
        build_joint_long_horizon_features if use_long_horizon_features else build_joint_features
    )
    X, y, meta = select_supervised_rows(
        bars, builder(bars), horizon=horizon,
        neutral_band_bps=neutral_band_bps, bar_minutes=bar_minutes,
    )
    order = meta["minute"].argsort(kind="stable")
    return (
        X.iloc[order].reset_index(drop=True),
        y.iloc[order].reset_index(drop=True),
        meta.iloc[order].reset_index(drop=True),
    )
