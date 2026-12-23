"""Unified, versioned fee-policy definitions for HFT simulation & paper trading.

Fixes audit finding F11 (fee schedule drift between ``backtest.py``,
``paper_trader.py``, ``fee_tiers.py``, and ``order_executor.py``).

IMPORTANT
---------
All schedules below are **historical research assumptions** recorded for
reproducible comparative evaluation (NOT live exchange fee-API queries).
Maker rebates (negative bps) require explicit exchange market-maker contracts
and must always be labelled as hypothetical tiers.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np

FEE_POLICY_VERSION: str = "2026-12-23.v1"

_BOOL_TYPES = (bool, np.bool_)

Venue = Literal["spot", "futures"]
OrderRole = Literal["maker", "taker"]


@dataclass(frozen=True)
class FeePolicy:
    """Explicit, versioned maker/taker fee schedule in basis points per side."""

    policy_id: str
    venue: Venue
    maker_fee_bps: float
    taker_fee_bps: float
    version: str = FEE_POLICY_VERSION
    description: str = ""
    is_historical_assumption: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.policy_id, str) or not self.policy_id.strip():
            raise ValueError(f"policy_id must be a non-empty string, got {self.policy_id!r}")
        if self.venue not in ("spot", "futures"):
            raise ValueError(f"venue must be 'spot' or 'futures', got {self.venue!r}")
        if isinstance(self.maker_fee_bps, _BOOL_TYPES) or not math.isfinite(float(self.maker_fee_bps)):
            raise ValueError(
                f"maker_fee_bps must be a finite number, got {self.maker_fee_bps!r}"
            )
        if isinstance(self.taker_fee_bps, _BOOL_TYPES) or not math.isfinite(float(self.taker_fee_bps)):
            raise ValueError(
                f"taker_fee_bps must be a finite number, got {self.taker_fee_bps!r}"
            )

    def per_side_bps(self, *, role: OrderRole = "taker") -> float:
        if role == "maker":
            return float(self.maker_fee_bps)
        if role == "taker":
            return float(self.taker_fee_bps)
        raise ValueError(f"role must be 'maker' or 'taker', got {role!r}")

    def blended_per_side_bps(self, maker_fill_rate: float) -> float:
        if isinstance(maker_fill_rate, _BOOL_TYPES) or not math.isfinite(float(maker_fill_rate)):
            raise ValueError(
                f"maker_fill_rate must be finite, got {maker_fill_rate!r}"
            )
        f = max(0.0, min(1.0, float(maker_fill_rate)))
        return f * float(self.maker_fee_bps) + (1.0 - f) * float(self.taker_fee_bps)

    def roundtrip_bps(self, *, role: OrderRole = "taker") -> float:
        return 2.0 * self.per_side_bps(role=role)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


FEE_POLICIES: dict[str, FeePolicy] = {
    "binance_spot_retail_bnb": FeePolicy(
        policy_id="binance_spot_retail_bnb",
        venue="spot",
        maker_fee_bps=7.5,
        taker_fee_bps=7.5,
        description="Binance Spot standard tier with BNB discount (historical assumption).",
    ),
    "binance_spot_standard": FeePolicy(
        policy_id="binance_spot_standard",
        venue="spot",
        maker_fee_bps=10.0,
        taker_fee_bps=10.0,
        description="Binance Spot tier-0 standard fee without BNB discount (historical assumption).",
    ),
    "binance_spot_vip5": FeePolicy(
        policy_id="binance_spot_vip5",
        venue="spot",
        maker_fee_bps=1.0,
        taker_fee_bps=3.0,
        description="Binance Spot VIP-5 maker/taker schedule (historical assumption).",
    ),
    "binance_spot_vip9": FeePolicy(
        policy_id="binance_spot_vip9",
        venue="spot",
        maker_fee_bps=0.0,
        taker_fee_bps=2.0,
        description="Binance Spot VIP-9 zero-maker schedule (historical assumption).",
    ),
    "binance_spot_mm_rebate": FeePolicy(
        policy_id="binance_spot_mm_rebate",
        venue="spot",
        maker_fee_bps=-0.4,
        taker_fee_bps=2.0,
        description="Hypothetical Binance Spot MM maker-rebate tier (requires contract).",
    ),
    "binance_futures_standard": FeePolicy(
        policy_id="binance_futures_standard",
        venue="futures",
        maker_fee_bps=2.0,
        taker_fee_bps=5.0,
        description="Binance USDM Perpetual Futures tier-0 schedule (historical assumption).",
    ),
    "frictionless_reference": FeePolicy(
        policy_id="frictionless_reference",
        venue="spot",
        maker_fee_bps=0.0,
        taker_fee_bps=0.0,
        description="Zero-fee analytical reference baseline.",
    ),
}


def get_fee_policy(policy_id: str) -> FeePolicy:
    """Resolve a named :class:`FeePolicy` from :data:`FEE_POLICIES`."""
    if policy_id not in FEE_POLICIES:
        raise ValueError(
            f"unknown fee_policy_id {policy_id!r}; available: {sorted(FEE_POLICIES)}"
        )
    return FEE_POLICIES[policy_id]


def default_fee_policy(venue: str = "spot") -> FeePolicy:
    """Canonical default historical fee policy for ``venue`` ('spot' or 'futures')."""
    if venue == "spot":
        return FEE_POLICIES["binance_spot_retail_bnb"]
    if venue == "futures":
        return FEE_POLICIES["binance_futures_standard"]
    raise ValueError(f"venue must be 'spot' or 'futures', got {venue!r}")
