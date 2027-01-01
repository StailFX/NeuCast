"""Stateful, SIM-only portfolio limits. No orders, credentials or network access."""

from dataclasses import dataclass
import math
from types import MappingProxyType
from typing import ClassVar, Literal, Mapping


def _is_real_number(x: object) -> bool:
    """Reject bool explicitly because Python treats it as an int."""
    return not isinstance(x, bool) and isinstance(x, (int, float)) and math.isfinite(x)


@dataclass(frozen=True)
class AllocatorProfile:
    weights: Mapping[str, float]
    max_portfolio_dd_pct: float
    ladder: tuple[float, float, float]
    carry_allowed: bool
    daily_sleeve_loss_caps: Mapping[str, float]
    base_leverage: float
    floor_leverage: float
    vol_target_ann: float

    def __post_init__(self) -> None:
        if not all(_is_real_number(w) and 0 <= w <= 1 for w in self.weights.values()) or not math.isclose(
            sum(self.weights.values()), 1
        ):
            raise ValueError("invalid portfolio weights")
        if not all(_is_real_number(x) for x in (*self.ladder, self.max_portfolio_dd_pct)):
            raise ValueError("invalid portfolio ladder")
        start, reduce, stop = self.ladder
        if not 0 < start < reduce < stop == self.max_portfolio_dd_pct <= 100:
            raise ValueError("invalid portfolio ladder")
        if not all(_is_real_number(x) for x in (self.base_leverage, self.floor_leverage, self.vol_target_ann)):
            raise ValueError("invalid leverage or volatility")
        if self.base_leverage <= 0 or not 0 <= self.floor_leverage <= self.base_leverage or self.vol_target_ann <= 0:
            raise ValueError("invalid leverage or volatility")
        if not all(_is_real_number(x) and x >= 0 for x in self.daily_sleeve_loss_caps.values()):
            raise ValueError("invalid daily sleeve loss cap")
        object.__setattr__(self, "weights", MappingProxyType(dict(self.weights)))
        object.__setattr__(self, "daily_sleeve_loss_caps", MappingProxyType(dict(self.daily_sleeve_loss_caps)))


RETAIL_ALLOCATOR_PROFILE = AllocatorProfile(
    weights={"v52_4h": 0.85, "perp_1h": 0.10, "hft_1m": 0.0, "hft_5m": 0.0, "sniper": 0.0, "cash_reserve": 0.05},
    max_portfolio_dd_pct=15.0,
    ladder=(8.0, 12.0, 15.0),
    carry_allowed=False,
    daily_sleeve_loss_caps={"v52_4h": 3.5, "perp_1h": 2.0, "hft_1m": 0.5},
    base_leverage=2.0,
    floor_leverage=0.75,
    vol_target_ann=0.28,
)
FUND_VIP_ALLOCATOR_PROFILE = AllocatorProfile(
    weights={"v52_4h": 0.70, "perp_1h": 0.15, "hft_1m": 0.15, "hft_5m": 0.0, "sniper": 0.0, "cash_reserve": 0.0},
    max_portfolio_dd_pct=20.0,
    ladder=(10.0, 15.0, 20.0),
    carry_allowed=True,
    daily_sleeve_loss_caps={"v52_4h": 5.0, "perp_1h": 2.0, "hft_1m": 0.75},
    base_leverage=3.0,
    floor_leverage=1.0,
    vol_target_ann=0.42,
)


@dataclass(frozen=True)
class AllocationDirective:
    """Multipliers apply to the profile's target capital, not the whole account."""

    level: Literal["L0", "L1", "L2", "L3_KILL"]
    sleeve_multipliers: Mapping[str, float]
    perp_leverage_mult: float
    carry_leverage_cap: float
    halted_sleeves: frozenset[str]
    kill_switch_active: bool
    is_paper_only: ClassVar[bool] = True


class MultiHorizonRiskAllocator:
    """One instance per SIM account. Margin ratio and annual vol are fractions."""

    is_paper_only: ClassVar[bool] = True

    @staticmethod
    def _require_paper_only(value: object) -> None:
        if value is not True:
            raise ValueError("MultiHorizonRiskAllocator is strictly SIM/paper-only")

    def __setattr__(self, name: str, value: object) -> None:
        if name == "is_paper_only":
            self._require_paper_only(value)
            return
        super().__setattr__(name, value)

    def __init__(self, profile: AllocatorProfile = RETAIL_ALLOCATOR_PROFILE, *, is_paper_only: bool = True):
        self._require_paper_only(is_paper_only)
        self.profile = profile
        self._peak = 0.0
        self._last_ts = None
        self._open: dict[str, float] = {}
        self._stopped: set[str] = set()
        self._killed = False
        self._last: AllocationDirective | None = None
        self.last_reset_reason: str | None = None

    def evaluate_bar(
        self,
        utc_ts_sec: int,
        total_equity_usd: float,
        sleeve_equities: Mapping[str, float],
        *,
        cross_margin_ratio: float = 0.0,
        realized_vol_ann: float | None = None,
        futures_fee_bps: float = 5.0,
    ) -> AllocationDirective:
        p = self.profile
        if not all(
            _is_real_number(x)
            for x in (utc_ts_sec, total_equity_usd, cross_margin_ratio, futures_fee_bps, *sleeve_equities.values())
        ):
            raise ValueError("invalid numeric allocator input")
        if cross_margin_ratio < 0 or (
            realized_vol_ann is not None and (not _is_real_number(realized_vol_ann) or realized_vol_ann < 0)
        ):
            raise ValueError("invalid margin or volatility")
        if self._last_ts is not None and utc_ts_sec < self._last_ts:
            raise ValueError("bars must be chronological")
        if self._last_ts is None or utc_ts_sec // 86400 != self._last_ts // 86400:
            self._open.clear()
            self._stopped.clear()
        self._last_ts = utc_ts_sec
        for sleeve, cap in p.daily_sleeve_loss_caps.items():
            if sleeve in sleeve_equities and p.weights[sleeve]:
                value = sleeve_equities[sleeve]
                start = self._open.setdefault(sleeve, value)
                if value <= 0 or (start - value) * 100 >= start * cap - 1e-10:
                    self._stopped.add(sleeve)

        self._peak = max(self._peak, total_equity_usd)
        dd = (self._peak - total_equity_usd) * 100 / self._peak if self._peak else 100.0
        l1, l2, l3 = p.ladder
        self._killed |= dd >= l3 or cross_margin_ratio > 0.35
        mult = {s: float(w > 0) for s, w in p.weights.items()}
        satellites = ("perp_1h", "hft_1m", "hft_5m", "sniper")
        level = "L0"
        leverage = 1.0
        if self._killed:
            level, leverage = "L3_KILL", 0.0
            mult = {s: float(s == "cash_reserve") for s in mult}
        elif dd >= l2:
            level, leverage = "L2", p.floor_leverage / p.base_leverage
            for s in satellites:
                mult[s] = 0.0
        elif dd >= l1:
            level = "L1"
            leverage = 1 - 0.5 * (dd - l1) / (l2 - l1)
            for s in satellites:
                if p.weights[s]:
                    target = p.weights[s] * total_equity_usd
                    mult[s] = min(1.0, max(0.0, sleeve_equities.get(s, 0) / target))
        if realized_vol_ann:
            leverage = min(leverage, p.vol_target_ann / (p.base_leverage * realized_vol_ann))
        for s in self._stopped:
            mult[s] = 0.0
        halted = frozenset(s for s in mult if s != "cash_reserve" and not mult[s])
        if "v52_4h" in halted:
            leverage = 0.0
        carry = float(p.carry_allowed and futures_fee_bps < 4.0 and "v52_4h" not in halted)
        self._last = AllocationDirective(level, MappingProxyType(mult), leverage, carry, halted, self._killed)
        return self._last

    @staticmethod
    def clamp_symbol_notional(
        symbol: str,
        target_notional_usd: float,
        equity_usd: float,
        *,
        adv_4h_usd: float | None = None,
        oi_usd: float | None = None,
        max_symbol_weight: float = 0.06,
        leverage: float = 1.0,
    ) -> float:
        limits = (equity_usd, leverage, max_symbol_weight, *(x for x in (adv_4h_usd, oi_usd) if x is not None))
        if not _is_real_number(target_notional_usd) or not all(_is_real_number(x) and x >= 0 for x in limits):
            raise ValueError(f"invalid notional inputs for {symbol}")
        limit = min(abs(target_notional_usd), max_symbol_weight * leverage * equity_usd)
        if adv_4h_usd is not None:
            limit = min(limit, 0.01 * adv_4h_usd)
        if oi_usd is not None:
            limit = min(limit, 0.02 * oi_usd)
        return math.copysign(limit, target_notional_usd)

    def reset_kill_switch(self, operator_reason: str) -> None:
        if not isinstance(operator_reason, str) or not operator_reason.strip():
            raise ValueError("operator reason is required")
        self.last_reset_reason = operator_reason.strip()
        if self._killed:
            self._killed = False
            self._peak = 0.0
            self._last = None

    def format_prometheus_metrics(self) -> str:
        last = self._last
        lines = []
        for name, value in (
            ("level", int(last.level[1]) if last else 0),
            ("kill_switch", int(self._killed)),
            ("leverage_mult", last.perp_leverage_mult if last else 0.0),
        ):
            lines.extend([f"# TYPE neucast_allocator_{name} gauge", f"neucast_allocator_{name} {value}"])
        lines.append("# TYPE neucast_allocator_sleeve_halted gauge")
        for sleeve in self.profile.weights:
            if sleeve != "cash_reserve":
                halted = sleeve in last.halted_sleeves if last else True
                lines.append(f'neucast_allocator_sleeve_halted{{sleeve="{sleeve}"}} {int(halted)}')
        return "\n".join(lines) + "\n"
