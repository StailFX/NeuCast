"""Single-writer SIM guard. Approval commits the target immediately as a dry-run fill."""

from collections import Counter, deque
from dataclasses import dataclass, fields
from math import isnan, nan
from sys import float_info
from typing import Any, Sequence

from .execution import _HORIZONS, _SYMBOLS


def _finite(x):
    return type(x) in (int, float) and abs(x) <= float_info.max


def _book(symbol, horizon):
    return type(symbol) is str and symbol in _SYMBOLS and type(horizon) is str and horizon in _HORIZONS


@dataclass(frozen=True)
class RiskLimits:
    max_symbol_notional_usd: float = 3_500.0
    max_total_symbol_notional_usd: float = 6_000.0
    max_gross_notional_usd: float = 10_000.0
    max_daily_drawdown_usd: float = 300.0
    max_orders_per_10s: int = 12
    max_orders_per_60s: int = 45
    max_quote_age_ms: int = 500
    max_spread_bps: float = 25.0

    def __post_init__(self):
        for field in fields(self):
            value = getattr(self, field.name)
            if not _finite(value) or value <= 0 or (field.type is int and type(value) is not int):
                raise ValueError(f"Invalid {field.name}")


@dataclass(frozen=True)
class RiskDecision:
    allowed: bool
    reason: str
    approved_units: float | None = None
    client_order_id: str | None = None
    clamped_to_flatten: bool = False


class PreTradeRiskGuard:
    def __init__(self, limits: RiskLimits = RiskLimits(), *, is_dry_run_only: bool = True):
        if is_dry_run_only is not True:
            raise ValueError("Live order routing is prohibited outside Gate G6")
        self.is_dry_run_only = True
        self.limits = limits
        self._positions, self._marks, self._last_close = {}, {}, {}
        self._orders, self._rejected = deque(), Counter()
        self._approved, self._now = 0, -1
        self._drawdown = self._mismatch = self._pending = False

    @property
    def kill_switch_active(self) -> bool:
        return self._drawdown or self._mismatch or self._pending

    def reset_kill_switch(self, operator_reason: str) -> None:
        if not isinstance(operator_reason, str) or not operator_reason.strip():
            raise ValueError("Operator reason required")
        self._drawdown = self._mismatch = False
        if self._now >= 0:
            self._high = self._equity

    def _observe(self, now, equity):
        if type(now) is not int or now < max(0, self._now) or not _finite(equity):
            raise ValueError("Invalid clock or equity")
        if now // 86_400_000 != self._now // 86_400_000:
            self._high, self._drawdown = equity, False
        self._now, self._equity = now, equity
        self._high = max(self._high, equity)  # includes UTC opening equity
        if equity <= 0 or equity <= self._high - self.limits.max_daily_drawdown_usd:
            self._drawdown = True

    def _reject(self, reason):
        self._rejected[reason] += 1
        return RiskDecision(False, reason)

    def _notionals(self, positions):
        for (symbol, _), units in positions.items():
            if units:
                price, expiry = self._marks.get(symbol, (nan, -1))
                yield symbol, abs(units) * price if self._now <= expiry else nan

    def _exposure_gate(self, book, target, spread):
        limits = self.limits
        if self.kill_switch_active:
            return "kill_switch"
        if spread > limits.max_spread_bps:
            return "spread_circuit_breaker"
        totals = Counter()
        for symbol, usd in self._notionals({**self._positions, book: target}):
            if isnan(usd):
                return "stale_quote"
            totals[symbol] += usd
            if usd > limits.max_symbol_notional_usd or totals[symbol] > limits.max_total_symbol_notional_usd:
                return "symbol_notional_cap"
        if sum(totals.values()) > limits.max_gross_notional_usd:
            return "gross_notional_cap"

    def evaluate(self, *, symbol: str, horizon: str, close_sec: int, target_units: float,
                 mid_price: float, quote_age_ms: int, spread_bps: float, now_ms: int,
                 equity_usd: float, attempt: int = 0) -> RiskDecision:
        """Evaluate in nondecreasing UTC milliseconds, with increasing closes per book."""
        try:
            self._observe(now_ms, equity_usd)
        except ValueError:
            return self._reject("invalid_input")
        if (not _book(symbol, horizon) or not _finite(target_units)
                or any(type(i) is not int or not 0 <= i < 10**36 for i in (close_sec, attempt))):
            return self._reject("invalid_input")
        order_id = f"ncv3_{symbol[:-4].lower()}_{horizon}_{close_sec}_{attempt}"
        if len(order_id) > 36:
            return self._reject("invalid_input")
        if (not _finite(mid_price) or mid_price <= 0 or not _finite(spread_bps)
                or spread_bps < 0 or type(quote_age_ms) is not int or quote_age_ms < 0):
            return self._reject("invalid_quote")
        limits, key = self.limits, (symbol, horizon)
        if quote_age_ms > limits.max_quote_age_ms:
            return self._reject("stale_quote")
        self._marks[symbol] = float(mid_price), now_ms - quote_age_ms + limits.max_quote_age_ms
        if close_sec <= self._last_close.get(key, -1):
            return self._reject("duplicate_intent")
        old = self._positions.get(key, 0.0)
        if target_units == old:
            return self._reject("no_change")
        flip = old < 0 < target_units or target_units < 0 < old
        clamp = flip and self.kill_switch_active
        if clamp:
            target_units = 0.0
        elif flip or abs(target_units) > abs(old):
            if reason := self._exposure_gate(key, target_units, spread_bps):
                return self._reject(reason)
        while self._orders and self._orders[0] <= now_ms - 60_000:
            self._orders.popleft()
        n = limits.max_orders_per_10s
        if (len(self._orders) >= limits.max_orders_per_60s
                or (len(self._orders) >= n and self._orders[-n] > now_ms - 10_000)):
            return self._reject("rate_limit")
        self._orders.append(now_ms)
        self._approved += 1
        self._last_close[key], self._positions[key] = close_sec, target_units
        return RiskDecision(True, "approved", target_units, order_id, clamp)

    def reconcile_positions(self, venue_positions: dict[tuple[str, str], float], *, equity_usd: float,
                            now_ms: int, tolerance: float = 1e-9, accept_authoritative: bool = False,
                            open_orders: Sequence[tuple[str, str, int]] = ()) -> dict[str, Any]:
        """Reserve outstanding closes. Only a fresh empty order snapshot clears pending risk."""
        if (not _finite(tolerance) or tolerance < 0 or type(accept_authoritative) is not bool
                or any(not _book(s, h) or not _finite(u) for (s, h), u in venue_positions.items())):
            raise ValueError("Invalid reconciliation")
        closes = self._last_close.copy()
        for s, h, close in open_orders:
            if not _book(s, h) or type(close) is not int or close < 0:
                raise ValueError("Invalid open order")
            closes[s, h] = max(closes.get((s, h), -1), close)
        self._observe(now_ms, equity_usd)
        delta = {k: venue_positions.get(k, 0.0) - self._positions.get(k, 0.0)
                 for k in self._positions.keys() | venue_positions.keys()}
        discrepancies = {k: v for k, v in delta.items() if abs(v) > tolerance}
        self._positions, self._last_close = venue_positions.copy(), closes
        self._pending = bool(open_orders)
        mismatch = bool(discrepancies) and not accept_authoritative
        self._mismatch |= mismatch
        return {"discrepancies": discrepancies, "reason": "reconciliation_mismatch" if mismatch else "reconciled",
                "kill_switch_active": self.kill_switch_active}

    def format_risk_metrics(self) -> str:
        prefix = "neucast_stream_risk_"
        gross = sum(usd for _, usd in self._notionals(self._positions))
        lines = [f"{prefix}kill_switch_active {int(self.kill_switch_active)}",
                 f"{prefix}approved_total {self._approved}",
                 f"{prefix}gross_notional_usd {gross}"]
        lines.extend(f'{prefix}rejected_total{{reason="{r}"}} {n}' for r, n in sorted(self._rejected.items()))
        return "\n".join(lines) + "\n"
