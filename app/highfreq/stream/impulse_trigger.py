"""Strictly causal O(1)-per-second sub-bar microstructure impulse detector."""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any

_DEFAULT_SYMBOLS: tuple[str, ...] = ("BTCUSDT", "ETHUSDT", "BNBUSDT")
_MIN_STD = 1e-9
_MIN_PRIOR_WINDOWS = 30


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_positive_finite(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and 0 < val < math.inf


@dataclass(frozen=True, slots=True)
class ImpulseEvent:
    symbol: str
    ts_sec: int
    direction: int
    ofi_z: float
    trade_z: float
    composite_z: float
    microprice: float
    spread_bps: float
    window_bars_equiv: dict[str, Any]


@dataclass(frozen=True, slots=True)
class _SecSample:
    ts_sec: int
    microprice: float
    ofi: float
    depth_imb: float
    spread_bps: float
    trade_imb: float
    n_updates: int


class _RollingMoments:
    """O(1) bounded rolling mean and sample standard deviation (Welford with eviction)."""

    __slots__ = ("_maxlen", "_buf", "_mean", "_m2", "_run", "_last")

    def __init__(self, maxlen: int) -> None:
        self._maxlen = maxlen
        self._buf: deque[float] = deque()
        self._mean = 0.0
        self._m2 = 0.0
        self._run = 0
        self._last = 0.0

    def __len__(self) -> int:
        return len(self._buf)

    def mean_std(self) -> tuple[float, float]:
        n = len(self._buf)
        if n < 2:
            return (self._mean if n == 1 else 0.0), 0.0
        if self._run >= n:
            return self._last, 0.0
        var = self._m2 / (n - 1)
        return self._mean, math.sqrt(var) if var > 0.0 else 0.0

    def push(self, x: float) -> None:
        if len(self._buf) >= self._maxlen:
            old = self._buf.popleft()
            n_rem = len(self._buf)
            if n_rem == 0:
                self._mean = 0.0
                self._m2 = 0.0
            else:
                delta = old - self._mean
                self._mean -= delta / n_rem
                self._m2 = max(0.0, self._m2 - delta * (old - self._mean))
        self._buf.append(x)
        n = len(self._buf)
        if n == 1:
            self._mean, self._m2, self._run = x, 0.0, 1
        else:
            delta = x - self._mean
            self._mean += delta / n
            self._m2 = max(0.0, self._m2 + delta * (x - self._mean))
            self._run = self._run + 1 if x == self._last else 1
        self._last = x


@dataclass
class _SymbolState:
    max_history: int
    last_ts_sec: int | None = None
    last_trigger_sec: int | None = None
    window: deque[_SecSample] = field(default_factory=deque)
    max_mp: deque[tuple[int, float]] = field(default_factory=deque)
    min_mp: deque[tuple[int, float]] = field(default_factory=deque)
    ofi_sum: float = 0.0
    depth_imb_sum: float = 0.0
    trade_imb_sum: float = 0.0
    trade_imb_abs_sum: float = 0.0
    spread_bps_sum: float = 0.0
    n_updates_sum: int = 0
    ofi_hist: _RollingMoments = field(init=False)
    trade_hist: _RollingMoments = field(init=False)

    def __post_init__(self) -> None:
        self.ofi_hist = _RollingMoments(self.max_history)
        self.trade_hist = _RollingMoments(self.max_history)


def _parse_sample(row: dict[str, Any], allowed: frozenset[str]) -> tuple[str, _SecSample] | None:
    if not isinstance(row, dict):
        return None
    raw_sym = row.get("symbol")
    if not isinstance(raw_sym, str) or (sym := raw_sym.strip().upper()) not in allowed:
        return None
    ts_sec, n_upd = row.get("ts_sec"), row.get("n_updates")
    if isinstance(ts_sec, bool) or not isinstance(ts_sec, int):
        return None
    if isinstance(n_upd, bool) or not isinstance(n_upd, int) or n_upd <= 0:
        return None
    floats: list[float] = []
    for key in ("microprice", "ofi", "depth_imb", "spread_bps", "trade_imb"):
        val = row.get(key)
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return None
        fval = float(val)
        if not math.isfinite(fval):
            return None
        floats.append(fval)
    mp, ofi, dimb, spread, timb = floats
    if mp <= 0.0 or spread < 0.0:
        return None
    return sym, _SecSample(ts_sec, mp, ofi, dimb, spread, timb, n_upd)


class ImpulseDetector:
    """Strictly causal O(1)-per-second rolling 60s microstructure impulse detector."""

    def __init__(
        self,
        *,
        window_sec: int = 60,
        min_coverage_sec: int = 48,
        z_threshold: float = 3.0,
        cooldown_sec: int = 15,
        max_spread_bps: float = 15.0,
        symbols: tuple[str, ...] = _DEFAULT_SYMBOLS,
        min_history: int = _MIN_PRIOR_WINDOWS,
        max_history: int = 600,
    ) -> None:
        if (
            not _is_strict_int(window_sec)
            or not _is_strict_int(min_coverage_sec)
            or not 1 <= min_coverage_sec <= window_sec
        ):
            raise ValueError("Invalid window_sec or min_coverage_sec")
        if not _is_strict_int(cooldown_sec) or cooldown_sec < 0:
            raise ValueError("Invalid cooldown_sec")
        if not _is_positive_finite(z_threshold):
            raise ValueError("Invalid z_threshold")
        if not _is_positive_finite(max_spread_bps):
            raise ValueError("Invalid max_spread_bps")
        if not _is_strict_int(min_history) or min_history < _MIN_PRIOR_WINDOWS:
            raise ValueError(f"min_history must be an integer >= {_MIN_PRIOR_WINDOWS}")
        if not _is_strict_int(max_history) or max_history < min_history:
            raise ValueError("Invalid max_history")
        clean = tuple(dict.fromkeys(s.strip().upper() for s in symbols if isinstance(s, str) and s.strip()))
        if not clean:
            raise ValueError("symbols must be non-empty")
        self.window_sec = int(window_sec)
        self.min_coverage_sec = int(min_coverage_sec)
        self.z_threshold = float(z_threshold)
        self.cooldown_sec = int(cooldown_sec)
        self.max_spread_bps = float(max_spread_bps)
        self.symbols = clean
        self.min_history = int(min_history)
        self.max_history = int(max_history)
        self._allowed = frozenset(clean)
        self._states = {sym: _SymbolState(self.max_history) for sym in clean}

    def on_second(self, row: dict[str, Any]) -> ImpulseEvent | None:
        parsed = _parse_sample(row, self._allowed)
        if parsed is None:
            return None
        sym, s = parsed
        st = self._states[sym]
        if st.last_ts_sec is not None and s.ts_sec <= st.last_ts_sec:
            return None
        st.last_ts_sec = s.ts_sec

        cutoff = s.ts_sec - self.window_sec + 1
        while st.window and st.window[0].ts_sec < cutoff:
            old = st.window.popleft()
            st.ofi_sum -= old.ofi
            st.depth_imb_sum -= old.depth_imb
            st.trade_imb_sum -= old.trade_imb
            st.trade_imb_abs_sum -= abs(old.trade_imb)
            st.spread_bps_sum -= old.spread_bps
            st.n_updates_sum -= old.n_updates
        while st.max_mp and st.max_mp[0][0] < cutoff:
            st.max_mp.popleft()
        while st.min_mp and st.min_mp[0][0] < cutoff:
            st.min_mp.popleft()
        if not st.window:
            st.ofi_sum = st.depth_imb_sum = st.trade_imb_sum = st.trade_imb_abs_sum = st.spread_bps_sum = 0.0
            st.n_updates_sum = 0

        st.window.append(s)
        st.ofi_sum += s.ofi
        st.depth_imb_sum += s.depth_imb
        st.trade_imb_sum += s.trade_imb
        st.trade_imb_abs_sum += abs(s.trade_imb)
        st.spread_bps_sum += s.spread_bps
        st.n_updates_sum += s.n_updates
        while st.max_mp and st.max_mp[-1][1] <= s.microprice:
            st.max_mp.pop()
        st.max_mp.append((s.ts_sec, s.microprice))
        while st.min_mp and st.min_mp[-1][1] >= s.microprice:
            st.min_mp.pop()
        st.min_mp.append((s.ts_sec, s.microprice))

        n_sec = len(st.window)
        if n_sec < self.min_coverage_sec:
            return None

        ofi_60s, trade_60s = st.ofi_sum, st.trade_imb_sum
        event: ImpulseEvent | None = None
        cooldown_ok = st.last_trigger_sec is None or (s.ts_sec - st.last_trigger_sec) >= self.cooldown_sec
        history_ready = len(st.ofi_hist) >= max(_MIN_PRIOR_WINDOWS, self.min_history)
        if history_ready and s.spread_bps <= self.max_spread_bps and cooldown_ok:
            ofi_mean, ofi_std = st.ofi_hist.mean_std()
            trade_mean, trade_std = st.trade_hist.mean_std()
            if ofi_std >= _MIN_STD and trade_std >= _MIN_STD:
                ofi_z = (ofi_60s - ofi_mean) / ofi_std
                trade_z = (trade_60s - trade_mean) / trade_std
                if abs(ofi_z) >= self.z_threshold and ofi_z * trade_z >= 0.0:
                    st.last_trigger_sec = s.ts_sec
                    event = ImpulseEvent(
                        symbol=sym,
                        ts_sec=s.ts_sec,
                        direction=1 if ofi_z > 0.0 else -1,
                        ofi_z=ofi_z,
                        trade_z=trade_z,
                        composite_z=0.5 * (ofi_z + trade_z),
                        microprice=s.microprice,
                        spread_bps=s.spread_bps,
                        window_bars_equiv={
                            "bucket_sec": cutoff,
                            "n_sec": n_sec,
                            "microprice_open": st.window[0].microprice,
                            "microprice_high": st.max_mp[0][1],
                            "microprice_low": st.min_mp[0][1],
                            "microprice_close": s.microprice,
                            "ofi_sum": ofi_60s,
                            "ofi_mean": ofi_60s / n_sec,
                            "depth_imb_last": s.depth_imb,
                            "depth_imb_mean": st.depth_imb_sum / n_sec,
                            "trade_imb_sum": trade_60s,
                            "trade_imb_abs_sum": st.trade_imb_abs_sum,
                            "spread_bps_mean": st.spread_bps_sum / n_sec,
                            "n_updates_sum": st.n_updates_sum,
                        },
                    )
        # Strictly causal: current window enters prior_history AFTER evaluation.
        st.ofi_hist.push(ofi_60s)
        st.trade_hist.push(trade_60s)
        return event
