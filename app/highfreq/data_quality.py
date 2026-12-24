"""Offline Data Quality Audit Engine (NC-003 / NC-011 / Gate G1) &
source-semantics transfer guard.

Measures per-symbol data readiness without touching production databases:
* calendar coverage, missing seconds, and outage gap distribution
  (``> 5s``, ``> 60s``, ``max_gap_seconds``, top-K gap intervals);
* duplicate 1-second buckets and out-of-order arrivals;
* book & price validity (invalid/zero/NaN/Inf microprices, trade-only
  zero-book rows with ``n_updates <= 0`` and invalid microprice, negative
  spreads, non-finite OFI);
* freshness percentiles (``p50``/``p95``/``p99``) ONLY from genuine
  ``received_at - ts`` / ``ingested_at - ts`` deltas (explicitly refusing
  to misinterpret ``local_recv_ms`` intra-second spread as latency);
* bar-level eligibility under ``MIN_SECONDS_PER_MINUTE * bar_minutes``;
* deterministic ``dataset_sha256`` fingerprint and strict RFC-7159 JSON
  serialization.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from app.highfreq.feature_pipeline import (
    MIN_SECONDS_PER_MINUTE,
    aggregate_to_minute,
)

DATA_QUALITY_SCHEMA_VERSION: str = "2026-12-24.v1"
LIVE_ORDERBOOK_SOURCE_SEMANTICS: str = "live_orderbook_ofi_1s.v1"
KLINES_OHLC_PROXY_SOURCE_SEMANTICS: str = "binance_klines_ohlc_proxy.v1"

_BOOL_TYPES = (bool, np.bool_)


def _check_ratio(name: str, value: Any) -> float:
    if isinstance(value, _BOOL_TYPES) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite float in [0, 1], got {value!r}")
    v = float(value)
    if not math.isfinite(v) or not (0.0 <= v <= 1.0):
        raise ValueError(f"{name} must be in [0, 1], got {value!r}")
    return v


def _check_non_negative_float(name: str, value: Any) -> float:
    if isinstance(value, _BOOL_TYPES) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a non-negative finite float, got {value!r}")
    v = float(value)
    if not math.isfinite(v) or v < 0.0:
        raise ValueError(f"{name} must be >= 0 and finite, got {value!r}")
    return v


def _check_positive_int(name: str, value: Any) -> int:
    if isinstance(value, _BOOL_TYPES) or not isinstance(value, (int, np.integer)) or int(value) < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _check_bool(name: str, value: Any) -> bool:
    if not isinstance(value, _BOOL_TYPES):
        raise ValueError(f"{name} must be bool, got {value!r}")
    return bool(value)


def _to_utc_ns_coerce(series: pd.Series) -> pd.Series:
    """Coerce any timestamp series (ns/us/ms/s, PyArrow, naive, or strings) to
    ``datetime64[ns, UTC]`` with unparseable values mapped to ``NaT``."""
    if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
        try:
            s = pd.to_datetime(series, utc=True, format="ISO8601", errors="coerce")
        except (TypeError, ValueError):
            s = pd.to_datetime(series, utc=True, format="mixed", errors="coerce")
        else:
            still_bad = series.notna() & s.isna()
            if still_bad.any():
                fallback = pd.to_datetime(
                    series.loc[still_bad], utc=True, format="mixed", errors="coerce",
                )
                s.loc[still_bad] = fallback
    else:
        s = pd.to_datetime(series, utc=True, errors="coerce")
    if isinstance(s.dtype, pd.ArrowDtype):
        s = pd.to_datetime(s.astype("datetime64[ns, UTC]"), utc=True, errors="coerce")
    else:
        s = s.dt.as_unit("ns")
    return s


def _normalize_symbol_series(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Return ``(normalized_symbol_series, is_null_or_blank_mask)`` without
    converting ``None``/``NaN``/``pd.NA`` into fake strings like ``'NONE'``."""
    is_na = series.isna()
    norm = pd.Series("", index=series.index, dtype="object")
    non_na = ~is_na
    if non_na.any():
        norm.loc[non_na] = series.loc[non_na].astype(str).str.strip().str.upper()
    is_blank = is_na | (norm == "")
    return norm, is_blank


def _to_numeric_strict(series: pd.Series) -> np.ndarray:
    """Convert a pandas Series to float64, mapping booleans & non-numerics to NaN."""
    vals = []
    for v in series.tolist():
        if isinstance(v, _BOOL_TYPES) or v is None:
            vals.append(float("nan"))
        elif isinstance(v, (int, float, np.integer, np.floating)):
            vals.append(float(v))
        else:
            try:
                vals.append(float(v))
            except (TypeError, ValueError):
                vals.append(float("nan"))
    return np.asarray(vals, dtype=np.float64)


def _hash_lp(hasher: Any, tag: bytes, payload: bytes) -> None:
    hasher.update(len(tag).to_bytes(4, "big"))
    hasher.update(tag)
    hasher.update(len(payload).to_bytes(8, "big"))
    hasher.update(payload)


def _compute_seconds_dataset_sha256(df: pd.DataFrame) -> str:
    """Deterministic, type-tagged, collision-free SHA-256 over sorted rows & columns."""
    h = hashlib.sha256()
    cols = sorted(str(c) for c in df.columns)
    _hash_lp(h, b"schema_version", DATA_QUALITY_SCHEMA_VERSION.encode("utf-8"))
    _hash_lp(h, b"n_rows", str(len(df)).encode("ascii"))
    for c in cols:
        _hash_lp(h, b"col", c.encode("utf-8"))
    if df.empty:
        return h.hexdigest()

    work = df.copy()
    work["_ts_norm"] = _to_utc_ns_coerce(work["ts"])
    sym_norm, _ = _normalize_symbol_series(work["symbol"])
    work["_sym_norm"] = sym_norm
    work = work.sort_values(["_sym_norm", "_ts_norm"], kind="mergesort")

    for c in cols:
        s = work[c]
        if c == "ts":
            _hash_lp(h, b"col_type", b"datetime_ns")
            ns = work["_ts_norm"].astype("int64").to_numpy(dtype="<i8")
            _hash_lp(h, b"ts_ns", ns.tobytes())
        elif pd.api.types.is_datetime64_any_dtype(s) or (
            isinstance(s.dtype, pd.ArrowDtype) and "timestamp" in str(s.dtype)
        ):
            _hash_lp(h, b"col_type", b"datetime_ns")
            ns = _to_utc_ns_coerce(s).astype("int64").to_numpy(dtype="<i8")
            _hash_lp(h, c.encode("utf-8"), ns.tobytes())
        elif pd.api.types.is_bool_dtype(s):
            _hash_lp(h, b"col_type", b"bool")
            packed = bytearray()
            for v in s.tolist():
                if pd.isna(v):
                    packed.append(2)
                else:
                    packed.append(1 if bool(v) else 0)
            _hash_lp(h, c.encode("utf-8"), bytes(packed))
        elif pd.api.types.is_numeric_dtype(s):
            _hash_lp(h, b"col_type", b"float64")
            arr = np.asarray(s.to_numpy(dtype=np.float64, na_value=np.nan), dtype="<f8")
            arr = np.where(arr == 0.0, 0.0, arr)
            arr = np.where(np.isnan(arr), np.nan, arr)
            _hash_lp(h, c.encode("utf-8"), arr.tobytes())
        else:
            _hash_lp(h, b"col_type", b"str")
            _hash_lp(h, b"col_name", c.encode("utf-8"))
            for v in s.tolist():
                if pd.isna(v):
                    h.update(b"\x00")
                elif isinstance(v, _BOOL_TYPES):
                    h.update(b"\x02" + (b"\x01" if bool(v) else b"\x00"))
                else:
                    enc = str(v).encode("utf-8")
                    h.update(b"\x01" + len(enc).to_bytes(4, "big") + enc)
    return h.hexdigest()


@dataclass(frozen=True)
class DataQualityPolicy:
    """Gate G1 admission policy for 1-second market-data datasets."""

    min_coverage_ratio: float = 0.99
    max_gap_seconds: float = 60.0
    max_invalid_microprice_ratio: float = 0.0
    max_duplicate_ratio: float = 0.01
    min_eligible_bar_ratio: float = 0.95
    max_nonfinite_ofi_ratio: float = 0.0
    allow_trade_only_zero_book: bool = False
    allow_negative_spread: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "min_coverage_ratio", _check_ratio("min_coverage_ratio", self.min_coverage_ratio))
        object.__setattr__(self, "max_gap_seconds", _check_non_negative_float("max_gap_seconds", self.max_gap_seconds))
        object.__setattr__(
            self, "max_invalid_microprice_ratio",
            _check_ratio("max_invalid_microprice_ratio", self.max_invalid_microprice_ratio),
        )
        object.__setattr__(self, "max_duplicate_ratio", _check_ratio("max_duplicate_ratio", self.max_duplicate_ratio))
        object.__setattr__(
            self, "min_eligible_bar_ratio",
            _check_ratio("min_eligible_bar_ratio", self.min_eligible_bar_ratio),
        )
        object.__setattr__(
            self, "max_nonfinite_ofi_ratio",
            _check_ratio("max_nonfinite_ofi_ratio", self.max_nonfinite_ofi_ratio),
        )
        object.__setattr__(
            self, "allow_trade_only_zero_book",
            _check_bool("allow_trade_only_zero_book", self.allow_trade_only_zero_book),
        )
        object.__setattr__(
            self, "allow_negative_spread",
            _check_bool("allow_negative_spread", self.allow_negative_spread),
        )


@dataclass(frozen=True)
class GapSegment:
    """One missing-data interval between consecutive observed 1s buckets."""

    start_ts_iso: str
    end_ts_iso: str
    duration_seconds: float


@dataclass(frozen=True)
class SymbolQualityReport:
    """Per-symbol data quality summary."""

    symbol: str
    n_raw_rows: int
    n_invalid_ts: int
    n_unique_seconds: int
    n_duplicate_seconds: int
    n_out_of_order_rows: int
    start_ts_iso: str | None
    end_ts_iso: str | None
    calendar_span_seconds: int
    coverage_ratio: float
    n_missing_seconds: int
    n_gaps_gt_5s: int
    n_gaps_gt_60s: int
    max_gap_seconds: float
    gap_segments: list[GapSegment]
    n_invalid_microprice: int
    n_trade_only_zero_book: int
    n_negative_spread: int
    n_nonfinite_ofi: int
    freshness_ms_p50: float | None
    freshness_ms_p95: float | None
    freshness_ms_p99: float | None
    n_negative_freshness: int
    freshness_source: str
    bar_minutes: int
    n_total_bars: int
    n_eligible_bars: int
    eligible_bar_ratio: float
    admitted: bool
    rejection_reasons: list[str]


@dataclass(frozen=True)
class DatasetQualityReport:
    """Complete Gate G1 audit artifact for a multi-symbol dataset."""

    schema_version: str
    generated_at: str
    dataset_sha256: str
    bar_minutes: int
    n_total_rows: int
    policy: DataQualityPolicy
    symbols: dict[str, SymbolQualityReport]
    admitted: bool
    rejection_reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, sort_keys=True, allow_nan=False)


def _audit_one_symbol(
    symbol: str,
    g: pd.DataFrame,
    *,
    policy: DataQualityPolicy,
    bar_minutes: int,
    top_k_gaps: int,
) -> SymbolQualityReport:
    n_raw = len(g)
    ts_series = _to_utc_ns_coerce(g["ts"])
    valid_ts_mask = ts_series.notna()
    n_invalid_ts = int((~valid_ts_mask).sum())
    valid_ts = ts_series.loc[valid_ts_mask]

    # Out-of-order check on raw arrival order (normalized to ns)
    if len(valid_ts) >= 2:
        raw_ns = valid_ts.astype("int64").to_numpy()
        n_out_of_order = int((raw_ns[1:] < raw_ns[:-1]).sum())
    else:
        n_out_of_order = 0

    # 1-second bucket uniqueness & calendar span (unit-agnostic timedelta math)
    if valid_ts.empty:
        n_unique = 0
        n_dups = 0
        start_iso = None
        end_iso = None
        span_sec = 0
        coverage = 0.0
        n_missing = 0
        n_gaps_gt_5s = 0
        n_gaps_gt_60s = 0
        max_gap = 0.0
        top_gaps: list[GapSegment] = []
    else:
        ts_sec = valid_ts.dt.floor("1s")
        uniq_sec = pd.DatetimeIndex(ts_sec.unique()).sort_values().as_unit("ns")
        n_unique = len(uniq_sec)
        n_dups = len(valid_ts) - n_unique
        start_iso = uniq_sec[0].isoformat()
        end_iso = uniq_sec[-1].isoformat()
        span_sec = int((uniq_sec[-1] - uniq_sec[0]).total_seconds()) + 1
        coverage = float(n_unique / span_sec) if span_sec > 0 else 0.0
        n_missing = max(0, span_sec - n_unique)

        if len(uniq_sec) >= 2:
            deltas = (uniq_sec[1:] - uniq_sec[:-1]).total_seconds().to_numpy(dtype=np.float64)
            gap_durs = np.maximum(0.0, deltas - 1.0)
            n_gaps_gt_5s = int((gap_durs > 5.0).sum())
            n_gaps_gt_60s = int((gap_durs > 60.0).sum())
            max_gap = float(gap_durs.max())
            gap_idxs = np.flatnonzero(gap_durs > 0.0)
            ranked = sorted(
                gap_idxs.tolist(),
                key=lambda i: (-float(gap_durs[i]), int(uniq_sec.asi8[i])),
            )[:top_k_gaps]
            top_gaps = [
                GapSegment(
                    start_ts_iso=uniq_sec[i].isoformat(),
                    end_ts_iso=uniq_sec[i + 1].isoformat(),
                    duration_seconds=float(gap_durs[i]),
                )
                for i in ranked
            ]
        else:
            n_gaps_gt_5s = 0
            n_gaps_gt_60s = 0
            max_gap = 0.0
            top_gaps = []

    # Book & price validity checks
    mp_arr = _to_numeric_strict(g["microprice"])
    invalid_mp_mask = (~np.isfinite(mp_arr)) | (mp_arr <= 0.0)
    n_invalid_mp = int(invalid_mp_mask.sum())

    if "n_updates" in g.columns:
        upd_arr = _to_numeric_strict(g["n_updates"])
        zero_book_mask = ((~np.isfinite(upd_arr)) | (upd_arr <= 0.0)) & invalid_mp_mask
        n_trade_only_zero_book = int(zero_book_mask.sum())
    else:
        n_trade_only_zero_book = 0

    if "spread_bps" in g.columns:
        sp_arr = _to_numeric_strict(g["spread_bps"])
        n_neg_spread = int((np.isfinite(sp_arr) & (sp_arr < 0.0)).sum())
    else:
        n_neg_spread = 0

    if "ofi" in g.columns:
        ofi_arr = _to_numeric_strict(g["ofi"])
        n_nonfinite_ofi = int((~np.isfinite(ofi_arr)).sum())
    else:
        n_nonfinite_ofi = 0

    # Freshness percentiles ONLY from real receive/ingest timestamps
    fresh_p50 = fresh_p95 = fresh_p99 = None
    n_neg_fresh = 0
    fresh_src = "unavailable"
    for recv_col, src_label in (
        ("received_at", "received_at_minus_ts"),
        ("ingested_at", "ingested_at_minus_ts"),
    ):
        if recv_col in g.columns:
            recv_ts = _to_utc_ns_coerce(g[recv_col])
            both = valid_ts_mask & recv_ts.notna()
            if both.any():
                lat_ms = (recv_ts.loc[both] - ts_series.loc[both]).dt.total_seconds().to_numpy() * 1000.0
                lat_ms = lat_ms[np.isfinite(lat_ms)]
                if len(lat_ms) > 0:
                    n_neg_fresh = int((lat_ms < 0.0).sum())
                    p50, p95, p99 = np.percentile(lat_ms, [50, 95, 99])
                    fresh_p50, fresh_p95, fresh_p99 = float(p50), float(p95), float(p99)
                    fresh_src = src_label
                    break
    if fresh_src == "unavailable" and "local_recv_ms" in g.columns:
        fresh_src = "unavailable_local_recv_ms_is_intra_second_spread"

    # Bar-level readiness using exact aggregate_to_minute contract
    if valid_ts.empty:
        n_total_bars = 0
        n_eligible_bars = 0
        eligible_bar_ratio = 0.0
    else:
        n_total_bars = int(valid_ts.dt.floor(f"{bar_minutes}min").nunique())
        agg_input = pd.DataFrame({
            "ts": ts_series,
            "symbol": symbol,
            "microprice": mp_arr,
            "ofi": _to_numeric_strict(g["ofi"]) if "ofi" in g.columns else 0.0,
            "depth_imb": _to_numeric_strict(g["depth_imb"]) if "depth_imb" in g.columns else 0.0,
            "spread_bps": _to_numeric_strict(g["spread_bps"]) if "spread_bps" in g.columns else 0.0,
            "trade_imb": _to_numeric_strict(g["trade_imb"]) if "trade_imb" in g.columns else 0.0,
            "n_updates": _to_numeric_strict(g["n_updates"]) if "n_updates" in g.columns else 1.0,
        })
        bars = aggregate_to_minute(agg_input, bar_minutes=bar_minutes)
        if bars.empty:
            n_eligible_bars = 0
        else:
            b_mp = _to_numeric_strict(bars["microprice_close"])
            b_obs = (
                bars["close_observed"].astype(bool).to_numpy()
                if "close_observed" in bars.columns
                else np.ones(len(bars), dtype=bool)
            )
            n_eligible_bars = int((b_obs & np.isfinite(b_mp) & (b_mp > 0.0)).sum())
        eligible_bar_ratio = float(n_eligible_bars / n_total_bars) if n_total_bars > 0 else 0.0

    # Evaluate Gate G1 admission rules
    reasons: list[str] = []
    if n_unique == 0:
        reasons.append(f"{symbol}: no valid timestamps observed")
    if n_invalid_ts > 0:
        reasons.append(f"{symbol}: {n_invalid_ts} invalid/NaT timestamps")
    if coverage < policy.min_coverage_ratio:
        reasons.append(
            f"{symbol}: coverage_ratio={coverage:.4f} < min_coverage_ratio={policy.min_coverage_ratio:.4f}"
        )
    if max_gap > policy.max_gap_seconds:
        reasons.append(
            f"{symbol}: max_gap_seconds={max_gap:.1f}s > max_gap_seconds={policy.max_gap_seconds:.1f}s"
        )
    inv_ratio = float(n_invalid_mp / n_raw) if n_raw > 0 else 0.0
    if inv_ratio > policy.max_invalid_microprice_ratio:
        reasons.append(
            f"{symbol}: invalid_microprice_ratio={inv_ratio:.4f} ({n_invalid_mp}/{n_raw}) "
            f"> max={policy.max_invalid_microprice_ratio:.4f}"
        )
    if not policy.allow_trade_only_zero_book and n_trade_only_zero_book > 0:
        reasons.append(
            f"{symbol}: {n_trade_only_zero_book} trade_only_zero_book rows detected"
        )
    dup_ratio = float(n_dups / len(valid_ts)) if len(valid_ts) > 0 else 0.0
    if dup_ratio > policy.max_duplicate_ratio:
        reasons.append(
            f"{symbol}: duplicate_ratio={dup_ratio:.4f} > max_duplicate_ratio={policy.max_duplicate_ratio:.4f}"
        )
    if not policy.allow_negative_spread and n_neg_spread > 0:
        reasons.append(f"{symbol}: {n_neg_spread} negative spread_bps rows detected")
    nonfinite_ofi_ratio = float(n_nonfinite_ofi / n_raw) if n_raw > 0 else 0.0
    if nonfinite_ofi_ratio > policy.max_nonfinite_ofi_ratio:
        reasons.append(
            f"{symbol}: nonfinite_ofi_ratio={nonfinite_ofi_ratio:.4f} ({n_nonfinite_ofi}/{n_raw}) "
            f"> max={policy.max_nonfinite_ofi_ratio:.4f}"
        )
    if eligible_bar_ratio < policy.min_eligible_bar_ratio:
        reasons.append(
            f"{symbol}: eligible_bar_ratio={eligible_bar_ratio:.4f} "
            f"< min_eligible_bar_ratio={policy.min_eligible_bar_ratio:.4f} "
            f"(bar_minutes={bar_minutes}, min_seconds={MIN_SECONDS_PER_MINUTE * bar_minutes})"
        )

    return SymbolQualityReport(
        symbol=symbol,
        n_raw_rows=n_raw,
        n_invalid_ts=n_invalid_ts,
        n_unique_seconds=n_unique,
        n_duplicate_seconds=n_dups,
        n_out_of_order_rows=n_out_of_order,
        start_ts_iso=start_iso,
        end_ts_iso=end_iso,
        calendar_span_seconds=span_sec,
        coverage_ratio=coverage,
        n_missing_seconds=n_missing,
        n_gaps_gt_5s=n_gaps_gt_5s,
        n_gaps_gt_60s=n_gaps_gt_60s,
        max_gap_seconds=max_gap,
        gap_segments=top_gaps,
        n_invalid_microprice=n_invalid_mp,
        n_trade_only_zero_book=n_trade_only_zero_book,
        n_negative_spread=n_neg_spread,
        n_nonfinite_ofi=n_nonfinite_ofi,
        freshness_ms_p50=fresh_p50,
        freshness_ms_p95=fresh_p95,
        freshness_ms_p99=fresh_p99,
        n_negative_freshness=n_neg_fresh,
        freshness_source=fresh_src,
        bar_minutes=bar_minutes,
        n_total_bars=n_total_bars,
        n_eligible_bars=n_eligible_bars,
        eligible_bar_ratio=eligible_bar_ratio,
        admitted=(len(reasons) == 0),
        rejection_reasons=reasons,
    )


def audit_seconds_quality(
    df_seconds: pd.DataFrame,
    *,
    policy: DataQualityPolicy | None = None,
    bar_minutes: int = 1,
    top_k_gaps: int = 10,
    now: datetime | None = None,
) -> DatasetQualityReport:
    """Audit a 1-second DataFrame and evaluate Gate G1 data-readiness policy."""
    if not isinstance(df_seconds, pd.DataFrame):
        raise ValueError(f"df_seconds must be a pandas DataFrame, got {type(df_seconds).__name__}")
    required_cols = {"ts", "symbol", "microprice"}
    missing = sorted(required_cols - set(df_seconds.columns))
    if missing:
        raise ValueError(f"df_seconds missing required columns: {missing}")

    pol = policy or DataQualityPolicy()
    bm = _check_positive_int("bar_minutes", bar_minutes)
    k_gaps = _check_positive_int("top_k_gaps", top_k_gaps)
    if now is None:
        now_utc = datetime.now(tz=timezone.utc)
    elif now.tzinfo is None:
        now_utc = now.replace(tzinfo=timezone.utc)
    else:
        now_utc = now.astimezone(timezone.utc)
    gen_ts = now_utc.isoformat()
    ds_sha = _compute_seconds_dataset_sha256(df_seconds)

    if df_seconds.empty:
        return DatasetQualityReport(
            schema_version=DATA_QUALITY_SCHEMA_VERSION,
            generated_at=gen_ts,
            dataset_sha256=ds_sha,
            bar_minutes=bm,
            n_total_rows=0,
            policy=pol,
            symbols={},
            admitted=False,
            rejection_reasons=["dataset is empty"],
        )

    sym_col, blank_mask = _normalize_symbol_series(df_seconds["symbol"])
    symbols_out: dict[str, SymbolQualityReport] = {}
    all_reasons: list[str] = []

    n_blank_syms = int(blank_mask.sum())
    if n_blank_syms > 0:
        all_reasons.append(f"dataset contains {n_blank_syms} null or blank symbol rows")

    valid_syms = sorted(sym_col.loc[~blank_mask].unique().tolist())
    for sym in valid_syms:
        sub = df_seconds.loc[(~blank_mask) & (sym_col == sym)]
        srep = _audit_one_symbol(
            sym, sub, policy=pol, bar_minutes=bm, top_k_gaps=k_gaps,
        )
        symbols_out[sym] = srep
        all_reasons.extend(srep.rejection_reasons)

    return DatasetQualityReport(
        schema_version=DATA_QUALITY_SCHEMA_VERSION,
        generated_at=gen_ts,
        dataset_sha256=ds_sha,
        bar_minutes=bm,
        n_total_rows=len(df_seconds),
        policy=pol,
        symbols=symbols_out,
        admitted=(len(all_reasons) == 0 and len(symbols_out) > 0),
        rejection_reasons=all_reasons,
    )


# ────────────────────────────────────────────────────────────────────────────
# Source-semantics transfer guard (klines proxy vs live L2 orderbook)
# ────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class SourceTransferCheck:
    """Compatibility audit between training data source and live serving source."""

    train_source: str
    serve_source: str
    feature_set: str
    compatible: bool
    incompatible_features: list[str]
    warnings: list[str]


def check_source_semantics_transfer(
    *,
    train_source: str,
    serve_source: str,
    feature_set: str,
) -> SourceTransferCheck:
    """Verify whether a model trained on ``train_source`` can transfer cleanly
    to ``serve_source`` without silent feature semantic drift.
    """
    for name, val in (
        ("train_source", train_source),
        ("serve_source", serve_source),
        ("feature_set", feature_set),
    ):
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"{name} must be a non-empty string, got {val!r}")

    t_src = train_source.strip()
    s_src = serve_source.strip()
    fs = feature_set.strip().lower()

    if t_src == s_src:
        return SourceTransferCheck(
            train_source=t_src,
            serve_source=s_src,
            feature_set=fs,
            compatible=True,
            incompatible_features=[],
            warnings=[],
        )

    pair = {t_src, s_src}
    if pair == {KLINES_OHLC_PROXY_SOURCE_SEMANTICS, LIVE_ORDERBOOK_SOURCE_SEMANTICS}:
        if fs == "long_horizon":
            incompat = ["bar_volume_proxy", "spread_bps_mean"]
            warns = [
                "bar_volume_proxy semantic mismatch: klines encodes n_trades while live aggregator encodes L2 n_updates frames",
                "spread_bps_mean semantic mismatch: klines zero-fills 0.0 while live aggregator emits real bid-ask spread in bps",
                "OHLC microprice proxy vs live L2 volume-weighted microprice may shift tail return distributions",
            ]
            return SourceTransferCheck(
                train_source=t_src,
                serve_source=s_src,
                feature_set=fs,
                compatible=False,
                incompatible_features=incompat,
                warnings=warns,
            )
        incompat = [
            "ofi_sum", "ofi_mean", "ofi_std",
            "depth_imb_mean", "depth_imb_std", "depth_imb_last",
            "spread_bps_mean", "spread_bps_last", "spread_bps_max",
            "n_updates_sum",
        ]
        warns = [
            f"feature_set={fs!r} relies on L2 orderbook microstructure columns that are synthetic zeros in Binance klines",
        ]
        return SourceTransferCheck(
            train_source=t_src,
            serve_source=s_src,
            feature_set=fs,
            compatible=False,
            incompatible_features=incompat,
            warnings=warns,
        )

    return SourceTransferCheck(
        train_source=t_src,
        serve_source=s_src,
        feature_set=fs,
        compatible=False,
        incompatible_features=[],
        warnings=[
            f"source semantics mismatch: train_source={t_src!r} != serve_source={s_src!r}",
        ],
    )
