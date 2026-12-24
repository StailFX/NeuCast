"""TDD regression suite for NC-011 (NC-003 Data Quality Engine + Audit F07 +
remaining local pipeline & tooling defects):

1. `app.highfreq.data_quality`: per-symbol coverage, gaps, duplicates,
   out-of-order ticks, invalid/zero/NaN/Inf microprices, trade-only zero-book
   rows, negative spreads, freshness percentiles, bar eligibility, G1 admission
   policy, deterministic dataset SHA-256, and strict RFC-7159 JSON output.
2. `check_source_semantics_transfer`: detects klines-to-live feature transfer
   mismatch on `bar_volume_proxy` and `spread_bps_mean`.
3. `feature_pipeline_microstructure_v3`: single missing futures bar produces
   `basis_change_bps == 0.0` (on BOTH missing and rebound bars) and
   `ofi_diff_sum == 0.0` (never `-spot_ofi_sum`), and rejects non-positive
   futures/mark prices without `-10,000 bps` spikes.
4. `feature_pipeline_long_horizon`: Wilder RSI returns `100.0` for strictly
   increasing prices, `0.0` for strictly decreasing prices, `50.0` for flat.
5. `tools.train_hft_60m`: passes `--bar-minutes 60 --horizon 1` (never 60h!).
6. `tools.binance_klines_download`: stamps `SOURCE_SEMANTICS_VERSION` on both
   DataFrame attrs and Parquet schema metadata.
7. `docs/highfreq/deploy/neucast-highfreq-trainer@.service`: fixes F07 template
   away from `--frozen-holdout-days 0` / `--since-hours 93`.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.highfreq.feature_pipeline_long_horizon import (
    _rsi,
    build_long_horizon_features,
)
from app.highfreq.feature_pipeline_microstructure_v3 import (
    build_futures_basis_block,
)


def _clean_seconds(
    n_seconds: int = 180,
    *,
    symbol: str = "BTCUSDT",
    start: str = "2026-05-24T12:00:00Z",
    base_price: float = 80_000.0,
) -> pd.DataFrame:
    t0 = pd.Timestamp(start)
    ts = [t0 + pd.Timedelta(seconds=i) for i in range(n_seconds)]
    return pd.DataFrame({
        "ts": ts,
        "symbol": symbol,
        "ofi": np.linspace(-0.5, 0.5, n_seconds),
        "microprice": base_price + np.arange(n_seconds) * 0.1,
        "depth_imb": 0.1,
        "spread_bps": 1.0,
        "trade_imb": 0.01,
        "n_updates": 5,
        "local_recv_ms": 12.0,
    })


# ────────────────────────────────────────────────────────────────────────────
# 1. NC-003 Data Quality Audit Engine (Gate G1)
# ────────────────────────────────────────────────────────────────────────────


def test_nc003_clean_dataset_passes_g1_quality_gate():
    from app.highfreq.data_quality import (
        DATA_QUALITY_SCHEMA_VERSION,
        DataQualityPolicy,
        audit_seconds_quality,
    )

    df = pd.concat([
        _clean_seconds(180, symbol="BTCUSDT", base_price=80_000.0),
        _clean_seconds(180, symbol="ETHUSDT", base_price=3_000.0),
    ], ignore_index=True)
    # Add true received_at 150ms after ts so freshness percentiles are measured
    df["received_at"] = df["ts"] + pd.Timedelta(milliseconds=150)

    rep = audit_seconds_quality(df, policy=DataQualityPolicy())
    assert rep.schema_version == DATA_QUALITY_SCHEMA_VERSION
    assert rep.admitted is True
    assert rep.rejection_reasons == []
    assert len(rep.dataset_sha256) == 64
    assert set(rep.symbols.keys()) == {"BTCUSDT", "ETHUSDT"}

    btc = rep.symbols["BTCUSDT"]
    assert btc.n_raw_rows == 180
    assert btc.n_unique_seconds == 180
    assert btc.n_duplicate_seconds == 0
    assert btc.n_out_of_order_rows == 0
    assert btc.coverage_ratio == pytest.approx(1.0)
    assert btc.max_gap_seconds == pytest.approx(0.0)
    assert btc.n_invalid_microprice == 0
    assert btc.n_trade_only_zero_book == 0
    assert btc.n_eligible_bars == 3
    assert btc.eligible_bar_ratio == pytest.approx(1.0)
    assert btc.freshness_ms_p50 == pytest.approx(150.0)
    assert btc.freshness_ms_p95 == pytest.approx(150.0)
    assert btc.freshness_ms_p99 == pytest.approx(150.0)
    assert btc.freshness_source == "received_at_minus_ts"

    # Strict RFC-7159 JSON round-trip & deterministic fingerprint
    raw_json = rep.to_json()
    parsed = json.loads(raw_json)
    assert parsed["admitted"] is True
    rep2 = audit_seconds_quality(df, policy=DataQualityPolicy())
    assert rep2.dataset_sha256 == rep.dataset_sha256


def test_nc003_detects_gaps_duplicates_out_of_order_and_trade_only_zero_book():
    from app.highfreq.data_quality import DataQualityPolicy, audit_seconds_quality

    df = _clean_seconds(180, symbol="BTCUSDT")
    # Inject a 75-second outage gap (drop rows 60..134 inclusive)
    df = pd.concat([df.iloc[:60], df.iloc[135:]], ignore_index=True)
    # Inject a duplicate timestamp row
    dup = df.iloc[[5]].copy()
    df = pd.concat([df, dup], ignore_index=True)
    # Inject a trade-only zero-book row (microprice=0, n_updates=0)
    df.loc[10, "microprice"] = 0.0
    df.loc[10, "n_updates"] = 0
    # Inject a negative spread and NaN OFI
    df.loc[12, "spread_bps"] = -0.5
    df.loc[13, "ofi"] = float("nan")

    rep = audit_seconds_quality(df, policy=DataQualityPolicy())
    assert rep.admitted is False
    btc = rep.symbols["BTCUSDT"]
    assert btc.n_duplicate_seconds == 1
    assert btc.n_out_of_order_rows >= 1  # appended dup ts < previous ts
    assert btc.n_gaps_gt_5s >= 1
    assert btc.n_gaps_gt_60s == 1
    assert btc.max_gap_seconds == pytest.approx(75.0)
    assert btc.n_invalid_microprice == 1
    assert btc.n_trade_only_zero_book == 1
    assert btc.n_negative_spread == 1
    assert btc.n_nonfinite_ofi == 1
    assert btc.freshness_source == "unavailable_local_recv_ms_is_intra_second_spread"
    assert btc.freshness_ms_p50 is None
    assert any("coverage" in r or "gap" in r for r in rep.rejection_reasons)
    assert any("trade_only" in r or "invalid_microprice" in r for r in rep.rejection_reasons)


def test_nc003_source_semantics_transfer_guard():
    from app.highfreq.data_quality import (
        LIVE_ORDERBOOK_SOURCE_SEMANTICS,
        check_source_semantics_transfer,
    )
    from tools.binance_klines_download import SOURCE_SEMANTICS_VERSION

    # Transferring klines-pretrained long_horizon model to live orderbook serving
    # must flag bar_volume_proxy (n_trades vs n_updates) & spread_bps_mean (0 vs live).
    chk = check_source_semantics_transfer(
        train_source=SOURCE_SEMANTICS_VERSION,
        serve_source=LIVE_ORDERBOOK_SOURCE_SEMANTICS,
        feature_set="long_horizon",
    )
    assert chk.compatible is False
    assert "bar_volume_proxy" in chk.incompatible_features
    assert "spread_bps_mean" in chk.incompatible_features
    assert len(chk.warnings) >= 1

    # Same source semantics -> compatible
    ok = check_source_semantics_transfer(
        train_source=LIVE_ORDERBOOK_SOURCE_SEMANTICS,
        serve_source=LIVE_ORDERBOOK_SOURCE_SEMANTICS,
        feature_set="long_horizon",
    )
    assert ok.compatible is True
    assert ok.incompatible_features == []


# ────────────────────────────────────────────────────────────────────────────
# 2. Microstructure v3 single-bar futures gap & invalid price hardening
# ────────────────────────────────────────────────────────────────────────────


def test_v3_single_futures_gap_does_not_create_fake_basis_spike_or_neg_spot_ofi():
    """Audit regression: when a single futures minute is missing between two
    populated minutes with +10 bps basis, basis_change_bps MUST be 0.0 on BOTH
    the missing bar AND the rebound bar (NOT -10/+10 bps), and ofi_diff_sum MUST
    be 0.0 on the missing bar (NOT -spot_ofi_sum)."""
    t0 = pd.Timestamp("2026-05-24T00:00:00Z")
    spot = pd.DataFrame({
        "minute": [t0 + pd.Timedelta(minutes=i) for i in range(4)],
        "symbol": ["BTCUSDT"] * 4,
        "microprice_close": [80_000.0, 80_000.0, 80_000.0, 80_000.0],
        "ofi_sum": [12.0, 15.0, 20.0, 18.0],
    })
    # Populate futures for minutes 0, 2, 3 ONLY (minute 1 is MISSING!)
    rows = []
    for m in (0, 2, 3):
        fut_px = 80_000.0 * (1.0 + 10.0 / 1e4)  # constant +10 bps basis
        for s in range(60):
            rows.append({
                "ts": t0 + pd.Timedelta(minutes=m, seconds=s),
                "symbol": "BTCUSDT",
                "ofi": 0.2,
                "microprice": fut_px,
                "depth_imb": 0.0,
                "spread_bps": 1.0,
                "trade_imb": 0.0,
                "n_updates": 5,
                "mark_price": fut_px,
                "funding_rate": 0.0001,
            })
    fut = pd.DataFrame(rows)
    out = build_futures_basis_block(spot, fut, bar_minutes=1)

    # Bar 0: basis=+10 bps
    assert out.loc[0, "basis_bps_close"] == pytest.approx(10.0, abs=1e-6)
    # Bar 1 (missing futures): NO -10 bps shock and NO -spot_ofi_sum (-15.0)!
    assert out.loc[1, "basis_bps_close"] == pytest.approx(0.0)
    assert out.loc[1, "basis_change_bps"] == pytest.approx(0.0)
    assert out.loc[1, "ofi_diff_sum"] == pytest.approx(0.0)
    assert out.loc[1, "mark_premium_bps_close"] == pytest.approx(0.0)
    # Bar 2 (rebound after missing bar): NO fake +10 bps basis_change shock!
    assert out.loc[2, "basis_bps_close"] == pytest.approx(10.0, abs=1e-6)
    assert out.loc[2, "basis_change_bps"] == pytest.approx(0.0)
    # Bar 3 (consecutive valid bars with constant basis): diff == 0.0
    assert out.loc[3, "basis_change_bps"] == pytest.approx(0.0)

    # Non-positive futures/mark prices must NOT produce -10,000 bps spikes
    bad_fut = fut.copy()
    bad_fut.loc[bad_fut["ts"] >= t0 + pd.Timedelta(minutes=3), "microprice"] = 0.0
    bad_fut.loc[bad_fut["ts"] >= t0 + pd.Timedelta(minutes=3), "mark_price"] = 0.0
    out_bad = build_futures_basis_block(spot, bad_fut, bar_minutes=1)
    assert out_bad.loc[3, "basis_bps_close"] == pytest.approx(0.0)
    assert out_bad.loc[3, "mark_premium_bps_close"] == pytest.approx(0.0)
    assert out_bad.loc[3, "basis_change_bps"] == pytest.approx(0.0)


# ────────────────────────────────────────────────────────────────────────────
# 3. Long-horizon Wilder RSI boundary fix (100 / 0 / 50)
# ────────────────────────────────────────────────────────────────────────────


def test_long_horizon_rsi_strictly_increasing_returns_100_not_50():
    """Audit regression: strictly increasing closes must give RSI=100.0
    (and rsi_extreme_flag=1.0), strictly decreasing -> 0.0, flat -> 50.0."""
    inc = pd.Series([100.0 + i for i in range(25)])
    dec = pd.Series([200.0 - i for i in range(25)])
    flat = pd.Series([100.0] * 25)

    rsi_inc = _rsi(inc, period=14)
    rsi_dec = _rsi(dec, period=14)
    rsi_flat = _rsi(flat, period=14)

    assert rsi_inc.iloc[0] == pytest.approx(50.0)
    assert (rsi_inc.iloc[1:] == 100.0).all()
    assert rsi_dec.iloc[0] == pytest.approx(50.0)
    assert (rsi_dec.iloc[1:] == 0.0).all()
    assert (rsi_flat == 50.0).all()

    # Full build_long_horizon_features integration check
    t0 = pd.Timestamp("2026-05-24T00:00:00Z")
    bars = pd.DataFrame({
        "symbol": ["BTCUSDT"] * 25,
        "minute": [t0 + pd.Timedelta(minutes=i) for i in range(25)],
        "microprice_open": inc.values,
        "microprice_close": inc.values + 0.5,
        "microprice_high": inc.values + 1.0,
        "microprice_low": inc.values - 0.1,
        "n_updates_sum": [10] * 25,
        "spread_bps_mean": [1.0] * 25,
    })
    feats = build_long_horizon_features(bars)
    assert feats["rsi_14"].iloc[-1] == pytest.approx(100.0)
    assert feats["rsi_extreme_flag"].iloc[-1] == pytest.approx(1.0)


# ────────────────────────────────────────────────────────────────────────────
# 4. P0 60m trainer script horizon fix, klines source semantics & F07 template
# ────────────────────────────────────────────────────────────────────────────


def test_train_hft_60m_uses_1_bar_horizon_not_60_hours(tmp_path):
    """P0 regression: 60-minute bars with --horizon 60 predicted 60 HOURS.
    Must emit --bar-minutes 60 and --horizon 1."""
    from tools.train_hft_60m import build_pretrain_60m_cmd

    cmd = build_pretrain_60m_cmd(
        "BTCUSDT",
        tmp_path / "btcusdt_1h_klines.parquet",
        tmp_path / "weights",
    )
    bm_idx = cmd.index("--bar-minutes")
    hz_idx = cmd.index("--horizon")
    assert cmd[bm_idx + 1] == "60"
    assert cmd[hz_idx + 1] == "1"


def test_klines_download_stamps_source_semantics_version_and_parquet_metadata(tmp_path):
    import pyarrow.parquet as pq
    from unittest.mock import patch
    from tools.binance_klines_download import (
        SOURCE_SEMANTICS_VERSION,
        klines_to_minute_df,
        stream_klines_to_parquet,
    )

    sample = [[
        1714542000000, "60170.41", "60176.00", "60156.81", "60156.81",
        "3.0987", 1714542059999, "186437.7", 337,
        "1.8797", "113091.84", "0",
    ]]
    df = klines_to_minute_df([sample], symbol="BTCUSDT")
    assert df.attrs.get("source_semantics") == SOURCE_SEMANTICS_VERSION

    out_pq = tmp_path / "btc.parquet"
    with patch("tools.binance_klines_download.fetch_klines_range", return_value=iter([sample])):
        n = stream_klines_to_parquet(
            "BTCUSDT",
            start=pd.Timestamp("2024-05-01T00:00:00Z").to_pydatetime(),
            end=pd.Timestamp("2024-05-01T01:00:00Z").to_pydatetime(),
            interval="1m",
            out_path=out_pq,
        )
    assert n == 1
    meta = pq.read_schema(out_pq).metadata or {}
    assert meta.get(b"source_semantics") == SOURCE_SEMANTICS_VERSION.encode("utf-8")


def test_f07_trainer_systemd_template_enforces_nonzero_frozen_holdout():
    """F07: repo systemd template must NOT ship with --frozen-holdout-days 0
    or --since-hours 93."""
    repo_root = Path(__file__).resolve().parents[1]
    unit = (repo_root / "docs" / "highfreq" / "deploy" / "neucast-highfreq-trainer@.service").read_text(encoding="utf-8")
    exec_lines = [line.strip() for line in unit.splitlines() if line.strip() and not line.strip().startswith("#")]
    exec_blob = " ".join(exec_lines)
    assert "--frozen-holdout-days 0" not in exec_blob
    assert "--since-hours 93" not in exec_blob
    assert "--frozen-holdout-days 7" in exec_blob
    assert "--since-hours 336" in exec_blob


# ────────────────────────────────────────────────────────────────────────────
# 5. Adversarial regression tests for Pass-1 review blockers B1–B7 & polish
# ────────────────────────────────────────────────────────────────────────────


def test_nc011_review_b1_to_b5_us_timestamps_null_symbols_numpy_policy_corrupt_ts_and_ofi(tmp_path):
    """Blockers B1–B5 + polish #1–#4:
    - datetime64[us/ms/s, UTC] & Parquet round-trip gap detection + deterministic sha256
    - Null/NaN/pd.NA symbols rejected (never stringified to 'NONE'/'NAN'/'<NA>')
    - DataQualityPolicy coerces numpy scalars cleanly for to_json()
    - Unparseable timestamp strings counted in n_invalid_ts (never crash)
    - Non-finite OFI gated via max_nonfinite_ofi_ratio
    - dataset_sha256 distinguishes None vs '', delimiter escape, bool vs str
    - Naive `now` treated as UTC; case-insensitive feature_set in transfer check
    """
    from datetime import datetime
    from app.highfreq.data_quality import (
        LIVE_ORDERBOOK_SOURCE_SEMANTICS,
        DataQualityPolicy,
        audit_seconds_quality,
        check_source_semantics_transfer,
    )
    from tools.binance_klines_download import SOURCE_SEMANTICS_VERSION

    # B1: datetime64[us, UTC] (Parquet default) detects 75s gap & matches ns sha256
    df_ns = _clean_seconds(200, symbol="BTCUSDT")
    df_ns_gap = pd.concat([df_ns.iloc[:60], df_ns.iloc[135:]], ignore_index=True)
    df_us_gap = df_ns_gap.copy()
    df_us_gap["ts"] = df_us_gap["ts"].astype("datetime64[us, UTC]")

    rep_ns = audit_seconds_quality(df_ns_gap)
    rep_us = audit_seconds_quality(df_us_gap)
    assert rep_us.admitted is False
    assert rep_us.symbols["BTCUSDT"].max_gap_seconds == pytest.approx(75.0)
    assert rep_us.symbols["BTCUSDT"].n_gaps_gt_60s == 1
    assert rep_us.dataset_sha256 == rep_ns.dataset_sha256

    # Also verify Parquet round-trip preserves exact gap detection
    pq_path = tmp_path / "gap.parquet"
    df_us_gap.to_parquet(pq_path, index=False)
    rep_pq = audit_seconds_quality(pd.read_parquet(pq_path))
    assert rep_pq.admitted is False
    assert rep_pq.symbols["BTCUSDT"].max_gap_seconds == pytest.approx(75.0)

    # B2: None / np.nan / pd.NA symbols MUST NOT become 'NONE'/'NAN'/'<NA>'
    for bad_sym in (None, float("nan"), pd.NA):
        df_bad_sym = _clean_seconds(60, symbol="BTCUSDT")
        df_bad_sym["symbol"] = bad_sym
        rep_sym = audit_seconds_quality(df_bad_sym)
        assert rep_sym.admitted is False
        assert "NONE" not in rep_sym.symbols
        assert "NAN" not in rep_sym.symbols
        assert "<NA>" not in rep_sym.symbols
        assert any("symbol" in r.lower() for r in rep_sym.rejection_reasons)

    # B3: DataQualityPolicy numpy scalars serialize cleanly to JSON
    pol_np = DataQualityPolicy(
        max_gap_seconds=np.int64(60),
        min_coverage_ratio=np.float32(0.99),
        allow_trade_only_zero_book=np.bool_(False),  # type: ignore[arg-type]
    )
    rep_np = audit_seconds_quality(_clean_seconds(60), policy=pol_np, now=datetime(2026, 5, 1, 12, 0, 0))
    parsed = json.loads(rep_np.to_json())
    assert parsed["generated_at"] == "2026-05-01T12:00:00+00:00"

    # B4 + P2-B1: Unparseable timestamp strings counted in n_invalid_ts, while
    # mixed whole-second + fractional-second ISO-8601 strings parse cleanly (0 NaT!)
    df_bad_ts = _clean_seconds(60, symbol="BTCUSDT")
    df_bad_ts["ts"] = df_bad_ts["ts"].astype(str)
    df_bad_ts.loc[2, "ts"] = "NOT_A_TIMESTAMP"
    df_bad_ts["received_at"] = df_bad_ts["ts"]
    df_bad_ts.loc[3, "received_at"] = "ALSO_BAD"
    rep_bad_ts = audit_seconds_quality(df_bad_ts)
    assert rep_bad_ts.admitted is False
    assert rep_bad_ts.symbols["BTCUSDT"].n_invalid_ts == 1

    t0_iso = pd.Timestamp("2026-05-24T12:00:00Z")
    ts_mixed_iso = [t0_iso.isoformat()] + [
        (t0_iso + pd.Timedelta(seconds=i, milliseconds=150)).isoformat()
        for i in range(1, 60)
    ]
    recv_mixed_iso = [t0_iso.isoformat()] + [
        (t0_iso + pd.Timedelta(seconds=i, milliseconds=250)).isoformat()
        for i in range(1, 60)
    ]
    df_mixed_iso = pd.DataFrame({
        "ts": ts_mixed_iso,
        "received_at": recv_mixed_iso,
        "symbol": "BTCUSDT",
        "microprice": 80_000.0,
    })
    rep_mixed_iso = audit_seconds_quality(df_mixed_iso)
    assert rep_mixed_iso.admitted is True
    assert rep_mixed_iso.symbols["BTCUSDT"].n_invalid_ts == 0
    assert rep_mixed_iso.symbols["BTCUSDT"].freshness_ms_p50 == pytest.approx(100.0)

    # B5: Non-finite OFI rejected by Gate G1
    df_nan_ofi = _clean_seconds(60, symbol="BTCUSDT")
    df_nan_ofi["ofi"] = float("nan")
    rep_ofi = audit_seconds_quality(df_nan_ofi)
    assert rep_ofi.symbols["BTCUSDT"].n_nonfinite_ofi == 60
    assert rep_ofi.admitted is False
    assert any("ofi" in r.lower() for r in rep_ofi.rejection_reasons)

    # Polish #1: dataset_sha256 distinguishes None vs "", delimiter collisions, bool vs str
    base_d = _clean_seconds(2, symbol="BTCUSDT")
    d_none = base_d.assign(extra=[None, "a"])
    d_empty = base_d.assign(extra=["", "a"])
    assert audit_seconds_quality(d_none).dataset_sha256 != audit_seconds_quality(d_empty).dataset_sha256
    d_sep1 = base_d.assign(extra=["a\x1fb", "c"])
    d_sep2 = base_d.assign(extra=["a", "b\x1fc"])
    assert audit_seconds_quality(d_sep1).dataset_sha256 != audit_seconds_quality(d_sep2).dataset_sha256
    d_bool = base_d.assign(flag=[True, False])
    d_str = base_d.assign(flag=["True", "False"])
    assert audit_seconds_quality(d_bool).dataset_sha256 != audit_seconds_quality(d_str).dataset_sha256

    # Polish #4: case-insensitive feature_set in transfer check
    chk_upper = check_source_semantics_transfer(
        train_source=SOURCE_SEMANTICS_VERSION,
        serve_source=LIVE_ORDERBOOK_SOURCE_SEMANTICS,
        feature_set="LONG_HORIZON",
    )
    assert chk_upper.incompatible_features == ["bar_volume_proxy", "spread_bps_mean"]


def test_nc011_review_b6_b7_v3_intra_bar_bad_mark_unsorted_spot_and_polish(tmp_path):
    """Blockers B6 & B7 + polish #5, #6, #7:
    - Single mark_price=0 tick inside 60s bar dropped before mean (no -156 bps spike)
    - Unsorted spot_minute_df computes chronological basis_change_bps & restores row order
    - String ISO spot_minute_df['minute'] merges cleanly
    - _rsi scrubs ±inf inside closes
    - train_hft_60m rejects blank symbol
    - klines_to_minute_df stamps attrs on empty df & uses float64 across int/float chunks
    """
    from unittest.mock import patch
    from tools.binance_klines_download import (
        SOURCE_SEMANTICS_VERSION,
        klines_to_minute_df,
        stream_klines_to_parquet,
    )
    from tools.train_hft_60m import build_pretrain_60m_cmd

    t0 = pd.Timestamp("2026-05-24T00:00:00Z")
    spot_asc = pd.DataFrame({
        "minute": [t0 + pd.Timedelta(minutes=i) for i in range(4)],
        "symbol": ["BTCUSDT"] * 4,
        "microprice_close": [80_000.0] * 4,
        "ofi_sum": [10.0] * 4,
    })
    # Basis decreases chronologically: +16, +14, +12, +10 bps (diff = -2 bps per bar)
    rows = []
    for m, bps in enumerate((16.0, 14.0, 12.0, 10.0)):
        px = 80_000.0 * (1.0 + bps / 1e4)
        for s in range(60):
            # B6: inject ONE mark_price=0.0 tick inside minute 1!
            mp_mark = 0.0 if (m == 1 and s == 30) else px
            rows.append({
                "ts": t0 + pd.Timedelta(minutes=m, seconds=s),
                "symbol": "BTCUSDT", "ofi": 0.1, "microprice": px,
                "depth_imb": 0.0, "spread_bps": 1.0, "trade_imb": 0.0,
                "n_updates": 5, "mark_price": mp_mark, "funding_rate": 0.0001,
            })
    fut = pd.DataFrame(rows)

    out_asc = build_futures_basis_block(spot_asc, fut, bar_minutes=1)
    # B6: single zero mark_price tick dropped BEFORE mean -> stays +14.0 bps!
    assert out_asc.loc[1, "mark_premium_bps_close"] == pytest.approx(14.0, abs=1e-6)

    # B7a: descending spot_minute_df computes chronological diff (-2 bps) aligned to input order
    spot_desc = spot_asc.iloc[::-1].reset_index(drop=True)
    out_desc = build_futures_basis_block(spot_desc, fut, bar_minutes=1)
    assert out_desc["basis_change_bps"].tolist() == pytest.approx([-2.0, -2.0, -2.0, 0.0], abs=1e-6)

    # B7b: string ISO timestamps in spot_minute_df['minute'] merge cleanly
    spot_str = spot_asc.copy()
    spot_str["minute"] = [ts.isoformat() for ts in spot_asc["minute"]]
    out_str = build_futures_basis_block(spot_str, fut, bar_minutes=1)
    assert out_str["basis_bps_close"].tolist() == pytest.approx([16.0, 14.0, 12.0, 10.0], abs=1e-6)

    # Polish #5: train_hft_60m rejects blank symbol
    with pytest.raises(ValueError, match="symbol"):
        build_pretrain_60m_cmd("   ", tmp_path / "x.parquet", tmp_path)

    # Polish #6: empty klines df carries attrs & int-vs-float chunks stream cleanly
    empty_k = klines_to_minute_df([], "BTCUSDT")
    assert empty_k.attrs.get("source_semantics") == SOURCE_SEMANTICS_VERSION
    chunk_int = [[1714542000000, "60170", "60176", "60156", "60156", "3", 1714542059999, "186437", 337, "1", "113091", "0"]]
    chunk_flt = [[1714542060000, "60156.5", "60176.2", "60150.1", "60155.3", "3.5", 1714542119999, "186437.5", 311, "1.5", "113091.2", "0"]]
    pq_multi = tmp_path / "multi.parquet"
    with patch("tools.binance_klines_download.fetch_klines_range", return_value=iter([chunk_int, chunk_flt])):
        n_rows = stream_klines_to_parquet(
            "BTCUSDT",
            start=pd.Timestamp("2024-05-01T00:00:00Z").to_pydatetime(),
            end=pd.Timestamp("2024-05-01T01:00:00Z").to_pydatetime(),
            interval="1m",
            out_path=pq_multi,
        )
    assert n_rows == 2

    # Polish #7: _rsi scrubs ±inf cleanly (same as NaN, never poisoned 100.0 after down-move)
    s_inf = pd.Series([100.0, 101.0, float("inf"), 99.0, 98.0, 97.0])
    s_nan = pd.Series([100.0, 101.0, float("nan"), 99.0, 98.0, 97.0])
    assert _rsi(s_inf, 14).tolist() == pytest.approx(_rsi(s_nan, 14).tolist())
