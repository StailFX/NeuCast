"""Unit tests for PortablePerpMLBundle (15m/1h), MM Rebate (-0.5bp) tier, and 4h 3.5x Turbo Futures."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from app.highfreq.multi_horizon_arena import (
    _apply_book_return_and_turnover,
    build_unified_arena_snapshot,
    compute_turbo_4h_from_ledger,
    format_arena_prometheus_metrics,
    format_arena_telegram_digest,
    load_arena_state,
    step_1h_crypto_swing,
)
from app.highfreq.portable_perp_bundle import (
    PortablePerpMLBundle,
    attach_funding_and_spot_to_perp_bars,
    build_perp_intraday_features,
    train_portable_perp_bundle,
)


def _synthetic_perp_bars(
    symbols: tuple[str, ...] = ("BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT"),
    n_bars: int = 720,
    bar_seconds: int = 3600,
    seed: int = 202612,
) -> dict[str, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    base_sec = 1_760_000_000 - (1_760_000_000 % bar_seconds)
    out: dict[str, pd.DataFrame] = {}
    mkt_flow = rng.normal(0.0, 1.0, size=n_bars)
    for j, sym in enumerate(symbols):
        px = 100.0 * (j + 1)
        rows = []
        fnd_rows = []
        spot_rows = []
        prev_ti = 0.0
        for i in range(n_bars):
            osec = base_sec + i * bar_seconds
            # Causal predictive structure: lagged taker imbalance + slight mean-reversion
            drift = 0.0018 * prev_ti + 0.0008 * (mkt_flow[i - 1] if i > 0 else 0.0)
            ret = drift + rng.normal(0.0, 0.007)
            px_next = px * float(np.exp(ret))
            hi = max(px, px_next) * (1.0 + abs(rng.normal(0.0, 0.003)))
            lo = min(px, px_next) * (1.0 - abs(rng.normal(0.0, 0.003)))
            vol = float(rng.uniform(800.0, 2500.0))
            ti = float(np.clip(rng.normal(0.0, 0.35), -0.9, 0.9))
            tb = 0.5 * vol * (1.0 + ti)
            rows.append([osec, px, hi, lo, px_next, vol, vol * px_next, 450, tb])
            spot_rows.append([osec, px_next * (1.0 - 0.0003 * ti)])
            if osec % 28_800 == 0:
                fnd_rows.append([osec * 1000, 0.0001 + 0.00005 * ti])
            px = px_next
            prev_ti = ti

        base_df = pd.DataFrame(
            rows,
            columns=["open_sec", "open", "high", "low", "close", "vol", "qvol", "n_trades", "taker_buy"],
        )
        out[sym] = attach_funding_and_spot_to_perp_bars(
            base_df,
            bar_seconds=bar_seconds,
            funding_rows=fnd_rows,
            spot_rows=spot_rows,
        )
    return out


def test_perp_intraday_features_prefix_invariance_and_sha256_tamper(tmp_path: Path) -> None:
    bars = _synthetic_perp_bars(n_bars=680, bar_seconds=900)
    f_orig = build_perp_intraday_features(bars, "BTCUSDT", bar_seconds=900)

    bars_pert = {k: v.copy() for k, v in bars.items()}
    cut = 450
    for d in bars_pert.values():
        d.iloc[cut:, d.columns.get_loc("close")] *= 3.5
        d.iloc[cut:, d.columns.get_loc("taker_buy")] *= 0.1
        d.iloc[cut:, d.columns.get_loc("funding_obs")] = 0.02
    f_pert = build_perp_intraday_features(bars_pert, "BTCUSDT", bar_seconds=900)

    max_diff = float(np.max(np.abs(f_orig.iloc[:cut].to_numpy() - f_pert.iloc[:cut].to_numpy())))
    assert max_diff == 0.0

    w_dir = tmp_path / "perp_w"
    ptr = train_portable_perp_bundle(
        bars,
        horizon_label="15m",
        bar_seconds=900,
        target_symbols=["BTCUSDT"],
        output_root=w_dir,
        slot_name="BTCUSDT_PERP_15m",
        deadband_bps=1.0,
    )
    bdir = w_dir / ptr["bundle_relpath"]
    bundle = PortablePerpMLBundle.load(bdir)
    probs, exp_pct = bundle.predict_proba_and_expected_pct(f_orig.tail(15))
    assert probs.shape == (15,)
    assert np.all((probs >= 0.02) & (probs <= 0.98))
    assert exp_pct.shape == (15,)

    # Tampering with bundle.json MUST trigger SHA-256 rejection
    spec = json.loads((bdir / "bundle.json").read_text(encoding="utf-8"))
    spec["logreg_intercept"] += 0.25
    (bdir / "bundle.json").write_text(json.dumps(spec), encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        PortablePerpMLBundle.load(bdir)


def test_1h_arena_uses_perp_ml_bundle_when_available(tmp_path: Path) -> None:
    syms = ("BTCUSDT", "ETHUSDT", "BNBUSDT", "SOLUSDT", "XRPUSDT")
    bars = _synthetic_perp_bars(symbols=syms, n_bars=650, bar_seconds=3600, seed=99)
    perp_w = tmp_path / "perp_weights"
    train_portable_perp_bundle(
        bars,
        horizon_label="1h",
        bar_seconds=3600,
        target_symbols=list(syms),
        output_root=perp_w,
        slot_name="PERP_15P_1h",
        deadband_bps=1.5,
    )

    arena_dir = tmp_path / "arena"
    arena_dir.mkdir(parents=True)
    st = load_arena_state(arena_dir)

    last_open_sec = int(bars["BTCUSDT"]["open_sec"].iloc[-1])
    srv_ms = (last_open_sec + 3600) * 1000 + 15_000

    def _mock_fapi(url: str) -> Any:
        if "/fapi/v1/time" in url:
            return {"serverTime": srv_ms}
        if "/fapi/v1/fundingRate" in url:
            return [{"fundingTime": last_open_sec * 1000, "fundingRate": "0.0001"}]
        for s in syms:
            if f"symbol={s}" in url:
                d = bars[s].tail(140)
                return [
                    [
                        int(r.open_sec) * 1000,
                        str(r.open),
                        str(r.high),
                        str(r.low),
                        str(r.close),
                        str(r.vol),
                        int(r.open_sec) * 1000 + 3_599_999,
                        str(r.qvol),
                        int(r.n_trades),
                        str(r.taker_buy),
                    ]
                    for r in d.itertuples()
                ]
        return []

    led = step_1h_crypto_swing(
        st,
        arena_dir,
        symbols=syms,
        perp_weights_root=perp_w,
        http_get_json=_mock_fapi,
        sleep_sec=0.0,
    )
    assert len(led) == 1
    fc_list = st["books"]["1h"]["latest_forecasts"]
    assert len(fc_list) == len(syms)
    assert all(0.02 <= float(f["prob_up"]) <= 0.98 for f in fc_list)


def test_mm_rebate_tier_backfill_and_4h_35x_turbo_causal_replay(tmp_path: Path) -> None:
    arena_dir = tmp_path / "arena"
    arena_dir.mkdir(parents=True)
    st = load_arena_state(arena_dir)

    b1m = st["books"]["1m"]
    led_row = _apply_book_return_and_turnover(
        b1m,
        gross_ret=0.0004,  # +4.0 bps gross
        turnover=1.20,     # 120% turnover -> +0.6 bps MM rebate, -2.4 bps maker fee, -6.0 bps retail fee
        bar_key="1766800000",
        new_positions={"BTCUSDT": 0.30},
        new_prices={"BTCUSDT": 95_000.0},
    )
    assert b1m["equity_mm_rebate_usd"] > b1m["equity_gross_usd"] > b1m["equity_maker_usd"] > b1m["equity_retail_usd"]
    assert led_row["net_mm_rebate_bps"] == pytest.approx(4.6, abs=1e-3)

    # Legacy v5 migration: remove equity_mm_rebate_usd, write ledger, verify load_arena_state backfills it!
    (arena_dir / "arena_ledger.jsonl").write_text(json.dumps(led_row) + "\n", encoding="utf-8")
    del st["books"]["1m"]["equity_mm_rebate_usd"]
    (arena_dir / "arena_state.json").write_text(json.dumps(st), encoding="utf-8")
    reloaded = load_arena_state(arena_dir)
    assert reloaded["books"]["1m"]["equity_mm_rebate_usd"] == pytest.approx(10_004.60, abs=0.02)

    # Write 3 synthetic closed 4h V5 bars and verify 3.5x Turbo replay + drawdown safety throttle
    p_led = [
        {"gross_ret_bps": 10.0, "net_maker_bps": 8.0, "net_retail_bps": 5.0, "turnover_perp": 0.5, "turnover_carry": 0.0},
        {"gross_ret_bps": 12.0, "net_maker_bps": 10.0, "net_retail_bps": 7.0, "turnover_perp": 0.4, "turnover_carry": 0.0},
        {"gross_ret_bps": -4.0, "net_maker_bps": -5.0, "net_retail_bps": -7.0, "turnover_perp": 0.3, "turnover_carry": 0.0},
    ]
    (tmp_path / "portfolio_paper_ledger.jsonl").write_text(
        "\n".join(json.dumps(r) for r in p_led) + "\n",
        encoding="utf-8",
    )
    turbo = compute_turbo_4h_from_ledger(tmp_path, base_leverage=3.5)
    assert turbo["horizon"] == "4h_35x"
    assert turbo["n_bars_processed"] == 3
    assert turbo["equity_maker_usd"] > 10_040.0
    assert turbo["max_dd_maker_pct"] < 0.0

    # Test deep drawdown throttle (< -18% DD throttles effective_leverage down from 3.5x)
    dd_root = tmp_path / "dd_case"
    dd_root.mkdir()
    deep_rows = [
        {"gross_ret_bps": -600.0, "net_maker_bps": -600.0, "net_retail_bps": -610.0, "turnover_perp": 0.5, "turnover_carry": 0.0},
        {"gross_ret_bps": 50.0, "net_maker_bps": 48.0, "net_retail_bps": 45.0, "turnover_perp": 0.2, "turnover_carry": 0.0},
    ]
    (dd_root / "portfolio_paper_ledger.jsonl").write_text(
        "\n".join(json.dumps(r) for r in deep_rows) + "\n",
        encoding="utf-8",
    )
    turbo_dd = compute_turbo_4h_from_ledger(dd_root, base_leverage=3.5)
    assert turbo_dd["effective_leverage"] < 2.0

    snap = build_unified_arena_snapshot(reloaded, paper_root=tmp_path)
    prom = format_arena_prometheus_metrics(snap)
    assert 'neucast_arena_equity_usd{horizon="1m",tier="mm_rebate_05bp"}' in prom
    assert 'neucast_arena_equity_usd{horizon="4h_35x",tier="vip_maker"}' in prom
    tg = format_arena_telegram_digest(snap)
    assert "Портфель 4ч Турбо" in tg
    assert "фонд/MM" in tg


@pytest.mark.parametrize("bar_seconds", [900, 3600])
def test_funding_uses_exact_inclusive_ms_cutoff(bar_seconds: int) -> None:
    start = 1_800_000_000
    close_ms = (start + bar_seconds) * 1000
    df = pd.DataFrame({"open_sec": [start + bar_seconds, start, start - bar_seconds]})
    attached = attach_funding_and_spot_to_perp_bars(
        df,
        bar_seconds=bar_seconds,
        funding_rows=[(close_ms + 1, 0.0007), (close_ms - 1, 0.0002), (close_ms, 0.0003)],
    )
    assert attached["funding_obs"].tolist() == [0.0, 0.0003, 0.0007]


def test_spot_gap_over_one_bar_neutralizes_basis_until_recovery() -> None:
    df = _synthetic_perp_bars(("BTCUSDT",), n_bars=40, bar_seconds=900)["BTCUSDT"]
    rows = [(int(t), float(c) * 0.999) for t, c in zip(df["open_sec"], df["close"])]
    attached = attach_funding_and_spot_to_perp_bars(
        df, bar_seconds=900, spot_rows=rows[:30] + rows[34:],
    )
    assert attached.at[30, "spot_close"] == rows[29][1]
    assert attached.loc[31:33, "spot_close"].isna().all()
    assert attached.at[34, "spot_close"] == rows[34][1]
    features = build_perp_intraday_features({"BTCUSDT": attached}, "BTCUSDT", bar_seconds=900)
    assert (features.loc[31:33, ["basis_bps", "basis_chg4", "basis_z24"]] == 0).all().all()
    assert features.at[35, "basis_chg4"] == 0  # lagged observation still missing
    assert features.at[35, "basis_bps"] > 0
