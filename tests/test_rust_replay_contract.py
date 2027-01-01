import functools
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "rust" / "replay_engine" / "Cargo.toml"


@functools.lru_cache(maxsize=1)
def _binary():
    cargo = shutil.which("cargo")
    if cargo is None:
        pytest.skip("cargo is not installed")
    subprocess.run([cargo, "build", "--locked", "--manifest-path", str(MANIFEST)], cwd=ROOT, check=True)
    target = ROOT / "rust" / "replay_engine" / "target" / "debug" / "replay-engine"
    if os.name == "nt":
        target = target.with_suffix(".exe")
    return target


def _run(rows):
    proc = subprocess.run(
        [str(_binary())],
        input="".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows),
        text=True,
        capture_output=True,
        cwd=ROOT,
        check=True,
    )
    return [json.loads(line) for line in proc.stdout.splitlines()]


def test_valid_target_changes_match_fixed_capital_turnover():
    rows = [
        {"symbol": "BTCUSDT", "ts_sec": 1, "microprice": 100.0, "spread_bps": 1.0, "weight": 0.25},
        {"symbol": "BTCUSDT", "ts_sec": 2, "microprice": 101.0, "spread_bps": 1.0, "weight": 0.25},
        {"symbol": "BTCUSDT", "ts_sec": 3, "microprice": 101.0, "spread_bps": 1.0, "weight": -0.10},
    ]
    assert _run(rows) == [
        {"symbol": "BTCUSDT", "ts_sec": 1, "old_weight": 0.0, "new_weight": 0.25, "turnover_usd": 2500.0, "engine": "rust"},
        {"symbol": "BTCUSDT", "ts_sec": 3, "old_weight": 0.25, "new_weight": -0.10, "turnover_usd": 3500.0, "engine": "rust"},
    ]


def test_invalid_unknown_and_out_of_order_rows_are_skipped():
    rows = [
        {"symbol": "BTCUSDT", "ts_sec": 2, "microprice": 100.0, "spread_bps": 1.0, "weight": 0.1},
        {"symbol": "BTCUSDT", "ts_sec": 1, "microprice": 100.0, "spread_bps": 1.0, "weight": 0.2},
        {"symbol": "DOGEUSDT", "ts_sec": 3, "microprice": 1.0, "spread_bps": 1.0, "weight": 0.2},
        {"symbol": "BTCUSDT", "ts_sec": 3, "microprice": 0.0, "spread_bps": 1.0, "weight": 0.3},
        {"symbol": "BTCUSDT", "ts_sec": 4, "microprice": 100.0, "spread_bps": -1.0, "weight": 0.3},
        {"symbol": "BTCUSDT", "ts_sec": 5, "microprice": 100.0, "spread_bps": 1.0, "weight": 0.2},
    ]
    assert _run(rows) == [
        {"symbol": "BTCUSDT", "ts_sec": 2, "old_weight": 0.0, "new_weight": 0.1, "turnover_usd": 1000.0, "engine": "rust"},
        {"symbol": "BTCUSDT", "ts_sec": 5, "old_weight": 0.1, "new_weight": 0.2, "turnover_usd": 1000.0, "engine": "rust"},
    ]


def test_malformed_json_does_not_abort_stream():
    binary = _binary()
    payload = '{"symbol":"BTCUSDT","ts_sec":1,"microprice":100,"spread_bps":1,"weight":0.1}\nnot-json\n'
    proc = subprocess.run([str(binary)], input=payload, text=True, capture_output=True, cwd=ROOT, check=True)
    assert json.loads(proc.stdout) == {"symbol": "BTCUSDT", "ts_sec": 1, "old_weight": 0.0, "new_weight": 0.1, "turnover_usd": 1000.0, "engine": "rust"}


def test_seeded_prior_state_and_multi_horizon_isolation():
    rows = [
        {"symbol": "BNBUSDT", "horizon": "5m", "ts_sec": 0, "microprice": 1.0, "spread_bps": 0.0, "weight": 0.3, "seed": True},
        {"symbol": "BTCUSDT", "horizon": "15m", "ts_sec": 0, "microprice": 1.0, "spread_bps": 0.0, "weight": 0.3, "seed": True},
        {"symbol": "BTCUSDT", "horizon": "99m", "ts_sec": 10, "microprice": 50000.0, "spread_bps": 0.2, "weight": 0.3},
        {"symbol": "BNBUSDT", "horizon": "5m", "ts_sec": 10, "microprice": 460.0, "spread_bps": 0.2, "weight": 0.0},
        {"symbol": "BTCUSDT", "horizon": "5m", "ts_sec": 10, "microprice": 50000.0, "spread_bps": 0.2, "weight": 0.3},
        {"symbol": "BTCUSDT", "horizon": "15m", "ts_sec": 10, "microprice": 50000.0, "spread_bps": 0.2, "weight": -0.2},
    ]
    assert _run(rows) == [
        {"symbol": "BNBUSDT", "horizon": "5m", "ts_sec": 10, "old_weight": 0.3, "new_weight": 0.0, "turnover_usd": 3000.0, "engine": "rust"},
        {"symbol": "BTCUSDT", "horizon": "5m", "ts_sec": 10, "old_weight": 0.0, "new_weight": 0.3, "turnover_usd": 3000.0, "engine": "rust"},
        {"symbol": "BTCUSDT", "horizon": "15m", "ts_sec": 10, "old_weight": 0.3, "new_weight": -0.2, "turnover_usd": 5000.0, "engine": "rust"},
    ]


def test_randomized_accounting_parity_across_settlement_and_cost_gate():
    import random

    from app.highfreq.forward_hft import FEES, step_hft

    rng = random.Random(28800)
    state, rows, expected = {}, [], []
    # Exercise exact gate equality, a rejected reversal, accepted flips and a close.
    targets = [(0.2, 20), (0.3, 7), (-0.1, -3), (-0.2, -20), (0.3, 20), (0.0, 0)]
    targets.extend((rng.choice([0, .1, -.1, .3, -.3]), rng.uniform(-25, 25)) for _ in range(90))
    for i, (weight, prediction) in enumerate(targets):
        symbol = "BTCUSDT" if i < 6 else rng.choice(["BTCUSDT", "ETHUSDT"])
        ts = 28800 + (i - 1) * 60
        signal = dict(symbol=symbol, horizon="1m", close_sec=ts - 1, decision_sec=ts - 1,
                      weight=weight, pred_bps=prediction, gated_weight=weight if i < 6 else -weight)
        tick = dict(symbol=symbol, ts_sec=ts, microprice=rng.uniform(95, 105),
                    spread_bps=1.0 if i < 6 else rng.uniform(.1, 3),
                    mark_price=110.0, next_funding_ms=28800000 if i == 0 else 57600000,
                    funding_rate=.0002)
        for variant in ("books", "gated"):
            target = weight if variant == "books" else signal["gated_weight"]
            rows.append(dict(tick, variant=variant, horizon="1m", weight=target, pred_bps=prediction))
        for fill in step_hft(state, [signal], [tick]):
            book = state[fill["variant"]]["1m"]
            expected.append({
                **{k: fill[k] for k in ("symbol", "ts_sec", "variant", "old_weight", "new_weight",
                                        "turnover_usd", "fill_price", "delta_units")},
                "units": book["units"].get(symbol, 0.0),
                **{k: book[k] for k in ("gross_pnl_usd", "spread_usd", "slippage_usd", "funding_usd", "n_blocked")},
                "fees_usd": book["fees_usd"].copy(), "equity_usd": book["equity_usd"].copy(),
            })
    assert state["gated"]["1m"]["n_blocked"] >= 2
    assert all(state[v]["1m"]["funding_usd"] < 0 for v in ("books", "gated"))
    actual = _run(rows)
    assert len(actual) == len(expected)
    for result, reference in zip(actual, expected):
        for key, value in reference.items():
            if isinstance(value, dict):
                assert set(result[key]) == set(FEES) == {"rebate", "zero", "maker", "retail"}
            if isinstance(value, (float, dict)):
                assert result[key] == pytest.approx(value, rel=0, abs=1e-9), (result["ts_sec"], key)
            else:
                assert result[key] == value


def test_seed_carries_units_balances_and_funding_settles_once_on_hold():
    base = dict(symbol="ETHUSDT", horizon="5m", accounting=True, weight=.2, spread_bps=2.)
    rows = [
        dict(base, ts_sec=0, seed=True, microprice=105, mid=100, units=15, due_ms=1000, rate=.01,
             gross_pnl_usd=1, funding_usd=2, spread_usd=3, slippage_usd=4, fees_usd={"maker": 5}),
        dict(base, ts_sec=1, microprice=110, mark_price=-1, next_funding_ms=3000, funding_rate=-.01),
        dict(base, ts_sec=2, microprice=112),
        dict(base, ts_sec=3, microprice=120, weight=0, mark_price=130),
    ]
    fill, = _run(rows)
    assert fill["variant"] == "books"
    assert fill["delta_units"] == -15
    assert fill["gross_pnl_usd"] == 301
    assert fill["funding_usd"] == pytest.approx(2 - 110 * .01 * 15 + 130 * .01 * 15)
    assert fill["spread_usd"] == pytest.approx(3.18)
    assert fill["slippage_usd"] == pytest.approx(4.18)
    assert fill["fees_usd"]["maker"] == pytest.approx(5 + 15 * 120 * .9998 * .0002)
