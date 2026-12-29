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
