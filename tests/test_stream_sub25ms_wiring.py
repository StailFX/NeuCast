"""End-to-end local SIM-ONLY tests for sub-25ms Rust & Python wiring in StreamingDaemon."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from catboost import CatBoostClassifier

from app.highfreq.feature_pipeline_hybrid import HYBRID_BASE_COLUMNS, _peer_columns
from app.highfreq.stream.book_seeder import BookReseedController, fetch_depth_snapshot
from app.highfreq.stream.bridge import StreamBridge
from app.highfreq.stream.bundle_cache import MAJORS, BundleCache
from app.highfreq.stream.daemon import StreamingDaemon, _parse_auto_watermark_ms
from app.highfreq.stream.execution import ExecutionJournal
from app.highfreq.stream.metrics import format_stream_metrics
from app.highfreq.stream.perp_ws_klines import ingest_ws_kline_message, record_settled_funding
from app.highfreq.stream.risk_guard import PreTradeRiskGuard, RiskLimits
from app.highfreq.stream.store import load_state, open_db

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "rust/stream_core/target/release/stream-core"


def _wire_cols(sym: str) -> list[str]:
    return HYBRID_BASE_COLUMNS + [c for s in sorted(MAJORS) if s != sym for c in _peer_columns(s)]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_trained_hft_root(
    base: Path,
    *,
    minutes: int = 1,
    include_trees: bool = False,
    pointer_name: str = ".active.json",
    slot_relative_relpath: bool = False,
    enter: float = 0.54,
) -> Path:
    rng = np.random.default_rng(7)
    x = rng.normal(size=(200, 40))
    model = CatBoostClassifier(
        iterations=32, depth=3, random_seed=7, learning_rate=0.08,
        verbose=False, allow_writing_files=False, thread_count=2,
    )
    model.fit(x, x[:, 0] + x[:, 1] > 0)
    root = base / "hft_weights"
    for sym in MAJORS:
        slot = f"{sym}_{minutes}m"
        bdir = root / slot / "v1"
        bdir.mkdir(parents=True, exist_ok=True)
        spec = {
            "schema": "neucast.portable_hft_bundle.v1",
            "symbol": sym,
            "bar_minutes": minutes,
            "feature_columns": _wire_cols(sym),
            "scaler_mean": x.mean(axis=0).tolist(),
            "scaler_std": np.maximum(x.std(axis=0), 1e-3).tolist(),
            "logreg_coef": (rng.normal(size=40) / 10.0).tolist(),
            "logreg_intercept": 0.05,
            "blend_w_cb": 0.65,
            "isotonic_x": [0.0, 0.5, 1.0],
            "isotonic_y": [0.05, 0.50, 0.95],
            "mean_abs_move_bps": 12.5,
            "conformal_q05_bps": -8.0,
            "conformal_q95_bps": 8.0,
            "hysteresis_enter": enter,
            "hysteresis_exit": 0.50,
        }
        model.save_model(str(bdir / "model.cbm"))
        (bdir / "bundle.json").write_text(json.dumps(spec), encoding="utf-8")
        files = {
            "model_cbm_sha256": _sha256(bdir / "model.cbm"),
            "bundle_json_sha256": _sha256(bdir / "bundle.json"),
        }
        if include_trees:
            from app.highfreq.portable_ml_bundle import export_catboost_trees_json

            files["trees_json_sha256"] = export_catboost_trees_json(model, bdir / "trees.json")
        (bdir / "manifest.json").write_text(json.dumps({"files": files}), encoding="utf-8")
        rel = "v1" if slot_relative_relpath else f"{slot}/v1"
        (root / slot / pointer_name).write_text(
            json.dumps({"bundle_relpath": rel, "manifest_sha256": _sha256(bdir / "manifest.json")}),
            encoding="utf-8",
        )
    return root


class _FakeBridge:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self.sent: list[dict[str, Any]] = []
        self._responses = list(responses)

    async def send(self, payload: dict[str, Any]) -> None:
        self.sent.append(dict(payload))

    async def recv(self) -> dict[str, Any] | None:
        if not self._responses:
            return None
        return self._responses.pop(0)


def test_bundle_cache_uses_native_rust_predictions_without_python_catboost_and_blends_15m(
    tmp_path: Path, monkeypatch,
) -> None:
    root = _make_trained_hft_root(tmp_path, minutes=1, include_trees=True)
    _make_trained_hft_root(tmp_path, minutes=15, include_trees=True)
    cache = BundleCache(root, tmp_path / "perp")
    assert cache.preload()["hft"] == 6

    for bm in (1, 15):
        for sym in MAJORS:
            bundle = cache.get_hft_bundle(sym, bm)
            assert bundle is not None

            def _boom(*_a, **_kw):
                raise AssertionError("Python CatBoost/NumPy inference must not run when Rust predictions are present")

            monkeypatch.setattr(bundle, "predict_proba_up_array", _boom)
            monkeypatch.setattr(bundle, "predict_expected_return_bps", _boom)

    event_1m = {
        "type": "bar_closed",
        "horizon": "1m",
        "bar_minutes": 1,
        "bucket_sec": 1_700_000_000,
        "close_sec": 1_700_000_060,
        "feature_schema": 1,
        "feature_ns": 25_000,
        "model_ns": 4_200,
        "features": {sym: [0.0] * 40 for sym in MAJORS},
        "toxicity": {sym: False for sym in MAJORS},
        "predictions": {
            "BTCUSDT": {"prob_up": 0.65, "pred_bps": 3.75},
            "ETHUSDT": {"prob_up": 0.35, "pred_bps": -3.75},
            "BNBUSDT": {"prob_up": 0.50, "pred_bps": 0.0},
        },
    }
    rows_1m = {r["symbol"]: r for r in cache.evaluate_hft_bar_close(event_1m, {"books": {}, "gated": {}}, [])}
    assert rows_1m["BTCUSDT"]["weight"] == pytest.approx(0.3)
    assert rows_1m["ETHUSDT"]["weight"] == pytest.approx(-0.3)
    assert rows_1m["BNBUSDT"]["weight"] == pytest.approx(0.0)

    # 15m blends 0.55 perp + 0.45 Rust spot and applies OI LONG_SQUEEZE_RISK halving
    event_15m = {
        "type": "bar_closed",
        "horizon": "15m",
        "bar_minutes": 15,
        "bucket_sec": 1_700_000_400,
        "close_sec": 1_700_001_300,
        "bars": {sym: [] for sym in MAJORS},
        "feature_schema": 1,
        "feature_ns": 26_000,
        "model_ns": 4_500,
        "features": {sym: [0.0] * 40 for sym in MAJORS},
        "toxicity": {sym: False for sym in MAJORS},
        "predictions": {sym: {"prob_up": 0.60, "pred_bps": 4.0} for sym in MAJORS},
    }
    perp_15m = {
        "overlay": {sym: (0.70, 10.0) for sym in MAJORS},
        "atr_pct": {sym: 0.004 for sym in MAJORS},
    }
    oi_radar = [{"symbol": "BTCUSDT", "ts_sec": 1_700_001_200, "squeeze_status": "LONG_SQUEEZE_RISK"}]
    rows_15m = {r["symbol"]: r for r in cache.evaluate_hft_bar_close(event_15m, {"books": {}, "gated": {}}, oi_radar, perp_15m_data=perp_15m)}
    assert rows_15m["BTCUSDT"]["prob_up"] == pytest.approx(0.55 * 0.70 + 0.45 * 0.60)
    assert rows_15m["BTCUSDT"]["pred_bps"] == pytest.approx(0.55 * 10.0 + 0.45 * 4.0)
    assert rows_15m["BTCUSDT"]["weight"] == pytest.approx(0.15)
    assert rows_15m["ETHUSDT"]["weight"] == pytest.approx(0.30)


def test_bundle_cache_active_json_fallback_and_traversal_guards(tmp_path: Path) -> None:
    root = _make_trained_hft_root(
        tmp_path, include_trees=False, pointer_name="active.json", slot_relative_relpath=True,
    )
    cache = BundleCache(root, tmp_path / "perp")
    assert cache.ensure_trees_json() == 3
    assert cache.preload()["hft"] == 3
    assert len(cache.hft_active_signature()) == 3

    # Traversal / empty / dot paths must be rejected cleanly
    bad_root = tmp_path / "bad_weights"
    (bad_root / "BTCUSDT_1m").mkdir(parents=True)
    for bad_rel in ("", ".", "../escape", "/etc/passwd"):
        (bad_root / "BTCUSDT_1m/.active.json").write_text(json.dumps({"bundle_relpath": bad_rel}), encoding="utf-8")
        bad_cache = BundleCache(bad_root, tmp_path / "perp")
        assert bad_cache.get_hft_bundle("BTCUSDT", 1) is None
        assert bad_cache.ensure_trees_json() == 0


@pytest.mark.parametrize("mutator", [
    lambda e: e.pop("model_ns"),
    lambda e: e.__setitem__("model_ns", -1),
    lambda e: e.__setitem__("model_ns", True),
    lambda e: e["predictions"]["BTCUSDT"].__setitem__("prob_up", float("nan")),
    lambda e: e["predictions"]["BTCUSDT"].__setitem__("prob_up", 1.5),
    lambda e: e["predictions"].pop("ETHUSDT"),
])
def test_bundle_cache_rejects_malformed_rust_predictions_fail_closed(tmp_path: Path, mutator) -> None:
    root = _make_trained_hft_root(tmp_path, include_trees=True)
    cache = BundleCache(root, tmp_path / "perp")
    event: dict[str, Any] = {
        "type": "bar_closed",
        "horizon": "1m",
        "bar_minutes": 1,
        "bucket_sec": 1_700_000_000,
        "close_sec": 1_700_000_060,
        "feature_schema": 1,
        "feature_ns": 25_000,
        "model_ns": 4_200,
        "features": {sym: [0.0] * 40 for sym in MAJORS},
        "toxicity": {sym: False for sym in MAJORS},
        "predictions": {sym: {"prob_up": 0.6, "pred_bps": 2.5} for sym in MAJORS},
    }
    mutator(event)
    assert cache.evaluate_hft_bar_close(event, {"books": {}, "gated": {}}, []) == []


def test_book_seeder_validation_retries_transient_errors_and_handles_unsynced_ack() -> None:
    # Strict validation: booleans, crossed spread, unordered bids/asks, overflow id, bad USDM limit
    for bad_payload in (
        {"lastUpdateId": 10, "bids": [[True, "1.0"]], "asks": [["101.0", "1.0"]]},
        {"lastUpdateId": 10, "bids": [["100.0", "1.0", "extra"]], "asks": [["101.0", "1.0"]]},
        {"lastUpdateId": 10, "bids": [["99.0", "1.0"], ["100.0", "1.0"]], "asks": [["101.0", "1.0"]]},
        {"lastUpdateId": 10, "bids": [["101.0", "1.0"]], "asks": [["100.0", "1.0"]]},
        {"lastUpdateId": 1 << 63, "bids": [["100.0", "1.0"]], "asks": [["101.0", "1.0"]]},
    ):
        with pytest.raises(ValueError):
            fetch_depth_snapshot("spot", "BTCUSDT", http_get_json=lambda _u, p=bad_payload: p)
    with pytest.raises(ValueError):
        fetch_depth_snapshot("usdm", "BTCUSDT", limit=250, http_get_json=lambda _u: {})

    attempts = {"n": 0}

    def flaky_get(url: str) -> dict[str, Any]:
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise TimeoutError("transient Binance REST timeout")
        return {
            "lastUpdateId": 9001,
            "bids": [["100.0", "2.5"], ["99.5", "3.0"]],
            "asks": [["100.5", "1.5"], ["101.0", "4.0"]],
        }

    async def _run() -> list[dict[str, Any]]:
        sent: list[dict[str, Any]] = []
        stop = asyncio.Event()

        async def _send(c: dict[str, Any]) -> None:
            sent.append(c)

        ctrl = BookReseedController(_send, stop, min_interval_sec=0.02, max_backoff_sec=0.05, http_get_json=flaky_get)
        ctrl.request_seed("spot", "BTCUSDT")
        await asyncio.sleep(0.45)
        await ctrl.cancel_all()
        return sent

    sent = asyncio.run(_run())
    assert attempts["n"] >= 2
    assert len(sent) == 1 and sent[0]["op"] == "seed_book" and sent[0]["last_update_id"] == 9001

    # Verify daemon._on_message retries when Rust emits book_seeded with synced=False
    daemon = StreamingDaemon("postgresql://unused", fast_feeds=True)
    reseed_calls: list[tuple[str, str]] = []

    class _StubSeeder:
        def request_seed(self, venue: str, symbol: str) -> None:
            reseed_calls.append((venue, symbol))

    daemon.book_seeder = _StubSeeder()  # type: ignore[assignment]
    asyncio.run(daemon._on_message({"type": "book_seeded", "venue": "spot", "symbol": "BTCUSDT", "synced": False}))
    asyncio.run(daemon._on_message({"type": "book_seeded", "venue": "spot", "symbol": "BTCUSDT", "synced": True}))
    assert reseed_calls == [("spot", "BTCUSDT")]


def test_start_native_handshake_and_error_rejections(tmp_path: Path) -> None:
    root = _make_trained_hft_root(tmp_path, include_trees=False)
    daemon = StreamingDaemon(
        "postgresql://unused",
        root=tmp_path / "state",
        hft_weights_root=root,
        perp_weights_root=tmp_path / "perp",
        compact_bars=True,
        rust_models=True,
        sim_execution=True,
        auto_watermark_ms=20,
        fast_feeds=True,
        book_ticker_standalone=True,
    )
    bridge = _FakeBridge([
        {"type": "ready", "bars_1m": 70, "bars_5m": 0, "bars_15m": 0},
        {"type": "compact_ready"},
        {"type": "models_ready", "loaded": 3},
        {"type": "sim_ready"},
        {"type": "fast_feeds_ready"},
    ])
    asyncio.run(daemon._start_native(bridge))  # type: ignore[arg-type]
    for sym in MAJORS:
        assert (root / f"{sym}_1m/v1/trees.json").exists()
    # auto_watermark is intentionally armed after _reader starts in _serve (zero handshake race)
    assert [c["op"] for c in bridge.sent] == [
        "compact_bars",
        "load_models",
        "start_execution",
        "start_fast_feeds",
    ]
    assert bridge.sent[3] == {
        "op": "start_fast_feeds",
        "spot_fast": False,
        "book_ticker_standalone": True,
    }

    # Reject loaded=0, loaded=True, and models_error
    for bad_ack in (
        {"type": "models_ready", "loaded": 0},
        {"type": "models_ready", "loaded": True},
        {"type": "models_error", "error": "corrupt cbm"},
    ):
        bad_bridge = _FakeBridge([{"type": "ready"}, bad_ack])
        d2 = StreamingDaemon("postgresql://unused", hft_weights_root=root, rust_models=True)
        with pytest.raises(RuntimeError):
            asyncio.run(d2._start_native(bad_bridge))  # type: ignore[arg-type]

    # Async _arm_auto_watermark verifies exact interval_ms and rejects mismatches
    async def _test_arm() -> None:
        b = _FakeBridge([])
        d3 = StreamingDaemon("postgresql://unused", auto_watermark_ms=20)
        arm = asyncio.create_task(d3._arm_auto_watermark(b))  # type: ignore[arg-type]
        await asyncio.sleep(0.01)
        assert b.sent == [{"op": "auto_watermark", "interval_ms": 20}]
        await d3._on_message({"type": "auto_watermark_ready", "interval_ms": 20})
        await arm

        arm_bad = asyncio.create_task(d3._arm_auto_watermark(b))  # type: ignore[arg-type]
        await asyncio.sleep(0.01)
        await d3._on_message({"type": "auto_watermark_ready", "interval_ms": 50})
        with pytest.raises(RuntimeError, match="mismatch"):
            await arm_bad

    asyncio.run(_test_arm())


def test_auto_watermark_validation_and_env_parser() -> None:
    assert _parse_auto_watermark_ms(None) is None
    assert _parse_auto_watermark_ms("") is None
    assert _parse_auto_watermark_ms("20") == 20
    with pytest.raises(ValueError):
        _parse_auto_watermark_ms("5")
    with pytest.raises(ValueError):
        StreamingDaemon("postgresql://unused", auto_watermark_ms=2000)


def test_risk_guard_concurrent_settlement_drift_free_and_held_mark_refresh(tmp_path: Path, monkeypatch) -> None:
    daemon = StreamingDaemon(
        "postgresql://unused",
        root=tmp_path / "state",
        prom_out=tmp_path / "metrics.prom",
        sim_execution=True,
        risk_guard=True,
    )
    daemon.db = open_db(tmp_path / "state/stream.sqlite3")
    daemon.state = load_state(daemon.db)
    daemon.journal = ExecutionJournal(tmp_path / "state")
    daemon.risk = PreTradeRiskGuard(RiskLimits(max_spread_bps=10.0, max_quote_age_ms=2500), is_dry_run_only=True)
    daemon.bridge = _FakeBridge([])  # type: ignore[assignment]

    t1_sec = int(time.time()) - 5
    t1_ms = t1_sec * 1000 + 100
    daemon.risk.reconcile_positions({}, equity_usd=10_000.0, now_ms=t1_ms - 1000, accept_authoritative=True)

    def quote(sym, sec, mid, spread=2.0):
        with monkeypatch.context() as clock:
            clock.setattr(time, "time", lambda: sec + 0.05)
            asyncio.run(daemon._on_message({
                "type": "usdm_quote", "symbol": sym, "ts_sec": sec,
                "microprice": mid, "spread_bps": spread, "mark_price": mid,
                "funding_rate": 0.0001, "next_funding_ms": (sec + 3600) * 1000,
            }))

    quote("BTCUSDT", t1_sec, 50_000.0)
    quote("ETHUSDT", t1_sec, 3_000.0)
    quote("BNBUSDT", t1_sec, 500.0, 25.0)
    assert daemon.state["hft"]["quotes"]["BTCUSDT"] == {
        "ts_sec": t1_sec, "mid": 50_000.0, "due_ms": (t1_sec + 3600) * 1000, "rate": 0.0001,
    }

    # Bar 1: BNB rejected by spread_circuit_breaker; BTC and ETH both approved & dispatched concurrently
    fresh1 = [
        {"symbol": "BTCUSDT", "horizon": "1m", "close_sec": t1_sec, "weight": 0.3, "gated_weight": 0.3},
        {"symbol": "ETHUSDT", "horizon": "1m", "close_sec": t1_sec, "weight": 0.3, "gated_weight": 0.3},
        {"symbol": "BNBUSDT", "horizon": "1m", "close_sec": t1_sec, "weight": 0.3, "gated_weight": 0.3},
    ]
    approved1, units1 = daemon._risk_filter_signals(fresh1, t1_ms)
    assert [s["symbol"] for s in approved1] == ["BTCUSDT", "ETHUSDT"]
    targets1 = daemon.journal.targets(approved1, t1_ms)
    for tgt in targets1:
        daemon._risk_pending_units[(tgt["symbol"], tgt["horizon"])] = units1[(tgt["symbol"], tgt["horizon"])]

    # BTC returns insufficient_depth FIRST while ETH is still pending -> ETH reservation MUST survive!
    asyncio.run(daemon._on_message({
        "type": "sim_execution",
        "status": "insufficient_depth",
        "symbol": "BTCUSDT",
        "horizon": "1m",
        "close_sec": t1_sec,
        "decision_ms": t1_ms,
        "weight": 0.3,
        "old_units": 0.0,
        "recv_ms": t1_ms + 30,
        "event_ms": t1_ms + 20,
        "update_id": 100,
    }))
    assert ("BTCUSDT", "1m") not in daemon.risk._positions
    assert ("ETHUSDT", "1m") in daemon.risk._positions

    # ETH then fills at a DIFFERENT live midpoint -> risk._positions reconciles to exact Rust new_units=0.98!
    asyncio.run(daemon._on_message({
        "type": "sim_execution",
        "status": "filled",
        "symbol": "ETHUSDT",
        "horizon": "1m",
        "close_sec": t1_sec,
        "decision_ms": t1_ms,
        "weight": 0.3,
        "old_units": 0.0,
        "new_units": 0.98,
        "delta_units": 0.98,
        "fill_price": 3_061.2244897959185,
        "turnover_usd": 3_000.0,
        "recv_ms": t1_ms + 40,
        "event_ms": t1_ms + 25,
        "update_id": 101,
    }))
    assert daemon.risk._positions == {("ETHUSDT", "1m"): pytest.approx(0.98)}

    # Bar 2 (60s later): ETH held steady (skipped by would_target), BTC opens new long.
    # Fresh quotes for both symbols must refresh ETH's mark so BTC is NOT blocked by stale_quote!
    t2_sec = t1_sec + 60
    t2_ms = t2_sec * 1000 + 100
    quote("BTCUSDT", t2_sec, 50_000.0)
    quote("ETHUSDT", t2_sec, 3_000.0)
    approved2, _ = daemon._risk_filter_signals([
        {"symbol": "ETHUSDT", "horizon": "1m", "close_sec": t2_sec, "weight": 0.3, "gated_weight": 0.3},
        {"symbol": "BTCUSDT", "horizon": "1m", "close_sec": t2_sec, "weight": 0.3, "gated_weight": 0.3},
    ], t2_ms)
    assert [s["symbol"] for s in approved2] == ["BTCUSDT"]

    # Bar 3: ETH flattens (weight=0.0) -> MUST be approved (not rejected as no_change!)
    t3_sec = t2_sec + 60
    t3_ms = t3_sec * 1000 + 100
    quote("ETHUSDT", t3_sec, 3_000.0)
    approved3, _ = daemon._risk_filter_signals([
        {"symbol": "ETHUSDT", "horizon": "1m", "close_sec": t3_sec, "weight": 0.0, "gated_weight": 0.0},
    ], t3_ms)
    assert len(approved3) == 1 and approved3[0]["symbol"] == "ETHUSDT" and approved3[0]["weight"] == 0.0

    # Kill-switch flip clamp -> weight=0.0
    t4_sec = t3_sec + 60
    t4_ms = t4_sec * 1000 + 100
    daemon.risk.reconcile_positions({("ETHUSDT", "1m"): 1.0}, equity_usd=9_600.0, now_ms=t4_ms - 10, accept_authoritative=True)
    assert daemon.risk.kill_switch_active is True
    daemon.journal._positions[("ETHUSDT", "1m")] = (0.3, 1.0)
    quote("ETHUSDT", t4_sec, 3_000.0)
    clamped, _ = daemon._risk_filter_signals(
        [{"symbol": "ETHUSDT", "horizon": "1m", "close_sec": t4_sec, "weight": -0.3, "gated_weight": -0.3}],
        t4_ms,
    )
    assert len(clamped) == 1 and clamped[0]["weight"] == 0.0

    prom_text = (tmp_path / "metrics.prom").read_text(encoding="utf-8")
    assert 'neucast_stream_risk_rejected_total{reason="spread_circuit_breaker"} 1' in prom_text
    daemon.journal.close()
    daemon.db.close()


def test_daemon_1h_perp_preserves_full_15_symbol_universe(tmp_path: Path, monkeypatch) -> None:
    daemon = StreamingDaemon("postgresql://unused", root=tmp_path / "state", perp_ws_klines=True)
    daemon.db = open_db(tmp_path / "state/stream.sqlite3")
    daemon.state = load_state(daemon.db)
    seen_kwargs: list[dict[str, Any]] = []

    async def fake_15m(*_a, **_kw):
        return {}

    async def fake_1h(_cache, _close_sec, **kw):
        seen_kwargs.append(kw)
        return []

    monkeypatch.setattr("app.highfreq.stream.daemon.fetch_15m_perp_overlay", fake_15m)
    monkeypatch.setattr("app.highfreq.stream.daemon.fetch_1h_perp_signals", fake_1h)
    monkeypatch.setattr(daemon.cache, "evaluate_hft_bar_close", lambda *_a, **_kw: [])

    async def replay():
        await daemon._on_bar({"type": "bar_closed", "horizon": "15m", "close_sec": 3600, "bars": {}})
        await asyncio.gather(*daemon._bar_tasks)

    try:
        asyncio.run(replay())
        assert len(seen_kwargs) == 1
        assert "symbols" not in seen_kwargs[0]
        assert seen_kwargs[0]["history_cache"] is daemon.perp_history_cache
    finally:
        daemon.db.close()


def test_perp_ws_klines_wiring_serves_warm_15m_overlay_with_zero_http(tmp_path: Path, monkeypatch) -> None:
    from tests.test_stream_perp_ws_klines import _build_full_series, _kline_row_to_ws_msg

    daemon = StreamingDaemon("postgresql://unused", root=tmp_path / "state", perp_ws_klines=True)
    assert daemon.perp_history_cache is not None
    start = 1_700_006_400
    klines, funding = _build_full_series(MAJORS, start_open_sec=start, bar_seconds=900, n_bars=121)
    close_sec = start + 120 * 900
    cutoff_ms = close_sec * 1000
    for sym in MAJORS:
        for row in klines[sym][:120]:
            assert ingest_ws_kline_message(daemon.perp_history_cache, _kline_row_to_ws_msg(sym, "15m", row))
        for f in funding[sym]:
            if int(f["fundingTime"]) <= cutoff_ms:
                assert record_settled_funding(daemon.perp_history_cache, sym, int(f["fundingTime"]), float(f["fundingRate"]))

    def _no_http(*_a, **_kw):
        raise AssertionError("HTTP must not be called when daemon PerpHistoryCache is warm")

    monkeypatch.setattr("app.highfreq.multi_horizon_arena._default_http_get_json", _no_http)
    from app.highfreq.stream.perp_overlay import _fetch_all_with_retry

    res = asyncio.run(_fetch_all_with_retry(MAJORS, "15m", close_sec - 900, cutoff_ms, None, 0, 0, daemon.perp_history_cache))
    assert set(res) == set(MAJORS)
    assert all(len(res[s][0]) == 119 and len(res[s][1]) == 16 for s in MAJORS)


def test_real_rust_binary_end_to_end_models_and_metrics(tmp_path: Path) -> None:
    if not BINARY.exists():
        pytest.skip("release stream-core binary not built")
    hft_root = _make_trained_hft_root(tmp_path, include_trees=False)
    prom_path = tmp_path / "stream.prom"
    daemon = StreamingDaemon(
        "postgresql://unused",
        root=tmp_path / "state",
        prom_out=prom_path,
        binary=BINARY,
        compact_bars=True,
        rust_models=True,
        sim_execution=True,
        auto_watermark_ms=20,
        hft_weights_root=hft_root,
        perp_weights_root=tmp_path / "perp",
    )
    daemon.cache.preload()
    daemon.db = open_db(tmp_path / "state/stream.sqlite3")
    daemon.state = load_state(daemon.db)
    daemon.journal = ExecutionJournal(tmp_path / "state")

    async def _run() -> dict[str, Any]:
        async with StreamBridge(BINARY) as bridge:
            daemon.bridge = bridge
            t0 = 1_700_000_000 - (1_700_000_000 % 60)
            for minute in range(65):
                base_sec = t0 + minute * 60
                for offset in range(60):
                    ts_sec = base_sec + offset
                    for idx, sym in enumerate(MAJORS):
                        mp = (50_000.0 if idx == 0 else (3_000.0 if idx == 1 else 500.0)) + 0.1 * offset
                        await bridge.send({
                            "op": "seed_spot_1s",
                            "symbol": sym,
                            "ts_sec": ts_sec,
                            "ofi": 0.5 + 0.01 * minute,
                            "microprice": mp,
                            "depth_imb": 0.1,
                            "spread_bps": 1.0,
                            "trade_imb": 0.2,
                            "n_updates": 5,
                        })
            await bridge.send({"op": "go_live"})
            await daemon._start_native(bridge)

            live_min = t0 + 65 * 60
            for offset in range(61):
                ev_ms = (live_min + offset) * 1000 + 500
                for idx, sym in enumerate(MAJORS):
                    base_p = 50_000.0 if idx == 0 else (3_000.0 if idx == 1 else 500.0)
                    await bridge.send({
                        "op": "ws",
                        "venue": "spot",
                        "recv_ms": ev_ms + 5,
                        "msg": {
                            "stream": f"{sym.lower()}@depth20@100ms",
                            "data": {
                                "E": ev_ms,
                                "s": sym,
                                "bids": [[f"{base_p - 0.5:.2f}", "5.0"]],
                                "asks": [[f"{base_p + 0.5:.2f}", "5.0"]],
                            },
                        },
                    })
            await bridge.send({"op": "watermark", "now_ms": (live_min + 62) * 1000})

            bar_event = None
            for _ in range(30):
                ev = await asyncio.wait_for(bridge.recv(), timeout=2.0)
                if ev and ev.get("type") == "bar_closed" and ev.get("horizon") == "1m":
                    bar_event = ev
                    break
            assert bar_event is not None
            assert "bars" not in bar_event
            assert "predictions" in bar_event and isinstance(bar_event["model_ns"], int)
            await daemon._on_bar(bar_event)
            return bar_event

    try:
        ev = asyncio.run(_run())
        assert set(ev["predictions"]) == set(MAJORS)
        assert daemon.state["model_ns"]["1m"] == ev["model_ns"]
        assert "rust_model" in daemon.state["evaluation_ns"]["1m"]
        prom = format_stream_metrics(daemon.state)
        assert 'neucast_stream_model_seconds{horizon="1m"}' in prom
        assert 'neucast_stream_evaluation_seconds{horizon="1m",path="rust_model"}' in prom
    finally:
        daemon.journal.close()
        daemon.db.close()


def test_atomic_staged_hot_reload_locks_python_and_rust_versions(tmp_path: Path) -> None:
    hft_root = _make_trained_hft_root(tmp_path, include_trees=True, enter=0.54)
    daemon = StreamingDaemon(
        "postgresql://unused",
        root=tmp_path / "state",
        hft_weights_root=hft_root,
        perp_weights_root=tmp_path / "perp",
        rust_models=True,
        fast_feeds=True,
    )
    assert daemon.cache.preload()["hft"] == 3
    bridge = _FakeBridge([])
    daemon.bridge = bridge  # type: ignore[assignment]
    daemon._hft_sig = daemon.cache.hft_active_signature()

    # Rotate BTCUSDT_1m bundle on disk to a v2 bundle with hysteresis_enter=0.62
    bdir_v2 = hft_root / "BTCUSDT_1m/v2"
    bdir_v1 = hft_root / "BTCUSDT_1m/v1"
    bdir_v2.mkdir(parents=True)
    for fname in ("model.cbm", "trees.json"):
        (bdir_v2 / fname).write_bytes((bdir_v1 / fname).read_bytes())
    spec_v2 = json.loads((bdir_v1 / "bundle.json").read_text(encoding="utf-8"))
    spec_v2["hysteresis_enter"] = 0.62
    (bdir_v2 / "bundle.json").write_text(json.dumps(spec_v2), encoding="utf-8")
    manifest_v2 = {
        "files": {
            "model_cbm_sha256": _sha256(bdir_v2 / "model.cbm"),
            "bundle_json_sha256": _sha256(bdir_v2 / "bundle.json"),
            "trees_json_sha256": _sha256(bdir_v2 / "trees.json"),
        }
    }
    (bdir_v2 / "manifest.json").write_text(json.dumps(manifest_v2), encoding="utf-8")
    ptr = hft_root / "BTCUSDT_1m/.active.json"
    ptr.write_text(
        json.dumps({"bundle_relpath": "BTCUSDT_1m/v2", "manifest_sha256": _sha256(bdir_v2 / "manifest.json")}),
        encoding="utf-8",
    )
    st = ptr.stat()
    os.utime(ptr, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))

    async def _run() -> None:
        # Before models_ready, evaluate_hft_bar_close with Rust predictions keeps cached v1 (0.54), NOT v2 (0.62)!
        assert daemon.cache.get_hft_bundle("BTCUSDT", 1, prefer_cached=True).spec["hysteresis_enter"] == 0.54  # type: ignore[union-attr]
        await daemon._maybe_reload_rust_models()
        assert len(bridge.sent) == 1 and bridge.sent[0]["op"] == "load_models"
        # Still v1 until Rust confirms models_ready!
        assert daemon.cache.get_hft_bundle("BTCUSDT", 1, prefer_cached=True).spec["hysteresis_enter"] == 0.54  # type: ignore[union-attr]

        # On models_error: staged v2 discarded, Python stays locked to v1!
        await daemon._on_message({"type": "models_error", "error": "corrupt cbm"})
        assert daemon._models_reload_inflight is False
        assert daemon.cache.get_hft_bundle("BTCUSDT", 1, prefer_cached=True).spec["hysteresis_enter"] == 0.54  # type: ignore[union-attr]

        # Retry succeeds -> models_ready atomically swaps Python cache to v2 (0.62)!
        await daemon._maybe_reload_rust_models()
        assert len(bridge.sent) == 2
        await daemon._on_message({"type": "models_ready", "loaded": 3})
        assert daemon._models_reload_inflight is False
        assert daemon.cache.get_hft_bundle("BTCUSDT", 1, prefer_cached=True).spec["hysteresis_enter"] == 0.62  # type: ignore[union-attr]

    asyncio.run(_run())


def test_risk_hydration_age_and_invalid_or_reordered_raw_quotes(tmp_path, monkeypatch):
    from app.highfreq.stream.store import record_quotes

    daemon = StreamingDaemon("unused", root=tmp_path, risk_guard=True)
    daemon.db = open_db(tmp_path / "stream.sqlite3")
    sec = 1_700_000_000
    monkeypatch.setattr(time, "time", lambda: sec + 1.125)
    tick = dict(type="usdm_quote", symbol="BTCUSDT", ts_sec=sec, microprice=50000.0,
                mark_price=50001.0, spread_bps=1.5, funding_rate=None, next_funding_ms=None)
    try:
        record_quotes(daemon.db, load_state(daemon.db), [tick], now_sec=sec, flush_snapshot=True)
        daemon.state = load_state(daemon.db)
        assert daemon._quote_for_risk("BTCUSDT", sec * 1000 + 5000) == (50000.0, 0.0, 4000)
        live = dict(tick, ts_sec=sec + 1, spread_bps=25.0)
        asyncio.run(daemon._on_message(live))
        for bad in (dict(tick, microprice=1.0), dict(live, ts_sec=sec + 2, spread_bps=float("nan")),
                    dict(live, ts_sec=sec + 2, microprice=True), dict(live, ts_sec=sec + 2, next_funding_ms=True)):
            asyncio.run(daemon._on_message(bad))
        assert daemon._quote_for_risk("BTCUSDT", sec * 1000 + 5000) == (50000.0, 25.0, 3875)
    finally:
        daemon.db.close()


@pytest.mark.parametrize("interval,deliver", [("15m", True), ("15m", False), ("1h", True), ("1h", False)])
def test_daemon_waits_for_late_ws_close_then_matches_cold_rest(tmp_path, monkeypatch, interval, deliver):
    from app.highfreq import multi_horizon_arena as arena
    from app.highfreq.stream.perp_overlay import _fetch_all_with_retry
    from tests.test_stream_perp_overlay import _build_full_series, _make_exchange_http
    from tests.test_stream_perp_ws_klines import _kline_row_to_ws_msg

    daemon = StreamingDaemon("unused", root=tmp_path, perp_ws_klines=True)
    daemon.db = open_db(tmp_path / "stream.sqlite3")
    daemon.state = load_state(daemon.db)
    start = 1_700_006_400
    symbols, step = (MAJORS, 900) if interval == "15m" else (arena.DEFAULT_UNIVERSE_15, 3600)
    close = start + 169 * step
    klines, funding = _build_full_series(symbols, start_open_sec=start, bar_seconds=step, n_bars=171)
    http, calls, state = _make_exchange_http(klines, funding, bar_seconds=step)
    state["now_close_sec"] = close
    cold = asyncio.run(_fetch_all_with_retry(symbols, interval, close - step, close * 1000, http, 0, 0, None))
    calls.clear()
    hc = daemon.perp_history_cache
    for sym in symbols:
        for row in klines[sym][:168]:
            assert ingest_ws_kline_message(hc, _kline_row_to_ws_msg(sym, interval, row))
        for f in funding[sym]:
            if f["fundingTime"] <= close * 1000:
                assert record_settled_funding(hc, sym, f["fundingTime"], f["fundingRate"])
    got = {}
    monkeypatch.setattr("app.highfreq.multi_horizon_arena._default_http_get_json", lambda url, **kw: http(url))
    monkeypatch.setattr(daemon.cache, "get_perp_bundle", lambda key: object())
    monkeypatch.setattr(daemon.cache, "evaluate_hft_bar_close", lambda *a, **kw: [])

    def capture(bundle, universe, raw, *times):
        got.update(raw)
        return []

    monkeypatch.setattr(f"app.highfreq.stream.perp_overlay._evaluate_{interval}", capture)

    async def replay():
        started = time.monotonic()
        bars = dict.fromkeys(MAJORS) if interval == "15m" else {}
        task = asyncio.create_task(daemon._on_bar(dict(horizon="15m", close_sec=close, bars=bars)))
        if deliver:
            await asyncio.sleep(0.080)
            for sym in symbols:
                assert ingest_ws_kline_message(hc, _kline_row_to_ws_msg(sym, interval, klines[sym][168]))
        await task
        await asyncio.gather(*daemon._bar_tasks)
        return time.monotonic() - started

    try:
        elapsed = asyncio.run(replay())
        assert got == cold
        assert not hc._ws_waiters
        if deliver:
            assert not calls
            assert 0.075 <= elapsed < 0.25
        else:
            assert len(calls) == 2 * len(symbols)
            assert 0.30 <= elapsed < 0.65
    finally:
        daemon.db.close()


def test_funding_refresh_only_accepts_exact_rest_settlements(tmp_path, monkeypatch):
    from app.highfreq import multi_horizon_arena as arena
    from urllib.parse import parse_qs, urlsplit

    daemon = StreamingDaemon("unused", root=tmp_path, perp_ws_klines=True)
    hc = daemon.perp_history_cache
    boundary = 60_000 * 28_800_000
    monkeypatch.setattr(time, "time", lambda: boundary / 1000 + 5)
    responses = {
        "BTCUSDT": {"fundingTime": boundary, "fundingRate": "0.001"},
        "ETHUSDT": {"fundingTime": boundary - 28_800_000, "fundingRate": "0.002"},
        "BNBUSDT": {"fundingTime": boundary + 28_800_000, "fundingRate": "0.003"},
        "SOLUSDT": {"fundingTime": boundary, "fundingRate": "nan"},
        "XRPUSDT": {"fundingTime": boundary, "fundingRate": "0.004", "symbol": "BTCUSDT"},
    }
    calls = []

    def rest(url, **kw):
        parsed = urlsplit(url)
        assert parsed.path.endswith("/fundingRate")
        sym = parse_qs(parsed.query)["symbol"][0]
        calls.append(sym)
        if sym not in responses:
            raise TimeoutError
        return [{"symbol": sym, **responses[sym]}]

    monkeypatch.setattr(arena, "_default_http_get_json", rest)
    asyncio.run(daemon._refresh_settled_funding(boundary))
    assert set(calls) == set(arena.DEFAULT_UNIVERSE_15)
    for interval, seconds in (("15m", 900), ("1h", 3600)):
        for sym in arena.DEFAULT_UNIVERSE_15:
            opened = boundary // 1000 - seconds
            hc.ingest_closed_kline(interval, sym, [opened] + [1.0] * 8, boundary - 1)
            ready = hc.try_get_ready_window(interval, sym, opened, boundary, min_bars=1, target_closed=1, target_f=1)
            if sym == "BTCUSDT":
                assert ready[1] == [(boundary, 0.001)]
            else:
                assert ready is None
