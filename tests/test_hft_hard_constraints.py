"""Offline regression and integration checks for the SIM-only HFT profiles."""
import asyncio
import json
from dataclasses import FrozenInstanceError, replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest

from app.highfreq import forward_hft as engine
from app.highfreq import portable_ml_bundle as ml
from app.highfreq.stream import daemon, store
from app.highfreq.stream.bundle_cache import MAJORS, BundleCache, _WIRE_COLUMNS
from app.highfreq.stream.risk_guard import PreTradeRiskGuard, RiskLimits
from tests.test_portable_ml_and_oi import _synthetic_1s_l2
from tests.test_stream_risk_guard import MIDNIGHT, order
from tests.test_stream_store_metrics import _signal, _tick

BTC, ETH, BNB = MAJORS


def _model(**params):
    spec = dict(feature_columns=["p"], scaler_mean=[0], scaler_std=[1], logreg_coef=[0],
                logreg_intercept=0, blend_w_cb=1, isotonic_x=[0, 1], isotonic_y=[.5, .5],
                mean_abs_move_bps=50, conformal_q05_bps=-1, conformal_q95_bps=2, bar_minutes=1)
    cb = SimpleNamespace(predict_proba=lambda x, **kw: np.column_stack((1-x[:, 0], x[:, 0])))
    return ml.PortableHFTBundle(None, {}, {**spec, **params}, cb)


@pytest.mark.parametrize("kind", ["temperature", "platt"])
def test_smooth_no_plateau(kind):
    x = np.linspace(.001, .999, 1000)
    assert np.all(_model().predict_proba_up_array(x[:, None]) == .5)
    y = _model(calibration_type=kind, platt_a=.5, platt_b=.2, temp_T=2).predict_proba_up_array(x[:, None])
    assert np.all(np.diff(y) > 0)
    np.testing.assert_allclose(y, 1 / (1 + np.exp(-(.5*np.log(x/(1-x)) + (.2 if kind == "platt" else 0)))))
    saturated = _model(calibration_type="platt", platt_a=1e12, platt_b=0)
    np.testing.assert_allclose(saturated.predict_proba_up_array([[0], [1]]), [.0001, .9999])


@pytest.mark.parametrize("params", [dict(calibration_type="invalid"), dict(calibration_type="platt"),
    dict(calibration_type="platt", platt_a=1, platt_b=np.inf),
    dict(calibration_type="platt", platt_a=np.nan, platt_b=1),
    *[dict(calibration_type="temperature", temp_T=t) for t in (0, -1, None, np.inf, np.nan, True)]])
def test_bad_calibration(params):
    with pytest.raises(ValueError):
        _model(**params).predict_proba_up_array([.5])


def test_scale_and_bounds():
    model = _model()
    p = np.array([.75, .25])
    np.testing.assert_array_equal(model.predict_expected_return_bps(p)[0], [25, -25])
    np.testing.assert_allclose(model.predict_expected_return_bps(p, np.array([1., 40.])),
                               [[.75, -17.5], [-.25, -18.5], [2.75, -15.5]])
    np.testing.assert_allclose(_model(bar_minutes=5).predict_expected_return_bps(p, 40)[0], [20, -20])
    for scale in [0, -1, np.inf, np.array([2, np.nan])]:
        with pytest.raises(ValueError):
            model.predict_expected_return_bps(p, scale)


def test_train_platt_and_reload(tmp_path):
    a, b = ml.fit_platt_calibration(np.array([0, .2, .8, 1]), np.array([0, 0, 1, 1]))
    assert a > 0 and abs(b) < 1e-6
    bars = ml.aggregate_seconds_to_closed_bars(_synthetic_1s_l2(340, 17), bar_minutes=1)
    ptr = ml.train_portable_hft_bundle(bars, symbol=BTC, bar_minutes=1, output_root=tmp_path, calibration_mode="platt")
    bundle = ml.PortableHFTBundle.load(tmp_path / ptr["bundle_relpath"])
    assert bundle.spec["calibration_type"] == "platt"
    assert np.isfinite(bundle.predict_proba_up_array(np.zeros(len(bundle.feature_columns)))).all()


@pytest.mark.parametrize("profile", ["retail", "fund_mm", "legacy"])
def test_gate_fail_closed_even_with_warm_cache(tmp_path, monkeypatch, profile):
    cache = BundleCache(tmp_path, hft_profile=profile)
    slot = BTC + "_1m"
    pointer = tmp_path / slot / ".active.json"
    pointer.parent.mkdir()
    index = tmp_path / "bundles_index.json"
    ptr = dict(slot=slot, bundle_relpath=f"{slot}/v1")
    model = _model()
    monkeypatch.setattr(ml.PortableHFTBundle, "load", lambda path: model)
    pointer.write_text(json.dumps(ptr))
    expected = model if profile == "legacy" else None
    assert cache.get_hft_bundle(BTC, 1) is expected
    index.write_text(json.dumps({"bundles": [dict(ptr, gate_passed=True, bundle_relpath=f"{slot}/old")]}))
    assert cache.get_hft_bundle(BTC, 1) is expected
    index.write_text(json.dumps({"bundles": [dict(ptr, gate_passed=True)]}))
    assert cache.get_hft_bundle(BTC, 1) is model
    for bad in [False, 1, "true", None]:
        pointer.write_text(json.dumps(dict(ptr, gate_passed=bad)))
        assert cache.get_hft_bundle(BTC, 1, prefer_cached=True) is expected
    assert BundleCache(tmp_path, hft_profile=profile, require_gate_passed=False).get_hft_bundle(BTC, 1) is model
    pointer.write_text(json.dumps(dict(ptr, gate_passed=True)))
    index.write_text(json.dumps({"bundles": []}))
    assert cache.get_hft_bundle(BTC, 1) is model
    index.write_text("invalid")
    assert cache.get_hft_bundle(BTC, 1) is expected
    if profile != "legacy":
        pointer.write_text("{")
        assert cache.get_hft_bundle(BTC, 1, prefer_cached=True) is None
        assert not cache.stage_hft_bundles()


def _event(minutes=1, p=.6):
    return dict(bucket_sec=3600, bar_minutes=minutes, bars={s: [] for s in MAJORS},
                feature_schema=1, feature_ns=0, features={s: [0.] * len(_WIRE_COLUMNS[s]) for s in MAJORS},
                toxicity=dict.fromkeys(MAJORS, False), model_ns=1,
                predictions={s: dict(prob_up=p, pred_bps=12.) for s in MAJORS})


def _oi(ts):
    return [dict(symbol=s, ts_sec=ts, squeeze_status=side+"_SQUEEZE_RISK")
            for s, side in [(BTC, "LONG"), (ETH, "SHORT")]]


def test_retail_perp_only(monkeypatch):
    cache = BundleCache(hft_profile="retail")
    monkeypatch.setattr(cache, "get_hft_bundle", Mock(side_effect=AssertionError))
    for bm in (1, 5):
        assert cache.evaluate_hft_bar_close(_event(bm), {}) == []
    event = _event(15)
    overlay = dict(overlay={BTC: (.58, 11), ETH: (.4, -12), BNB: (.57, 8)}, atr_pct=dict.fromkeys(MAJORS, .005))
    rows = cache.evaluate_hft_bar_close(event, {}, perp_15m_data=overlay)
    assert [(r["prob_up"], r["pred_bps"]) for r in rows] == list(overlay["overlay"].values())
    assert [r["weight"] for r in rows] == [.3, -.3, 0.]
    assert all(r["atr_pct"] == .005 for r in rows)
    state = {"books": {"15m": {"positions": {BTC: .3}}}}
    rows = cache.evaluate_hft_bar_close(event, state, _oi(4500), perp_15m_data=overlay)
    assert rows[0]["weight"] == .15
    assert all(r["gated_weight"] == 0 for r in rows)
    event["toxicity"][BTC] = True
    assert cache.evaluate_hft_bar_close(event, {}, perp_15m_data=overlay)[0]["weight"] == 0


@pytest.fixture
def fund(monkeypatch):
    cache = BundleCache(hft_profile="fund_mm")
    def bundle(sym, bm, **kw):
        assert bm == 1
        mode = {BTC: "platt", ETH: "temperature", BNB: "isotonic"}[sym]
        return SimpleNamespace(spec={"calibration_type": mode}, feature_columns=_WIRE_COLUMNS[sym],
                               predict_proba_up_array=lambda values: [.7],
                               predict_expected_return_bps=lambda p: ([16.],))
    monkeypatch.setattr(cache, "get_hft_bundle", bundle)
    return cache


def test_fund_native_calibration_bounds(fund):
    event = _event()
    event["predictions"][BTC]["prob_up"] = 1e-4
    event["predictions"][ETH]["prob_up"] = 1 - 1e-4
    assert [r["prob_up"] for r in fund.evaluate_hft_bar_close(event, {})] == [1e-4, 1 - 1e-4, .6]
    for symbol, bad in [(BTC, 0.), (ETH, 1.), (BNB, .001)]:
        event = _event()
        event["predictions"][symbol]["prob_up"] = bad
        assert fund.evaluate_hft_bar_close(event, {}) == []


def test_fund_thresholds_oi_and_toxicity(fund):
    for bm in (5, 15):
        assert fund.evaluate_hft_bar_close(_event(bm), {}) == []
    state = {"gated": {"1m": {"positions": {BTC: .3}}}}
    for p, new, held in [(.6, .3, .3), (.59, 0, .3), (.52, 0, .3), (.519, 0, 0), (.4, -.3, -.3)]:
        row = fund.evaluate_hft_bar_close(_event(p=p), state)[0]
        assert (row["weight"], row["gated_weight"]) == (new, held)
    event = _event()
    event["predictions"][ETH]["prob_up"] = .39
    assert [r["weight"] for r in fund.evaluate_hft_bar_close(event, {}, _oi(3660))] == [0, 0, .3]
    event["features"][BTC][_WIRE_COLUMNS[BTC].index("vol_ratio")] = 2.201
    event["bars"][ETH] = [{"vol_ratio": 3.}]
    event["bars"][BNB] = [{"vol_ratio": 2.2}]
    assert [r["tox"] for r in fund.evaluate_hft_bar_close(event, {})] == [True, True, False]


@pytest.mark.parametrize("rust", [True, False])
def test_ewma_per_symbol_warmup_and_duplicate(fund, rust):
    event = _event()
    if not rust:
        del event["predictions"], event["model_ns"]
    for i in range(10):
        event["bucket_sec"] = 60*i
        for sym, factor in zip(MAJORS, (1.001, 1.01, 1.)):
            event["bars"][sym] = [dict(bucket_sec=60*i, microprice_close=100*factor**i)]
        rows = fund.evaluate_hft_bar_close(event, {})
        if i < 9:
            assert rows[0]["pred_bps"] == (12 if rust else 16)
    for result in (rows, fund.evaluate_hft_bar_close(event, {})):
        np.testing.assert_allclose([r["pred_bps"] for r in result], np.array([10, 35, 1.5])*(.2 if rust else .4))
    event["bucket_sec"] += 60
    event["bars"][BTC] = [dict(bucket_sec=600, microprice_close=100*1.001**9)]
    assert fund.evaluate_hft_bar_close(event, {})[0]["pred_bps"] == pytest.approx((2 if rust else 4)*59/61)


def _trade(state, ts=60, target=.3, pred=30, price=100, spread=1, profile="retail", sym=BTC):
    signal = dict(_signal("1m", symbol=sym, close_sec=ts, weight=target, pred_bps=pred), decision_sec=ts)
    tick = dict(_tick(ts+1, symbol=sym, price=price), spread_bps=spread)
    return engine.step_hft(state, [signal], [tick], profile=profile)


@pytest.mark.parametrize("name,cost,cap,dd,tier", [("retail", 10.5, 6, .5, "maker"), ("fund_mm", 2, 25, .75, "rebate")])
def test_cost_spread_and_presets(name, cost, cap, dd, tier):
    profile = engine.HFT_PROFILES[name]
    assert (profile.max_daily_turnover_x, profile.daily_dd_kill_pct) == (cap, dd)
    with pytest.raises(FrozenInstanceError):
        profile.cost_k = 1
    state = {}
    assert len(_trade(state, pred=cost, profile=profile)) == 1
    book = state["gated"]["1m"]
    assert book["block_reasons"] == {"cost": 1}
    _trade(state, 120, pred=cost+.001, profile=name)
    for variant in ["books", "gated"]:
        assert state[variant]["1m"]["positions"][BTC] == .3
    _trade(state, 180, -.3, -100, spread=3.01, profile=name)
    for variant in ["books", "gated"]:
        current = state[variant]["1m"]
        assert not current["positions"] and current["block_reasons"]["spread"] == 1
    equity = book["equity_usd"][tier]
    _trade(state, 86400, spread=3., profile=name)
    assert book["day_start_equity_usd"] == equity
    assert book["day_turnover_usd"] == pytest.approx(3000*(1+(1.5+profile.slip_bps)/1e4))


def test_turnover_cap_reductions_and_utc_rollover():
    state = {}
    profile = replace(engine.HFT_PROFILES["retail"], max_daily_turnover_x=.31)
    _trade(state, profile=profile)
    assert not _trade(state, 120, target=.32, profile=profile)
    assert _trade(state, 180, target=.2, profile=profile)
    assert _trade(state, 240, target=-.2, pred=-50, profile=profile)
    book = state["gated"]["1m"]
    assert not book["positions"] and book["block_reasons"] == {"daily_turnover": 2}
    assert book["day_turnover_usd"] == book["turnover_usd"]
    assert _trade(state, 86400, profile=profile)
    assert book["day_utc"] == 1 and book["day_turnover_usd"] < 3100


def test_drawdown_includes_current_tick_reductions_and_flatten():
    state = {}
    _trade(state)
    assert not _trade(state, 120, target=.32, price=98)
    assert not _trade(state, 180, sym=ETH)
    assert _trade(state, 240, target=.1, price=98)
    assert _trade(state, 300, target=0, price=98)
    book = state["gated"]["1m"]
    assert not book["positions"] and book["block_reasons"] == {"daily_dd": 2}
    assert _trade(state, 86400, price=98)


@pytest.mark.parametrize("flip", [False, True])
def test_round_trip_fee_loss_and_cooldown(flip):
    state = {}
    _trade(state)
    _trade(state, 120, target=-.1 if flip else 0, pred=-30)
    book = state["gated"]["1m"]
    assert book["cooldown_until_sec"][BTC] == 181
    assert not _trade(state, 179, target=-.2, pred=-30)
    assert book["block_reasons"] == {"cooldown": 1}
    assert _trade(state, 180, target=-.2, pred=-30)
    _trade(state, 240, target=0, price=99)
    assert book["cooldown_until_sec"].get(BTC, 0) <= 241


def test_risk_cap_approved_turnover_and_metrics():
    guard = PreTradeRiskGuard(RiskLimits(max_daily_turnover_usd=1000))
    assert order(guard).allowed
    assert order(guard, 1, 1.01).reason == "daily_turnover_cap"
    assert order(guard, 2, -.2).reason == "daily_turnover_cap"
    assert order(guard, 3, .2).allowed
    assert order(guard, 4, 0).allowed
    assert guard._daily_turnover_usd == 2000
    assert 'neucast_stream_risk_rejected_total{reason="daily_turnover_cap"} 2' in guard.format_risk_metrics()
    assert order(guard, 5, now_ms=MIDNIGHT).allowed
    assert guard._daily_turnover_usd == 1000


@pytest.mark.parametrize("name,dd,cap,spread,cost", [
    ("legacy", 300, None, 25, 7), ("retail", 50, 60000, 3, 10.5), ("fund_mm", 75, 250000, 3, 2)])
def test_daemon_profile(monkeypatch, name, dd, cap, spread, cost):
    if name == "legacy":
        monkeypatch.delenv("NEUCAST_HFT_PROFILE", raising=False)
    else:
        monkeypatch.setenv("NEUCAST_HFT_PROFILE", name)
    d = daemon.ForwardStreamDaemon.from_env("unused", risk_guard=True)
    assert d.hft_profile == d.cache.hft_profile == name
    limits = d.risk.limits
    assert limits.max_quote_age_ms == 2500
    assert (limits.max_daily_drawdown_usd, limits.max_daily_turnover_usd, limits.max_spread_bps) == (dd, cap, spread)
    d.journal = Mock()
    d.journal.position_weight.return_value = 0.
    monkeypatch.setattr(d, "_quote_for_risk", lambda *args: (100, 1, 0))
    assert d._gated_signal(_signal(pred_bps=cost), 1)["weight"] == 0
    assert d._gated_signal(_signal(pred_bps=cost+.01), 2)["weight"] == .3
    monkeypatch.setattr(d, "_quote_for_risk", lambda *args: (100, 4, 0))
    assert d._gated_signal(_signal(), 3)["weight"] == (.3 if name == "legacy" else 0.)


def test_invalid_profile(monkeypatch):
    monkeypatch.setenv("NEUCAST_HFT_PROFILE", "invalid")
    with pytest.raises(ValueError):
        daemon.StreamingDaemon.from_env("unused")
    with pytest.raises(ValueError):
        BundleCache(hft_profile="invalid")
    with pytest.raises(ValueError):
        engine.step_hft({}, [], [], profile="invalid")


def test_sqlite_snapshot_and_replay(tmp_path):
    db = store.open_db(tmp_path/"snapshot.db")
    try:
        state = store.load_state(db)
        store.record_decisions(db, state, [_signal(pred_bps=9)], [], decision_wall_ms=3600000, infer_ms=0,
                               hft_profile="retail")
        state = store.load_state(db, hft_profile="retail")
        store.record_quotes(db, state, [_tick(3601)], now_sec=3601, flush_snapshot=True, hft_profile="retail")
        saved = store.load_state(db, hft_profile="retail")["hft"]
        assert saved["books"]["15m"]["day_turnover_usd"] > 0
        assert saved["gated"]["15m"]["block_reasons"] == {"cost": 1}
    finally:
        db.close()


def test_compact_close_prices_and_ewma_restart(fund):
    event = _event()
    del event["bars"]
    for i in range(10):
        event.update(bucket_sec=i * 60, close_prices=dict.fromkeys(MAJORS, 100.))
        rows = fund.evaluate_hft_bar_close(event, {})
    assert rows[0]["pred_bps"] == pytest.approx(.3)
    event["bucket_sec"] += 120
    assert fund.evaluate_hft_bar_close(event, {})[0]["pred_bps"] == 12


def test_preload_only_enabled_layers(monkeypatch):
    for profile, minutes in [("retail", []), ("fund_mm", [1]), ("legacy", [1, 5, 15])]:
        cache = BundleCache(hft_profile=profile)
        get = Mock()
        monkeypatch.setattr(cache, "get_hft_bundle", get)
        monkeypatch.setattr(cache, "get_perp_bundle", Mock())
        cache.preload()
        assert [c.args for c in get.call_args_list] == [(s, bm) for s in MAJORS for bm in minutes]


@pytest.mark.parametrize("profile", ["legacy", "fund_mm", "retail"])
def test_native_registry_gate_at_start_and_reload(tmp_path, profile):
    d = daemon.StreamingDaemon("unused", hft_profile=profile, rust_models=True, hft_weights_root=tmp_path)
    bridge = AsyncMock()
    bridge.recv.side_effect = [{"type": "ready"}, {"type": "models_ready", "loaded": 3}]
    asyncio.run(d._start_native(bridge))
    d.bridge = bridge
    d.cache.hft_active_signature = Mock(return_value=(("BTCUSDT_1m", 1, "v2"),))
    if profile == "retail":
        asyncio.run(d._maybe_reload_rust_models())
        bridge.send.assert_not_awaited()
        return
    command = {"op": "load_models", "root": str(tmp_path)}
    if profile == "fund_mm":
        command["require_gate_passed"] = True
    bridge.send.assert_awaited_once_with(command)
    bridge.send.reset_mock()
    asyncio.run(d._maybe_reload_rust_models())
    bridge.send.assert_awaited_once_with(command)


def test_fund_uses_python_until_new_registry_is_acknowledged(tmp_path):
    d = daemon.StreamingDaemon("unused", hft_profile="fund_mm", rust_models=True, hft_weights_root=tmp_path)
    d.db, d.state = Mock(), {"hft": {}}
    d.cache.evaluate_hft_bar_close = Mock(return_value=[])
    d._hft_sig = (("BTCUSDT_1m", 1, "v1"),)
    current = (("BTCUSDT_1m", 2, "v2"),)
    d.cache.hft_active_signature = Mock(return_value=current)

    def received_native_scores():
        asyncio.run(d._on_bar(_event()))
        event = d.cache.evaluate_hft_bar_close.call_args.args[0]
        assert ("predictions" in event) == ("model_ns" in event)
        return "predictions" in event

    assert not received_native_scores()
    d._pending_hft_sig = current
    d._models_reload_inflight = True
    assert not received_native_scores()
    asyncio.run(d._on_message({"type": "models_error", "error": "invalid bundle"}))
    assert not received_native_scores()
    async def acknowledge_after_bar():
        d._models_reload_inflight = True
        d._schedule_bar(_event())
        await d._on_message({"type": "models_ready", "loaded": 3})
        await asyncio.gather(*d._bar_tasks)

    asyncio.run(acknowledge_after_bar())
    assert "predictions" not in d.cache.evaluate_hft_bar_close.call_args.args[0]
    assert received_native_scores()


def test_explicit_legacy_and_default_match():
    default, explicit = {}, {}
    for ts, target in [(60, .3), (120, -.3), (86400, 0.)]:
        assert _trade(default, ts, target, profile=None) == _trade(explicit, ts, target, profile="legacy")
    assert default == explicit


@pytest.mark.parametrize("label,prob", [(0, 1e-4), (1, 1 - 1e-4)])
def test_platt_constant_fold(label, prob):
    a, b = ml.fit_platt_calibration(np.array([.3, .7]), np.full(2, label))
    filtered = ml.fit_platt_calibration(np.array([.3, .7, np.nan]), np.array([label, label, 1-label]))
    assert filtered == (a, b)
    assert a == 0.
    assert b == pytest.approx(np.log(prob / (1 - prob)))


def test_platt_filters_invalid_pairs_and_empty_fold():
    p = np.array([.2, .8, np.nan, np.inf, .9, .8, .7])
    y = np.array([0, 1, 1, 0, np.nan, 2, np.inf])
    assert ml.fit_platt_calibration(p, y) == pytest.approx(ml.fit_platt_calibration(p[:2], y[:2]))
    assert ml.fit_platt_calibration(p[2:], y[2:]) == (1., 0.)
    assert ml.fit_platt_calibration(np.array([]), np.array([])) == (1., 0.)


@pytest.mark.parametrize("scale", [
    True, np.bool_(True), np.array([True, True]), [True, 5.], ((np.bool_(True), 2.),),
    "5.0", b"5.0", [5., "2"], np.array([1., 2.], dtype=object), np.array([2+1j]), np.complex64(2),
])
def test_realized_scale_rejects_non_real_before_cast(scale):
    with pytest.raises(ValueError):
        _model().predict_expected_return_bps(np.array([.75, .25]), scale)


def test_realized_scale_mixed_real_types():
    result = _model().predict_expected_return_bps(np.array([.75, .25]), [np.int32(2), np.float32(3)])
    np.testing.assert_array_equal(result[0], [1., -1.5])


@pytest.mark.parametrize("profile", ["retail", "fund_mm"])
def test_pointer_and_index_must_agree_on_gate_and_identity(tmp_path, monkeypatch, profile):
    cache = BundleCache(tmp_path, hft_profile=profile)
    slot = BTC + "_1m"
    pointer = tmp_path / slot / ".active.json"
    pointer.parent.mkdir()
    index = tmp_path / "bundles_index.json"
    ptr = dict(slot=slot, bundle_relpath=f"{slot}/v1", active_version="v1", manifest_sha256="abc")
    pointer.write_text(json.dumps(dict(ptr, gate_passed=True)))
    model = _model()
    monkeypatch.setattr(ml.PortableHFTBundle, "load", lambda path: model)
    assert cache.get_hft_bundle(BTC, 1) is model
    good = dict(ptr, gate_passed=True)
    for entries in [[dict(good, gate_passed=False)], [ptr], [good, good],
                    [dict(good, active_version="old")], [dict(good, manifest_sha256="old")],
                    [dict(good, bundle_relpath=f"{slot}/old")], [dict(slot=slot, gate_passed=True)],
                    [dict(good, gate_passed=1)], [None], {}]:
        index.write_text(json.dumps({"bundles": entries}))
        assert cache.get_hft_bundle(BTC, 1, prefer_cached=True) is None
    index.write_text(json.dumps({"bundles": [dict(good, slot="other")]}))
    assert cache.get_hft_bundle(BTC, 1) is model
    pointer.write_text(json.dumps(ptr))
    assert cache.get_hft_bundle(BTC, 1) is None
    for identity in ({}, {"active_version": "v1"}, {"manifest_sha256": "abc"}, {"bundle_relpath": "v1"}):
        index.write_text(json.dumps({"bundles": [dict(slot=slot, gate_passed=True, **identity)]}))
        assert cache.get_hft_bundle(BTC, 1) is (model if identity else None)


@pytest.mark.parametrize("profile,horizon,tier", [("retail", "15m", "maker"), ("fund_mm", "1m", "rebate")])
@pytest.mark.parametrize("variant", ["books", "gated"])
def test_active_horizon_equity_drives_drawdown(profile, horizon, tier, variant):
    d = daemon.StreamingDaemon("unused", hft_profile=profile, sim_variant=variant, risk_guard=True)
    d.state = {"hft": {}}
    engine.step_hft(d.state["hft"], [], [], profile=profile)
    equity = d.state["hft"][variant][horizon]["equity_usd"]
    equity[tier] = 10500.
    assert d._sim_equity_usd() == 10500.
    assert order(d.risk, equity_usd=d._sim_equity_usd()).allowed
    equity[tier] = 10300.
    assert d._sim_equity_usd() == 10300.
    assert order(d.risk, 1, 2, equity_usd=d._sim_equity_usd()).reason == "kill_switch"


@pytest.mark.parametrize("profile", ["legacy", "retail", "fund_mm"])
def test_native_keeps_full_bars_for_ewma_only(profile):
    d = daemon.StreamingDaemon("unused", hft_profile=profile, compact_bars=True)
    bridge = AsyncMock()
    bridge.recv.side_effect = [{"type": "ready"}, {"type": "compact_ready"}]
    asyncio.run(d._start_native(bridge))
    if profile == "fund_mm":
        bridge.send.assert_not_awaited()
        assert not d.compact_bars
    else:
        bridge.send.assert_awaited_once_with({"op": "compact_bars"})
        assert d.compact_bars


def test_kill_switch_reason_precedes_turnover_cap():
    guard = PreTradeRiskGuard(RiskLimits(max_daily_turnover_usd=1000))
    assert order(guard).allowed
    assert order(guard, 1, 2, equity_usd=9500).reason == "kill_switch"
    assert 'neucast_stream_risk_rejected_total{reason="daily_turnover_cap"} 0' in guard.format_risk_metrics()
    assert order(guard, 2, -.5, equity_usd=9500).clamped_to_flatten
