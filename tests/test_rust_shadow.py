import json

from app.highfreq import rust_shadow


def quote(ts=1):
    return {"symbol": "BTCUSDT", "ts_sec": ts, "microprice": 100.0,
            "spread_bps": 1.0, "weight": 0.1}


def event(ts=1, old=0.0, new=0.1):
    return {"symbol": "BTCUSDT", "ts_sec": ts, "old_weight": old,
            "new_weight": new, "turnover_usd": 1000.0}


def test_disabled_by_default_does_not_spawn(monkeypatch):
    monkeypatch.delenv("NEUCAST_RUST_SHADOW", raising=False)
    monkeypatch.setattr(rust_shadow.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError()))
    report = rust_shadow.run_shadow([quote()], [event()])
    assert report["status"] == "disabled"
    assert report["mismatch_count"] == 0


def test_enabled_compares_normalized_jsonl_and_reports_latency(monkeypatch):
    monkeypatch.setenv("NEUCAST_RUST_SHADOW", "1")

    def fake_run(command, *, input, **kwargs):
        assert kwargs["timeout"] == 2.0
        assert json.loads(input) == quote()
        return type("Completed", (), {"returncode": 0, "stdout": json.dumps({**event(), "engine": "rust"}) + "\n", "stderr": ""})()

    monkeypatch.setattr(rust_shadow.subprocess, "run", fake_run)
    report = rust_shadow.run_shadow([quote()], [dict(event(), engine="python")], timeout_seconds=2.0)
    assert report["status"] == "ok"
    assert report["mismatch_count"] == 0
    assert report["sample_count"] == 1
    assert report["latency_ms"] >= 0


def test_failures_are_nonfatal_and_mismatches_are_counted(monkeypatch):
    monkeypatch.setenv("NEUCAST_RUST_SHADOW", "1")
    monkeypatch.setattr(rust_shadow.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(FileNotFoundError()))
    missing = rust_shadow.run_shadow([quote()], [event()])
    assert missing["status"] == "unavailable"

    monkeypatch.setattr(rust_shadow.subprocess, "run", lambda *a, **k: type(
        "Completed", (), {"returncode": 0, "stdout": json.dumps(dict(event(), new_weight=.2)), "stderr": ""}
    )())
    mismatch = rust_shadow.run_shadow([quote()], [event()])
    assert mismatch["status"] == "mismatch"
    assert mismatch["mismatch_count"] == 1


def test_timeout_is_nonfatal_and_does_not_mutate_inputs(monkeypatch):
    monkeypatch.setenv("NEUCAST_RUST_SHADOW", "1")
    quotes = [quote()]
    expected = [event()]
    monkeypatch.setattr(rust_shadow.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(TimeoutError()))
    report = rust_shadow.run_shadow(quotes, expected)
    assert report["status"] == "timeout"
    assert quotes == [quote()]
    assert expected == [event()]


def test_invalid_rust_output_is_nonfatal(monkeypatch):
    monkeypatch.setenv("NEUCAST_RUST_SHADOW", "1")
    monkeypatch.setattr(rust_shadow.subprocess, "run", lambda *a, **k: type(
        "Completed", (), {"returncode": 0, "stdout": "42\n", "stderr": ""}
    )())
    report = rust_shadow.run_shadow([quote()], [event()])
    assert report["status"] == "error"
    assert report["mismatch_count"] == 1


def test_multi_horizon_normalization_distinguishes_horizon_labels(monkeypatch):
    monkeypatch.setenv("NEUCAST_RUST_SHADOW", "1")
    rust_out = json.dumps({**event(10, 0.0, 0.3), "horizon": "15m", "turnover_usd": 3000.0, "engine": "rust"}) + "\n"
    monkeypatch.setattr(rust_shadow.subprocess, "run", lambda *a, **k: type(
        "Completed", (), {"returncode": 0, "stdout": rust_out, "stderr": ""}
    )())
    py_events = [{**event(10, 0.0, 0.3), "horizon": "5m", "turnover_usd": 3000.0}]
    report = rust_shadow.run_shadow([{**quote(10), "horizon": "5m", "weight": 0.3}], py_events)
    assert report["status"] == "mismatch"
    assert report["mismatch_count"] == 1


def test_bounded_truncation_slices_expected_non_seed_events(monkeypatch):
    monkeypatch.setenv("NEUCAST_RUST_SHADOW", "1")
    seed = {"symbol": "BTCUSDT", "horizon": "5m", "ts_sec": 0, "microprice": 1.0,
            "spread_bps": 0.0, "weight": 0.3, "seed": True}
    quotes = [seed] + [
        {"symbol": "BTCUSDT", "horizon": "5m", "ts_sec": i, "microprice": 100.0,
         "spread_bps": 1.0, "weight": 0.0 if i % 2 else 0.3}
        for i in range(1, 140)
    ]
    py_events = [
        {"symbol": "BTCUSDT", "horizon": "5m", "ts_sec": i,
         "old_weight": 0.3 if i % 2 else 0.0, "new_weight": 0.0 if i % 2 else 0.3,
         "turnover_usd": 3000.0}
        for i in range(1, 140)
    ]
    rust_lines = "".join(
        json.dumps({**e, "engine": "rust"}) + "\n"
        for e in py_events[: rust_shadow.MAX_ROWS - 1]
    )
    monkeypatch.setattr(rust_shadow.subprocess, "run", lambda *a, **k: type(
        "Completed", (), {"returncode": 0, "stdout": rust_lines, "stderr": ""}
    )())
    report = rust_shadow.run_shadow(quotes, py_events)
    assert report["status"] == "ok"
    assert report["mismatch_count"] == 0


def test_wrong_or_missing_rust_turnover_is_flagged(monkeypatch):
    monkeypatch.setenv("NEUCAST_RUST_SHADOW", "1")
    wrong = json.dumps({**event(1, 0.0, 0.1), "turnover_usd": 9999.0, "engine": "rust"}) + "\n"
    monkeypatch.setattr(rust_shadow.subprocess, "run", lambda *a, **k: type(
        "Completed", (), {"returncode": 0, "stdout": wrong, "stderr": ""}
    )())
    mismatch = rust_shadow.run_shadow([quote()], [event()])
    assert mismatch["status"] == "mismatch"
    assert mismatch["mismatch_count"] == 1

    missing = json.dumps({"symbol": "BTCUSDT", "ts_sec": 1, "old_weight": 0.0, "new_weight": 0.1}) + "\n"
    monkeypatch.setattr(rust_shadow.subprocess, "run", lambda *a, **k: type(
        "Completed", (), {"returncode": 0, "stdout": missing, "stderr": ""}
    )())
    errored = rust_shadow.run_shadow([quote()], [event()])
    assert errored["status"] == "error"
    assert errored["mismatch_count"] == 1


def test_non_utf8_output_and_nan_input_are_nonfatal(monkeypatch):
    monkeypatch.setenv("NEUCAST_RUST_SHADOW", "1")
    monkeypatch.setattr(rust_shadow.subprocess, "run", lambda *a, **k: (_ for _ in ()).throw(
        UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")
    ))
    bad_utf8 = rust_shadow.run_shadow([quote()], [event()])
    assert bad_utf8["status"] == "error"
    assert bad_utf8["mismatch_count"] == 1

    nan_report = rust_shadow.run_shadow([dict(quote(), microprice=float("nan"))], [])
    assert nan_report["status"] == "error"


def test_extended_shadow_compares_fills_and_accepts_legacy_notional(monkeypatch):
    monkeypatch.setenv("NEUCAST_RUST_SHADOW", "1")
    expected = dict(event(), variant="books", turnover_usd=1000.15, fill_price=100.015, delta_units=10)
    output = dict(expected)
    monkeypatch.setattr(rust_shadow.subprocess, "run", lambda *a, **k: type(
        "Completed", (), {"returncode": 0, "stdout": json.dumps(output)}
    )())
    for key, wrong in (("fill_price", 100), ("delta_units", -10), ("variant", "gated"), ("turnover_usd", 1000)):
        output = dict(expected, **{key: wrong})
        assert rust_shadow.run_shadow([dict(quote(), variant="books")], [expected])["status"] == "mismatch"
    output = dict(expected, fill_price=100.01500001)
    assert rust_shadow.run_shadow([quote()], [expected])["status"] == "ok"
    output = event()
    assert rust_shadow.run_shadow([quote()], [expected])["status"] == "ok"
    output = dict(event(), turnover_usd=123)
    assert rust_shadow.run_shadow([quote()], [expected])["status"] == "mismatch"


def test_runner_replays_original_ticks_and_blocked_flip_with_seeded_inventory(monkeypatch):
    from copy import deepcopy

    from app.highfreq import forward_runner as runner
    from app.highfreq.forward_hft import step_hft
    from tests.test_rust_replay_contract import _binary

    monkeypatch.setenv("NEUCAST_RUST_SHADOW", "1")
    monkeypatch.setenv("NEUCAST_RUST_SHADOW_BIN", str(_binary()))
    state = {"hft": {}}
    hft = state["hft"]
    signal = dict(symbol="BTCUSDT", horizon="1m", weight=.1, close_sec=0, decision_sec=0, pred_bps=20)
    tick = dict(quote(), funding_rate=.002, next_funding_ms=61000)
    step_hft(hft, [signal], [tick])
    step_hft(hft, [dict(signal, close_sec=60, decision_sec=60, weight=-.2, pred_bps=-1)], [])
    seeds = runner._seed_quotes(state)
    assert seeds[0]["units"] == 10
    before = deepcopy(hft)
    ticks = [dict(quote(60), microprice=105.), dict(quote(61), microprice=106., mark_price=110.)]
    events = step_hft(hft, [], ticks)
    assert [e["new_weight"] for e in events] == [-.2, 0.]
    runner._record_shadow(state, seeds, events, before=deepcopy(before), ticks=ticks)
    assert state["rust_shadow"]["status"] == "ok"
    assert state["rust_shadow"]["sample_count"] >= 2
    wrong_seeds = deepcopy(seeds)
    wrong_seeds[0]["fees_usd"]["retail"] += .01
    runner._record_shadow(state, wrong_seeds, events, before=deepcopy(before), ticks=ticks)
    assert state["rust_shadow"]["mismatch_count"] == 1
    events[1]["fill_price"] += 1
    runner._record_shadow(state, seeds, events, before=before, ticks=ticks)
    assert state["rust_shadow"]["mismatch_count"] == 1
    events[1]["fill_price"] -= 1
    runner._record_shadow(state, seeds, events)
    assert state["rust_shadow"]["status"] == "ok"


def test_legacy_binary_ignores_paired_gated_rows_and_true_turnover(monkeypatch):
    monkeypatch.setenv("NEUCAST_RUST_SHADOW", "1")
    expected = [dict(event(), variant=v, turnover_usd=1000.15, fill_price=100.015, delta_units=10)
                for v in ("books", "gated")]
    monkeypatch.setattr(rust_shadow.subprocess, "run", lambda *a, **k: type(
        "Completed", (), {"returncode": 0, "stdout": json.dumps(event())}
    )())
    rows = [dict(quote(), variant=v, pred_bps=10) for v in ("books", "gated")]
    assert rust_shadow.run_shadow(rows, expected)["status"] == "ok"


def test_mixed_legacy_and_extended_rows_compare_only_shared_details(monkeypatch):
    monkeypatch.setenv("NEUCAST_RUST_SHADOW", "1")
    expected = [event(), dict(event(2), variant="books", turnover_usd=1000.15, fill_price=100.015)]
    output = [event(), dict(expected[1], units=10., delta_units=10.)]
    monkeypatch.setattr(rust_shadow.subprocess, "run", lambda *a, **k: type(
        "Completed", (), {"returncode": 0, "stdout": "\n".join(map(json.dumps, output))}
    )())
    assert rust_shadow.run_shadow([quote(), dict(quote(2), variant="books")], expected)["status"] == "ok"


def test_truncated_sample_excludes_unsampled_fills_after_holds(monkeypatch):
    monkeypatch.setenv("NEUCAST_RUST_SHADOW", "1")
    monkeypatch.setattr(rust_shadow, "MAX_ROWS", 2)
    rows = [dict(quote(i), variant="books") for i in range(1, 4)]
    rows[2]["weight"] = 0.
    buy = dict(event(), variant="books", turnover_usd=1000.15, fill_price=100.015)
    sell = dict(event(3, .1, 0.), variant="books", turnover_usd=999.85, fill_price=99.985)
    monkeypatch.setattr(rust_shadow.subprocess, "run", lambda *a, **k: type(
        "Completed", (), {"returncode": 0, "stdout": json.dumps(buy)}
    )())
    assert rust_shadow.run_shadow(rows, [buy, sell])["status"] == "ok"
