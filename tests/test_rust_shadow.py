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
