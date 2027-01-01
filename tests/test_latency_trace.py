import json

import pytest

from app.highfreq.latency_trace import LatencyTrace, StageEvent, aggregate


def test_trace_records_stages_and_round_trips_finite_json():
    trace = LatencyTrace()
    trace.mark("pg_fetch", 1_000, "2026-12-29T10:00:00Z")
    trace.mark("feature_build", 1_100, "2026-12-29T10:00:00.000100Z")
    trace.mark("model_infer", 1_300, "2026-12-29T10:00:00.000300Z")

    payload = trace.to_json()
    assert json.loads(payload) == trace.to_dict()
    restored = LatencyTrace.from_json(payload)
    assert restored.durations() == {"pg_fetch_to_feature_build": 100,
                                    "feature_build_to_model_infer": 200}


def test_missing_stages_are_allowed_and_duration_is_nonnegative():
    trace = LatencyTrace()
    trace.mark("pg_fetch", 10, "2026-12-29T10:00:00Z")
    trace.mark("model_infer", 25, "2026-12-29T10:00:00.000015Z")
    assert trace.duration_ns("pg_fetch", "feature_build") is None
    assert trace.durations() == {"pg_fetch_to_model_infer": 15}


def test_rejects_bad_stage_timestamps_and_non_utc_wall_clock():
    with pytest.raises(ValueError):
        StageEvent("unknown", 1, "2026-12-29T10:00:00Z")
    with pytest.raises(ValueError):
        StageEvent("pg_fetch", -1, "2026-12-29T10:00:00Z")
    with pytest.raises(ValueError):
        StageEvent("pg_fetch", 1, "2026-12-29T10:00:00+03:00")

    trace = LatencyTrace()
    trace.mark("pg_fetch", 20, "2026-12-29T10:00:00Z")
    with pytest.raises(ValueError):
        trace.mark("feature_build", 19, "2026-12-29T10:00:00Z")


def test_aggregate_uses_linear_p50_and_p95_without_numpy():
    assert aggregate([1, 2, 3, 4]) == {"count": 4, "p50": 2.5, "p95": 3.85}
    assert aggregate([]) == {"count": 0, "p50": None, "p95": None}
    with pytest.raises(ValueError):
        aggregate([1, -2])
