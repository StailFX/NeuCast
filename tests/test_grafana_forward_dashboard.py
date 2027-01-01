"""Contract tests for deploy/grafana/neucast-forward.json against live metric exporters."""

from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

import pytest

from app.highfreq import forward_runner
from app.highfreq.latency_trace import LatencyTrace
from app.highfreq.stream.execution import ExecutionJournal
from app.highfreq.stream.metrics import format_stream_metrics
from app.highfreq.stream.store import load_state, open_db, record_decisions, record_quotes

DASHBOARD_PATH = Path("deploy/grafana/neucast-forward.json")
ALLOWED_EXTERNAL_METRICS = frozenset(
    {
        "neucast_hl_cross_stress_covered_bars",
        "neucast_hl_cross_stress_unknown_bars",
    }
)
PROMQL_METRIC_RE = re.compile(r"\b(neucast_[a-zA-Z0-9_]+)(?:\{([^}]*)\})?")
SELECTOR_LABEL_RE = re.compile(r"([a-zA-Z_][a-zA-Z0-9_]*)\s*(?:=|!=|=~|!~)")
LEGEND_LABEL_RE = re.compile(r"\{\{([a-zA-Z_][a-zA-Z0-9_]*)\}\}")
SAMPLE_LINE_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^}]*)\})?\s+\S+$")
LABEL_PAIR_RE = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="[^"]*"')


def _parse_exposition(text: str) -> dict[str, set[str]]:
    """Parse Prometheus text exposition into {metric_name: set_of_label_keys}."""
    families: dict[str, set[str]] = {}
    help_seen: set[str] = set()
    type_seen: set[str] = set()
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("# HELP "):
            help_seen.add(line.split(" ", 3)[2])
            continue
        if line.startswith("# TYPE "):
            type_seen.add(line.split(" ", 3)[2])
            continue
        match = SAMPLE_LINE_RE.match(line)
        assert match is not None, f"Unparseable Prometheus sample line: {line!r}"
        name, label_block = match.group(1), match.group(2)
        labels = set(LABEL_PAIR_RE.findall(label_block)) if label_block else set()
        families.setdefault(name, set()).update(labels)
    assert set(families) == help_seen, f"HELP mismatch: {set(families) ^ help_seen}"
    assert set(families) == type_seen, f"TYPE mismatch: {set(families) ^ type_seen}"
    return families


def _build_v2_exposition() -> str:
    """Generate a real V2 forward_runner Prometheus exposition covering all families."""
    close_sec = 3600
    oi = [
        {"symbol": "BTCUSDT", "ts_sec": close_sec - 10, "squeeze_status": "NORMAL"},
        {"symbol": "ETHUSDT", "ts_sec": close_sec - 10, "squeeze_status": "NORMAL"},
    ]
    raw_signals = [
        {
            "symbol": "BTCUSDT",
            "horizon": "15m",
            "close_sec": close_sec,
            "weight": 0.3,
            "pred_bps": 22.0,
            "prob_up": 0.62,
            "atr_pct": 0.004,
            "tox": False,
        },
        {
            "symbol": "ETHUSDT",
            "horizon": "15m",
            "close_sec": close_sec,
            "weight": 0.2,
            "pred_bps": 18.0,
            "prob_up": 0.52,
            "atr_pct": 0.004,
            "tox": False,
        },
    ]
    ticks_initial = [
        {
            "symbol": "BTCUSDT",
            "ts_sec": close_sec,
            "microprice": 50000.0,
            "mark_price": 50000.0,
            "spread_bps": 0.2,
            "funding_rate": 0.0001,
            "next_funding_ms": (close_sec + 7200) * 1000,
        },
        {
            "symbol": "ETHUSDT",
            "ts_sec": close_sec,
            "microprice": 3000.0,
            "mark_price": 3000.0,
            "spread_bps": 0.2,
            "funding_rate": 0.0001,
            "next_funding_ms": (close_sec + 7200) * 1000,
        },
    ]
    ticks_fill = [dict(t, ts_sec=close_sec + 1) for t in ticks_initial]

    with sqlite3.connect(":memory:") as db:
        state = forward_runner.load(db)
        decisions = forward_runner.decisions(raw_signals, oi, close_sec)
        forward_runner.advance(db, state, ticks_initial, decisions, close_sec)
        forward_runner.advance(db, state, ticks_fill, [], close_sec + 1)

        trace = LatencyTrace()
        trace.mark("pg_fetch", 1_000_000, "2026-12-30T00:00:00.001000Z")
        trace.mark("quote_fetch", 5_000_000, "2026-12-30T00:00:00.005000Z")
        trace.mark("feature_build", 15_000_000, "2026-12-30T00:00:00.015000Z")
        trace.mark("model_infer", 22_000_000, "2026-12-30T00:00:00.022000Z")
        trace.mark("decision_persist", 25_000_000, "2026-12-30T00:00:00.025000Z")
        trace.mark("python_replay", 28_000_000, "2026-12-30T00:00:00.028000Z")
        forward_runner._save_trace(state, trace)
        state["rust_shadow"] = {
            "status": "ok",
            "enabled": True,
            "mismatch_count": 0,
            "sample_count": 1,
            "latency_ms": 1.25,
        }
        return forward_runner.metrics(state)


def _build_v3_exposition(tmp_path: Path) -> str:
    """Generate a real V3 stream/metrics.py Prometheus exposition covering all families."""
    close_sec = 3600
    oi = [
        {"symbol": "BTCUSDT", "ts_sec": close_sec - 10, "squeeze_status": "NORMAL"},
        {"symbol": "ETHUSDT", "ts_sec": close_sec - 10, "squeeze_status": "NORMAL"},
    ]
    signals = [
        {
            "symbol": "BTCUSDT",
            "horizon": "15m",
            "close_sec": close_sec,
            "weight": 0.3,
            "gated_weight": 0.3,
            "pred_bps": 22.0,
            "prob_up": 0.62,
            "atr_pct": 0.004,
            "tox": False,
        },
        {
            "symbol": "ETHUSDT",
            "horizon": "15m",
            "close_sec": close_sec,
            "weight": 0.2,
            "gated_weight": 0.2,
            "pred_bps": 18.0,
            "prob_up": 0.52,
            "atr_pct": 0.004,
            "tox": False,
        },
    ]
    ticks = [
        {
            "symbol": "BTCUSDT",
            "ts_sec": close_sec + 1,
            "microprice": 50000.0,
            "mark_price": 50000.0,
            "spread_bps": 0.2,
            "funding_rate": 0.0001,
            "next_funding_ms": (close_sec + 7200) * 1000,
        },
        {
            "symbol": "ETHUSDT",
            "ts_sec": close_sec + 1,
            "microprice": 3000.0,
            "mark_price": 3000.0,
            "spread_bps": 0.2,
            "funding_rate": 0.0001,
            "next_funding_ms": (close_sec + 7200) * 1000,
        },
    ]

    db = open_db(tmp_path / "stream.sqlite3")
    try:
        state = load_state(db)
        record_decisions(
            db,
            state,
            signals,
            oi,
            decision_wall_ms=close_sec * 1000 + 120,
            infer_ms=4.25,
        )
        record_quotes(db, state, ticks, now_sec=close_sec + 1)
        state.setdefault("feature_ns", {})["15m"] = 48_000
        state.setdefault("evaluation_ns", {}).setdefault("15m", {})["rust"] = 810_000
        return format_stream_metrics(state)
    finally:
        db.close()


def _build_sim_execution_exposition(tmp_path: Path) -> str:
    """Generate a real ExecutionJournal.metrics() exposition covering all counters and lag gauges."""
    close_sec = 1_800_000_000
    decision_ms = close_sec * 1000 + 100
    journal = ExecutionJournal(tmp_path / "sim")
    try:
        signal = {
            "symbol": "BTCUSDT",
            "horizon": "1m",
            "close_sec": close_sec,
            "weight": 0.1,
            "gated_weight": 0.1,
        }
        targets = journal.targets([signal], decision_ms)
        assert len(targets) == 1
        journal.record(
            {
                "type": "sim_execution",
                "status": "filled",
                "symbol": "BTCUSDT",
                "horizon": "1m",
                "close_sec": close_sec,
                "decision_ms": decision_ms,
                "weight": 0.1,
                "old_units": 0.0,
                "recv_ms": decision_ms + 53,
                "event_ms": decision_ms + 50,
                "update_id": 101,
                "new_units": 0.02,
                "delta_units": 0.02,
                "fill_price": 50000.0,
                "turnover_usd": 1000.0,
            },
            observed_ms=decision_ms + 56,
        )
        return journal.metrics()
    finally:
        journal.close()


@pytest.fixture(scope="module")
def dashboard() -> dict:
    return json.loads(DASHBOARD_PATH.read_text(encoding="utf-8"))


@pytest.fixture()
def exported_families(tmp_path: Path) -> dict[str, set[str]]:
    combined: dict[str, set[str]] = {}
    for text in (
        _build_v2_exposition(),
        _build_v3_exposition(tmp_path),
        _build_sim_execution_exposition(tmp_path),
    ):
        for name, labels in _parse_exposition(text).items():
            combined.setdefault(name, set()).update(labels)
    return combined


def test_dashboard_metadata_unique_ids_and_non_overlapping_grid(dashboard: dict) -> None:
    assert dashboard["uid"] == "neucast-forward"
    assert isinstance(dashboard.get("title"), str) and dashboard["title"].strip()
    assert "SIM-ONLY" in dashboard["title"]
    assert isinstance(dashboard.get("schemaVersion"), int) and dashboard["schemaVersion"] >= 36

    panels = dashboard.get("panels")
    assert isinstance(panels, list) and len(panels) >= 16

    ids = [p["id"] for p in panels]
    assert all(type(pid) is int and pid > 0 for pid in ids)
    assert len(ids) == len(set(ids)), f"Duplicate panel IDs: {ids}"

    boxes: list[tuple[int, int, int, int, int]] = []
    for panel in panels:
        gp = panel["gridPos"]
        x, y, w, h = gp["x"], gp["y"], gp["w"], gp["h"]
        assert all(type(v) is int for v in (x, y, w, h)), f"Non-int gridPos on panel {panel['id']}"
        assert x >= 0 and y >= 0 and w > 0 and h > 0
        assert x + w <= 24, f"Panel {panel['id']} overflows 24-column grid: {gp}"
        boxes.append((panel["id"], x, y, w, h))

        if panel.get("type") != "row":
            assert panel.get("datasource") == {
                "type": "prometheus",
                "uid": "prom-tokyo",
            }, f"Panel {panel['id']} missing/unexpected datasource"
            targets = panel.get("targets")
            assert isinstance(targets, list) and targets, f"Panel {panel['id']} has no targets"
            ref_ids = [t.get("refId") for t in targets]
            assert all(isinstance(r, str) and r for r in ref_ids), f"Missing refId on panel {panel['id']}"
            assert len(ref_ids) == len(set(ref_ids)), f"Duplicate refId on panel {panel['id']}"

    for i, (id_a, ax, ay, aw, ah) in enumerate(boxes):
        for id_b, bx, by, bw, bh in boxes[i + 1 :]:
            overlaps = ax < bx + bw and bx < ax + aw and ay < by + bh and by < ay + ah
            assert not overlaps, (
                f"Panels {id_a} ({ax},{ay},{aw}x{ah}) and {id_b} ({bx},{by},{bw}x{bh}) overlap"
            )


def test_all_promql_metrics_and_labels_match_live_exporters(
    dashboard: dict, exported_families: dict[str, set[str]]
) -> None:
    referenced_metrics: set[str] = set()

    for panel in dashboard["panels"]:
        for target in panel.get("targets", []):
            expr = target.get("expr", "")
            assert expr.strip(), f"Empty PromQL expr on panel {panel['id']}"
            matches = list(PROMQL_METRIC_RE.finditer(expr))
            assert matches, f"No neucast_* metric found in expr {expr!r} on panel {panel['id']}"

            target_exported_labels: set[str] = set()
            for match in matches:
                metric_name = match.group(1)
                selector_body = match.group(2) or ""
                referenced_metrics.add(metric_name)

                assert not metric_name.endswith(("_sec", "_ms")), (
                    f"Obsolete non-base-unit metric {metric_name!r} on panel {panel['id']}"
                )
                assert "_sec_" not in metric_name and "_ms_" not in metric_name, (
                    f"Obsolete unit suffix inside metric {metric_name!r} on panel {panel['id']}"
                )

                if metric_name.startswith(("neucast_forward_", "neucast_stream_")):
                    assert metric_name in exported_families, (
                        f"Panel {panel['id']} references unexported metric {metric_name!r}"
                    )
                    allowed_labels = exported_families[metric_name]
                    target_exported_labels.update(allowed_labels)
                    used_labels = set(SELECTOR_LABEL_RE.findall(selector_body))
                    unknown_labels = used_labels - allowed_labels
                    assert not unknown_labels, (
                        f"Panel {panel['id']} uses unknown label(s) {unknown_labels} on {metric_name!r} "
                        f"(exported: {sorted(allowed_labels)})"
                    )
                else:
                    assert metric_name in ALLOWED_EXTERNAL_METRICS, (
                        f"Unexpected non-forward/stream metric {metric_name!r} on panel {panel['id']}"
                    )

            legend = target.get("legendFormat", "")
            legend_labels = set(LEGEND_LABEL_RE.findall(legend))
            if legend_labels:
                unknown_legend = legend_labels - target_exported_labels
                assert not unknown_legend, (
                    f"Panel {panel['id']} legend {legend!r} references unknown label(s) "
                    f"{unknown_legend} (exported: {sorted(target_exported_labels)})"
                )

    assert "neucast_arena_equity" not in referenced_metrics


def test_required_v3_native_sim_hotpath_and_v2_stage_panels_present(dashboard: dict) -> None:
    panel_exprs = {
        panel["id"]: [t["expr"] for t in panel.get("targets", [])]
        for panel in dashboard["panels"]
        if panel.get("type") != "row"
    }
    all_exprs = [expr for exprs in panel_exprs.values() for expr in exprs]
    joined_exprs = "\n".join(all_exprs)

    # 1. V3 End-to-End Native SIM Execution Latency compared against 1s proxy.
    required_sim_latency = (
        'neucast_stream_sim_close_to_quote_seconds{symbol=~".+",horizon=~".+"}',
        'neucast_stream_sim_decision_to_quote_seconds{symbol=~".+",horizon=~".+"}',
        'neucast_stream_sim_close_to_observed_seconds{symbol=~".+",horizon=~".+"}',
        "neucast_stream_candle_to_fill_lag_seconds",
    )
    assert any(
        all(any(req in expr for expr in exprs) for req in required_sim_latency)
        for exprs in panel_exprs.values()
    ), "Expected a dedicated panel comparing V3 Native SIM execution latency against 1s proxy lag"

    # 2. V3 Native SIM Execution Outcomes.
    required_sim_outcomes = (
        "neucast_stream_sim_filled_total",
        "neucast_stream_sim_expired_total",
        "neucast_stream_sim_insufficient_depth_total",
        "neucast_stream_sim_noop_total",
    )
    assert any(
        all(any(req in expr for expr in exprs) for req in required_sim_outcomes)
        for exprs in panel_exprs.values()
    ), "Expected a dedicated panel with all four V3 Native SIM outcome counters"

    # 3. V3 Hot-Path Decision, Inference & Rust Feature/Evaluation Latency.
    required_hotpath = (
        "neucast_stream_decision_lag_p50_seconds",
        "neucast_stream_decision_lag_p95_seconds",
        "neucast_stream_infer_latency_seconds",
        "neucast_stream_feature_seconds",
        'neucast_stream_evaluation_seconds{path="rust"}',
    )
    assert any(
        all(any(req in expr for expr in exprs) for req in required_hotpath)
        for exprs in panel_exprs.values()
    ), "Expected a dedicated panel covering V3 decision p50/p95, infer, feature, and Rust evaluation latency"

    # 4. V2 Stage Latency & V2/V3 Rust Shadow Parity.
    for required in (
        'neucast_forward_latency_seconds{stage=~".+"}',
        "neucast_forward_n_shadow_mismatches",
        "neucast_stream_n_shadow_mismatches",
        "neucast_forward_rust_shadow_latency_seconds",
        "neucast_stream_rust_shadow_latency_seconds",
    ):
        assert required in joined_exprs, f"Missing required PromQL expression: {required}"

    # 5. Existing V2 + V3 core observability preserved.
    for preserved in (
        "neucast_forward_equity_usd",
        "neucast_forward_open",
        "neucast_forward_n_trades",
        "neucast_forward_gross_pnl_usd",
        "neucast_forward_spread_usd",
        "neucast_forward_slippage_usd",
        "neucast_forward_rejected",
        "neucast_forward_n_fills",
        "neucast_forward_n_expired",
        "neucast_forward_quote_seconds",
        "neucast_forward_last_lag_seconds",
        "neucast_forward_decision_seconds",
        "neucast_stream_equity_usd",
    ):
        assert preserved in joined_exprs, f"Missing preserved core metric: {preserved}"
