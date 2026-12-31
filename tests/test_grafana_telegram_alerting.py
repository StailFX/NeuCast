"""Validation and rendering tests for NeuCast human-friendly Grafana 13.3.2 Telegram alerts."""

from __future__ import annotations

import html as html_lib
import json
import re
from pathlib import Path

import pytest

from app.highfreq.stream.metrics import format_stream_metrics
from app.highfreq.stream.risk_guard import PreTradeRiskGuard
from app.highfreq.stream.store import load_state, open_db, record_decisions, record_quotes
from tools.render_grafana_telegram_preview import (
    DEFAULT_CONTACT_POINT_PATH,
    DEFAULT_RULES_PATH,
    DEFAULT_TEMPLATES_PATH,
    TEMPLATE_CALL_RE,
    TelegramHTMLValidationError,
    TemplateSyntaxError,
    _parse_grafana_templates_yaml,
    build_alert_from_rule,
    build_notification_payload,
    get_primary_template_source,
    get_rules_by_uid,
    load_contact_point_file,
    load_rules_file,
    load_templates_file,
    main,
    render_go_template,
    render_preview_for_rule,
    validate_all_provisioning,
    validate_go_template,
    validate_telegram_html,
)

LEGACY_RULE_EXPECTATIONS: dict[str, dict[str, object]] = {
    "ingest-dead-rule": {
        "title": "Ingest dead — no Binance frames for 5 min",
        "severity": "critical",
        "for": "5m",
        "expr": 'rate(neucast_hf_ws_frames_total{job="hf_ingest"}[2m])',
        "eval_type": "lt",
        "eval_params": [0.01],
        "noDataState": "Alerting",
        "execErrState": "Error",
    },
    "reconnect-storm-rule": {
        "title": "WS reconnect storm",
        "severity": "warning",
        "for": "0m",
        "expr": 'increase(neucast_hf_ws_reconnects_total{job="hf_ingest"}[1h])',
        "eval_type": "gt",
        "eval_params": [5],
        "noDataState": "OK",
        "execErrState": "OK",
    },
    "disk-full-rule": {
        "title": "Tokyo disk usage >75%",
        "severity": "critical",
        "for": "10m",
        "expr": '1 - (node_filesystem_avail_bytes{mountpoint="/"} / node_filesystem_size_bytes{mountpoint="/"})',
        "eval_type": "gt",
        "eval_params": [0.75],
        "noDataState": "OK",
        "execErrState": "OK",
    },
    "ofi-stalled-rule": {
        "title": "OFI rows stopped writing",
        "severity": "critical",
        "for": "5m",
        "expr": 'sum(rate(neucast_hf_ofi_rows_written_total{job="hf_ingest"}[5m]))',
        "eval_type": "lt",
        "eval_params": [0.5],
        "noDataState": "OK",
        "execErrState": "OK",
    },
    "tokyo-minute-coverage": {
        "title": "Неполные минуты за последние 15 минут",
        "severity": "warning",
        "for": "0m",
        "expr": "neucast_quality_missing_complete_minutes",
        "eval_type": "gt",
        "eval_params": [0],
        "noDataState": "Alerting",
        "execErrState": "Error",
    },
    "tokyo-ofi-freshness": {
        "title": "Секундные данные перестали обновляться",
        "severity": "critical",
        "for": "1m",
        "expr": "time() - neucast_quality_ofi_last_event_timestamp_seconds",
        "eval_type": "gt",
        "eval_params": [105],
        "noDataState": "Alerting",
        "execErrState": "Error",
    },
    "tokyo-raw-handoff": {
        "title": "Пропуск update ID между сегментами BTC",
        "severity": "warning",
        "for": "0m",
        "expr": "neucast_quality_raw_handoff_missing_update_ids",
        "eval_type": "gt",
        "eval_params": [0],
        "noDataState": "Alerting",
        "execErrState": "Error",
    },
    "tokyo-raw-session-integrity": {
        "title": "Проблема в сегменте сырого стакана BTC",
        "severity": "warning",
        "for": "0m",
        "expr": "neucast_quality_raw_issue_sessions",
        "eval_type": "gt",
        "eval_params": [0],
        "noDataState": "Alerting",
        "execErrState": "Error",
    },
    "tokyo-raw-stale": {
        "title": "Нет свежего завершённого сегмента BTC",
        "severity": "critical",
        "for": "2m",
        "expr": "time() - neucast_quality_raw_last_complete_timestamp_seconds",
        "eval_type": "gt",
        "eval_params": [1500],
        "noDataState": "Alerting",
        "execErrState": "Error",
    },
    "tokyo-raw-budget": {
        "title": "Сырые данные BTC заняли > 2 ГиБ",
        "severity": "critical",
        "for": "5m",
        "expr": "neucast_quality_raw_bytes",
        "eval_type": "gt",
        "eval_params": [2147483648],
        "noDataState": "Alerting",
        "execErrState": "Error",
    },
    "tokyo-backup-stale": {
        "title": "Ежедневный бэкап PostgreSQL просрочен",
        "severity": "critical",
        "for": "5m",
        "expr": "time() - neucast_quality_backup_timestamp_seconds",
        "eval_type": "gt",
        "eval_params": [93600],
        "noDataState": "Alerting",
        "execErrState": "Error",
    },
    "tokyo-quality-exporter-stale": {
        "title": "Монитор качества данных устарел",
        "severity": "critical",
        "for": "2m",
        "expr": "time() - neucast_quality_last_success_timestamp_seconds",
        "eval_type": "gt",
        "eval_params": [180],
        "noDataState": "Alerting",
        "execErrState": "Error",
    },
}

V3_RULE_EXPECTATIONS: dict[str, dict[str, object]] = {
    "v3-stream-stalled": {
        "severity": "critical",
        "for": "3m",
        "expr": "time() - neucast_stream_updated_seconds",
        "eval_type": "gt",
        "eval_params": [180],
        "noDataState": "Alerting",
    },
    "v3-stream-decision-lag-high": {
        "severity": "warning",
        "for": "5m",
        "expr": 'neucast_stream_decision_lag_p95_seconds{horizon="1m"}',
        "eval_type": "gt",
        "eval_params": [2],
        "noDataState": "OK",
    },
    "v3-risk-kill-switch": {
        "severity": "critical",
        "for": "1m",
        "expr": "neucast_stream_risk_kill_switch_active",
        "eval_type": "gt",
        "eval_params": [0],
        "noDataState": "OK",
    },
}

FORBIDDEN_JARGON_PATTERNS = (
    "rate(",
    "increase(",
    "sum(",
    "time()",
    "neucast_hf_",
    "neucast_quality_",
    "neucast_stream_",
    "node_filesystem_",
    "systemctl",
    "journalctl",
    "docker logs",
    "df -h",
    ".service",
)
CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")
BOT_TOKEN_RE = re.compile(r"\b\d{8,12}:[A-Za-z0-9_-]{20,}\b")
NUMERIC_CHAT_ID_RE = re.compile(r'"chatid"\s*:\s*"-?\d{5,}"')
METRIC_NAME_RE = re.compile(r"\b(neucast_stream_[a-zA-Z0-9_]+)\b")


def test_provisioning_files_parse_and_cross_validate() -> None:
    templates_doc = load_templates_file(DEFAULT_TEMPLATES_PATH)
    contact_point_doc = load_contact_point_file(DEFAULT_CONTACT_POINT_PATH)
    rules_doc = load_rules_file(DEFAULT_RULES_PATH)

    assert templates_doc["apiVersion"] == 1
    assert contact_point_doc["apiVersion"] == 1
    assert rules_doc["apiVersion"] == 1

    template_source, cp_doc, rules_by_uid = validate_all_provisioning()
    assert len(rules_by_uid) == 15
    assert "neucast.telegram.message" in validate_go_template(template_source)

    receiver = cp_doc["contactPoints"][0]["receivers"][0]
    assert receiver["uid"] == "neucast-telegram-critical"
    assert receiver["type"] == "telegram"
    assert receiver["disableResolveMessage"] is False
    settings = receiver["settings"]
    assert settings["bottoken"] == "${TELEGRAM_BOT_TOKEN}"
    assert settings["chatid"] == "${TELEGRAM_CHAT_ID}"
    assert settings["parse_mode"] == "HTML"
    assert settings["disable_web_page_preview"] is True
    match = TEMPLATE_CALL_RE.fullmatch(settings["message"])
    assert match is not None and match.group(1) == "neucast.telegram.message"


def test_all_12_legacy_rules_and_3_v3_rules_preserve_queries_and_thresholds() -> None:
    rules_doc = load_rules_file(DEFAULT_RULES_PATH)
    groups = {g["name"]: g for g in rules_doc["groups"]}
    assert set(groups) == {"neucast-hf-critical", "neucast-v3-stream"}

    for group in groups.values():
        assert group["orgId"] == 1
        assert group["folder"] == "NeuCast"
        assert group["interval"] == "1m"

    legacy_rules = {r["uid"]: r for r in groups["neucast-hf-critical"]["rules"]}
    v3_rules = {r["uid"]: r for r in groups["neucast-v3-stream"]["rules"]}
    assert set(legacy_rules) == set(LEGACY_RULE_EXPECTATIONS)
    assert set(v3_rules) == set(V3_RULE_EXPECTATIONS)

    all_expected = {**LEGACY_RULE_EXPECTATIONS, **V3_RULE_EXPECTATIONS}
    all_rules = {**legacy_rules, **v3_rules}

    for uid, expected in all_expected.items():
        rule = all_rules[uid]
        assert rule["condition"] == "B"
        if "title" in expected:
            assert rule["title"] == expected["title"], f"{uid}: legacy title must be preserved for alertname silences"
        assert rule["labels"]["severity"] == expected["severity"], uid
        assert rule["for"] == expected["for"], uid
        assert rule["noDataState"] == expected["noDataState"], uid
        if "execErrState" in expected:
            assert rule["execErrState"] == expected["execErrState"], uid

        query_a, query_b = rule["data"]
        assert query_a["refId"] == "A"
        assert query_a["datasourceUid"] == "prom-tokyo", uid
        assert query_a["model"]["expr"] == expected["expr"], uid
        assert query_b["refId"] == "B"
        assert query_b["datasourceUid"] == "__expr__", uid
        evaluator = query_b["model"]["conditions"][0]["evaluator"]
        assert evaluator["type"] == expected["eval_type"], uid
        assert evaluator["params"] == expected["eval_params"], uid


def test_v3_stream_rule_metrics_match_live_exporters(tmp_path: Path) -> None:
    close_sec = 3600
    db = open_db(tmp_path / "stream.sqlite3")
    try:
        state = load_state(db)
        record_decisions(
            db,
            state,
            [
                {
                    "symbol": "BTCUSDT",
                    "horizon": "1m",
                    "close_sec": close_sec,
                    "weight": 0.1,
                    "gated_weight": 0.1,
                    "pred_bps": 10.0,
                    "prob_up": 0.6,
                    "atr_pct": 0.002,
                    "tox": False,
                }
            ],
            [{"symbol": "BTCUSDT", "ts_sec": close_sec - 5, "squeeze_status": "NORMAL"}],
            decision_wall_ms=close_sec * 1000 + 80,
            infer_ms=2.5,
        )
        record_quotes(
            db,
            state,
            [
                {
                    "symbol": "BTCUSDT",
                    "ts_sec": close_sec + 1,
                    "microprice": 50000.0,
                    "mark_price": 50000.0,
                    "spread_bps": 0.2,
                    "funding_rate": 0.0001,
                    "next_funding_ms": (close_sec + 7200) * 1000,
                }
            ],
            now_sec=close_sec + 1,
        )
        stream_text = format_stream_metrics(state)
    finally:
        db.close()

    risk_text = PreTradeRiskGuard().format_risk_metrics()
    exported_metrics = set(METRIC_NAME_RE.findall(stream_text + "\n" + risk_text))

    rules_doc = load_rules_file(DEFAULT_RULES_PATH)
    v3_group = next(g for g in rules_doc["groups"] if g["name"] == "neucast-v3-stream")
    for rule in v3_group["rules"]:
        expr = rule["data"][0]["model"]["expr"]
        referenced = set(METRIC_NAME_RE.findall(expr))
        assert referenced, f"Rule {rule['uid']} has no neucast_stream_* metric"
        missing = referenced - exported_metrics
        assert not missing, f"Rule {rule['uid']} references unexported metric(s): {missing}"


def test_dashboard_uid_and_panel_id_are_strictly_paired_and_valid() -> None:
    rules_by_uid = get_rules_by_uid(DEFAULT_RULES_PATH)
    repo_dashboards = {
        "hf-overview": json.loads(Path("deploy/grafana/hf-overview.json").read_text(encoding="utf-8")),
        "neucast-forward": json.loads(Path("deploy/grafana/neucast-forward.json").read_text(encoding="utf-8")),
    }
    valid_panels = {
        uid: {str(p["id"]) for p in dash["panels"] if p.get("type") != "row"}
        for uid, dash in repo_dashboards.items()
    }

    for uid, rule in rules_by_uid.items():
        ann = rule["annotations"]
        has_dash = "__dashboardUid__" in ann
        has_panel = "__panelId__" in ann
        assert has_dash == has_panel, f"{uid}: __dashboardUid__ and __panelId__ must be strictly paired"
        if has_dash:
            dash_uid = ann["__dashboardUid__"]
            panel_id = ann["__panelId__"]
            assert isinstance(dash_uid, str) and dash_uid.strip(), uid
            assert isinstance(panel_id, str) and panel_id.strip(), uid
            if dash_uid in valid_panels:
                assert panel_id in valid_panels[dash_uid], (
                    f"{uid}: panel {panel_id!r} not found in {dash_uid!r} ({sorted(valid_panels[dash_uid])})"
                )


    assert "__dashboardUid__" not in rules_by_uid["v3-risk-kill-switch"]["annotations"]
    assert "__panelId__" not in rules_by_uid["v3-risk-kill-switch"]["annotations"]


def test_all_rules_have_human_russian_annotations_without_jargon_or_raw_angle_brackets() -> None:
    rules_by_uid = get_rules_by_uid(DEFAULT_RULES_PATH)
    assert len(rules_by_uid) == 15

    for uid, rule in rules_by_uid.items():
        annotations = rule["annotations"]
        for field_name in ("summary", "impact", "action", "description"):
            value = annotations.get(field_name, "")
            assert isinstance(value, str) and value.strip(), f"{uid}: missing {field_name}"
            assert CYRILLIC_RE.search(value), f"{uid}.{field_name} must be human Russian"
            assert "<" not in value and ">" not in value, (
                f"{uid}.{field_name} contains raw angle brackets: {value!r}"
            )
            lowered = value.lower()
            for forbidden in FORBIDDEN_JARGON_PATTERNS:
                assert forbidden not in lowered, (
                    f"{uid}.{field_name} contains forbidden technical jargon {forbidden!r}: {value!r}"
                )

        assert annotations["impact"] in annotations["description"], uid
        assert annotations["action"] in annotations["description"], uid


def test_no_secrets_or_live_telegram_ids_in_alerting_files() -> None:
    alerting_files = sorted(DEFAULT_RULES_PATH.parent.glob("*"))
    assert len(alerting_files) >= 4
    for path in alerting_files:
        text = path.read_text(encoding="utf-8")
        assert not BOT_TOKEN_RE.search(text), f"Possible Telegram bot token found in {path}"
        assert not NUMERIC_CHAT_ID_RE.search(text), f"Hardcoded numeric chatid found in {path}"


def test_every_rule_renders_clean_telegram_html_for_firing_and_resolved() -> None:
    template_source = get_primary_template_source(DEFAULT_TEMPLATES_PATH)
    rules_by_uid = get_rules_by_uid(DEFAULT_RULES_PATH)

    for uid, rule in rules_by_uid.items():
        firing_msg = render_preview_for_rule(rule, template_source, state="firing")
        expected_icon = "🔴" if rule["labels"]["severity"] == "critical" else "⚠️"
        assert firing_msg.startswith(expected_icon), f"{uid}: {firing_msg!r}"
        assert rule["annotations"]["summary"] in firing_msg
        assert rule["annotations"]["impact"] in firing_msg
        assert rule["annotations"]["action"] in firing_msg
        for nerd_noise in ("[FIRING:", "var='A'", "Labels:", "Silence:", "Source:"):
            assert nerd_noise not in firing_msg
        if "__dashboardUid__" in rule["annotations"]:
            assert "Открыть дашборд" in firing_msg
        else:
            assert "Открыть дашборд" not in firing_msg

        resolved_msg = render_preview_for_rule(rule, template_source, state="resolved")
        assert resolved_msg.startswith("🟢 <b>Всё восстановилось</b>"), f"{uid}: {resolved_msg!r}"
        assert rule["annotations"]["summary"] in resolved_msg
        assert "снова в норме" in resolved_msg


def test_template_handles_multi_alert_mixed_state_html_escaping_and_test_fallback() -> None:
    template_source = get_primary_template_source(DEFAULT_TEMPLATES_PATH)
    rules_by_uid = get_rules_by_uid(DEFAULT_RULES_PATH)

    # 1. Multiple warning alerts with symbol labels.
    payload_multi = build_notification_payload(
        firing=[
            build_alert_from_rule(
                rules_by_uid["tokyo-minute-coverage"], extra_labels={"symbol": "BTCUSDT"}
            ),
            build_alert_from_rule(
                rules_by_uid["tokyo-minute-coverage"], extra_labels={"symbol": "ETHUSDT"}
            ),
        ]
    )
    rendered_multi = render_go_template(template_source, payload_multi)
    validate_telegram_html(rendered_multi)
    assert "⚠️ <b>Внимание в NeuCast (2)</b>" in rendered_multi
    assert "(BTCUSDT)" in rendered_multi and "(ETHUSDT)" in rendered_multi

    # 2. Mixed firing + resolved group.
    payload_mixed = build_notification_payload(
        firing=[build_alert_from_rule(rules_by_uid["v3-risk-kill-switch"])],
        resolved=[build_alert_from_rule(rules_by_uid["ingest-dead-rule"], status="resolved")],
    )
    rendered_mixed = render_go_template(template_source, payload_mixed)
    validate_telegram_html(rendered_mixed)
    assert rendered_mixed.startswith("🔴 <b>Проблема в NeuCast</b>")
    assert "🟢 <b>Обновление по ранее сработавшим:</b>" in rendered_mixed

    # 3. Special HTML characters in dynamic annotations/labels are safely escaped.
    payload_unsafe = build_notification_payload(
        firing=[
            {
                "Status": "firing",
                "Labels": {"severity": "critical", "alertname": "A & B <test>"},
                "Annotations": {
                    "summary": "Проверка <тега> & 'кавычек'",
                    "impact": "Значение > 10 & < 20",
                    "action": 'Открой "дашборд"',
                },
                "DashboardURL": "https://grafana.neucast.local/d/test?a=1&b=2",
            }
        ]
    )
    rendered_unsafe = render_go_template(template_source, payload_unsafe)
    validate_telegram_html(rendered_unsafe)
    assert "&lt;тега&gt;" in rendered_unsafe
    assert "&amp;" in rendered_unsafe

    # 4. Grafana UI "Test" notification fallback (only description, no impact/action).
    payload_test = build_notification_payload(
        firing=[
            {
                "Status": "firing",
                "Labels": {"alertname": "TestAlert"},
                "Annotations": {
                    "summary": "Тестовое уведомление Grafana",
                    "description": "Проверка доставки в Telegram.",
                },
                "DashboardURL": "",
            }
        ]
    )
    rendered_test = render_go_template(template_source, payload_test)
    validate_telegram_html(rendered_test)
    assert "<b>Подробности:</b> Проверка доставки в Telegram." in rendered_test
    assert "Открыть дашборд" not in rendered_test


def _plain_text(html_msg: str) -> str:
    return html_lib.unescape(re.sub(r"<[^>]+>", "", html_msg))


def test_grouped_20_alerts_respect_telegram_4096_char_cap_with_overflow() -> None:
    template_source = get_primary_template_source(DEFAULT_TEMPLATES_PATH)
    rules_by_uid = get_rules_by_uid(DEFAULT_RULES_PATH)
    rule = rules_by_uid["tokyo-minute-coverage"]

    firing_20 = [
        build_alert_from_rule(rule, status="firing", extra_labels={"symbol": f"PAIR{i:02d}USDT"})
        for i in range(1, 21)
    ]
    rendered_firing = render_go_template(template_source, build_notification_payload(firing=firing_20))
    validate_telegram_html(rendered_firing)
    assert len(rendered_firing) < 4096 and len(_plain_text(rendered_firing)) < 4096
    assert "⚠️ <b>Внимание в NeuCast (20)</b>" in rendered_firing
    assert "… и ещё 16 событий — подробности на дашборде." in rendered_firing

    resolved_20 = [
        build_alert_from_rule(rule, status="resolved", extra_labels={"symbol": f"PAIR{i:02d}USDT"})
        for i in range(1, 21)
    ]
    rendered_resolved = render_go_template(
        template_source, build_notification_payload(resolved=resolved_20)
    )
    validate_telegram_html(rendered_resolved)
    assert len(rendered_resolved) < 4096 and len(_plain_text(rendered_resolved)) < 4096
    assert "🟢 <b>Всё восстановилось (20)</b>" in rendered_resolved
    assert "… и ещё 16 событий — подробности на дашборде." in rendered_resolved

    rendered_mixed_40 = render_go_template(
        template_source, build_notification_payload(firing=firing_20, resolved=resolved_20)
    )
    validate_telegram_html(rendered_mixed_40)
    assert len(rendered_mixed_40) < 4096 and len(_plain_text(rendered_mixed_40)) < 4096
    assert "… и ещё 16 событий — подробности на дашборде." in rendered_mixed_40
    assert "… и ещё 17 событий — подробности на дашборде." in rendered_mixed_40


def test_adversarial_huge_html_special_fields_strictly_bounded_and_valid_html() -> None:
    template_source = get_primary_template_source(DEFAULT_TEMPLATES_PATH)
    poison = '<script>&"\'Кириллица\n' * 120
    assert len(poison) > 1000
    huge_url = "https://grafana.neucast.local/d/test?" + ("a=<script>&b=\"'&" * 100)

    def make_adversarial(status: str, idx: int) -> dict[str, object]:
        return {
            "Status": status,
            "Labels": {
                "severity": "critical",
                "alertname": f"adv-{idx}-{poison}",
                "symbol": f"SYM{idx}{poison}",
                "horizon": f"1m{poison}",
            },
            "Annotations": {
                "summary": f"Сводка {idx} {poison}",
                "impact": f"Влияние {idx} {poison}",
                "action": f"Действие {idx} {poison}",
                "description": poison,
            },
            "DashboardURL": huge_url,
        }

    # Test 5 firing + 5 resolved and 20 firing + 20 resolved with worst-case payloads.
    for count in (5, 20):
        payload = build_notification_payload(
            firing=[make_adversarial("firing", i) for i in range(count)],
            resolved=[make_adversarial("resolved", i) for i in range(count)],
        )
        rendered = render_go_template(template_source, payload)
        validate_telegram_html(rendered)
        assert len(rendered) < 4096, f"count={count} exceeded 4096 raw chars: {len(rendered)}"
        assert len(_plain_text(rendered)) < 4096
        assert "<script>" not in rendered
        # No truncated/broken HTML entity left right before ellipsis.
        assert not re.search(r"&[A-Za-z0-9#]+…", rendered), rendered
        assert not re.search(r"&(?![A-Za-z0-9#]+;)", rendered), rendered
        # Huge adversarial URL is safely omitted rather than truncated into a broken href.
        assert "Открыть дашборд" not in rendered

    # Pure entity-expansion stress test: 100% '"' / '&' / '<' characters across all fields.
    max_expand = '"&<>' * 500
    payload_max_expand = build_notification_payload(
        firing=[
            {
                "Status": "firing",
                "Labels": {"severity": "critical", "symbol": max_expand, "horizon": max_expand},
                "Annotations": {"summary": max_expand, "impact": max_expand, "action": max_expand},
                "DashboardURL": "https://grafana.neucast.local/d/hf-overview?a=1&b=2",
            }
            for _ in range(20)
        ],
        resolved=[
            {
                "Status": "resolved",
                "Labels": {"severity": "critical", "symbol": max_expand, "horizon": max_expand},
                "Annotations": {"summary": max_expand},
                "DashboardURL": "https://grafana.neucast.local/d/hf-overview?a=1&b=2",
            }
            for _ in range(20)
        ],
    )
    rendered_expand = render_go_template(template_source, payload_max_expand)
    validate_telegram_html(rendered_expand)
    assert len(rendered_expand) <= 3700 < 4096
    assert not re.search(r"&(?![A-Za-z0-9#]+;)", rendered_expand), rendered_expand
    assert "Открыть дашборд" in rendered_expand


def test_nodata_datasource_error_and_missing_series_never_claim_false_recovery() -> None:
    template_source = get_primary_template_source(DEFAULT_TEMPLATES_PATH)
    rules_by_uid = get_rules_by_uid(DEFAULT_RULES_PATH)

    # 1. Firing DatasourceNoData (even when legacy rulename contains '>').
    nodata_firing = build_notification_payload(
        firing=[
            {
                "Status": "firing",
                "Labels": {
                    "alertname": "DatasourceNoData",
                    "rulename": "Tokyo disk usage >75%",
                    "severity": "critical",
                },
                "Annotations": {},
                "DashboardURL": "https://grafana.neucast.local/d/hf-overview",
            }
        ]
    )
    rendered_nd_firing = render_go_template(template_source, nodata_firing)
    validate_telegram_html(rendered_nd_firing)
    assert "<b>Нет данных от мониторинга</b>" in rendered_nd_firing
    assert "Tokyo disk usage &gt;75%" in rendered_nd_firing

    # 2. Firing DatasourceError.
    dserror_firing = build_notification_payload(
        firing=[
            {
                "Status": "firing",
                "Labels": {
                    "alertname": "DatasourceError",
                    "rulename": "Ingest dead — no Binance frames for 5 min",
                    "severity": "critical",
                },
                "Annotations": {},
                "DashboardURL": "",
            }
        ]
    )
    rendered_err_firing = render_go_template(template_source, dserror_firing)
    validate_telegram_html(rendered_err_firing)
    assert "<b>Ошибка мониторинга</b>" in rendered_err_firing

    # 3. Resolved due to MissingSeries (e.g., v3-risk-kill-switch telemetry dropped).
    kill_switch_missing = build_alert_from_rule(rules_by_uid["v3-risk-kill-switch"], status="resolved")
    kill_switch_missing["Annotations"]["grafana_state_reason"] = "MissingSeries"
    rendered_missing = render_go_template(
        template_source, build_notification_payload(resolved=[kill_switch_missing])
    )
    validate_telegram_html(rendered_missing)
    assert "Всё восстановилось" not in rendered_missing
    assert "снова в норме" not in rendered_missing
    assert "делать ничего не нужно" not in rendered_missing
    assert "Статус не подтверждён" in rendered_missing
    assert "Нет данных от мониторинга — проверь дашборд, статус не подтверждён." in rendered_missing

    # 4. Resolved DatasourceNoData must also never claim full recovery.
    nodata_resolved = build_notification_payload(
        resolved=[
            {
                "Status": "resolved",
                "Labels": {
                    "alertname": "DatasourceNoData",
                    "rulename": "Ingest dead — no Binance frames for 5 min",
                    "severity": "critical",
                },
                "Annotations": {},
                "DashboardURL": "",
            }
        ]
    )
    rendered_nd_resolved = render_go_template(template_source, nodata_resolved)
    validate_telegram_html(rendered_nd_resolved)
    assert "Всё восстановилось" not in rendered_nd_resolved
    assert "Статус не подтверждён" in rendered_nd_resolved

    # 5. Mixed firing + MissingSeries resolved must not label missing series as recovered.
    mixed_missing = build_notification_payload(
        firing=[build_alert_from_rule(rules_by_uid["v3-stream-stalled"])],
        resolved=[kill_switch_missing],
    )
    rendered_mixed_missing = render_go_template(template_source, mixed_missing)
    validate_telegram_html(rendered_mixed_missing)
    assert "нет данных от мониторинга, статус не подтверждён." in rendered_mixed_missing


def test_readme_documents_grafana_delete_rules_and_delete_templates_rollback() -> None:
    readme = (DEFAULT_RULES_PATH.parent / "README.md").read_text(encoding="utf-8")
    assert "deleteRules:" in readme
    assert "deleteTemplates:" in readme
    assert "name: neucast-telegram" in readme
    for v3_uid in V3_RULE_EXPECTATIONS:
        assert f"uid: {v3_uid}" in readme


def test_validators_reject_broken_go_templates_and_invalid_telegram_html() -> None:
    with pytest.raises(TemplateSyntaxError):
        validate_go_template('{{ define "neucast.telegram.message" }}{{ if .Alerts }}oops{{ end }}')
    with pytest.raises(TemplateSyntaxError):
        validate_go_template('{{ define "other.name" }}hi{{ end }}')
    with pytest.raises(TelegramHTMLValidationError):
        validate_telegram_html("<b>unclosed bold")
    with pytest.raises(TelegramHTMLValidationError):
        validate_telegram_html("<div>unsupported tag</div>")


def test_stdlib_yaml_fallback_matches_templates_file(monkeypatch: pytest.MonkeyPatch) -> None:
    import tools.render_grafana_telegram_preview as preview_mod

    raw = DEFAULT_TEMPLATES_PATH.read_text(encoding="utf-8")
    parsed_fallback = _parse_grafana_templates_yaml(raw)
    if preview_mod.yaml is not None:
        assert parsed_fallback == preview_mod.yaml.safe_load(raw)
    monkeypatch.setattr(preview_mod, "yaml", None)
    loaded = load_templates_file(DEFAULT_TEMPLATES_PATH)
    assert loaded == parsed_fallback
    assert loaded["apiVersion"] == 1
    assert loaded["templates"][0]["name"] == "neucast-telegram"
    assert '{{ define "neucast.telegram.message" -}}' in loaded["templates"][0]["template"]


def test_preview_cli_exits_cleanly(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main([])
    assert rc == 0
    out = capsys.readouterr().out
    assert "OK: Validated 15 rules" in out
    assert "🔴 <b>Проблема в NeuCast</b>" in out
    assert "🟢 <b>Всё восстановилось</b>" in out
