from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.highfreq.portfolio_web import V52_OOS_REPORT_FILENAME, create_portfolio_web_app

REPO_EXPERIMENTS_DIR = Path(__file__).resolve().parents[1] / "docs" / "diploma" / "experiments"


def _write_state(state_dir: Path, payload: dict[str, Any]) -> None:
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "portfolio_paper_state.json").write_text(json.dumps(payload), encoding="utf-8")


def test_v52_status_with_real_verified_oos_report(tmp_path: Path) -> None:
    _write_state(
        tmp_path,
        {
            "is_paper_only": True,
            "initial_capital_usd": 10_000.0,
            "equity_retail_usd": 10_250.0,
            "peak_retail_usd": 10_250.0,
            "equity_maker_usd": 10_400.0,
            "peak_maker_usd": 10_400.0,
            "last_bar_ts": "2026-12-31T04:00:00+00:00",
            "n_bars_processed": 12,
        },
    )
    client = TestClient(create_portfolio_web_app(state_dir=tmp_path, experiments_dir=REPO_EXPERIMENTS_DIR))
    resp = client.get("/api/v52-status")
    assert resp.status_code == 200
    assert resp.headers.get("x-content-type-options") == "nosniff"
    data = resp.json()

    assert data["sim_only"] is True
    assert data["state_status"] == "live"
    assert data["last_bar_ts_msk"] == "31.12.2026 07:00 МСК"

    oos = data["oos_verified"]
    assert oos["report_available"] is True
    assert oos["report_sha256"] == "39f376ac376aed47729da20f0d1d9dbfb23df79fe0abe30f07ef87efc75003ba"
    assert oos["generated_at_msk"] is not None and "МСК" in oos["generated_at_msk"]

    retail_oos = oos["v52_perp_2x_retail"]
    assert retail_oos["deployment_eligible"] is True
    assert retail_oos["cagr_3y_pct"] == pytest.approx(60.93, abs=0.05)
    assert retail_oos["sharpe_3y"] == pytest.approx(2.12, abs=0.02)
    assert retail_oos["bear_holdout_sharpe"] == pytest.approx(2.14, abs=0.02)
    assert retail_oos["sync_stress_dd_pct"] == pytest.approx(-13.32, abs=0.05)
    assert retail_oos["plus_5bp_slip_cagr_pct"] == pytest.approx(53.46, abs=0.05)
    assert retail_oos["n_liquidations"] == 0

    fund_oos = oos["v52_cross_3x_fund"]
    assert fund_oos["deployment_eligible"] is True
    assert fund_oos["n_liquidations"] == 0
    assert fund_oos["fund"]["cagr_3y_pct"] == pytest.approx(94.98, abs=0.05)
    assert fund_oos["fund"]["bear_holdout_sharpe"] == pytest.approx(2.16, abs=0.02)
    assert fund_oos["fund"]["sync_stress_dd_pct"] == pytest.approx(-17.32, abs=0.05)
    assert fund_oos["maker"]["cagr_3y_pct"] == pytest.approx(86.75, abs=0.05)
    assert fund_oos["maker"]["bear_holdout_sharpe"] == pytest.approx(2.04, abs=0.02)
    assert fund_oos["maker"]["sync_stress_dd_pct"] == pytest.approx(-17.99, abs=0.05)

    alloc = data["allocator"]
    assert alloc["retail"]["level"] == "L0"
    assert alloc["retail"]["level_ru"] == "Штатный режим"
    assert alloc["retail"]["perp_leverage_mult"] == 1.0
    assert alloc["retail"]["carry_leverage_cap"] == 0.0
    assert alloc["retail"]["kill_switch_active"] is False

    assert alloc["fund_vip"]["level"] == "L0"
    assert alloc["fund_vip"]["level_ru"] == "Штатный режим"
    assert alloc["fund_vip"]["perp_leverage_mult"] == 1.0
    assert alloc["fund_vip"]["carry_leverage_cap"] == 1.0
    assert alloc["fund_vip"]["kill_switch_active"] is False

    by_key = {item["key"]: item for item in data["strategy_status"]}
    assert by_key["v52_4h"]["status"] == "ACTIVE"
    assert by_key["hft_1m_platt"]["status"] == "ACTIVE"
    for deprecated_key in ("v5_cross_10x", "sniper_20x", "sniper_50x", "hft_5m_15m_l2"):
        assert by_key[deprecated_key]["status"] == "DISABLED"
        assert by_key[deprecated_key]["reason_ru"]


def test_v52_status_graceful_fallback_when_oos_report_missing_or_corrupt(tmp_path: Path) -> None:
    missing_exp = tmp_path / "no_experiments"
    client = TestClient(create_portfolio_web_app(state_dir=tmp_path / "state", experiments_dir=missing_exp))
    resp = client.get("/api/v52-status")
    assert resp.status_code == 200
    data = resp.json()
    assert data["sim_only"] is True
    assert data["state_status"] == "initializing"
    assert data["oos_verified"]["report_available"] is False
    assert data["oos_verified"]["error"] == "report_missing"
    assert data["oos_verified"]["v52_perp_2x_retail"] is None
    assert data["oos_verified"]["v52_cross_3x_fund"] is None
    assert data["allocator"]["retail"]["level"] == "L0"
    assert data["allocator"]["fund_vip"]["level"] == "L0"

    corrupt_exp = tmp_path / "corrupt_experiments"
    corrupt_exp.mkdir(parents=True)
    (corrupt_exp / V52_OOS_REPORT_FILENAME).write_text("{corrupt json", encoding="utf-8")
    client2 = TestClient(create_portfolio_web_app(state_dir=tmp_path / "state", experiments_dir=corrupt_exp))
    resp2 = client2.get("/api/v52-status")
    assert resp2.status_code == 200
    assert resp2.json()["oos_verified"]["report_available"] is False
    assert resp2.json()["oos_verified"]["error"] == "report_invalid"


@pytest.mark.parametrize(
    (
        "peak_ret",
        "eq_ret",
        "exp_ret_level",
        "exp_ret_ru",
        "exp_ret_mult",
        "exp_ret_kill",
        "peak_mak",
        "eq_mak",
        "exp_mak_level",
        "exp_mak_ru",
        "exp_mak_mult",
        "exp_mak_carry",
        "exp_mak_kill",
    ),
    [
        # L0 for both
        (10_000.0, 9_500.0, "L0", "Штатный режим", 1.0, False, 10_000.0, 9_500.0, "L0", "Штатный режим", 1.0, 1.0, False),
        # L1 for both (10% retail DD -> 0.75x; 12% fund DD -> 0.80x)
        (10_000.0, 9_000.0, "L1", "Снижение плеча", 0.75, False, 10_000.0, 8_800.0, "L1", "Снижение плеча", 0.8, 1.0, False),
        # L2 for both (12.5% retail DD from 12k peak; 16% fund DD)
        (
            12_000.0,
            10_500.0,
            "L2",
            "Защитный режим",
            0.375,
            False,
            10_000.0,
            8_400.0,
            "L2",
            "Защитный режим",
            0.3333,
            1.0,
            False,
        ),
        # L3_KILL for both (15.5% retail DD; 21% fund DD)
        (
            10_000.0,
            8_450.0,
            "L3_KILL",
            "Аварийная остановка",
            0.0,
            True,
            10_000.0,
            7_900.0,
            "L3_KILL",
            "Аварийная остановка",
            0.0,
            0.0,
            True,
        ),
    ],
)
def test_allocator_risk_ladder_levels_l0_to_l3_kill(
    tmp_path: Path,
    peak_ret: float,
    eq_ret: float,
    exp_ret_level: str,
    exp_ret_ru: str,
    exp_ret_mult: float,
    exp_ret_kill: bool,
    peak_mak: float,
    eq_mak: float,
    exp_mak_level: str,
    exp_mak_ru: str,
    exp_mak_mult: float,
    exp_mak_carry: float,
    exp_mak_kill: bool,
) -> None:
    _write_state(
        tmp_path,
        {
            "is_paper_only": True,
            "initial_capital_usd": 10_000.0,
            "peak_retail_usd": peak_ret,
            "equity_retail_usd": eq_ret,
            "peak_maker_usd": peak_mak,
            "equity_maker_usd": eq_mak,
            "last_bar_ts": "2026-12-31T08:00:00+00:00",
        },
    )
    client = TestClient(create_portfolio_web_app(state_dir=tmp_path, experiments_dir=REPO_EXPERIMENTS_DIR))
    alloc = client.get("/api/v52-status").json()["allocator"]

    ret = alloc["retail"]
    assert ret["level"] == exp_ret_level
    assert ret["level_ru"] == exp_ret_ru
    assert ret["perp_leverage_mult"] == pytest.approx(exp_ret_mult, abs=1e-4)
    assert ret["carry_leverage_cap"] == 0.0
    assert ret["kill_switch_active"] is exp_ret_kill
    if exp_ret_level == "L2":
        assert "perp_1h" in ret["halted_sleeves"]
        assert "v52_4h" not in ret["halted_sleeves"]
    if exp_ret_level == "L3_KILL":
        assert "v52_4h" in ret["halted_sleeves"]

    mak = alloc["fund_vip"]
    assert mak["level"] == exp_mak_level
    assert mak["level_ru"] == exp_mak_ru
    assert mak["perp_leverage_mult"] == pytest.approx(exp_mak_mult, abs=1e-4)
    assert mak["carry_leverage_cap"] == pytest.approx(exp_mak_carry, abs=1e-4)
    assert mak["kill_switch_active"] is exp_mak_kill
    if exp_mak_level == "L2":
        assert {"perp_1h", "hft_1m"}.issubset(set(mak["halted_sleeves"]))
        assert "v52_4h" not in mak["halted_sleeves"]


def test_corrupt_or_malformed_paper_state_handled_safely_without_500(tmp_path: Path) -> None:
    state_fp = tmp_path / "portfolio_paper_state.json"

    # 1) Corrupt JSON syntax
    state_fp.write_text("{not valid json!!!", encoding="utf-8")
    client = TestClient(create_portfolio_web_app(state_dir=tmp_path, experiments_dir=REPO_EXPERIMENTS_DIR))
    for path in ("/health", "/api/state", "/api/v52-status"):
        resp = client.get(path)
        assert resp.status_code == 200, f"{path} failed on corrupt JSON"
    v52 = client.get("/api/v52-status").json()
    assert v52["state_status"] == "corrupt_fallback"
    assert v52["allocator"]["retail"]["level"] == "L0"

    # 2) Non-dict JSON
    state_fp.write_text("[1, 2, 3]", encoding="utf-8")
    resp_list = client.get("/api/v52-status")
    assert resp_list.status_code == 200
    assert resp_list.json()["state_status"] == "corrupt_fallback"

    # 3) Dict with hostile/malformed field types
    state_fp.write_text(
        json.dumps(
            {
                "initial_capital_usd": -100,
                "equity_retail_usd": "not-a-number",
                "peak_retail_usd": True,
                "equity_maker_usd": None,
                "peak_maker_usd": "Infinity",
                "cross_margin_ratio": "bad",
                "last_bar_ts": 12345,
            }
        ),
        encoding="utf-8",
    )
    resp_bad = client.get("/api/v52-status")
    assert resp_bad.status_code == 200
    payload = resp_bad.json()
    assert payload["allocator"]["retail"]["level"] == "L0"
    assert payload["allocator"]["fund_vip"]["level"] == "L0"


def test_dashboard_html_v52_russian_panel_compatibility_xss_and_read_only(tmp_path: Path) -> None:
    xss_payload = "<script>alert(1)</script>"
    _write_state(
        tmp_path,
        {
            "is_paper_only": True,
            "engine_version": xss_payload,
            "last_bar_ts": xss_payload,
            "initial_capital_usd": 10_000.0,
            "equity_retail_usd": 10_000.0,
            "peak_retail_usd": 10_000.0,
            "equity_maker_usd": 10_000.0,
            "peak_maker_usd": 10_000.0,
            "w_perp": {xss_payload: 0.1},
            "symbols": [xss_payload],
        },
    )
    exp_dir = tmp_path / "exp"
    exp_dir.mkdir(parents=True)
    report = json.loads((REPO_EXPERIMENTS_DIR / V52_OOS_REPORT_FILENAME).read_text(encoding="utf-8"))
    report["generated_at_utc"] = xss_payload
    report["report_sha256"] = xss_payload
    report["v52_guarded_oos"]["v52_perp_2x_retail"]["gates"]["retail"]["reasons"] = [xss_payload]
    (exp_dir / V52_OOS_REPORT_FILENAME).write_text(json.dumps(report), encoding="utf-8")

    app = create_portfolio_web_app(state_dir=tmp_path, experiments_dir=exp_dir)

    # Strictly read-only: zero mutating HTTP methods anywhere on the app
    for route in app.routes:
        methods = getattr(route, "methods", set()) or set()
        assert not (methods & {"POST", "PUT", "PATCH", "DELETE"}), f"Mutating route found: {route.path} {methods}"

    client = TestClient(app)

    # JSON endpoint handles hostile strings without crashing
    v52_resp = client.get("/api/v52-status")
    assert v52_resp.status_code == 200
    assert v52_resp.headers["content-type"].startswith("application/json")
    assert v52_resp.headers.get("x-content-type-options") == "nosniff"

    # HTML dashboard renders cleanly with zero unescaped XSS payloads
    html_resp = client.get("/")
    assert html_resp.status_code == 200
    html = html_resp.text
    assert xss_payload not in html

    # Required V5.2 Russian panel, fetch wiring, Moscow time, and deprecated bot notices
    assert "V5.2 Риск-контроль и Доходность (OOS)" in html
    assert "api/v52-status" in html
    assert "Статус защиты" in html
    assert "МСК" in html
    assert "v5_cross_10x" in html
    assert "sniper_20x" in html
    assert "sniper_50x" in html
    assert "отключены / устарели" in html

    # Required backwards-compatible markers for existing test suites
    assert "NeuCast Commercial Portfolio V4" in html
    assert "Multi-Horizon Arena" in html
    assert "High-Leverage Perpetual Futures League" in html
    assert "4. Daily Forecast (27 Global Assets)" in html

    # Strict JS XSS hygiene: V5.2 DOM builder functions MUST NOT use innerHTML
    v52_js_match = re.search(
        r"function buildAllocatorCard\(.*?\nfunction drawChart\(",
        html,
        flags=re.DOTALL,
    )
    assert v52_js_match is not None
    v52_js = v52_js_match.group(0)
    assert "innerHTML" not in v52_js
    assert "outerHTML" not in v52_js
    assert "insertAdjacentHTML" not in v52_js
    assert "textContent" in v52_js
