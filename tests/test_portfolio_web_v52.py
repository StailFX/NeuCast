from __future__ import annotations

import copy
import json
import re
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from app.highfreq.portfolio_web import (
    V52_OOS_REPORT_FILENAME,
    _build_v52_status,
    create_portfolio_web_app,
)

REPO_EXPERIMENTS_DIR = Path(__file__).resolve().parents[1] / "docs" / "diploma" / "experiments"


def _load_real_report() -> dict[str, Any]:
    return json.loads((REPO_EXPERIMENTS_DIR / V52_OOS_REPORT_FILENAME).read_text(encoding="utf-8"))


def _write_state(state_dir: Path, payload: dict[str, Any]) -> None:
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "portfolio_paper_state.json").write_text(json.dumps(payload), encoding="utf-8")


def _write_report(exp_dir: Path, payload: Any) -> None:
    exp_dir.mkdir(parents=True, exist_ok=True)
    (exp_dir / V52_OOS_REPORT_FILENAME).write_text(json.dumps(payload), encoding="utf-8")


def _assert_strict_json_serializable(payload: Any) -> None:
    encoded = json.dumps(payload, allow_nan=False)
    encoded.encode("utf-8", errors="strict")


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
    _assert_strict_json_serializable(data)

    assert data["sim_only"] is True
    assert data["state_status"] == "live"
    assert data["last_bar_ts_msk"] == "31.12.2026 07:00 МСК"

    oos = data["oos_verified"]
    assert oos["report_available"] is True
    assert oos["all_deployment_eligible"] is True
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
    assert retail_oos["n_liquidations_3y"] == 0
    assert retail_oos["n_liquidations_bear_12m"] == 0

    fund_oos = oos["v52_cross_3x_fund"]
    assert fund_oos["deployment_eligible"] is True
    assert fund_oos["n_liquidations"] == 0
    assert fund_oos["fund"]["deployment_eligible"] is True
    assert fund_oos["fund"]["cagr_3y_pct"] == pytest.approx(94.98, abs=0.05)
    assert fund_oos["fund"]["bear_holdout_sharpe"] == pytest.approx(2.16, abs=0.02)
    assert fund_oos["fund"]["sync_stress_dd_pct"] == pytest.approx(-17.32, abs=0.05)
    assert fund_oos["maker"]["deployment_eligible"] is True
    assert fund_oos["maker"]["cagr_3y_pct"] == pytest.approx(86.75, abs=0.05)
    assert fund_oos["maker"]["bear_holdout_sharpe"] == pytest.approx(2.04, abs=0.02)
    assert fund_oos["maker"]["sync_stress_dd_pct"] == pytest.approx(-17.99, abs=0.05)

    alloc = data["allocator"]
    assert alloc["retail"]["status"] == "live"
    assert alloc["retail"]["telemetry_valid"] is True
    assert alloc["retail"]["evaluation_mode"] == "stateless_drawdown_snapshot"
    assert alloc["retail"]["level"] == "L0"
    assert alloc["retail"]["level_ru"] == "Штатный режим"
    assert alloc["retail"]["perp_leverage_mult"] == 1.0
    assert alloc["retail"]["carry_leverage_cap"] == 0.0
    assert alloc["retail"]["kill_switch_active"] is False

    assert alloc["fund_vip"]["status"] == "live"
    assert alloc["fund_vip"]["telemetry_valid"] is True
    assert alloc["fund_vip"]["level"] == "L0"
    assert alloc["fund_vip"]["level_ru"] == "Штатный режим"
    assert alloc["fund_vip"]["perp_leverage_mult"] == 1.0
    assert alloc["fund_vip"]["carry_leverage_cap"] == 1.0
    assert alloc["fund_vip"]["kill_switch_active"] is False

    by_key = {item["key"]: item for item in data["strategy_status"]}
    assert by_key["v52_4h"]["status"] == "ACTIVE"
    assert "0 ликвидаций" not in by_key["v52_4h"]["reason_ru"]
    assert "+60.9%" not in by_key["v52_4h"]["reason_ru"]
    assert by_key["hft_1m_platt"]["status"] == "ACTIVE"
    for deprecated_key in ("v5_cross_10x", "sniper_20x", "sniper_50x", "hft_5m_15m_l2"):
        assert by_key[deprecated_key]["status"] == "DISABLED"
        assert by_key[deprecated_key]["reason_ru"]


def test_v52_status_graceful_fallback_when_oos_report_missing_corrupt_or_empty(tmp_path: Path) -> None:
    missing_exp = tmp_path / "no_experiments"
    client = TestClient(create_portfolio_web_app(state_dir=tmp_path / "state", experiments_dir=missing_exp))
    resp = client.get("/api/v52-status")
    assert resp.status_code == 200
    data = resp.json()
    assert data["sim_only"] is True
    assert data["state_status"] == "initializing"
    assert data["oos_verified"]["report_available"] is False
    assert data["oos_verified"]["all_deployment_eligible"] is False
    assert data["oos_verified"]["error"] == "report_missing"
    assert data["oos_verified"]["v52_perp_2x_retail"] is None
    assert data["oos_verified"]["v52_cross_3x_fund"] is None
    assert data["allocator"]["retail"]["status"] == "initializing"
    assert data["allocator"]["retail"]["level"] == "UNAVAILABLE"
    assert data["allocator"]["fund_vip"]["status"] == "initializing"
    assert data["allocator"]["fund_vip"]["level"] == "UNAVAILABLE"

    corrupt_exp = tmp_path / "corrupt_experiments"
    corrupt_exp.mkdir(parents=True)
    (corrupt_exp / V52_OOS_REPORT_FILENAME).write_text("{corrupt json", encoding="utf-8")
    client2 = TestClient(create_portfolio_web_app(state_dir=tmp_path / "state", experiments_dir=corrupt_exp))
    resp2 = client2.get("/api/v52-status")
    assert resp2.status_code == 200
    assert resp2.json()["oos_verified"]["report_available"] is False
    assert resp2.json()["oos_verified"]["error"] == "report_invalid"

    # Empty v52_guarded_oos object MUST NOT return report_available=True
    empty_exp = tmp_path / "empty_oos"
    _write_report(empty_exp, {"generated_at_utc": "2026-12-31T00:00:00+00:00", "v52_guarded_oos": {}})
    client3 = TestClient(create_portfolio_web_app(state_dir=tmp_path / "state", experiments_dir=empty_exp))
    resp3 = client3.get("/api/v52-status")
    assert resp3.status_code == 200
    assert resp3.json()["oos_verified"]["report_available"] is False
    assert resp3.json()["oos_verified"]["all_deployment_eligible"] is False


def test_oos_strict_boolean_gates_fail_closed_on_false_missing_conflicting_or_truthy_strings(
    tmp_path: Path,
) -> None:
    base_state = {
        "initial_capital_usd": 10_000.0,
        "equity_retail_usd": 10_000.0,
        "peak_retail_usd": 10_000.0,
        "equity_maker_usd": 10_000.0,
        "peak_maker_usd": 10_000.0,
    }
    _write_state(tmp_path / "state", base_state)

    # 1) Valid JSON false maker gate with true parent MUST fail aggregate fund eligibility
    rep = _load_real_report()
    rep["v52_guarded_oos"]["v52_cross_3x_fund"]["gates"]["maker"]["deployment_eligible"] = False
    exp1 = tmp_path / "exp_maker_false"
    _write_report(exp1, rep)
    oos1 = TestClient(
        create_portfolio_web_app(state_dir=tmp_path / "state", experiments_dir=exp1)
    ).get("/api/v52-status").json()["oos_verified"]
    assert oos1["v52_cross_3x_fund"]["maker"]["deployment_eligible"] is False
    assert oos1["v52_cross_3x_fund"]["deployment_eligible"] is False
    assert oos1["all_deployment_eligible"] is False

    # 2) Retail section flag false with true account gate MUST fail retail eligibility
    rep2 = _load_real_report()
    rep2["v52_guarded_oos"]["v52_perp_2x_retail"]["deployment_eligible"] = False
    exp2 = tmp_path / "exp_retail_sec_false"
    _write_report(exp2, rep2)
    oos2 = TestClient(
        create_portfolio_web_app(state_dir=tmp_path / "state", experiments_dir=exp2)
    ).get("/api/v52-status").json()["oos_verified"]
    assert oos2["v52_perp_2x_retail"]["deployment_eligible"] is False
    assert oos2["v52_perp_2x_retail"]["gate_status"] == "conflicting"
    assert oos2["all_deployment_eligible"] is False

    # 3) Deleting both gate maps MUST fail closed (never inherit parent true)
    rep3 = _load_real_report()
    rep3["v52_guarded_oos"]["v52_perp_2x_retail"].pop("gates")
    rep3["v52_guarded_oos"]["v52_cross_3x_fund"].pop("gates")
    exp3 = tmp_path / "exp_no_gates"
    _write_report(exp3, rep3)
    oos3 = TestClient(
        create_portfolio_web_app(state_dir=tmp_path / "state", experiments_dir=exp3)
    ).get("/api/v52-status").json()["oos_verified"]
    assert oos3["v52_perp_2x_retail"]["deployment_eligible"] is False
    assert oos3["v52_cross_3x_fund"]["deployment_eligible"] is False
    assert oos3["v52_cross_3x_fund"]["fund"]["deployment_eligible"] is False
    assert oos3["v52_cross_3x_fund"]["maker"]["deployment_eligible"] is False
    assert oos3["all_deployment_eligible"] is False

    # 4) Non-boolean truthy values ("false", 1, ["x"], NaN, Infinity) MUST NOT evaluate as True
    for idx, hostile_val in enumerate(["false", 1, ["x"], float("nan"), float("inf")]):
        rep_h = _load_real_report()
        rep_h["v52_guarded_oos"]["v52_perp_2x_retail"]["gates"]["retail"]["deployment_eligible"] = hostile_val
        exp_h = tmp_path / f"exp_hostile_{idx}"
        exp_h.mkdir(parents=True)
        # Allow writing NaN/Inf raw JSON to simulate malformed upstream files
        (exp_h / V52_OOS_REPORT_FILENAME).write_text(json.dumps(rep_h), encoding="utf-8")
        payload = _build_v52_status(tmp_path / "state", exp_h)
        _assert_strict_json_serializable(payload)
        assert payload["oos_verified"]["v52_perp_2x_retail"]["deployment_eligible"] is False
        assert payload["oos_verified"]["all_deployment_eligible"] is False


def test_oos_liquidations_never_hardcode_zero_when_nonzero_or_missing(tmp_path: Path) -> None:
    _write_state(
        tmp_path / "state",
        {
            "initial_capital_usd": 10_000.0,
            "equity_retail_usd": 10_000.0,
            "peak_retail_usd": 10_000.0,
            "equity_maker_usd": 10_000.0,
            "peak_maker_usd": 10_000.0,
        },
    )

    # Nonzero liquidations (=3) across 3y, bear, and gate
    rep = _load_real_report()
    rsec = rep["v52_guarded_oos"]["v52_perp_2x_retail"]
    rsec["deployment_eligible"] = False
    rsec["full_3y_oos"]["accounts"]["retail"]["n_liquidations"] = 3
    rsec["bear_12m_holdout"]["accounts"]["retail"]["n_liquidations"] = 3
    rsec["gates"]["retail"]["n_liquidations"] = 3
    rsec["gates"]["retail"]["deployment_eligible"] = False
    exp_liq = tmp_path / "exp_liq3"
    _write_report(exp_liq, rep)

    oos = TestClient(
        create_portfolio_web_app(state_dir=tmp_path / "state", experiments_dir=exp_liq)
    ).get("/api/v52-status").json()["oos_verified"]
    ret = oos["v52_perp_2x_retail"]
    assert ret["deployment_eligible"] is False
    assert ret["n_liquidations"] == 3
    assert ret["n_liquidations_3y"] == 3
    assert ret["n_liquidations_bear_12m"] == 3

    # Missing liquidation counts MUST stay None (not default to 0)
    rep_miss = _load_real_report()
    rsec_m = rep_miss["v52_guarded_oos"]["v52_perp_2x_retail"]
    rsec_m["full_3y_oos"]["accounts"]["retail"].pop("n_liquidations")
    rsec_m["bear_12m_holdout"]["accounts"]["retail"].pop("n_liquidations")
    rsec_m["gates"]["retail"].pop("n_liquidations")
    exp_miss = tmp_path / "exp_liq_missing"
    _write_report(exp_miss, rep_miss)

    oos_m = TestClient(
        create_portfolio_web_app(state_dir=tmp_path / "state", experiments_dir=exp_miss)
    ).get("/api/v52-status").json()["oos_verified"]
    assert oos_m["v52_perp_2x_retail"]["n_liquidations"] is None
    assert oos_m["v52_perp_2x_retail"]["n_liquidations_3y"] is None
    assert oos_m["v52_perp_2x_retail"]["n_liquidations_bear_12m"] is None


def test_extreme_overflow_boundary_dates_surrogates_and_subdollar_peaks_never_500(tmp_path: Path) -> None:
    # 1) 10**400 in equity, retail 3y CAGR, and retail gate liquidation count
    exp_big = tmp_path / "exp_big"
    rep_big = _load_real_report()
    rep_big["v52_guarded_oos"]["v52_perp_2x_retail"]["full_3y_oos"]["accounts"]["retail"]["cagr_pct"] = 10**400
    rep_big["v52_guarded_oos"]["v52_perp_2x_retail"]["gates"]["retail"]["n_liquidations"] = 10**400
    _write_report(exp_big, rep_big)

    s_big = tmp_path / "state_big"
    _write_state(
        s_big,
        {
            "initial_capital_usd": 10_000.0,
            "equity_retail_usd": 10**400,
            "peak_retail_usd": 10_000.0,
            "equity_maker_usd": 10_000.0,
            "peak_maker_usd": 10_000.0,
        },
    )
    client_big = TestClient(
        create_portfolio_web_app(state_dir=s_big, experiments_dir=exp_big),
        raise_server_exceptions=False,
    )
    r_big = client_big.get("/api/v52-status")
    assert r_big.status_code == 200
    _assert_strict_json_serializable(_build_v52_status(s_big, exp_big))
    d_big = r_big.json()
    assert d_big["allocator"]["retail"]["status"] == "degraded"
    assert d_big["allocator"]["retail"]["level"] == "UNAVAILABLE"
    assert d_big["allocator"]["fund_vip"]["status"] == "live"
    assert d_big["oos_verified"]["v52_perp_2x_retail"]["cagr_3y_pct"] is None
    assert d_big["oos_verified"]["v52_perp_2x_retail"]["n_liquidations_gate"] is None

    # 2) 9999-12-31T23:59:59Z MSK overflow boundary in both state and report
    exp_9999 = tmp_path / "exp_9999"
    rep_9999 = _load_real_report()
    rep_9999["generated_at_utc"] = "9999-12-31T23:59:59Z"
    _write_report(exp_9999, rep_9999)

    s_9999 = tmp_path / "state_9999"
    _write_state(
        s_9999,
        {
            "initial_capital_usd": 10_000.0,
            "equity_retail_usd": 10_000.0,
            "peak_retail_usd": 10_000.0,
            "equity_maker_usd": 10_000.0,
            "peak_maker_usd": 10_000.0,
            "last_bar_ts": "9999-12-31T23:59:59Z",
        },
    )
    client_9999 = TestClient(
        create_portfolio_web_app(state_dir=s_9999, experiments_dir=exp_9999),
        raise_server_exceptions=False,
    )
    r_9999 = client_9999.get("/api/v52-status")
    assert r_9999.status_code == 200
    d_9999 = r_9999.json()
    assert d_9999["last_bar_ts_msk"] is None
    assert d_9999["oos_verified"]["generated_at_msk"] is None

    # 3) Lone UTF-16 surrogate \ud800 in state last_bar_ts and report report_sha256
    exp_sur = tmp_path / "exp_surrogate"
    exp_sur.mkdir(parents=True)
    rep_sur = _load_real_report()
    rep_sur["report_sha256"] = "bad\ud800sha"
    (exp_sur / V52_OOS_REPORT_FILENAME).write_text(
        json.dumps(rep_sur, ensure_ascii=True),
        encoding="utf-8",
    )
    s_sur = tmp_path / "state_surrogate"
    s_sur.mkdir(parents=True)
    (s_sur / "portfolio_paper_state.json").write_text(
        json.dumps(
            {
                "initial_capital_usd": 10_000.0,
                "equity_retail_usd": 10_000.0,
                "peak_retail_usd": 10_000.0,
                "equity_maker_usd": 10_000.0,
                "peak_maker_usd": 10_000.0,
                "last_bar_ts": "2026-12-31\ud800Z",
            },
            ensure_ascii=True,
        ),
        encoding="utf-8",
    )
    client_sur = TestClient(
        create_portfolio_web_app(state_dir=s_sur, experiments_dir=exp_sur),
        raise_server_exceptions=False,
    )
    r_sur = client_sur.get("/api/v52-status")
    assert r_sur.status_code == 200
    _assert_strict_json_serializable(_build_v52_status(s_sur, exp_sur))
    assert client_sur.get("/api/state").status_code == 200

    # 4) Peak 1e308 overflow must NOT produce NaN/Inf in Python dict or wire response
    s_308 = tmp_path / "state_1e308"
    _write_state(
        s_308,
        {
            "initial_capital_usd": 10_000.0,
            "equity_retail_usd": 10_000.0,
            "peak_retail_usd": 1e308,
            "equity_maker_usd": 10_000.0,
            "peak_maker_usd": 10_000.0,
        },
    )
    raw_payload = _build_v52_status(s_308, REPO_EXPERIMENTS_DIR)
    _assert_strict_json_serializable(raw_payload)
    assert raw_payload["allocator"]["retail"]["status"] == "degraded"
    assert raw_payload["allocator"]["retail"]["level"] == "UNAVAILABLE"
    assert raw_payload["allocator"]["retail"]["drawdown_pct"] is None
    assert raw_payload["state_status"] == "degraded"

    r_308 = TestClient(
        create_portfolio_web_app(state_dir=s_308, experiments_dir=REPO_EXPERIMENTS_DIR),
        raise_server_exceptions=False,
    ).get("/api/v52-status")
    assert r_308.status_code == 200
    _assert_strict_json_serializable(r_308.json())

    # 5) Sub-dollar valid positive peak (equity = peak = $0.50) must be 0% drawdown L0, NOT 50% L3_KILL
    s_sub = tmp_path / "state_subdollar"
    _write_state(
        s_sub,
        {
            "initial_capital_usd": 0.50,
            "equity_retail_usd": 0.50,
            "peak_retail_usd": 0.50,
            "equity_maker_usd": 0.50,
            "peak_maker_usd": 0.50,
        },
    )
    sub_data = TestClient(
        create_portfolio_web_app(state_dir=s_sub, experiments_dir=REPO_EXPERIMENTS_DIR)
    ).get("/api/v52-status").json()
    assert sub_data["state_status"] == "live"
    assert sub_data["allocator"]["retail"]["level"] == "L0"
    assert sub_data["allocator"]["retail"]["drawdown_pct"] == 0.0
    assert sub_data["allocator"]["retail"]["peak_equity_usd"] == pytest.approx(0.50)
    assert sub_data["allocator"]["fund_vip"]["level"] == "L0"
    assert sub_data["allocator"]["fund_vip"]["drawdown_pct"] == 0.0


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
    assert ret["status"] == "live"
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
    assert mak["status"] == "live"
    assert mak["level"] == exp_mak_level
    assert mak["level_ru"] == exp_mak_ru
    assert mak["perp_leverage_mult"] == pytest.approx(exp_mak_mult, abs=1e-4)
    assert mak["carry_leverage_cap"] == pytest.approx(exp_mak_carry, abs=1e-4)
    assert mak["kill_switch_active"] is exp_mak_kill
    if exp_mak_level == "L2":
        assert {"perp_1h", "hft_1m"}.issubset(set(mak["halted_sleeves"]))
        assert "v52_4h" not in mak["halted_sleeves"]


def test_corrupt_empty_or_invalid_paper_state_never_claims_live_l0(tmp_path: Path) -> None:
    state_fp = tmp_path / "portfolio_paper_state.json"

    # 1) Corrupt JSON syntax -> 200 fallback, degraded (NOT live L0)
    state_fp.write_text("{not valid json!!!", encoding="utf-8")
    client = TestClient(
        create_portfolio_web_app(state_dir=tmp_path, experiments_dir=REPO_EXPERIMENTS_DIR),
        raise_server_exceptions=False,
    )
    for path in ("/health", "/api/state", "/api/v52-status"):
        resp = client.get(path)
        assert resp.status_code == 200, f"{path} failed on corrupt JSON"
    v52 = client.get("/api/v52-status").json()
    assert v52["state_status"] == "corrupt_fallback"
    assert v52["allocator"]["retail"]["status"] == "degraded"
    assert v52["allocator"]["retail"]["level"] == "UNAVAILABLE"
    assert v52["allocator"]["retail"]["equity_usd"] is None

    # 2) Non-dict JSON
    state_fp.write_text("[1, 2, 3]", encoding="utf-8")
    resp_list = client.get("/api/v52-status")
    assert resp_list.status_code == 200
    assert resp_list.json()["state_status"] == "corrupt_fallback"
    assert resp_list.json()["allocator"]["retail"]["level"] == "UNAVAILABLE"

    # 3) Empty JSON object {} MUST be degraded/unavailable, NEVER live $10,000 L0
    state_fp.write_text("{}", encoding="utf-8")
    empty_data = client.get("/api/v52-status").json()
    assert empty_data["state_status"] == "degraded"
    for side in ("retail", "fund_vip"):
        assert empty_data["allocator"][side]["status"] == "degraded"
        assert empty_data["allocator"][side]["telemetry_valid"] is False
        assert empty_data["allocator"][side]["level"] == "UNAVAILABLE"
        assert empty_data["allocator"][side]["level_ru"] == "Нет валидных данных баланса"
        assert empty_data["allocator"][side]["equity_usd"] is None

    # 4) Hostile field types (NaN, Infinity, bool, string "NaN") MUST be degraded per account
    for raw_text in (
        '{"equity_retail_usd": NaN, "equity_maker_usd": Infinity}',
        '{"equity_retail_usd": true, "equity_maker_usd": "NaN"}',
    ):
        state_fp.write_text(raw_text, encoding="utf-8")
        resp_bad = client.get("/api/v52-status")
        assert resp_bad.status_code == 200
        payload = resp_bad.json()
        _assert_strict_json_serializable(payload)
        assert payload["state_status"] == "degraded"
        assert payload["allocator"]["retail"]["status"] == "degraded"
        assert payload["allocator"]["retail"]["level"] == "UNAVAILABLE"
        assert payload["allocator"]["fund_vip"]["status"] == "degraded"
        assert payload["allocator"]["fund_vip"]["level"] == "UNAVAILABLE"


def test_dashboard_html_v52_russian_panel_compatibility_xss_decoupled_fetch_and_read_only(
    tmp_path: Path,
) -> None:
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
    report = copy.deepcopy(_load_real_report())
    report["generated_at_utc"] = xss_payload
    report["report_sha256"] = xss_payload
    report["v52_guarded_oos"]["v52_perp_2x_retail"]["gates"]["retail"]["reasons"] = [xss_payload]
    _write_report(exp_dir, report)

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

    # HTML dashboard renders cleanly with zero unescaped XSS payloads and zero hardcoded "0 ликвидаций"
    html_resp = client.get("/")
    assert html_resp.status_code == 200
    html = html_resp.text
    assert xss_payload not in html
    assert "0 ликвидаций" not in html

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

    # Strict JS XSS hygiene: V5.2 DOM builder & error functions MUST NOT use innerHTML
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
    assert "function refreshV52Status()" in v52_js
    assert "function renderV52Error(" in v52_js
    assert "if (!res.ok)" in v52_js

    # Decoupled refresh check: refreshLegacyPanels MUST NOT fetch api/v52-status
    legacy_js_match = re.search(
        r"async function refreshLegacyPanels\(\).*?\nasync function refresh\(",
        html,
        flags=re.DOTALL,
    )
    assert legacy_js_match is not None
    assert "api/v52-status" not in legacy_js_match.group(0)


def test_contradictory_oos_evidence_with_true_flags_fails_closed(tmp_path: Path) -> None:
    sdir = tmp_path / "state"
    _write_state(
        sdir,
        {
            "initial_capital_usd": 10_000.0,
            "equity_retail_usd": 10_000.0,
            "peak_retail_usd": 10_000.0,
            "equity_maker_usd": 10_000.0,
            "peak_maker_usd": 10_000.0,
        },
    )

    # 1) n_liquidations = 3 with ALL flags still True
    rep_liq = _load_real_report()
    rep_liq["v52_guarded_oos"]["v52_perp_2x_retail"]["gates"]["retail"]["n_liquidations"] = 3
    exp_liq = tmp_path / "exp_liq_true_flags"
    _write_report(exp_liq, rep_liq)
    oos_liq = TestClient(create_portfolio_web_app(state_dir=sdir, experiments_dir=exp_liq)).get(
        "/api/v52-status"
    ).json()["oos_verified"]
    assert oos_liq["v52_perp_2x_retail"]["n_liquidations"] == 3
    assert oos_liq["v52_perp_2x_retail"]["reported_deployment_eligible"] is True
    assert oos_liq["v52_perp_2x_retail"]["deployment_eligible"] is False
    assert oos_liq["v52_perp_2x_retail"]["gate_status"] == "evidence_failed"
    assert "n_liquidations" in oos_liq["v52_perp_2x_retail"]["evidence_failures"]
    assert oos_liq["all_deployment_eligible"] is False

    # 2) plus_5bp_slip_cagr = -20.0 with ALL flags still True
    rep_slip = _load_real_report()
    rep_slip["v52_guarded_oos"]["v52_perp_2x_retail"]["gates"]["retail"]["plus_5bp_slip_cagr"] = -20.0
    exp_slip = tmp_path / "exp_slip_neg"
    _write_report(exp_slip, rep_slip)
    oos_slip = TestClient(create_portfolio_web_app(state_dir=sdir, experiments_dir=exp_slip)).get(
        "/api/v52-status"
    ).json()["oos_verified"]
    assert oos_slip["v52_perp_2x_retail"]["plus_5bp_slip_cagr_pct"] == -20.0
    assert oos_slip["v52_perp_2x_retail"]["deployment_eligible"] is False
    assert "plus_5bp_slip_cagr" in oos_slip["v52_perp_2x_retail"]["evidence_failures"]
    assert oos_slip["all_deployment_eligible"] is False

    # 3) sync_stress_dd beyond hard kill (-18% for retail 15% limit) & bear_holdout_sharpe < 1.5 with True flags
    rep_dd = _load_real_report()
    rep_dd["v52_guarded_oos"]["v52_perp_2x_retail"]["gates"]["retail"]["sync_stress_dd"] = -18.0
    rep_dd["v52_guarded_oos"]["v52_perp_2x_retail"]["gates"]["retail"]["bear_holdout_sharpe"] = 1.2
    exp_dd = tmp_path / "exp_dd_sharpe"
    _write_report(exp_dd, rep_dd)
    oos_dd = TestClient(create_portfolio_web_app(state_dir=sdir, experiments_dir=exp_dd)).get(
        "/api/v52-status"
    ).json()["oos_verified"]
    assert oos_dd["v52_perp_2x_retail"]["deployment_eligible"] is False
    assert "sync_stress_dd" in oos_dd["v52_perp_2x_retail"]["evidence_failures"]
    assert "bear_holdout_sharpe" in oos_dd["v52_perp_2x_retail"]["evidence_failures"]
    assert oos_dd["all_deployment_eligible"] is False

    # 4) Missing windows (full_3y_oos & bear_12m_holdout omitted) with ALL flags still True
    rep_nowin = _load_real_report()
    for sec_key in ("v52_perp_2x_retail", "v52_cross_3x_fund"):
        rep_nowin["v52_guarded_oos"][sec_key].pop("full_3y_oos")
        rep_nowin["v52_guarded_oos"][sec_key].pop("bear_12m_holdout")
    exp_nowin = tmp_path / "exp_no_windows"
    _write_report(exp_nowin, rep_nowin)
    oos_nowin = TestClient(create_portfolio_web_app(state_dir=sdir, experiments_dir=exp_nowin)).get(
        "/api/v52-status"
    ).json()["oos_verified"]
    assert oos_nowin["v52_perp_2x_retail"]["deployment_eligible"] is False
    assert oos_nowin["v52_cross_3x_fund"]["deployment_eligible"] is False
    assert oos_nowin["all_deployment_eligible"] is False

    # 5) 10**400 or bool liquidation count with ALL flags still True
    for idx, bad_liq in enumerate((10**400, True)):
        rep_bad = _load_real_report()
        rep_bad["v52_guarded_oos"]["v52_perp_2x_retail"]["gates"]["retail"]["n_liquidations"] = bad_liq
        exp_bad = tmp_path / f"exp_bad_liq_{idx}"
        _write_report(exp_bad, rep_bad)
        payload = _build_v52_status(sdir, exp_bad)
        _assert_strict_json_serializable(payload)
        assert payload["oos_verified"]["v52_perp_2x_retail"]["deployment_eligible"] is False
        assert payload["oos_verified"]["all_deployment_eligible"] is False


def test_deeply_nested_json_degrades_only_affected_section_without_500(tmp_path: Path) -> None:
    nested_json = "[" * 3200 + "0" + "]" * 3200

    # 1) Deeply nested state file -> HTTP 200, state degraded, real OOS report stays healthy
    s_bad = tmp_path / "state_nested"
    s_bad.mkdir(parents=True)
    (s_bad / "portfolio_paper_state.json").write_text(nested_json, encoding="utf-8")
    client_s = TestClient(
        create_portfolio_web_app(state_dir=s_bad, experiments_dir=REPO_EXPERIMENTS_DIR),
        raise_server_exceptions=False,
    )
    resp_s = client_s.get("/api/v52-status")
    assert resp_s.status_code == 200
    data_s = resp_s.json()
    _assert_strict_json_serializable(data_s)
    assert data_s["state_status"] == "corrupt_fallback"
    assert data_s["allocator"]["retail"]["level"] == "UNAVAILABLE"
    assert data_s["oos_verified"]["report_available"] is True
    assert data_s["oos_verified"]["all_deployment_eligible"] is True
    assert client_s.get("/api/state").status_code == 200

    # 2) Deeply nested report file -> HTTP 200, report unavailable, live state stays healthy
    s_ok = tmp_path / "state_ok"
    _write_state(
        s_ok,
        {
            "initial_capital_usd": 10_000.0,
            "equity_retail_usd": 10_000.0,
            "peak_retail_usd": 10_000.0,
            "equity_maker_usd": 10_000.0,
            "peak_maker_usd": 10_000.0,
        },
    )
    exp_bad = tmp_path / "exp_nested"
    exp_bad.mkdir(parents=True)
    (exp_bad / V52_OOS_REPORT_FILENAME).write_text(nested_json, encoding="utf-8")
    client_e = TestClient(
        create_portfolio_web_app(state_dir=s_ok, experiments_dir=exp_bad),
        raise_server_exceptions=False,
    )
    resp_e = client_e.get("/api/v52-status")
    assert resp_e.status_code == 200
    data_e = resp_e.json()
    _assert_strict_json_serializable(data_e)
    assert data_e["oos_verified"]["report_available"] is False
    assert data_e["oos_verified"]["error"] == "report_invalid"
    assert data_e["state_status"] == "live"
    assert data_e["allocator"]["retail"]["status"] == "live"
    assert data_e["allocator"]["retail"]["level"] == "L0"
    assert data_e["allocator"]["fund_vip"]["status"] == "live"
    assert data_e["allocator"]["fund_vip"]["level"] == "L0"


def test_equity_only_state_without_peak_or_initial_capital_is_degraded(tmp_path: Path) -> None:
    _write_state(tmp_path, {"equity_retail_usd": 100.0, "equity_maker_usd": 500.0})
    client = TestClient(create_portfolio_web_app(state_dir=tmp_path, experiments_dir=REPO_EXPERIMENTS_DIR))
    resp = client.get("/api/v52-status")
    assert resp.status_code == 200
    data = resp.json()
    assert data["state_status"] == "degraded"
    for side in ("retail", "fund_vip"):
        assert data["allocator"][side]["status"] == "degraded"
        assert data["allocator"][side]["telemetry_valid"] is False
        assert data["allocator"][side]["level"] == "UNAVAILABLE"
        assert data["allocator"][side]["level_ru"] == "Нет валидных данных баланса"
        assert data["allocator"][side]["equity_usd"] is None
