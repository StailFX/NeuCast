"""Unit tests for the ACL-locked interactive Telegram control bot."""
from __future__ import annotations

import json
from pathlib import Path

from app.highfreq.portfolio_live_runner import PortfolioPaperState
from app.highfreq.portfolio_telegram_bot import build_command_reply, handle_update


def _seed_state(tmp_path: Path) -> None:
    st = PortfolioPaperState(
        initial_capital_usd=10_000.0,
        equity_retail_usd=10_125.50,
        peak_retail_usd=10_150.00,
        max_dd_retail_pct=-0.24,
        equity_maker_usd=10_160.20,
        peak_maker_usd=10_160.20,
        max_dd_maker_pct=0.0,
        n_bars_processed=12,
        last_bar_ts="2026-12-25T12:00:00+00:00",
        w_perp={"BTCUSDT": 0.08, "ETHUSDT": -0.07, "SOLUSDT": 0.05},
        w_carry={"BTCUSDT": 0.06, "BNBUSDT": 0.06},
        gross_perp_leverage=0.52,
        gross_spot_exposure=0.12,
        net_market_beta=0.01,
    )
    (tmp_path / "portfolio_paper_state.json").write_text(json.dumps(st.to_dict()), encoding="utf-8")
    row = {
        "bar_ts": "2026-12-25T12:00:00+00:00",
        "gross_ret_bps": 4.2,
        "funding_ret_bps": 0.8,
        "net_retail_bps": 3.9,
        "net_maker_bps": 4.1,
        "equity_retail_usd": 10_125.50,
        "active_carry_coins": ["BNBUSDT", "BTCUSDT"],
    }
    (tmp_path / "portfolio_paper_ledger.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")


def test_acl_rejects_unauthorized_chat_and_accepts_owner(tmp_path: Path) -> None:
    _seed_state(tmp_path)
    replies: list[tuple[str, str]] = []

    def fake_send(cid: str, txt: str) -> bool:
        replies.append((cid, txt))
        return True

    # Stranger MUST be ignored
    ok_bad = handle_update(
        {"message": {"chat": {"id": 999999}, "text": "/portfolio"}},
        allowed_chat_id="12345",
        state_dir=tmp_path,
        send_reply=fake_send,
    )
    assert ok_bad is False
    assert replies == []

    # Authorized owner gets response
    ok_good = handle_update(
        {"message": {"chat": {"id": 12345}, "text": "/portfolio@neucast_bot"}},
        allowed_chat_id="12345",
        state_dir=tmp_path,
        send_reply=fake_send,
    )
    assert ok_good is True
    assert len(replies) == 1
    assert "$10,125.50" in replies[0][1]
    assert "Портфель NeuCast" in replies[0][1]


def test_all_commands_render_cleanly(tmp_path: Path) -> None:
    _seed_state(tmp_path)
    pos = build_command_reply("/positions", state_dir=tmp_path)
    assert "Ставки на рост" in pos and "BTC" in pos and "ETH" in pos and "Арбитраж фандинга" in pos

    led = build_command_reply("/ledger", state_dir=tmp_path)
    assert "Последние 6 свечей портфеля" in led and "+0.04%" in led

    stat = build_command_reply(
        "/status",
        state_dir=tmp_path,
        service_probe=lambda units: {u: "active" for u in units},
        metrics_probe=lambda: {"neucast_hf_ws_frames_total": 123456.0, "neucast_hf_ws_reconnects_total": 0.0},
    )
    assert "123,456" in stat and "Приём стакана Binance" in stat

    hlp = build_command_reply("/help", state_dir=tmp_path)
    assert "/portfolio" in hlp and "/positions" in hlp and "/ml" in hlp

    # Seed ml_live_state.json and verify /ml, /drift, /oi
    ml_seed = {
        "updated_at_utc": "2026-12-25T17:20:00+00:00",
        "n_active_bundles": 3,
        "oi_crowding_count": 47,
        "signals": [
            {
                "slot": "ETHUSDT_1m",
                "symbol": "ETHUSDT",
                "bar_minutes": 1,
                "prob_up": 0.582,
                "expected_move_bps": 0.94,
                "conformal_90_bps": [-6.2, 8.1],
                "hysteresis_signal": "LONG",
                "spot_perp_basis_bps": 1.4,
                "drift": {"status": "OK", "median_ks": 0.084, "max_ks": 0.21, "top_features": [{"feature": "ofi_sum", "ks": 0.21}]},
            }
        ],
        "oi_crowding_top": [
            {"symbol": "BTCUSDT", "open_interest_usd": 4_250_000_000.0, "top_ls_ratio": 1.42, "taker_buy_sell_ratio": 0.96}
        ],
    }
    (tmp_path / "ml_live_state.json").write_text(json.dumps(ml_seed), encoding="utf-8")

    ml_rep = build_command_reply("/ml", state_dir=tmp_path)
    assert "ETH (1м)" in ml_rep and "58.2%" in ml_rep and "Рост" in ml_rep

    dr_rep = build_command_reply("/drift", state_dir=tmp_path)
    assert "ETH" in dr_rep and "0.084" in dr_rep

    oi_rep = build_command_reply("/oi", state_dir=tmp_path)
    assert "47 пар" in oi_rep and "BTC" in oi_rep

    sq_empty = build_command_reply("/squeezes", state_dir=tmp_path)
    assert "Радар сквизов" in sq_empty

    fc_rep = build_command_reply(
        "/forecast NVDA",
        state_dir=tmp_path,
        daily_forecaster=lambda tk: {
            "ticker": tk,
            "asset": "NVIDIA",
            "as_of_date": "2026-12-24",
            "last_close": 140.50,
            "pred_1d_return_pct": 0.42,
            "pred_end_p50": 148.20,
            "pred_end_return_pct": 5.48,
            "pred_end_90_interval": [125.00, 172.00],
            "meta_signal": "LONG",
            "meta_confidence_pct": 58.4,
            "recommended_size_pct": 16.1,
            "oos_metrics": {"mape_pct": 2.31, "r2": 0.9429, "conformal_90_coverage_pct": 93.4},
        },
    )
    assert "NVDA" in fc_rep and "$148.20" in fc_rep and "Покупка" in fc_rep
