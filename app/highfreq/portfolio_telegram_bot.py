"""Interactive Telegram control & status bot for NeuCast (SIM-ONLY, ACL-locked).

Uses ONLY Python stdlib (``urllib.request``) with Telegram ``getUpdates``
long-polling — zero extra dependencies. Strictly restricted to the authorized
``TELEGRAM_CHAT_ID`` so unauthorized users cannot query system state.

Supported commands:
  /start, /help  — Command list & links to live Quant Terminal and Grafana
  /portfolio     — Live V4 47-pair equity, PnL, funding, drawdown, leverage, beta
  /positions     — Top Longs, Top Shorts, and active Delta-Neutral Carry coins
  /ledger        — Last 6 closed 4h bars (24h history)
  /ml            — Live MacBook-trained 23d HFT orderbook ML predictions & conformal intervals
  /drift         — Live 3-hour median_ks covariate-shift monitor per symbol/horizon
  /oi            — Top Open Interest & Long/Short / Taker crowding across 47 pairs
  /status        — VPS services health, HFT ingestor frame/reconnect metrics & freshness
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import subprocess
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

from app.highfreq.portfolio_live_runner import (
    format_telegram_report,
    load_paper_state,
)

logger = logging.getLogger("neucast.portfolio_bot")

DEFAULT_STATE_DIR = Path(os.environ.get("NEUCAST_PORTFOLIO_STATE_DIR", "/var/lib/neucast-portfolio-paper"))
DASHBOARD_URL = os.environ.get("NEUCAST_DASHBOARD_URL", "https://grafana.neucast.ru/portfolio/")
GRAFANA_URL = os.environ.get("NEUCAST_GRAFANA_URL", "https://grafana.neucast.ru/")
HFT_METRICS_URL = os.environ.get("NEUCAST_HF_METRICS_URL", "http://127.0.0.1:9090/metrics")


def _read_ledger_tail(state_dir: Path, limit: int = 6) -> list[dict[str, Any]]:
    fp = state_dir / "portfolio_paper_ledger.jsonl"
    if not fp.exists():
        return []
    lines = [ln for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return [json.loads(ln) for ln in lines[-max(1, limit):]]


def _read_ml_state(state_dir: Path) -> dict[str, Any]:
    fp = state_dir / "ml_live_state.json"
    if not fp.exists():
        return {}
    try:
        return json.loads(fp.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _probe_services(units: tuple[str, ...]) -> dict[str, str]:
    out: dict[str, str] = {}
    for u in units:
        try:
            cp = subprocess.run(
                ["systemctl", "is-active", u],
                capture_output=True, text=True, timeout=3, check=False,
            )
            out[u] = (cp.stdout or cp.stderr or "unknown").strip() or "unknown"
        except Exception:
            out[u] = "unavailable"
    return out


def _probe_hf_metrics(url: str = HFT_METRICS_URL) -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        with urllib.request.urlopen(url, timeout=3) as resp:
            text = resp.read().decode("utf-8", errors="ignore")
        for line in text.splitlines():
            if line.startswith("#") or " " not in line:
                continue
            key, val = line.rsplit(" ", 1)
            if key in ("neucast_hf_ws_frames_total", "neucast_hf_ws_reconnects_total"):
                out[key] = float(val)
    except Exception:
        pass
    return out


def build_command_reply(
    command: str,
    *,
    state_dir: Path,
    service_probe: Callable[[tuple[str, ...]], dict[str, str]] | None = None,
    metrics_probe: Callable[[], dict[str, float]] | None = None,
) -> str:
    """Render an HTML Telegram response for an authorized command."""
    cmd = command.strip().split()[0].split("@")[0].lower() if command.strip() else "/help"

    if cmd in ("/start", "/help"):
        return (
            "<b>NeuCast Quant Control Bot (SIM-ONLY)</b>\n\n"
            "/portfolio — V4 47-pair equity, PnL, leverage & beta\n"
            "/positions — top Longs, Shorts & Carry coins\n"
            "/ledger — last 6 closed 4h bars (24h)\n"
            "/ml — live L2 orderbook ML predictions (MacBook 23d weights)\n"
            "/drift — live median-KS covariate-shift monitor\n"
            "/oi — 47-pair Open Interest & Long/Short crowding\n"
            "/status — VPS services & HFT ingestor health\n\n"
            f"Quant Terminal: {DASHBOARD_URL}\n"
            f"Grafana: {GRAFANA_URL}"
        )

    state = load_paper_state(state_dir / "portfolio_paper_state.json")
    ledger = _read_ledger_tail(state_dir, limit=6)
    ml_state = _read_ml_state(state_dir)

    if cmd == "/portfolio":
        last_entry = ledger[-1] if ledger else {
            "bar_ts": state.last_bar_ts or "initializing",
            "net_retail_bps": 0.0,
            "net_maker_bps": 0.0,
            "funding_ret_bps": 0.0,
            "active_carry_coins": sorted(s for s, v in state.w_carry.items() if v > 0.0),
        }
        return format_telegram_report(state, last_entry) + f"\nTerminal: {DASHBOARD_URL}"

    if cmd == "/positions":
        cap = state.equity_retail_usd
        longs = sorted([(s, v) for s, v in state.w_perp.items() if v > 0.002], key=lambda kv: -kv[1])[:8]
        shorts = sorted([(s, v) for s, v in state.w_perp.items() if v < -0.002], key=lambda kv: kv[1])[:8]
        carries = sorted([(s, v) for s, v in state.w_carry.items() if v > 0.001], key=lambda kv: -kv[1])

        def fmt_side(rows: list[tuple[str, float]]) -> str:
            if not rows:
                return "  none"
            return "\n".join(
                f"  <code>{s[:-4]:5s} {v*100:+6.2f}% (${v*cap:+8.1f})</code>" for s, v in rows
            )

        return (
            f"<b>NeuCast V4 Active Positions</b> (<code>{(state.last_bar_ts or '')[:16]}Z</code>)\n\n"
            f"<b>Top Longs (Perp):</b>\n{fmt_side(longs)}\n\n"
            f"<b>Top Shorts (Perp):</b>\n{fmt_side(shorts)}\n\n"
            f"<b>Delta-Neutral Carry (+Spot / -Perp, {len(carries)}):</b>\n{fmt_side(carries)}"
        )

    if cmd == "/ledger":
        if not ledger:
            return "<b>NeuCast Ledger</b>: no closed bars recorded yet."
        lines = ["<b>Last 6 Closed 4h Bars (Retail 5bp)</b>"]
        for r in reversed(ledger):
            lines.append(
                f"<code>{str(r['bar_ts'])[5:16]}Z | gr {r['gross_ret_bps']:+5.1f} | "
                f"fn {r['funding_ret_bps']:+4.1f} | net {r['net_retail_bps']:+5.1f}bp | "
                f"${r['equity_retail_usd']:,.1f}</code>"
            )
        return "\n".join(lines)

    if cmd == "/ml":
        sigs = ml_state.get("signals") or []
        if not sigs:
            return "<b>NeuCast Orderbook ML</b>: waiting for initial live evaluation."
        lines = [
            f"<b>Live Orderbook ML (MacBook 23d Weights)</b>\n"
            f"Updated: <code>{str(ml_state.get('updated_at_utc',''))[:19]}Z</code>"
        ]
        for s in sigs:
            if s.get("bar_minutes") not in (1, 5):
                continue
            cf = s.get("conformal_90_bps") or [0.0, 0.0]
            bs = s.get("spot_perp_basis_bps")
            bs_str = f" | bas {bs:+.1f}bp" if bs is not None else ""
            lines.append(
                f"<code>{s['slot']:10s} P(up)={s['prob_up']*100:4.1f}% "
                f"E={s['expected_move_bps']:+4.2f}bp [{cf[0]:+.0f},{cf[1]:+.0f}] "
                f"{s['hysteresis_signal']:5s}{bs_str}</code>"
            )
        return "\n".join(lines)

    if cmd == "/drift":
        sigs = ml_state.get("signals") or []
        if not sigs:
            return "<b>NeuCast KS-Drift Monitor</b>: waiting for initial live evaluation."
        lines = ["<b>Live Covariate-Shift Monitor (median_ks)</b>"]
        for s in sigs:
            if s.get("bar_minutes") != 1:
                continue
            dr = s.get("drift") or {}
            tops = ", ".join(f"{t['feature']}={t['ks']:.2f}" for t in (dr.get("top_features") or [])[:2])
            lines.append(
                f"<code>{s['symbol']:7s} 1m | {dr.get('status','?'):5s} | "
                f"med_ks={dr.get('median_ks',0):.3f} | max={dr.get('max_ks',0):.2f}</code>\n"
                f"  top: <code>{tops or 'n/a'}</code>"
            )
        return "\n".join(lines)

    if cmd == "/oi":
        top_oi = ml_state.get("oi_crowding_top") or []
        if not top_oi:
            return "<b>NeuCast OI & Crowding</b>: waiting for collector snapshot."
        lines = [f"<b>47-Pair Open Interest & Crowding ({ml_state.get('oi_crowding_count', 0)} pairs)</b>"]
        for r in top_oi[:8]:
            lines.append(
                f"<code>{r['symbol'][:-4]:5s} OI=${r['open_interest_usd']/1e6:6.1f}M | "
                f"TopLS={r['top_ls_ratio']:.2f} | Taker={r['taker_buy_sell_ratio']:.2f}</code>"
            )
        return "\n".join(lines)

    if cmd in ("/status", "/health"):
        units = (
            "neucast-highfreq.service",
            "neucast-futures-ingest.service",
            "neucast-portfolio-web.service",
            "neucast-portfolio-bot.service",
            "neucast-portfolio-paper.timer",
            "neucast-ml-live.timer",
            "neucast-oi-collector.timer",
            "grafana-server.service",
            "prometheus.service",
            "nginx.service",
        )
        svc = (service_probe or _probe_services)(units)
        met = (metrics_probe or _probe_hf_metrics)()
        svc_lines = "\n".join(
            f"  {'OK' if st == 'active' else st.upper():8s} <code>{u}</code>"
            for u, st in svc.items()
        )
        frames = met.get("neucast_hf_ws_frames_total")
        reconn = met.get("neucast_hf_ws_reconnects_total") or 0.0
        hf_str = (
            f"Spot WS frames: <code>{frames:,.0f}</code> | reconnects: <code>{reconn:.0f}</code>"
            if frames is not None
            else "Spot WS metrics: unavailable"
        )
        return (
            f"<b>NeuCast Infrastructure Status</b>\n"
            f"Last portfolio bar: <code>{state.last_bar_ts or 'none'}</code> (#{state.n_bars_processed})\n"
            f"Active ML bundles: <code>{ml_state.get('n_active_bundles', 0)}</code> | OI pairs: <code>{ml_state.get('oi_crowding_count', 0)}</code>\n"
            f"{hf_str}\n\n"
            f"<b>Services:</b>\n{svc_lines}"
        )

    return "Unknown command. Send /help to see available commands."


def handle_update(
    update: dict[str, Any],
    *,
    allowed_chat_id: str,
    state_dir: Path,
    send_reply: Callable[[str, str], bool],
    service_probe: Callable[[tuple[str, ...]], dict[str, str]] | None = None,
    metrics_probe: Callable[[], dict[str, float]] | None = None,
) -> bool:
    """Process one Telegram Update dict. Strictly enforces ``allowed_chat_id`` ACL."""
    msg = update.get("message") or update.get("edited_message")
    if not isinstance(msg, dict):
        return False
    chat = msg.get("chat") or {}
    chat_id = str(chat.get("id", "")).strip()
    if not chat_id or chat_id != str(allowed_chat_id).strip():
        logger.warning("Ignored unauthorized Telegram message from chat_id=%r", chat_id)
        return False
    text = str(msg.get("text") or "").strip()
    if not text.startswith("/"):
        return False
    reply = build_command_reply(
        text,
        state_dir=state_dir,
        service_probe=service_probe,
        metrics_probe=metrics_probe,
    )
    return bool(send_reply(chat_id, reply))


def _tg_call(token: str, method: str, params: dict[str, Any], timeout: float = 35.0) -> dict[str, Any]:
    data = urllib.parse.urlencode(params).encode("utf-8")
    req = urllib.request.Request(f"https://api.telegram.org/bot{token}/{method}", data=data, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_polling_loop(
    *,
    token: str,
    allowed_chat_id: str,
    state_dir: Path,
    poll_timeout_sec: int = 25,
) -> None:
    stop = False

    def _handle_sig(_sig: int, _frame: Any) -> None:
        nonlocal stop
        stop = True

    signal.signal(signal.SIGTERM, _handle_sig)
    signal.signal(signal.SIGINT, _handle_sig)

    def send_reply(chat_id: str, html_text: str) -> bool:
        try:
            res = _tg_call(
                token,
                "sendMessage",
                {
                    "chat_id": chat_id,
                    "text": html_text,
                    "parse_mode": "HTML",
                    "disable_web_page_preview": "true",
                },
                timeout=12.0,
            )
            return bool(res.get("ok"))
        except Exception as exc:
            logger.warning("Failed to send reply: %s", exc)
            return False

    try:
        _tg_call(
            token,
            "setMyCommands",
            {
                "commands": json.dumps([
                    {"command": "portfolio", "description": "Live V4 47-pair equity, PnL & risk"},
                    {"command": "positions", "description": "Top Longs, Shorts & Carry coins"},
                    {"command": "ml", "description": "Live L2 orderbook ML signals (MacBook 23d)"},
                    {"command": "drift", "description": "Live median-KS covariate-shift health"},
                    {"command": "oi", "description": "47-pair Open Interest & L/S crowding"},
                    {"command": "ledger", "description": "Last 6 closed 4h bars"},
                    {"command": "status", "description": "VPS services & HFT ingestor health"},
                    {"command": "help", "description": "Commands & terminal links"},
                ])
            },
            timeout=10.0,
        )
    except Exception as exc:
        logger.warning("setMyCommands failed (non-fatal): %s", exc)

    offset = 0
    logger.info("NeuCast Telegram control bot started (ACL locked to configured chat_id)")
    while not stop:
        try:
            res = _tg_call(
                token,
                "getUpdates",
                {"offset": offset, "timeout": poll_timeout_sec, "allowed_updates": '["message"]'},
                timeout=poll_timeout_sec + 10.0,
            )
            for upd in res.get("result", []):
                uid = int(upd.get("update_id", 0))
                if uid >= offset:
                    offset = uid + 1
                handle_update(
                    upd,
                    allowed_chat_id=allowed_chat_id,
                    state_dir=state_dir,
                    send_reply=send_reply,
                )
        except Exception as exc:
            logger.warning("Polling error (retrying in 5s): %s", exc)
            time.sleep(5.0)
    logger.info("NeuCast Telegram control bot stopped cleanly")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="NeuCast Interactive Telegram Control Bot")
    parser.add_argument("--state-dir", type=Path, default=DEFAULT_STATE_DIR)
    args = parser.parse_args()

    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if not token or not chat_id:
        raise SystemExit("Both TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID must be configured")

    run_polling_loop(token=token, allowed_chat_id=chat_id, state_dir=args.state_dir)


if __name__ == "__main__":
    main()
