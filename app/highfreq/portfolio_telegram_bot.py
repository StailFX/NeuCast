"""Interactive Telegram control & status bot for NeuCast (SIM-ONLY, ACL-locked).

Uses ONLY Python stdlib (``urllib.request``) for Telegram ``getUpdates``
long-polling. Strictly restricted to the authorized ``TELEGRAM_CHAT_ID``.

Supported commands:
  /start, /help      — Command list & links to live 4-Tab Quant Terminal and Grafana
  /portfolio         — Live V4 47-pair equity, PnL, funding, drawdown, leverage, beta
  /positions         — Top Longs, Top Shorts, and active Delta-Neutral Carry coins
  /ledger            — Last 6 closed 4h bars (24h history)
  /ml                — Live MacBook-trained 23d HFT orderbook ML + P(Y|X) scoreboard
  /drift             — Live 3-hour median_ks covariate-shift monitor P(X)
  /oi                — Top Open Interest & Long/Short / Taker crowding across 47 pairs
  /squeezes          — 7-day OI Z-Score & Long/Short Squeeze Risk alerts
  /forecast [TICKER] — Live 30-day Split-Conformal + Meta-Labeled forecast (27 global assets)
  /futures, /leverage — High-Leverage Perpetual Futures League (SIM-ONLY)
  /status            — VPS services health, HFT ingestor frame/reconnect metrics & freshness
"""
from __future__ import annotations

import argparse
import html as html_lib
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

from app.highfreq.portable_daily_bundle import DAILY_27_ASSETS, forecast_daily_live
from app.highfreq.portfolio_live_runner import (
    _fmt_signed_pct,
    _fmt_signed_usd,
    _format_msk_4h_window,
    _format_msk_ts,
    format_telegram_report,
    load_arena_horizons_summary,
    load_paper_state,
    load_v52_live_summary,
)

logger = logging.getLogger("neucast.portfolio_bot")

DEFAULT_STATE_DIR = Path(os.environ.get("NEUCAST_PORTFOLIO_STATE_DIR", "/var/lib/neucast-portfolio-paper"))
DEFAULT_DAILY_WEIGHTS_DIR = Path(os.environ.get("NEUCAST_DAILY_WEIGHTS_DIR", "/opt/neucast/weights/daily_live"))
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
    daily_weights_dir: Path | None = None,
    service_probe: Callable[[tuple[str, ...]], dict[str, str]] | None = None,
    metrics_probe: Callable[[], dict[str, float]] | None = None,
    daily_forecaster: Callable[[str], dict[str, Any]] | None = None,
) -> str:
    """Render an HTML Telegram response for an authorized command."""
    parts = command.strip().split()
    cmd = parts[0].split("@")[0].lower() if parts else "/help"
    arg = parts[1].strip().upper() if len(parts) > 1 else ""
    ddir = daily_weights_dir or DEFAULT_DAILY_WEIGHTS_DIR

    if cmd in ("/start", "/help"):
        return (
            "🤖 <b>Бот управления NeuCast (симуляция)</b>\n\n"
            "/portfolio — баланс, прибыль и риск главного 4ч портфеля\n"
            "/positions — открытые ставки на рост, падение и фандинг\n"
            "/ledger — история последних 6 свечей (за 24 часа)\n"
            "/arena — сводка по всем таймфреймам (1м–1д) и 4ч Турбо\n"
            "/futures — фьючерсы с плечом и открытые сделки\n"
            "/forecast AAPL — прогноз на 30 дней (27 акций, крипты и сырья)\n"
            "/squeezes — риск сквизов по рынку\n"
            "/oi — где сейчас больше всего открытого интереса\n"
            "/ml — сигналы и точность моделей стакана\n"
            "/drift — проверка, не изменился ли характер рынка\n"
            "/status — здоровье сервера и сервисов в Токио\n\n"
            f"📊 <a href=\"{html_lib.escape(DASHBOARD_URL)}\">Открыть веб-терминал</a> · "
            f"<a href=\"{html_lib.escape(GRAFANA_URL)}\">Открыть Grafana</a>"
        )

    if cmd == "/arena":
        from app.highfreq.multi_horizon_arena import (
            build_unified_arena_snapshot,
            format_arena_telegram_digest,
            load_arena_state,
        )

        ar_st = load_arena_state(state_dir / "arena")
        snap = build_unified_arena_snapshot(ar_st, paper_root=state_dir)
        return format_arena_telegram_digest(snap)

    if cmd in ("/futures", "/leverage"):
        from app.highfreq.high_leverage_futures import (
            build_high_leverage_summary,
            format_high_leverage_telegram_report,
        )

        summary = build_high_leverage_summary(state_dir / "arena", state_dir)
        return format_high_leverage_telegram_report(summary)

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
        return (
            format_telegram_report(
                state,
                last_entry,
                arena_horizons=load_arena_horizons_summary(state_dir),
                v52_summary=load_v52_live_summary(state_dir),
            )
            + f"\n\n📊 <a href=\"{html_lib.escape(DASHBOARD_URL)}\">Открыть веб-терминал</a>"
        )

    if cmd == "/positions":
        cap = state.equity_retail_usd
        longs = sorted([(s, v) for s, v in state.w_perp.items() if v > 0.002], key=lambda kv: -kv[1])[:8]
        shorts = sorted([(s, v) for s, v in state.w_perp.items() if v < -0.002], key=lambda kv: kv[1])[:8]
        carries = sorted([(s, v) for s, v in state.w_carry.items() if v > 0.001], key=lambda kv: -kv[1])

        def fmt_side(rows: list[tuple[str, float]]) -> str:
            if not rows:
                return "  • нет открытых"
            return "\n".join(
                f"  • <b>{html_lib.escape(s[:-4])}</b>: {_fmt_signed_pct(v * 100.0, 1)} ({_fmt_signed_usd(v * cap)})"
                for s, v in rows
            )

        return (
            f"📋 <b>Активные позиции портфеля NeuCast</b>\n"
            f"📅 {_format_msk_ts(state.last_bar_ts)}\n\n"
            f"📈 <b>Ставки на рост (фьючерсы):</b>\n{fmt_side(longs)}\n\n"
            f"📉 <b>Ставки на падение (фьючерсы):</b>\n{fmt_side(shorts)}\n\n"
            f"💵 <b>Арбитраж фандинга (+спот / −фьючерс, {len(carries)}):</b>\n{fmt_side(carries)}"
        )

    if cmd == "/ledger":
        if not ledger:
            return "📜 <b>История портфеля:</b> закрытых 4ч свечей пока нет."
        lines = ["📜 <b>Последние 6 свечей портфеля (24ч · обычный тариф)</b>"]
        for r in reversed(ledger):
            net_bps = float(r.get("net_retail_bps", 0.0))
            fund_bps = float(r.get("funding_ret_bps", 0.0))
            eq = float(r.get("equity_retail_usd", 10_000.0))
            denom = 1.0 + net_bps / 10_000.0
            prev_eq = eq / denom if denom > 0 else eq
            bar_usd = eq - prev_eq
            fund_usd = prev_eq * (fund_bps / 10_000.0)
            dot = "🟢" if bar_usd > 0.05 else ("🔴" if bar_usd < -0.05 else "⚪️")
            lines.append(
                f"{dot} <b>{_format_msk_4h_window(r.get('bar_ts'))}</b>: "
                f"<b>{_fmt_signed_usd(bar_usd)}</b> ({_fmt_signed_pct(net_bps / 100.0)}) · "
                f"фандинг {_fmt_signed_usd(fund_usd)} → <b>${eq:,.2f}</b>"
            )
        return "\n".join(lines)

    if cmd == "/ml":
        sigs = ml_state.get("signals") or []
        if not sigs:
            return "🧠 <b>Модели стакана NeuCast:</b> идёт первичный сбор данных."
        sb = ml_state.get("live_scoreboard") or {}
        agg_acc = f"{sb['aggregate_live_acc_pct']:.1f}%" if sb.get("aggregate_live_acc_pct") is not None else "копится статистика"
        sig_ru = {"LONG": "Рост", "SHORT": "Падение", "FLAT": "Ждём"}
        lines = [
            "🧠 <b>Сигналы моделей стакана NeuCast</b>",
            f"📅 Обновлено: {_format_msk_ts(ml_state.get('updated_at_utc'))}",
            f"🎯 Живая точность: <b>{agg_acc}</b> (проверено: {sb.get('total_settled', 0)}, в работе: {sb.get('total_pending', 0)})\n",
        ]
        for s in sigs:
            if s.get("bar_minutes") not in (1, 5):
                continue
            lsb = s.get("live_scoreboard") or {}
            l_str = f" · точность {lsb['live_dir_acc_pct']:.0f}% ({lsb['n_directional']})" if lsb.get("live_dir_acc_pct") is not None else ""
            raw_sig = str(s.get("hysteresis_signal", "FLAT"))
            sym = html_lib.escape(str(s.get("symbol", s.get("slot", ""))).replace("USDT", ""))
            bm = int(s.get("bar_minutes", 1))
            lines.append(
                f"• <b>{sym} ({bm}м):</b> {sig_ru.get(raw_sig, html_lib.escape(raw_sig))} · "
                f"шанс роста <b>{float(s['prob_up'])*100:.1f}%</b>{l_str}"
            )
        return "\n".join(lines)

    if cmd == "/drift":
        sigs = ml_state.get("signals") or []
        if not sigs:
            return "🧭 <b>Контроль рынка NeuCast:</b> идёт первичный сбор данных."
        status_ru = {
            "OK": "🟢 Рынок в норме",
            "WARN": "🟡 Умеренный сдвиг",
            "ALERT": "🔴 Сильный сдвиг режима",
        }
        lines = ["🧭 <b>Проверка: не изменился ли характер рынка</b>"]
        for s in sigs:
            if s.get("bar_minutes") != 1:
                continue
            dr = s.get("drift") or {}
            st_text = status_ru.get(str(dr.get("status", "")), html_lib.escape(str(dr.get("status", "?"))))
            sym = html_lib.escape(str(s.get("symbol", "")).replace("USDT", ""))
            lines.append(
                f"• <b>{sym}:</b> {st_text} (индекс сдвига {float(dr.get('median_ks', 0.0)):.3f})"
            )
        return "\n".join(lines)

    if cmd == "/oi":
        top_oi = ml_state.get("oi_crowding_top") or []
        if not top_oi:
            return "📦 <b>Открытый интерес (OI):</b> ждём свежий снимок рынка."
        lines = [f"📦 <b>Крупнейший открытый интерес ({ml_state.get('oi_crowding_count', 0)} пар)</b>"]
        for r in top_oi[:10]:
            chg = float(r.get("oi_chg_24h_pct", 0.0))
            ls = float(r.get("top_ls_ratio", 1.0))
            crowd = "больше лонгов" if ls > 1.25 else ("больше шортов" if ls < 0.85 else "баланс")
            lines.append(
                f"• <b>{html_lib.escape(str(r['symbol'])[:-4])}:</b> "
                f"${float(r['open_interest_usd'])/1e6:,.1f}M ({_fmt_signed_pct(chg, 1)} за 24ч · {crowd}, L/S {ls:.2f})"
            )
        return "\n".join(lines)

    if cmd == "/squeezes":
        alerts = ml_state.get("oi_squeeze_alerts") or []
        if not alerts:
            return (
                f"🚨 <b>Радар сквизов ({ml_state.get('oi_crowding_count', 0)} пар)</b>\n"
                "🟢 Перегревов и риска массовых ликвидаций сейчас нет — рынок сбалансирован."
            )
        sq_ru = {
            "LONG_SQUEEZE_RISK": "🔴 Риск сквиза лонгов",
            "SHORT_SQUEEZE_RISK": "🟢 Риск сквиза шортов",
            "OI_SURGE": "🟡 Резкий приток позиций",
            "BULL_FLOW": "📈 Сильный приток покупок",
            "BEAR_FLOW": "📉 Сильный приток продаж",
        }
        lines = [f"🚨 <b>Предупреждения по сквизам ({len(alerts)})</b>"]
        for r in alerts[:10]:
            raw_sq = str(r.get("squeeze_status", ""))
            lines.append(
                f"• <b>{html_lib.escape(str(r['symbol'])[:-4])}:</b> {sq_ru.get(raw_sq, html_lib.escape(raw_sq))} "
                f"({_fmt_signed_pct(float(r.get('oi_chg_24h_pct', 0.0)), 1)} за 24ч)"
            )
        return "\n".join(lines)

    if cmd == "/forecast":
        tk = arg or "SPY"
        known = ", ".join(t for t, _, _ in DAILY_27_ASSETS)
        sig_ru = {"LONG": "Покупка", "SHORT": "Продажа", "FLAT": "Ждать", "HOLD": "Держать"}
        try:
            fn = daily_forecaster or (lambda t: forecast_daily_live(t, weights_root=ddir, days_ahead=30))
            fc = fn(tk)
            m = fc.get("oos_metrics") or {}
            b90 = fc["pred_end_90_interval"]
            raw_sig = str(fc.get("meta_signal", ""))
            return (
                f"🔮 <b>Прогноз NeuCast на 30 дней — {html_lib.escape(str(fc['ticker']))} ({html_lib.escape(str(fc['asset']))})</b>\n"
                f"📅 На дату: {html_lib.escape(str(fc['as_of_date']))} · Текущая цена: <b>${float(fc['last_close']):,.2f}</b>\n\n"
                f"• Завтра (1д): <b>{_fmt_signed_pct(float(fc['pred_1d_return_pct']))}</b>\n"
                f"• Цель через 30 дней: <b>${float(fc['pred_end_p50']):,.2f}</b> ({_fmt_signed_pct(float(fc['pred_end_return_pct']))})\n"
                f"• Реалистичный коридор (90%): <b>${float(b90[0]):,.2f} … ${float(b90[1]):,.2f}</b>\n"
                f"• Рекомендация: <b>{sig_ru.get(raw_sig, html_lib.escape(raw_sig))}</b> "
                f"(уверенность {fc['meta_confidence_pct']}%, доля {fc['recommended_size_pct']}%)\n"
                f"<i>Точность на истории: ошибка {m.get('mape_pct')}% · попадание в коридор {m.get('conformal_90_coverage_pct')}%</i>\n\n"
                f"<i>Пример: /forecast NVDA, /forecast BTC-USD, /forecast GC=F</i>"
            )
        except KeyError:
            return f"Неизвестный тикер <b>{html_lib.escape(tk)}</b>.\nДоступно 27 активов: <code>{html_lib.escape(known)}</code>"
        except Exception as exc:
            return f"Прогноз по <b>{html_lib.escape(tk)}</b> временно недоступен: <code>{html_lib.escape(str(exc))}</code>"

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
        unit_labels = {
            "neucast-highfreq.service": "Приём стакана Binance (спот)",
            "neucast-futures-ingest.service": "Приём фьючерсов Binance",
            "neucast-portfolio-web.service": "Веб-терминал портфеля",
            "neucast-portfolio-bot.service": "Этот Telegram-бот",
            "neucast-portfolio-paper.timer": "Таймер 4ч портфеля",
            "neucast-ml-live.timer": "Таймер моделей стакана",
            "neucast-oi-collector.timer": "Сборщик открытого интереса",
            "grafana-server.service": "Grafana (дашборды и алерты)",
            "prometheus.service": "Prometheus (метрики)",
            "nginx.service": "Веб-сервер Nginx",
        }
        svc = (service_probe or _probe_services)(units)
        met = (metrics_probe or _probe_hf_metrics)()
        all_ok = all(st == "active" for st in svc.values())
        header = "🟢 <b>Сервер NeuCast в Токио: всё работает</b>" if all_ok else "⚠️ <b>Сервер NeuCast в Токио: есть сбои</b>"
        svc_lines = "\n".join(
            f"  {'🟢' if st == 'active' else '🔴'} {unit_labels.get(u, html_lib.escape(u))}"
            + ("" if st == "active" else f" (<b>{html_lib.escape(st)}</b>)")
            for u, st in svc.items()
        )
        frames = met.get("neucast_hf_ws_frames_total")
        reconn = met.get("neucast_hf_ws_reconnects_total") or 0.0
        hf_str = (
            f"📡 Поток Binance: <b>{frames:,.0f}</b> пакетов · переподключений: <b>{reconn:.0f}</b>"
            if frames is not None
            else "📡 Поток Binance: метрики временно недоступны"
        )
        sb = ml_state.get("live_scoreboard") or {}
        return (
            f"{header}\n"
            f"📅 Последняя 4ч свеча: {_format_msk_ts(state.last_bar_ts)} (#{state.n_bars_processed})\n"
            f"🧠 Активных моделей: {ml_state.get('n_active_bundles', 0)} (проверено: {sb.get('total_settled', 0)}) · "
            f"OI-пар: {ml_state.get('oi_crowding_count', 0)}\n"
            f"{hf_str}\n\n"
            f"<b>Сервисы:</b>\n{svc_lines}"
        )

    return "Неизвестная команда. Нажми /help, чтобы увидеть список команд."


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
                    {"command": "portfolio", "description": "Баланс, прибыль и риск 4ч портфеля"},
                    {"command": "positions", "description": "Открытые ставки на рост, падение и фандинг"},
                    {"command": "ledger", "description": "История последних 6 свечей (24ч)"},
                    {"command": "arena", "description": "Сводка по всем таймфреймам и 4ч Турбо"},
                    {"command": "futures", "description": "Фьючерсы с плечом и открытые сделки"},
                    {"command": "forecast", "description": "Прогноз на 30 дней (напр. /forecast NVDA)"},
                    {"command": "squeezes", "description": "Предупреждения по сквизам"},
                    {"command": "oi", "description": "Крупнейший открытый интерес (OI)"},
                    {"command": "ml", "description": "Сигналы и точность моделей стакана"},
                    {"command": "drift", "description": "Проверка стабильности рынка"},
                    {"command": "status", "description": "Здоровье сервера и сервисов в Токио"},
                    {"command": "help", "description": "Список команд и ссылки на дашборды"},
                ], ensure_ascii=False)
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
