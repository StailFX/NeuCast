"""Telegram-based process monitor for the VPS training run.

Watches the three tmux-windowed scripts (Optuna × N workers, Bootstrap,
HFT 60m × 3 symbols) and sends a Telegram message when:

  • a watched process dies (was running last tick, gone this tick)
  • a watched process exits with success markers in the log
  • optional periodic heartbeat (default every 30 min)

Designed to be cheap (one Telegram round-trip per tick + a few ps reads)
and robust — runs in its own tmux window, independent of the workers
it watches, so a worker crash never silences the alerter.

Environment
-----------

  • ``MONITOR_BOT_TOKEN``  — Telegram bot HTTP API token
  • ``MONITOR_CHAT_ID``    — chat id to send alerts to (integer as str)
  • ``MONITOR_INTERVAL``   — poll interval seconds (default 30)
  • ``MONITOR_HEARTBEAT``  — heartbeat interval seconds (default 1800)

CLI
---

::

    python -m tools.process_monitor \\
        --patterns "optuna_search_tcn,bootstrap_full_27,pretrain"

The script identifies a "process" by a python-cmdline substring match
plus optional symbol argv. On first tick it inventories all matching
PIDs, then on each subsequent tick checks which still live.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen, Request

logger = logging.getLogger("process_monitor")

# ─── Watched-process catalog ─────────────────────────────────────
#
# Each entry: (display_label, cmd-substring, optional success_marker
# in log file).  When a matching python process exists in `ps`, we
# track it; when it disappears, we send an alert. If success_marker
# is present in the named log file at exit time, the alert is "✅
# finished" instead of "🔴 died".

WATCHED = [
    # (label, cmd-substring, log-file path, success-marker regex)
    (
        "optuna_search_tcn",
        "tools.optuna_search_tcn",
        "tools/optuna_studies/run.log",
        r"Best params written to|Top-10 trials",
    ),
    (
        "bootstrap_full_27",
        "tools.bootstrap_full_27",
        "docs/diploma/experiments/bootstrap.log",
        r"Сводка по классам с бутстрэп|wrote.*\.json",
    ),
    (
        "hft_pretrain_btc",
        "app.highfreq.pretrain.*btcusdt",
        "weights/highfreq/60m_train.log",
        r"BTCUSDT.*✓|wrote weights/highfreq/btcusdt_60m\.cbm",
    ),
    (
        "hft_pretrain_eth",
        "app.highfreq.pretrain.*ethusdt",
        "weights/highfreq/ethusdt_60m_train.log",
        r"ETHUSDT.*✓|wrote weights/highfreq/ethusdt_60m\.cbm",
    ),
    (
        "hft_pretrain_bnb",
        "app.highfreq.pretrain.*bnbusdt",
        "weights/highfreq/bnbusdt_60m_train.log",
        r"BNBUSDT.*✓|wrote weights/highfreq/bnbusdt_60m\.cbm",
    ),
]


# ─── Telegram helpers ────────────────────────────────────────────


def send_telegram(token: str, chat_id: str, text: str) -> bool:
    """POST a message to Telegram Bot API. Returns success bool."""
    if not token or not chat_id:
        return False
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    body = urlencode({
        "chat_id": chat_id,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": "true",
    }).encode("utf-8")
    try:
        with urlopen(Request(url, data=body), timeout=10) as r:
            return r.status == 200
    except Exception as exc:
        logger.warning("telegram send failed: %s", exc)
        return False


# ─── Process snapshot ────────────────────────────────────────────


def ps_snapshot() -> list[dict]:
    """Run ``ps`` once, return rich dict per python process.

    Each row: {pid, etime_seconds, pcpu, pmem, cmd}.
    """
    cmd = ["ps", "-eo", "pid=,etime=,pcpu=,pmem=,cmd="]
    try:
        out = subprocess.check_output(cmd, text=True, timeout=5)
    except Exception as exc:
        logger.warning("ps failed: %s", exc)
        return []
    rows = []
    for line in out.splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split(None, 4)
        if len(parts) < 5:
            continue
        pid, etime, pcpu, pmem, cmdline = parts
        # Only python processes are interesting.
        if "python" not in cmdline:
            continue
        rows.append({
            "pid": int(pid),
            "etime": etime,
            "etime_seconds": _parse_etime(etime),
            "pcpu": float(pcpu),
            "pmem": float(pmem),
            "cmd": cmdline,
        })
    return rows


def _parse_etime(s: str) -> int:
    """Parse `ps` etime format → seconds.

    Accepts ``MM:SS``, ``HH:MM:SS``, or ``D-HH:MM:SS`` forms.
    """
    days = 0
    if "-" in s:
        days, s = s.split("-", 1)
        days = int(days)
    parts = s.split(":")
    parts = [int(x) for x in parts]
    while len(parts) < 3:
        parts.insert(0, 0)
    h, m, sec = parts
    return days * 86400 + h * 3600 + m * 60 + sec


def match_watched(
    rows: list[dict], pattern: str,
) -> list[dict]:
    """Filter ps rows where cmdline matches the pattern substring."""
    rgx = re.compile(pattern, re.IGNORECASE)
    return [r for r in rows if rgx.search(r["cmd"])]


# ─── Log tail / success-marker check ─────────────────────────────


def tail_log(path: str, n: int = 5) -> str:
    """Return last ``n`` lines of a log file, or '' if absent."""
    p = Path(path)
    if not p.exists():
        return ""
    try:
        with p.open("r", encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
        return "".join(lines[-n:]).strip()
    except Exception:
        return ""


def log_has_marker(path: str, marker_rgx: str) -> bool:
    """Check if the log file contains a success-marker regex (anywhere)."""
    if not marker_rgx:
        return False
    p = Path(path)
    if not p.exists():
        return False
    try:
        rgx = re.compile(marker_rgx)
        with p.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if rgx.search(line):
                    return True
    except Exception:
        return False
    return False


# ─── Disk usage of result artefacts ──────────────────────────────


def artifact_summary() -> str:
    """Brief multiline overview of what's been produced so far."""
    items = []
    for path, label in [
        ("tools/optuna_studies/tcn.db", "Optuna study"),
        ("tools/optuna_studies/best_params.json", "best params"),
        ("docs/diploma/experiments/robustness_full_27.json", "robustness JSON"),
        ("weights/highfreq/btcusdt_60m.cbm", "BTC 60m .cbm"),
        ("weights/highfreq/ethusdt_60m.cbm", "ETH 60m .cbm"),
        ("weights/highfreq/bnbusdt_60m.cbm", "BNB 60m .cbm"),
    ]:
        p = Path(path)
        if p.exists():
            sz_kb = p.stat().st_size // 1024
            items.append(f"  • {label}: {sz_kb} KB")
        else:
            items.append(f"  • {label}: —")
    return "\n".join(items)


def system_load() -> str:
    """One-line system load summary."""
    try:
        with open("/proc/loadavg") as f:
            la = f.read().split()[:3]
        with open("/proc/meminfo") as f:
            mem = {}
            for line in f:
                k, v = line.split(":", 1)
                mem[k] = int(v.strip().split()[0])  # KB
        total_g = mem["MemTotal"] / 1024 / 1024
        avail_g = mem["MemAvailable"] / 1024 / 1024
        return f"load {la[0]}/{la[1]}/{la[2]}, RAM {total_g - avail_g:.1f}/{total_g:.0f} GB"
    except Exception:
        return "load ?"


# ─── State machine ───────────────────────────────────────────────


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bot-token",
                   default=os.environ.get("MONITOR_BOT_TOKEN", ""))
    p.add_argument("--chat-id",
                   default=os.environ.get("MONITOR_CHAT_ID", ""))
    p.add_argument("--interval", type=int,
                   default=int(os.environ.get("MONITOR_INTERVAL", "30")))
    p.add_argument("--heartbeat", type=int,
                   default=int(os.environ.get("MONITOR_HEARTBEAT", "1800")))
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)

    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stdout,
    )

    if not args.bot_token or not args.chat_id:
        logger.error("MONITOR_BOT_TOKEN + MONITOR_CHAT_ID required "
                     "(via env or CLI flags)")
        return 2

    logger.info("starting monitor: poll=%ds, heartbeat=%ds, %d watched",
                args.interval, args.heartbeat, len(WATCHED))

    # ── Greeting message ──
    send_telegram(
        args.bot_token, args.chat_id,
        f"🟢 <b>NeuCast VPS monitor armed</b>\n"
        f"watching {len(WATCHED)} processes, poll {args.interval}s, "
        f"heartbeat {args.heartbeat // 60}min\n"
        f"\n"
        f"<i>Now:</i> {system_load()}\n"
        f"\n"
        f"<i>Artifacts so far:</i>\n{artifact_summary()}",
    )

    # ── State ──
    last_alive: dict[str, dict] = {}    # label → last-seen ps row
    notified_finished: set[str] = set()  # labels we've already sent "finished" for
    last_heartbeat = time.time()
    iter_count = 0

    while True:
        iter_count += 1
        rows = ps_snapshot()

        for (label, pattern, log_path, success_marker) in WATCHED:
            matched = match_watched(rows, pattern)
            was_alive = label in last_alive

            if matched:
                # Track the longest-running match (skip short-lived spawns).
                row = max(matched, key=lambda r: r["etime_seconds"])
                last_alive[label] = row

            elif was_alive:
                # Was alive last tick, now gone — alert and clear.
                prev = last_alive.pop(label)
                etime_h = prev["etime_seconds"] / 3600
                tail = tail_log(log_path, n=3)
                if success_marker and log_has_marker(log_path, success_marker):
                    if label not in notified_finished:
                        send_telegram(
                            args.bot_token, args.chat_id,
                            f"✅ <b>{label}</b> finished cleanly\n"
                            f"<i>ran {etime_h:.1f}h, PID {prev['pid']}</i>\n"
                            f"\n"
                            f"<i>Last log lines:</i>\n<pre>{tail or '(empty)'}</pre>\n"
                            f"\n"
                            f"<i>Artifacts:</i>\n{artifact_summary()}",
                        )
                        notified_finished.add(label)
                else:
                    send_telegram(
                        args.bot_token, args.chat_id,
                        f"🔴 <b>{label}</b> died unexpectedly\n"
                        f"<i>was running {etime_h:.1f}h, PID {prev['pid']}</i>\n"
                        f"\n"
                        f"<i>Last log lines:</i>\n<pre>{tail or '(empty)'}</pre>\n"
                        f"\n"
                        f"<i>System now:</i> {system_load()}",
                    )

        # ── Heartbeat ──
        if time.time() - last_heartbeat >= args.heartbeat:
            alive_now = sorted(last_alive.keys())
            done = sorted(notified_finished)
            send_telegram(
                args.bot_token, args.chat_id,
                f"📊 <b>Heartbeat</b> (iter {iter_count})\n"
                f"<i>Still running ({len(alive_now)}):</i> "
                f"{', '.join(alive_now) or 'none'}\n"
                f"<i>Finished ({len(done)}):</i> "
                f"{', '.join(done) or 'none'}\n"
                f"\n"
                f"<i>{system_load()}</i>\n"
                f"\n"
                f"<i>Artifacts:</i>\n{artifact_summary()}",
            )
            last_heartbeat = time.time()

        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
