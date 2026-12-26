#!/usr/bin/env bash
# Toggle Tokyo VPS between:
#   autopilot — 6-Month Silent Data Collection (~75 MB RAM: pauses Web UI, Bot & 2m ML timer;
#               keeps 4h Portfolio V4 forward track-record + 15m 47-pair OI + 1s Spot/Futures + DB rotation)
#   full-ui   — Thesis Defense / Live Demo Mode (wakes up 4-Tab Quant Terminal, Interactive TG Bot & 2m Live ML)
#   status    — Show live RAM, Swap, Disk, DB sizes, and systemd unit states
set -euo pipefail

VPS_HOST="${VPS_HOST:-root@69.8.143.35}"
VPS_PORT="${VPS_PORT:-3178}"
MODE="${1:-status}"

case "${MODE}" in
  autopilot)
    echo "Switching Tokyo VPS to 6-Month Silent Autopilot (~75 MB RAM)..."
    ssh -p "${VPS_PORT}" "${VPS_HOST}" "
      systemctl disable --now neucast-portfolio-web.service neucast-portfolio-bot.service neucast-ml-live.timer 2>/dev/null || true
      systemctl stop neucast-ml-live.service 2>/dev/null || true
      rm -f /var/lib/node_exporter/textfile_collector/neucast_ml_live.prom
      systemctl enable --now neucast-highfreq.service neucast-futures-ingest.service neucast-portfolio-paper.timer neucast-oi-collector.timer neucast-db-retention.timer neucast-arena-intraday.timer neucast-arena-daily.timer
    "
    echo "Autopilot enabled. Run '$0 full-ui' anytime before defense to wake up Web UI + Telegram Bot + Live ML."
    ;;
  full-ui)
    echo "Waking up full 5-Tab Quant Terminal + Interactive Telegram Bot + 2m Live ML on Tokyo VPS..."
    ssh -p "${VPS_PORT}" "${VPS_HOST}" "
      systemctl enable --now neucast-highfreq.service neucast-futures-ingest.service neucast-portfolio-paper.timer neucast-oi-collector.timer neucast-db-retention.timer neucast-arena-intraday.timer neucast-arena-daily.timer
      systemctl start neucast-ml-live.service
      systemctl enable --now neucast-ml-live.timer neucast-portfolio-web.service neucast-portfolio-bot.service
    "
    echo "Full UI active at https://grafana.neucast.ru/portfolio/"
    ;;
  status)
    ;;
  *)
    echo "Usage: $0 {autopilot|full-ui|status}" >&2
    exit 1
    ;;
esac

ssh -p "${VPS_PORT}" "${VPS_HOST}" "
  echo '=== RAM & SWAP ==='
  free -h
  echo '=== DISK & POSTGRES TABLES ==='
  df -h /
  docker exec neucast-postgres psql -U neucast -d neucast -c \"SELECT relname AS table, pg_size_pretty(pg_total_relation_size(relid)) AS size FROM pg_catalog.pg_statio_user_tables ORDER BY pg_total_relation_size(relid) DESC LIMIT 5;\"
  echo '=== SYSTEMD UNITS ==='
  for u in neucast-highfreq.service neucast-futures-ingest.service neucast-portfolio-paper.timer neucast-oi-collector.timer neucast-db-retention.timer neucast-portfolio-web.service neucast-portfolio-bot.service neucast-ml-live.timer; do
    printf '  %-34s %s\n' \"\$u\" \"\$(systemctl is-active \$u 2>/dev/null || true)\"
  done
"
