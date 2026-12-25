#!/usr/bin/env bash
# One-command MacBook ML Retrain & Atomic Weight Ship to Tokyo VPS.
# Trains BOTH:
#   1) 9 HFT L2 Microstructure Bundles (BTC/ETH/BNB x 1m/5m/15m) from Tokyo 1s Postgres
#   2) 27 Global Multi-Asset Daily Bundles (Stocks/ETFs/Gold/Bonds/Crypto)
# Ships verified pickle-free (.cbm + JSON + SHA-256) weights to /opt/neucast/weights/
set -euo pipefail

VPS_HOST="${VPS_HOST:-root@69.8.143.35}"
VPS_PORT="${VPS_PORT:-3178}"
STAMP="$(date -u +%Y%m%d_%H%M)"
EXPORT_DIR="/Users/stailfx/Desktop/unik/Диплом/artifacts/exports"
HFT_OUT="/Users/stailfx/Desktop/unik/Диплом/artifacts/weights/highfreq_live"
DAILY_OUT="/Users/stailfx/Desktop/unik/Диплом/artifacts/weights/daily_live"
CSV_GZ="${EXPORT_DIR}/tokyo_ofi_1s_${STAMP}.csv.gz"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
mkdir -p "${EXPORT_DIR}" "${HFT_OUT}" "${DAILY_OUT}"

echo "[1/4] Streaming clean 1s L2 corpus from Tokyo VPS (${VPS_HOST}:${VPS_PORT})..."
ssh -p "${VPS_PORT}" "${VPS_HOST}" \
  "docker exec neucast-postgres psql -U neucast -d neucast -c \"\copy (SELECT extract(epoch FROM ts)::bigint AS ts_sec, symbol, ofi, microprice, depth_imb, spread_bps, trade_imb, vpin, n_updates FROM highfreq_ofi_1s WHERE microprice > 0 AND n_updates > 0 ORDER BY ts) TO STDOUT WITH CSV HEADER\" | gzip -1" \
  > "${CSV_GZ}"

echo "[2/4] Training & calibrating 9 HFT L2 bundles locally on MacBook..."
PYTHONPATH=. python3 -B tools/train_mac_hft_bundles.py \
  --csv-gz "${CSV_GZ}" \
  --weights-out "${HFT_OUT}" \
  --version "${STAMP}_mac"

echo "[3/4] Training & calibrating 27 Global Daily bundles locally on MacBook..."
PYTHONPATH=. python3 -B tools/train_mac_daily_bundles.py \
  --weights-out "${DAILY_OUT}" \
  --version "${STAMP}_daily"

echo "[4/4] Shipping verified HFT + Daily weights (.cbm + JSON + SHA-256) to Tokyo VPS..."
COPYFILE_DISABLE=1 tar --no-xattrs -C "$(dirname "${HFT_OUT}")" -czf - highfreq_live daily_live | \
  ssh -p "${VPS_PORT}" "${VPS_HOST}" "mkdir -p /opt/neucast/weights && tar -C /opt/neucast/weights -xzf - && chown -R stailfx:stailfx /opt/neucast/weights && systemctl start neucast-ml-live.service"

echo "Done! Live Quant Terminal refreshed at https://grafana.neucast.ru/portfolio/"
