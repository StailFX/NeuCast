#!/usr/bin/env bash
# One-command MacBook ML Retrain & Atomic Weight Ship to Tokyo VPS.
# Pulls latest 1s L2 corpus from Tokyo Postgres -> trains portable pickle-free
# (.cbm + JSON + SHA-256) bundles locally on MacBook -> ships verified weights
# to /opt/neucast/weights/highfreq_live/ -> triggers immediate live inference.
set -euo pipefail

VPS_HOST="${VPS_HOST:-root@69.8.143.35}"
VPS_PORT="${VPS_PORT:-3178}"
STAMP="$(date -u +%Y%m%d_%H%M)"
EXPORT_DIR="/Users/stailfx/Desktop/unik/Диплом/artifacts/exports"
WEIGHTS_OUT="/Users/stailfx/Desktop/unik/Диплом/artifacts/weights/highfreq_live"
CSV_GZ="${EXPORT_DIR}/tokyo_ofi_1s_${STAMP}.csv.gz"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
mkdir -p "${EXPORT_DIR}" "${WEIGHTS_OUT}"

echo "[1/3] Streaming clean 1s L2 corpus from Tokyo VPS (${VPS_HOST}:${VPS_PORT})..."
ssh -p "${VPS_PORT}" "${VPS_HOST}" \
  "docker exec neucast-postgres psql -U neucast -d neucast -c \"\copy (SELECT extract(epoch FROM ts)::bigint AS ts_sec, symbol, ofi, microprice, depth_imb, spread_bps, trade_imb, vpin, n_updates FROM highfreq_ofi_1s WHERE microprice > 0 AND n_updates > 0 ORDER BY ts) TO STDOUT WITH CSV HEADER\" | gzip -1" \
  > "${CSV_GZ}"

echo "[2/3] Training & calibrating portable HFT bundles locally on MacBook..."
PYTHONPATH=. python3 -B tools/train_mac_hft_bundles.py \
  --csv-gz "${CSV_GZ}" \
  --weights-out "${WEIGHTS_OUT}" \
  --version "${STAMP}_mac"

echo "[3/3] Shipping verified weights (.cbm + JSON + SHA-256) to Tokyo VPS..."
ssh -p "${VPS_PORT}" "${VPS_HOST}" "mkdir -p /opt/neucast/weights/highfreq_live"
scp -r -P "${VPS_PORT}" "${WEIGHTS_OUT}"/* "${VPS_HOST}:/opt/neucast/weights/highfreq_live/"
for slot in BTCUSDT_1m ETHUSDT_1m BNBUSDT_1m BTCUSDT_5m ETHUSDT_5m BNBUSDT_5m BTCUSDT_15m ETHUSDT_15m BNBUSDT_15m; do
  if [[ -f "${WEIGHTS_OUT}/${slot}/.active.json" ]]; then
    scp -P "${VPS_PORT}" "${WEIGHTS_OUT}/${slot}/.active.json" "${VPS_HOST}:/opt/neucast/weights/highfreq_live/${slot}/.active.json"
  fi
done
ssh -p "${VPS_PORT}" "${VPS_HOST}" "chown -R stailfx:stailfx /opt/neucast/weights/highfreq_live && systemctl start neucast-ml-live.service"
echo "Done! Live signals refreshed at https://grafana.neucast.ru/portfolio/api/ml"
