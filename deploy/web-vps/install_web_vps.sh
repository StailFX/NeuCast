#!/usr/bin/env bash
# One-click idempotent bootstrap for NeuCast Web/ML Plane on a fresh Ubuntu/Debian EU VPS.
# Usage (as root on the new EU VPS):
#   DOMAIN=neucast.ru EMAIL=you@example.com bash install_web_vps.sh
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/StailFX/NeuCast.git}"
INSTALL_DIR="${INSTALL_DIR:-/opt/neucast}"
FRONTEND_DIR="${FRONTEND_DIR:-/var/www/neucast-frontend}"
DOMAIN="${DOMAIN:-neucast.ru}"
EMAIL="${EMAIL:-}"
ENABLE_TLS="${ENABLE_TLS:-1}"

if [[ "$(id -u)" -ne 0 ]]; then
  echo "ERROR: Please run as root (sudo bash install_web_vps.sh)" >&2
  exit 1
fi

echo "[1/7] Ensuring 2 GB swap file for safe ML burst headroom..."
if ! swapon --show | grep -q '/swapfile'; then
  fallocate -l 2G /swapfile
  chmod 600 /swapfile
  mkswap /swapfile
  swapon /swapfile
  grep -q '/swapfile' /etc/fstab || echo '/swapfile none swap sw 0 0' >> /etc/fstab
fi

echo "[2/7] Installing system packages (Docker, Nginx, Certbot, UFW)..."
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq ca-certificates curl git nginx certbot python3-certbot-nginx ufw openssl

if ! command -v docker >/dev/null 2>&1; then
  curl -fsSL https://get.docker.com | sh
  systemctl enable --now docker
fi

echo "[3/7] Configuring UFW firewall (SSH 22, HTTP 80, HTTPS 443 only)..."
ufw allow OpenSSH >/dev/null
ufw allow 'Nginx Full' >/dev/null
ufw --force enable >/dev/null

echo "[4/7] Cloning / updating NeuCast repository into ${INSTALL_DIR}..."
if [[ -d "${INSTALL_DIR}/.git" ]]; then
  git -C "${INSTALL_DIR}" pull --ff-only origin main
else
  git clone --depth 1 "${REPO_URL}" "${INSTALL_DIR}"
fi
mkdir -p "${FRONTEND_DIR}" /var/www/html

echo "[5/7] Generating .env.web secrets (idempotent — preserves existing file)..."
ENV_FILE="${INSTALL_DIR}/.env.web"
if [[ ! -f "${ENV_FILE}" ]]; then
  PG_PASS="$(openssl rand -hex 20)"
  APP_SECRET="$(openssl rand -hex 32)"
  cat > "${ENV_FILE}" <<EOF
POSTGRES_PASSWORD=${PG_PASS}
SECRET_KEY=${APP_SECRET}
USE_CELERY=1
CELERY_CONCURRENCY=2
APP_MEM_LIMIT=2g
CELERY_MEM_LIMIT=2g
TOKYO_PORTFOLIO_API=https://grafana.neucast.ru/portfolio
EOF
  chmod 600 "${ENV_FILE}"
  echo "  Created ${ENV_FILE} with generated secrets."
else
  echo "  Reusing existing ${ENV_FILE}."
fi

echo "[6/7] Building and starting Web/ML Docker stack..."
cd "${INSTALL_DIR}"
docker compose -f deploy/web-vps/docker-compose.web.yml --env-file "${ENV_FILE}" up -d --build

echo "[7/7] Installing Nginx site and optional Let's Encrypt TLS..."
cp "${INSTALL_DIR}/deploy/web-vps/nginx-neucast.conf" /etc/nginx/sites-available/neucast
ln -sf /etc/nginx/sites-available/neucast /etc/nginx/sites-enabled/neucast
rm -f /etc/nginx/sites-enabled/default
nginx -t
systemctl reload nginx

if [[ "${ENABLE_TLS}" == "1" && -n "${EMAIL}" ]]; then
  echo "  Requesting Let's Encrypt TLS certificate for ${DOMAIN} and www.${DOMAIN}..."
  certbot --nginx --non-interactive --agree-tos --redirect \
    -m "${EMAIL}" -d "${DOMAIN}" -d "www.${DOMAIN}" || \
    echo "  WARN: certbot failed (check DNS A-record points to this server's IP); HTTP is active."
else
  echo "  Skipping certbot (pass EMAIL=you@domain.com to auto-issue Let's Encrypt TLS)."
fi

echo ""
echo "=== HEALTH CHECK ==="
sleep 3
curl -fsS http://127.0.0.1:8100/health && echo " -> Local FastAPI OK" || echo "WARN: app still warming up — check: docker compose -f ${INSTALL_DIR}/deploy/web-vps/docker-compose.web.yml logs -f app"
curl -fsS https://grafana.neucast.ru/portfolio/health && echo " -> Tokyo Portfolio V4 upstream OK" || echo "WARN: Tokyo upstream unreachable"
echo "Done! Next: sync static Next.js export from Mac: cd frontend && npm run build && rsync -avz out/ root@<EU_IP>:${FRONTEND_DIR}/"
