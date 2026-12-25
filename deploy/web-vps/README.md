# NeuCast Web/ML Plane — Separate EU VPS Deploy Kit

Разделённая продакшн-архитектура из двух серверов:
- **Tokyo VPS (`69.8.143.35`, `grafana.neucast.ru`)** — Data & Execution Plane:
  1s Binance Spot + USDM Futures L2 WebSocket ingest, 4h SIM-ONLY Portfolio V4 paper-trader (47 пар), Telegram-бот управления, Prometheus + Grafana.
- **EU Web/ML VPS (`neucast.ru`, `www.neucast.ru`)** — Web & Daily ML Plane:
  основной сайт, FastAPI Daily прогнозирование (CatBoost + XGBoost + LightGBM + TCN), Celery/Redis, статический Next.js UI (`/v2/`) и прозрачный read-only прокси `/portfolio/` на живой Tokyo Portfolio V4.

---

## Рекомендуемые характеристики EU VPS
- **Оптимально (полный ML-стек с TensorFlow TCN + Celery):** `4 vCPU / 8 GB RAM / 60+ GB SSD`, Ubuntu 24.04 LTS (Финляндия / Германия / Нидерланды).
- **Минимум (только GBDT без тяжёлых одновременных задач):** `2 vCPU / 4 GB RAM / 40 GB SSD` (`CELERY_CONCURRENCY=1`).

---

## Запуск за 3 минуты

### 1. Настройте DNS-записи домена `neucast.ru`
- `A` запись `neucast.ru` → `<IP_НОВОГО_EU_VPS>`
- `A` запись `www.neucast.ru` → `<IP_НОВОГО_EU_VPS>`
- `A` запись `grafana.neucast.ru` → **оставить на `69.8.143.35` (Tokyo VPS)**!

### 2. Запустите one-click установщик на новом EU VPS (от `root`)
```bash
curl -fsSL https://raw.githubusercontent.com/StailFX/NeuCast/main/deploy/web-vps/install_web_vps.sh -o install_web_vps.sh
DOMAIN=neucast.ru EMAIL=your@email.com bash install_web_vps.sh
```
Скрипт автоматически:
1. Создаст `2 GB` swap-файл.
2. Установит Docker, Nginx, Certbot и закроет UFW (оставит только `22, 80, 443`).
3. Склонирует `NeuCast`, сгенерирует случайные пароли в `/opt/neucast/.env.web` (`chmod 600`).
4. Поднимет `postgres + redis + app + celery` через `deploy/web-vps/docker-compose.web.yml`.
5. Настроит Nginx (включая `/portfolio/` → Tokyo V4 и rate limits) и выпустит HTTPS-сертификат Let's Encrypt.

### 3. Залейте статический Next.js UI (с Mac, Node.js на сервере не нужен)
```bash
cd frontend && npm ci && npm run build
rsync -avz --delete out/ root@<IP_НОВОГО_EU_VPS>:/var/www/neucast-frontend/
```

---

## Проверка после запуска
- `https://neucast.ru/` — основной веб-сервис Daily Forecasting
- `https://neucast.ru/v2/` — статический Next.js UI
- `https://neucast.ru/portfolio/` — живой 47-парный Portfolio V4 (проксируется с Tokyo VPS)
- `https://grafana.neucast.ru/` — Grafana и мониторинг Tokyo Data Plane
