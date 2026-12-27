# NeuCast SIM-ONLY VPS Rollout

This rollout is for the high-leverage collector hook and validation reporting. It does not place exchange orders, enable order routing, or start a live execution service.

## Safety gates

- Deploy from branch `feature/high-leverage-sim-only-hook` after reviewing its commit.
- Require `deployment_eligibility.deployment_eligible == false` in `docs/diploma/experiments/high_leverage_futures_oos_20261227.json`.
- Do not copy `.env`, Telegram credentials, exchange credentials, model secrets, or local artifacts.
- Keep `neucast-portfolio-bot.service` and `neucast-portfolio-web.service` unchanged and disabled unless separately approved.
- The only permitted runtime action is a paper-only `neucast-arena-intraday.service` smoke tick after the code preflight.

## Local preflight

```bash
cd /opt/path/to/NeuCast
python3 -B -m ruff check --no-cache \
  app/highfreq/multi_horizon_arena.py \
  app/highfreq/high_leverage_futures.py \
  app/highfreq/portfolio_telegram_bot.py \
  app/highfreq/portfolio_web.py \
  tests/test_high_leverage_futures.py \
  tools/eval_high_leverage_futures_oos.py
PYTHONPATH=. python3 -B -m pytest -p no:cacheprovider -q tests/
python3 - <<'PY'
import json
from pathlib import Path
p = Path("docs/diploma/experiments/high_leverage_futures_oos_20261227.json")
r = json.loads(p.read_text())
assert r["deployment_eligibility"]["sim_only"] is True
assert r["deployment_eligibility"]["deployment_eligible"] is False
print("SIM-ONLY validation gate: PASS")
PY
git diff --check
```

## Transfer and backup

Replace `VPS_HOST` with the approved Tokyo host. The commands below stage files under `/tmp` first and never use `--delete`.

```bash
export VPS_HOST=root@69.8.143.35
export RELEASE_SHA="$(git rev-parse HEAD)"
export REMOTE_ROOT=/opt/neucast
export REMOTE_BACKUP="/var/backups/neucast-sim-only-${RELEASE_SHA}"

ssh "$VPS_HOST" "set -eu; mkdir -p '$REMOTE_BACKUP'; \
  tar -C '$REMOTE_ROOT' -czf '$REMOTE_BACKUP/pre-rollout.tgz' \
  app/highfreq/multi_horizon_arena.py \
  app/highfreq/high_leverage_futures.py \
  app/highfreq/portfolio_telegram_bot.py \
  app/highfreq/portfolio_web.py \
  deploy/grafana/neucast-multi-horizon-arena.json"

rsync -av --checksum \
  app/highfreq/multi_horizon_arena.py \
  app/highfreq/high_leverage_futures.py \
  app/highfreq/portfolio_telegram_bot.py \
  app/highfreq/portfolio_web.py \
  "$VPS_HOST:$REMOTE_ROOT/app/highfreq/"
rsync -av --checksum \
  deploy/grafana/neucast-multi-horizon-arena.json \
  "$VPS_HOST:$REMOTE_ROOT/deploy/grafana/"
```

## Remote smoke checks

```bash
ssh "$VPS_HOST" "set -eu; cd '$REMOTE_ROOT'; \
  test ! -e .env; \
  PYTHONPATH=. venv/bin/python -B -c 'from app.highfreq.multi_horizon_arena import advance_high_leverage_collector_hook; from app.highfreq.high_leverage_futures import load_high_leverage_state; print("SIM-ONLY imports: PASS")'; \
  PYTHONPATH=. venv/bin/python -B -m pytest -p no:cacheprovider -q tests/test_high_leverage_futures.py"
```

Do not run `systemctl enable` for the Telegram bot or web service. Do not call any order executor. If a paper-only Arena smoke tick is approved, run only:

```bash
ssh "$VPS_HOST" "sudo systemctl start neucast-arena-intraday.service"
ssh "$VPS_HOST" "sudo systemctl is-active neucast-arena-intraday.service || true; \
  sudo test -f /var/lib/node_exporter/textfile_collector/neucast_arena.prom; \
  sudo grep -q 'neucast_hl_equity_usd' /var/lib/node_exporter/textfile_collector/neucast_arena.prom"
```

## Rollback

```bash
ssh "$VPS_HOST" "set -eu; tar -C '$REMOTE_ROOT' -xzf '$REMOTE_BACKUP/pre-rollout.tgz'; \
  sudo systemctl reset-failed neucast-arena-intraday.service || true"
```

This document is a preparation artifact. No VPS command is executed by the commit workflow, and no real-order path is enabled by this rollout.
