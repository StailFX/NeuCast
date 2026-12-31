# NeuCast Human-Friendly Telegram Alerts (Grafana 13.3.2)

Provisioning configs for human-readable Russian Telegram notifications in Tokyo Grafana 13.3.2 — replacing raw `[FIRING:1]` / `Value: [ var='A' ... ]` / PromQL dumps with short, plain-language mobile alerts.

## Files

| File | Purpose |
| --- | --- |
| `neucast-telegram-templates.yaml` | Grafana `apiVersion: 1` notification template defining `neucast.telegram.message` (HTML format for Critical, Warning, and Resolved states). |
| `neucast-telegram-contact-point.template.json` | Secret-free Telegram contact point + routing policy template (`${TELEGRAM_BOT_TOKEN}` and `${TELEGRAM_CHAT_ID}` placeholders, `parse_mode: HTML`, `disable_web_page_preview: true`). |
| `neucast-tokyo-rules.json` | All 12 legacy Tokyo alert rules rewritten in plain Russian (exact UIDs, PromQL queries, thresholds, `for`, and `severity` preserved) plus 3 new Streaming V3 rules (`neucast-v3-stream`). |

## Local Validation & Preview

Before deploying to Tokyo, validate provisioning schemas and preview rendered Telegram HTML messages locally:

```bash
python3 tools/render_grafana_telegram_preview.py
python3 -m pytest -q tests/test_grafana_telegram_alerting.py tests/test_grafana_forward_dashboard.py
```

## Deploy to Tokyo Grafana 13.3.2

1. **Back up the current live files** on Tokyo:

   ```bash
   sudo mkdir -p /var/backups/grafana-alerting-$(date +%F)
   sudo cp -a /etc/grafana/provisioning/alerting/neucast-telegram.json \
              /etc/grafana/provisioning/alerting/neucast-tokyo.json \
              /var/backups/grafana-alerting-$(date +%F)/
   ```

2. **Install the notification template and rules**:

   ```bash
   sudo install -o root -g grafana -m 0640 \
     deploy/grafana/alerting/neucast-telegram-templates.yaml \
     /etc/grafana/provisioning/alerting/neucast-telegram-templates.yaml

   sudo install -o root -g grafana -m 0640 \
     deploy/grafana/alerting/neucast-tokyo-rules.json \
     /etc/grafana/provisioning/alerting/neucast-tokyo.json
   ```

3. **Render the Telegram contact point with live secrets** (never commit tokens to git):

   ```bash
   export TELEGRAM_BOT_TOKEN="$(sudo jq -r '.contactPoints[0].receivers[0].settings.bottoken' /var/backups/grafana-alerting-$(date +%F)/neucast-telegram.json)"
   export TELEGRAM_CHAT_ID="$(sudo jq -r '.contactPoints[0].receivers[0].settings.chatid' /var/backups/grafana-alerting-$(date +%F)/neucast-telegram.json)"

   envsubst '${TELEGRAM_BOT_TOKEN} ${TELEGRAM_CHAT_ID}' \
     < deploy/grafana/alerting/neucast-telegram-contact-point.template.json \
     | sudo tee /etc/grafana/provisioning/alerting/neucast-telegram.json >/dev/null
   sudo chown root:grafana /etc/grafana/provisioning/alerting/neucast-telegram.json
   sudo chmod 0640 /etc/grafana/provisioning/alerting/neucast-telegram.json
   unset TELEGRAM_BOT_TOKEN TELEGRAM_CHAT_ID
   ```

4. **Restart Grafana and verify zero provisioning errors**:

   ```bash
   sudo systemctl restart grafana-server
   sudo journalctl -u grafana-server -n 100 --no-pager | grep -iE 'alert|provision|error'
   ```

5. **Send a test notification**: in Grafana UI go to **Alerting → Contact points → NeuCast Telegram Critical → Test** and confirm the Telegram message renders cleanly with bold Russian headers and no raw HTML tags.

> **Optional warning alerts**: By default `policies.routes` preserves the existing Tokyo policy (only `severity = critical` goes to Telegram so warnings do not wake you at night). To also receive warnings, add a second route with `["severity", "=", "warning"]` pointing to `NeuCast Telegram Critical` — the template automatically formats warnings with `⚠️ Внимание в NeuCast`.

## Rollback

Removing a provisioning file alone does **not** delete already-provisioned rules or templates from Grafana Unified Alerting. To roll back cleanly:

1. Restore the previous files and remove the new template file:

   ```bash
   BACKUP_DIR=/var/backups/grafana-alerting-YYYY-MM-DD
   sudo cp -a "$BACKUP_DIR/neucast-telegram.json" /etc/grafana/provisioning/alerting/neucast-telegram.json
   sudo cp -a "$BACKUP_DIR/neucast-tokyo.json" /etc/grafana/provisioning/alerting/neucast-tokyo.json
   sudo rm -f /etc/grafana/provisioning/alerting/neucast-telegram-templates.yaml
   ```

2. Drop a temporary `apiVersion: 1` deletion file (`/etc/grafana/provisioning/alerting/neucast-rollback-delete.yaml`) so Grafana removes the 3 new V3 rules and the `neucast-telegram` template:

   ```yaml
   apiVersion: 1

   deleteRules:
     - orgId: 1
       uid: v3-stream-stalled
     - orgId: 1
       uid: v3-stream-decision-lag-high
     - orgId: 1
       uid: v3-risk-kill-switch

   deleteTemplates:
     - orgId: 1
       name: neucast-telegram
   ```

3. Restart Grafana to apply the rollback, verify clean logs, and then remove the temporary deletion file:

   ```bash
   sudo systemctl restart grafana-server
   sudo journalctl -u grafana-server -n 100 --no-pager | grep -iE 'alert|provision|error'
   sudo rm -f /etc/grafana/provisioning/alerting/neucast-rollback-delete.yaml
   ```
