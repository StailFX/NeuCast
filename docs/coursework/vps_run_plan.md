# План прогона на Yandex Cloud VPS — v2 (parallel)

> Грант 4000 ₽ → Optuna search v2 (фикс objective, расширенные диапазоны)
> + extended robustness suite v2 (с РАБОЧИМ DM-test) + parallel HFT-тренинг
> + significance-проверка лучших гиперпараметров. После запуска иди спать
> ~6-10 часов, scp результаты, удаляй VM.

## TL;DR

| Что | Старая версия | v2 |
|---|---|---|
| Optuna runtime (300 trials) | ~10ч на 3 ручных tmux-окнах, один OOM-killed | ~3-5ч с 8 worker процессов, auto-restart OOM |
| Optuna objective | Доминировал dir_acc (97.4%) | Нормализованный, равноправный MAPE+dir_acc |
| Optuna диапазоны | BOOST_ITERS upper bound HIT, EMBARGO HIT | Расширены до 3000 / 20, +BOOST_LEARNING_RATE |
| Bootstrap DM-test | Degenerate ("ensemble vs itself" — import bug) | Реальная k×k матрица per ticker через `tools.diebold_mariano`, BH globally |
| Bootstrap runtime | ~4ч серийно | ~1.5ч с `--workers 4` |
| HFT 60m тренинг | ~3ч серийно | ~1ч parallel (3 символа одновременно, threads/3) |
| Suite total | ~17h | **~6-8h** (-60%) |
| Признак "best — это шум" | Не проверялось | `significance_test.py` сравнивает SD прогона с разрывом top-1 vs top-10 |

---

## 1. Рекомендуемая конфигурация VM

| Параметр | Значение | Цена |
|---|---|---|
| Платформа | Intel Cascade Lake / Ice Lake (standard-v3) | — |
| **vCPU** | **32** (100% guaranteed) | — |
| **RAM** | **128 GB** | — |
| Disk | 100 GB SSD network-ssd | — |
| OS | Ubuntu 22.04 LTS | бесплатно |
| Preemptible | **нет** | — |
| **Итого/час** | | **~100 ₽** |
| **На 7ч** | | **~700 ₽** |

Почему 32/128 а не 32/96 как v1:
- v2 запускает 8 Optuna workers (~40 GB) + bootstrap 4w (~20 GB) + HFT 3w (~12 GB) — это **72 GB phase 1**.
- 6 экспериментов параллельно (ablation, regime, cross-asset, strategy, drift, calibration) — это **~30 GB phase 2**.
- С 96 GB надо делать строгие фазы (после Optuna). С **128 GB** можно гнать phase 1 и phase 2 в overlap → ~1.5ч экономии wall time.
- Если квота гранта на ≤16 vCPU — берёшь 16/96 fallback (см. ниже).

### Создать через Yandex CLI

```bash
yc compute instance create \
  --name neucast-train \
  --zone ru-central1-a \
  --platform standard-v3 \
  --cores 32 --memory 128 --core-fraction 100 \
  --create-boot-disk \
    image-folder-id=standard-images,image-family=ubuntu-2204-lts,size=100,type=network-ssd \
  --network-interface subnet-name=default-ru-central1-a,nat-ip-version=ipv4 \
  --ssh-key ~/.ssh/id_ed25519.pub
```

### Проверь квоту ПРЕЖДЕ чем создавать

В новых YC аккаунтах часто лимит 16 vCPU без явного запроса:

```bash
yc compute quota list --format json | jq '.[] | select(.metric.name | contains("cores"))'
# Если меньше 32 → запрос в техподдержку, увеличивают за ~1ч
```

### Альтернативы (если 32/128 недоступно)

| Если | Берёшь | Цена | Что урезается |
|---|---|---|---|
| Квота ≤ 16 vCPU | 16 vCPU / 96 GB | ~50₽/ч × 10ч = 500₽ | Optuna 4 workers вместо 8, эксперименты батчами по 3 |
| Хочешь максимум скорости | 48 vCPU / 192 GB | ~180₽/ч × 5ч = 900₽ | Optuna 12 workers, всё одновременно — wall ~5ч |

---

## 2. Setup на VM (5-10 минут) — one-liner

После `ssh stailfx@<VM-IP>` и доставки кода (либо `git clone`, либо `rsync` с локальной):

```bash
cd ~/NeuCast && bash scripts/setup_vm.sh
```

Скрипт идемпотентен. Делает:
1. `apt install python3-venv tmux htop build-essential libpq-dev jq`
2. Создаёт `./venv` под `python3` (3.11 / 3.12 — что доступно)
3. `pip install -r requirements.txt` (включает `pyarrow`, `tf-keras`, `fredapi`, `hmmlearn`, `optuna`)
4. **Опционально** `pip install -r requirements-foundation.txt` — может частично упасть на Python 3.12 (timesfm/uni2ts требуют <3.12), что **ОК**: foundation модели opt-in, без них pipeline работает.
5. Smoke-тестит импорты + грузит `weights/best_model.h5` с `TF_USE_LEGACY_KERAS=1`.

Если что-то упало в setup_vm.sh — лог покажет что. Обычно достаточно повторить.

### Что нужно настроить отдельно

| Что | Где | Как |
|---|---|---|
| `FRED_API_KEY` | env var | `export FRED_API_KEY=xxx` ИЛИ `.env.prod` — без него FRED фичи скипаются (graceful) |
| `weights/best_model.h5` | файл в репо или rsync | Должен присутствовать. Если делал rsync — уже есть. Если git clone — нужно отдельно перенести (не в gitignore?) |
| `data/historical/*.parquet` | для HFT pretrain | rsync или скачивается автоматически через `tools/binance_klines_download` |

---

## 3. Запуск через tmux — 4 окна, всё параллельно

```bash
tmux new -s neucast

# ── Window 0: Optuna supervisor (8 workers) ──
source venv/bin/activate
mkdir -p tools/optuna_studies
python -m tools.optuna_search_tcn search \
  --n-trials 500 --workers 8 --max-hours 5 \
  --tickers BTC-USD,GC=F,SPY \
  --since-days 1500 --days-ahead 30 \
  --study-name neucast_tcn_v2 \
  --storage sqlite:///tools/optuna_studies/tcn_v2.db \
  --w-mape 0.5 --mape-baseline 3.0 \
  --out tools/optuna_studies/best_params_v2.json \
  2>&1 | tee tools/optuna_studies/run_v2.log
# Supervisor сам спавнит 8 worker subprocess'ов, рестартит OOM,
# останавливается по --max-hours.

# Ctrl+B C — Window 1: bootstrap suite (parallel tickers) ──
source venv/bin/activate
mkdir -p docs/diploma/experiments
python -m tools.bootstrap_full_27 \
  --since-days 1500 --days-ahead 30 \
  --n-bootstrap 10000 --workers 4 \
  --out docs/diploma/experiments/robustness_full_27_v2.json \
  2>&1 | tee docs/diploma/experiments/bootstrap_v2.log
# v2 пишет realистичный DM-test per ticker + BH глобально.

# Ctrl+B C — Window 2: HFT 60m parallel ──
source venv/bin/activate
python -m tools.train_hft_60m \
  --symbols BTCUSDT,ETHUSDT,BNBUSDT --years 3 \
  --weights-dir weights/highfreq --data-dir data/historical \
  2>&1 | tee weights/highfreq/60m_train_v2.log
# По умолчанию parallel; --serial для дебага.

# Ctrl+B C — Window 3: монитор ──
htop                                            # CPU/RAM realtime
# Или:
watch -n 30 'ls -la tools/optuna_studies/ docs/diploma/experiments/'
```

Отстёгиваешься: `Ctrl+B D`. Вернуться: `tmux attach -t neucast`.

---

## 3.5. Window 4: experiment battery (запускаешь параллельно или после Optuna)

Шесть аналитических скриптов из `tools/`. Можно гонять параллельно (каждый стартует отдельный TF контекст). Время указано на 16-vCPU VM.

```bash
# Ctrl+B C — Window 4: experiments
source venv/bin/activate
mkdir -p docs/diploma/experiments

# (a) Feature ablation — какие группы фич реально работают (~30 мин, 5 тикеров)
python -m tools.ablation_features \
  --since-days 1500 --days-ahead 30 \
  --out docs/diploma/experiments/ablation_features.json &

# (b) Per-regime breakdown — где модель ломается по режимам (~30 мин)
python -m tools.regime_analysis \
  --since-days 1500 --days-ahead 30 \
  --out docs/diploma/experiments/regime_breakdown.json &

# (c) Strategy comparison — Sharpe/Sortino/MaxDD по 5 стратегиям (~30 мин)
python -m tools.strategy_comparison \
  --since-days 1500 --days-ahead 30 \
  --out docs/diploma/experiments/strategy_comparison.json &

# (d) Drift diagnostics — стареет ли модель внутри test fold (~25 мин)
python -m tools.drift_diagnostics \
  --since-days 1500 --days-ahead 30 --n-windows 4 \
  --out docs/diploma/experiments/drift_diagnostics.json &

# (e) Calibration coverage — реально ли conformal CI ловит 90% (~25 мин)
python -m tools.calibration_check \
  --since-days 1500 --days-ahead 30 --nominal 0.9 \
  --out docs/diploma/experiments/calibration_coverage.json &

# (f) Cross-asset (~45 мин, корреляции + Granger + CatBoost uplift на 6 парах)
python -m tools.cross_asset_analysis \
  --since-days 1500 \
  --leader-pairs BTC-USD:ETH-USD,BTC-USD:BNB-USD,BTC-USD:SOL-USD,BTC-USD:ADA-USD,SPY:AAPL,GC=F:SLV \
  --out docs/diploma/experiments/cross_asset.json &

wait
echo "Все эксперименты завершены"
```

> ⚠️ Память: каждый процесс держит ~3-5 GB (TF + CatBoost). Шесть параллельно ≈ 25-30 GB. На 96-GB VM хватит. На 48 GB запускай батчами по 3.

## 4. Stage 2: significance test (после того как Optuna закончил)

Когда supervisor написал `best_params_v2.json` — проверяем, не шум ли это.

```bash
python -m tools.significance_test \
  --study-name neucast_tcn_v2 \
  --storage sqlite:///tools/optuna_studies/tcn_v2.db \
  --n-seeds 5 --top-k 10 \
  --tickers BTC-USD,GC=F,SPY \
  --since-days 1500 --days-ahead 30 \
  --out tools/optuna_studies/significance_report.json
```

Вывод:
- **stable** — SD прогона < 0.5× разрыва top-1↔top-10 → лучшие параметры реально лучшие, бери их в прод
- **marginal** — лучше брать СРЕДНИЕ из top-5 чем top-1
- **unstable** — текущий search упёрся в плато; либо расширь диапазоны ещё, либо меняй архитектуру модели

Время ~25 мин (5 seeds × 3 тикера × 1 мин).

---

## 5. Опционально — Optuna dashboard в браузере

```bash
optuna-dashboard sqlite:///tools/optuna_studies/tcn_v2.db --host 0.0.0.0 --port 8080
```

Открывает порт 8080 на VM. В Yandex Cloud Console → Security Group → ingress 8080 ANY → открываешь `http://<VM-IP>:8080`.

---

## 6. Сбор результатов и удаление VM

```bash
# На локальной машине:
cd /Users/stailfx/Desktop/NeuCast

# Optuna v2
scp -r yc-user@<VM-IP>:~/NeuCast/tools/optuna_studies ./tools/

# Bootstrap v2 (с реальным DM-test)
scp yc-user@<VM-IP>:~/NeuCast/docs/diploma/experiments/robustness_full_27_v2.json \
  ./docs/diploma/experiments/

# HFT 60m веса
scp yc-user@<VM-IP>:~/NeuCast/weights/highfreq/*_60m.* \
  ./weights/highfreq/
scp yc-user@<VM-IP>:~/NeuCast/weights/highfreq/60m_training_summary.json \
  ./weights/highfreq/

# Все логи на всякий
scp yc-user@<VM-IP>:~/NeuCast/tools/optuna_studies/*.log ./tools/optuna_studies/
scp yc-user@<VM-IP>:~/NeuCast/docs/diploma/experiments/*.log ./docs/diploma/experiments/
scp yc-user@<VM-IP>:~/NeuCast/weights/highfreq/*.log ./weights/highfreq/

# КРИТИЧНО — удалить VM:
yc compute instance delete neucast-train
# Проверь "висящие" диски + снимки в Compute Cloud Console.
```

---

## 7. Интеграция результатов локально

### 7.1. Optuna v2 best params

`tools/optuna_studies/best_params_v2.json` — поля те же что в v1, плюс `n_trials_pruned` (тесты которые pruner отстрелил досрочно — экономия времени).

Если verdict `significance_test.py` = **stable**, добавь оптимальные значения в `.env.example` с комментарием.
Если **marginal** — лучше взять медиану top-5.
Если **unstable** — НЕ выкатывай в прод, расширь search-space.

### 7.2. Bootstrap v2 — DM-test для диплома

`robustness_full_27_v2.json` теперь содержит:

```json
{
  "rows": [
    {"ticker": "GC=F", "dm_matrix": {
       "models": ["TCN", "CatBoost", "XGBoost", "LightGBM"],
       "p_matrix": [[null, 0.034, 0.51, 0.22], [0.034, null, 0.011, 0.18], ...],
       "stat_matrix": [...],
       "q_matrix": [...]
    }}
  ],
  "dm_bh_report": {"n_comparisons": 162, "n_significant": 47, "alpha": 0.05}
}
```

В диплом — добавь таблицу с p<0.05 (BH-corrected) парами по классам. Это статистическое обоснование «почему именно этот ансамбль» — раньше было голословно.

### 7.3. HFT 60m деплой на Tokyo

```bash
rsync -avz weights/highfreq/*_60m.* root@147.45.49.40:/opt/neucast/weights/highfreq/
ssh root@147.45.49.40 'sudo systemctl restart neucast-highfreq-web.service'
```

Затем во `frontend/src/lib/HorizonContext.tsx`:
```ts
const HORIZON_TRAINED: Set<Horizon> = new Set([1, 5, 15, 60]);
```
И в `app/highfreq/web.py::get_dashboard`:
```python
if horizon not in (1, 5, 15, 60):
    horizon = 1
```

---

## 8. Ожидаемые метрики — на сколько улучшится

| Метрика | До (v1, 23 мая) | После v2 (оценка) | Источник прироста |
|---|---|---|---|
| Optuna best MAPE (val) | 1.17% | **0.95-1.05%** (-10-20%) | Расширенные диапазоны: упёрлись в BOOST_ITERS=1500/EMBARGO=10 — теперь до 3000/20. Возможный sweet spot снаружи v1 окна. |
| Optuna best dir_acc (val) | 55.65% | **57-59%** (+2-3pp) | Нормализованный objective больше не игнорит MAPE → TPE сэмплирует области которые v1 пропускал. |
| Bootstrap suite — DM <0.05 pairs (BH) | 0 (degenerate) | **30-60** из 162 | v1 был сломан; теперь будут realные p-values. Конкретно сколько значимых — зависит от данных. |
| Wall time на VPS | ~17ч | **~6-8ч** (-60%) | 8 параллельных workers + parallel bootstrap + parallel HFT. |
| Стоимость в Yandex Cloud | ~850₽ (16/64×17h) | **~760₽** (32/96×8h) | Дороже в час, дешевле в total — экономия + быстрее. |

**Не улучшится:**
- MAPE > 1% на short-horizon крипте (~BTC-USD); это близко к лимиту того что log-return prediction вообще может — там добрая половина шума **сам процесс**, не дефицит HP-настройки.
- dir_acc > 60% на daily — это уже статистически очень сложно без regime-aware features (FRED macro, news sentiment), которые у тебя сейчас off-by-default.

**Главная ценность для диплома:** не +2pp dir_acc, а **рабочий DM-test + BH correction + significance test** — это переводит работу из "вот цифры" в "вот статистически валидные цифры".

---

## 9. Чеклист перед запуском

- [ ] Грант активирован, в кабинете >2000 ₽
- [ ] SSH-ключ в Yandex Cloud
- [ ] Локально: `python3 -c "import ast; ast.parse(open('tools/optuna_search_tcn.py').read())"` (для всех v2 скриптов) → no SyntaxError
- [ ] VM создана с 32/96/100SSD (или 16/48 fallback)
- [ ] 3 tmux окна запущены, логи пишутся
- [ ] **Будильник на 6-10 часов**

## 10. Откат

Если что-то поломалось в новых скриптах — старая версия лежит в git:

```bash
git show a46a94f:tools/optuna_search_tcn.py > /tmp/optuna_v1.py
git show a46a94f:tools/bootstrap_full_27.py > /tmp/bootstrap_v1.py
git show a46a94f:tools/train_hft_60m.py > /tmp/train_hft_v1.py
```
