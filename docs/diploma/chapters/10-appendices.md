# Приложения

## Приложение А. Архитектура и реестр модулей системы NeuCast

В данном приложении приведены сквозные потоки данных обоих контуров системы NeuCast и реестр инженерных задач независимого архитектурного аудита (NC-004 — NC-013), устранивших методологические и производственные дефекты F01 — F16.

**Поток данных дневного контура (Daily):** Клиент (/v2/predict/) → POST /api/predict → FastAPI (валидация Pydantic) → постановка задачи Celery (Redis) → немедленный возврат task_id → периодический опрос /api/task/{task_id} → Celery-воркер (Yahoo Finance API → предобработка OHLCV + индикаторы → walk-forward обучение TCN + CatBoost/XGBoost/LightGBM + опциональные foundation-модели → NNLS-ансамблирование → FinBERT sentiment-поправка → пост-калибровка и split-conformal интервалы) → сохранение в PostgreSQL (prediction_history.result_json) → визуализация в /v2/dashboard/.

**Поток данных высокочастотного контура (HFT):** Binance Spot WebSocket (@depth20@100ms + @trade, BTCUSDT/ETHUSDT/BNBUSDT) → L2Consumer (сброс состояния и инкремент epoch при reconnect) → MicrostructureAggregator (строгая отбраковка trade-only строк без книги заявок, метки обрыва discontinuity_flags, буферизация с retry-очередью без потери батчей при сбое БД) → PostgreSQL (highfreq_ofi_1s + highfreq_l2_snapshots) → независимая архивация diff-depth и секундных агрегатов в Cloud.ru S3 (verify-before-delete с SHA-256 квитанциями) → причинный конвейер обучения (признаки на полной истории баров → точный timestamp-матчинг таргета с label_end → purged walk-forward + frozen UTC holdout) → иммутабельные бандлы моделей (.active.json) → каузальный симулятор исполнения и отказоустойчивый paper-трейдер (PaperStateStore) → мониторинг Prometheus (9090) и KS-детектор дрейфа.

**Таблица А.1 — Реестр задач архитектурного аудита и ремедиации высокочастотного контура.**

| Задача | Коммит | Закрытые дефекты | Ключевые модули |
|--------|--------|------------------|-----------------|
| NC-006A | fd3a56f | F04, N01 | app/highfreq/feature_pipeline.py, pretrain.py |
| NC-005A | a772706 | F05 (причинность признаков) | feature_pipeline*.py, trainer.py, research tools |
| NC-006B | 3108a6e | F06 (purging, holdout, OOS-калибровка) | app/highfreq/trainer.py |
| NC-005B | c36d895 | F08, F16 (свежесть, warmup, схема) | predictor.py, web.py, paper_trader_runner.py |
| NC-004 | bf45717 | F01–F03 (ingest retry, S3 verify, zero-book) | l2_consumer.py, aggregator.py, runner.py, archive_* |
| NC-009A | b9009a6 | F09–F11 (fee policy, causal sim, Sharpe) | fee_policy.py, execution_simulator.py, backtest.py |
| NC-008 | 49b21d4 | F14 (block-bootstrap, baselines, ablation) | evaluation.py, ablation_benchmark.py |
| NC-007 | 8ef3bb3 | F12–F13 (immutable bundles, rollback) | model_bundle.py, predictor.py, web.py |
| NC-010 | 8ae666b | F11/paper crash-restart, backfill, fee sync | paper_state.py, paper_trader_runner.py, paper_executor.py |
| NC-011 | b24c56d | G1 data audit, v3/RSI/60m/klines/F07 | data_audit.py, feature_pipeline_*, train_hft_60m.py |
| NC-012 | c6ce42d | Воспроизводимые манифесты G1–G5 | experiment_manifest.py, thesis_protocol_runner.py |
| NC-013 | 96c50ce, 10d6456 | Верифицированные отчёты, conformal/rollback | thesis_report.py, tools/run_thesis_protocol.py |

## Приложение Б. Криптографическая воспроизводимость и команды запуска

Каждый официальный оффлайн-прогон протокола G1 — G5 (Глава 5) записывает неизменяемый манифест experiment_manifest.json с хэшами SHA-256 входных данных, конфигурации, метрик ворот и сгенерированного отчёта. Все три манифеста успешно прошли проверку целостности verify_manifest() и независимую верификацию отчётного бандла.

**Таблица Б.1 — Реестр верифицированных экспериментов протокола G1 — G5 (чистый срез 10–22 декабря 2026 г.).**

| Символ | Experiment ID | Чистых строк | Отброшено zero-book | Ворота G1–G5 | SHA-256 манифеста (префикс 16) | SHA-256 отчёта (префикс 16) |
|--------|---------------|--------------|---------------------|--------------|--------------------------------|-----------------------------|
| BTCUSDT | exp_1ea8270f1ef4ab7a | 1 061 721 | 121 | G1/G2/G3/G5 PASS, G4 NEG | a00d8cca80ebdd3e | 3b066c20a689101a |
| ETHUSDT | exp_e2cef1d1d54c387b | 1 061 708 | 103 | G1/G2/G3/G5 PASS, G4 NEG | 4b94a4f60ae12a63 | 5bd383a85286a3a7 |
| BNBUSDT | exp_e623542ecbfa7409 | 1 061 475 | 99 | G1/G2/G3/G5 PASS, G4 NEG | fdc0243209aa8be7 | 749ace31ce4452e9 |
| 15-Pair Portfolio V1 (4h) | commercial_15pairs_4h | 6 179 (×15) | 0 | Prefix=0.0, p=0.0095/0.0195 | c922400d071cc61d | commercial_portfolio_15pairs |
| 30-Pair Portfolio V3 (4h) | commercial_v3_30pairs | 6 179 (×30) | 0 | Prefix=0.0, p=0.0005 | b9a5768920ec3c57 | commercial_portfolio_v3_30pairs |
| **47-Pair Portfolio V4 (4h)** | **commercial_v4_47pairs** | **6 184 (×47)** | **0** | **Prefix=0.0, p=0.0005, Sh +2.35/+2.13** | **8d0a82857bf9b867** | **commercial_portfolio_v4_47pairs** |
| **NeuCast V5 Full Suite (4h+1s+1d)** | **neucast_v5_deep_research** | **6 184 (×47) + 5.87M 1s + 27×1d** | **0** | **Prefix=0.0, Sh +2.55 (Hold +2.63), DSR 99.95%, ACI 27/27, ΔIS -1.90bp** | **d1c813983676f8d1** | **neucast_v5_deep_research_suite** |

**Ключевые команды воспроизведения экспериментов и сборки ВКР:**

1. Backend-тесты (1 234 passed, 1 skipped): `python3 -B -m pytest -p no:cacheprovider -q tests/`
2. Frontend-тесты (33 файла, 136 passed): `cd frontend && npx vitest run`
3. Оффлайн-прогон G1 — G5 + LaTeX + SHA-256: `python3 -B tools/run_thesis_protocol.py --parquet <parquet> --symbol BTCUSDT --output-dir <out>`
4. Полный эмпирический и эконометрический аудит NeuCast V5 (WS1 + WS2 + WS3): `PYTHONPATH=. python3 -B tools/evaluate_neucast_v5_suite.py`
5. Тест Дибольда-Мариано (HLN): `python3 -B -m tools.diebold_mariano --errors-a <a.npy> --errors-b <b.npy> --horizon 1`
6. Сборка `Diplom_2026.docx` (ГОСТ / КФУ): `node tools/build_diploma.js`

## Приложение В. Полная сводка результатов на дневном горизонте (27 инструментов)

В Таблице В.1 приведены полные результаты расширенного эксперимента на дневном горизонте (31 марта 2022 г. — 9 мая 2026 г., горизонт 30 дней, файл docs/diploma/experiments/extended_experiments_30.json). Три валютные пары (EURUSD=X, USDJPY=X, GBPUSD=X) исключены из таблицы ввиду недостаточной глубины истории Yahoo Finance (< 120 торговых дней после агрегации).

**Таблица В.1 — Полная таблица метрик, выбранных ансамблей и времени обучения по 27 финансовым инструментам.**

| Тикер | Класс | MAE | RMSE | MAPE, % | R² | Dir. acc, % | Победившая модель | Время, с |
|-------|-------|-----|------|---------|------|-------------|-------------------|----------|
| GC=F | Сырьё | 55.72 | 86.06 | 1.25 | 0.9761 | 59.9 | Ens (TCN+XGB+CB+LGB) | 53.9 |
| SLV | Сырьё | 1.80 | 3.24 | 2.79 | 0.9641 | 59.9 | Ens (XGB+LGB+CB) | 67.8 |
| PPLT | Сырьё | 4.42 | 6.66 | 2.50 | 0.9580 | 42.1 | TCN | 59.1 |
| PALL | Сырьё | 3.38 | 5.08 | 2.41 | 0.9404 | 48.2 | Ens (CB+LGB) | 59.6 |
| USO | Энергия | 1.93 | 3.11 | 1.99 | 0.9819 | 51.8 | Ens (CB+LGB+XGB) | 90.3 |
| UNG | Энергия | 0.36 | 0.54 | 2.80 | 0.8158 | 50.3 | Ens (LGB+TCN+CB+XGB) | 94.9 |
| BTC-USD | Крипто | 1514.49 | 2079.53 | 1.69 | 0.9872 | 48.5 | Ens (CB+LGB+XGB) | 93.2 |
| ETH-USD | Крипто | 83.43 | 119.80 | 2.64 | 0.9816 | 50.2 | TCN | 94.0 |
| BNB-USD | Крипто | 17.54 | 27.47 | 2.03 | 0.9741 | 52.9 | Ens (LGB+CB+XGB) | 118.3 |
| SOL-USD | Крипто | 4.41 | 6.17 | 3.06 | 0.9847 | 49.8 | Ens (CB+XGB+LGB) | 105.8 |
| ADA-USD | Крипто | 0.02 | 0.02 | 3.15 | 0.9900 | 54.6 | Ens (LGB+XGB+TCN) | 99.3 |
| AAPL | Tech | 2.73 | 3.76 | 1.07 | 0.9567 | 51.8 | Ens (TCN+CB+XGB+LGB) | 106.8 |
| MSFT | Tech | 5.18 | 7.40 | 1.14 | 0.9791 | 49.2 | Ens (CB+LGB+XGB) | 86.1 |
| NVDA | Tech | 3.12 | 4.06 | 1.69 | 0.8146 | 52.3 | Ens (CB+XGB+LGB) | 89.5 |
| GOOGL | Tech | 3.99 | 5.76 | 1.38 | 0.9854 | 54.3 | Ens (CB+XGB) | 111.0 |
| META | Tech | 10.47 | 15.82 | 1.57 | 0.9273 | 52.3 | Ens (CB+LGB) | 80.1 |
| AMZN | Consumer | 3.39 | 4.59 | 1.49 | 0.9154 | 55.8 | TCN | 57.4 |
| TSLA | Consumer | 9.60 | 12.00 | 2.34 | 0.9243 | 47.2 | TCN | 51.8 |
| JPM | Finance | 3.21 | 4.28 | 1.06 | 0.8486 | 53.3 | Ens (XGB+CB+LGB) | 87.0 |
| XOM | Energy | 1.56 | 2.10 | 1.18 | 0.9885 | 56.9 | Ens (LGB+XGB+CB) | 67.9 |
| JNJ | Healthcare | 2.07 | 2.56 | 1.01 | 0.9903 | 52.8 | TCN | 56.6 |
| SPY | Индекс | 4.00 | 5.27 | 0.60 | 0.9488 | 54.3 | Ens (CB+XGB+LGB) | 64.3 |
| QQQ | Индекс | 4.98 | 6.48 | 0.82 | 0.9420 | 56.9 | Ens (CB+XGB+LGB) | 69.8 |
| IWM | Индекс | 2.40 | 3.06 | 0.96 | 0.9591 | 56.3 | Ens (CB+LGB+XGB) | 72.0 |
| TLT | Облигации | 0.42 | 0.54 | 0.48 | 0.8587 | 54.3 | CatBoost | 64.4 |
| HYG | Облигации | 0.14 | 0.19 | 0.18 | 0.9581 | 53.3 | Ens (CB+LGB+XGB) | 66.2 |
| LQD | Облигации | 0.29 | 0.37 | 0.26 | 0.9016 | 51.8 | Ens (XGB+CB+LGB) | 50.7 |
