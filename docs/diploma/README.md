# Выпускная квалификационная работа (диплом)

Полный комплект исходников и верифицированных экспериментальных артефактов выпускной квалификационной работы по платформе **NeuCast** (Daily + High-Frequency Binance Spot, аудит NC-004 — NC-013, протокол ворот G0 — G5, исследование дрейфа RQ4).

## Текущий статус

| Раздел | Файл | Статус | Основа |
|--------|------|--------|--------|
| Введение | `chapters/01-introduction.md` | ✅ Готово | Аудированные результаты G0–G5, RQ1–RQ4 |
| Глава 1. Теоретические основы | `chapters/02-theory.md` | ✅ Готово | §§1.1–1.12 (LOB, OFI, purged CV, NexCP+ACI, NLS, Execution Alpha, DSR/PBO/RW) |
| Глава 2. Архитектура веб-сервиса (Daily) | `chapters/03-daily-architecture.md` | ✅ Готово | §§2.1–2.6 из курсовой + сопряжение с HFT-узлом |
| Глава 3. Эксперименты на дневном горизонте | `chapters/04-daily-experiments.md` | ✅ Готово | §§3.1–3.8 + 27 активов + адаптивный конформный вывод NexCP+ACI (`Kupiec 27/27`) |
| Глава 4. Архитектура высокочастотного слайса | `chapters/05-hft-architecture.md` | ✅ Готово | Контракт данных, аудит NC-004..NC-013, Gate G0 production |
| Глава 5. Эксперименты HFT, Execution Alpha и портфель V4→V5 | `chapters/06-hft-experiments.md` | ✅ Готово | G1–G5, 47-парный V5 (`Sh +2.55`, Hold `+2.63`, `DSR 99.95%`), Execution Alpha (`-1.90 bp IS`) |
| Глава 6. Детекция дрейфа распределений | `chapters/07-drift-detection.md` | ✅ Готово | RQ4 почасовой KS-анализ, `spread_bps` over-alerting, рисунок 5 |
| Заключение | `chapters/08-conclusion.md` | ✅ Готово | Итоги по всем задачам + синтез V5, ограничения, перспективы |
| Список использованных источников | `chapters/09-references.md` | ✅ Готово | 56 источников по ГОСТ 7.1-2003 |
| Приложения А–В | `chapters/10-appendices.md` | ✅ Готово | Реестр NC-004..NC-013, SHA-256 манифесты (включая V5), полная таблица 27 активов |
| Проспективная пререгистрация (6 мес. OOS) | `PREREGISTRATION_V5_6M_OOS.md` | ✅ Готово | Неизменяемый протокол гипотез H1–H5 (`2026-12-26 → 2027-06-26`) |

## Структура директории

```
docs/diploma/
├── README.md                          — этот файл
├── chapters/                          — полные markdown-исходники всех разделов
│   ├── 01-introduction.md
│   ├── 02-theory.md
│   ├── 03-daily-architecture.md
│   ├── 04-daily-experiments.md
│   ├── 05-hft-architecture.md
│   ├── 06-hft-experiments.md
│   ├── 07-drift-detection.md
│   ├── 08-conclusion.md
│   ├── 09-references.md
│   └── 10-appendices.md
├── experiments/                       — JSON и LaTeX-таблицы экспериментов
│   ├── extended_experiments_30.json
│   ├── robustness_full_27.json
│   ├── hft_protocol_g1_g5_20261224.json
│   ├── hft_audited_matrix_20261224.json
│   ├── hft_audited_tables_20261224.tex
│   ├── hft_drift_rq4_20261225.json
│   ├── hft_drift_rq4_20261225.tex
│   └── commercial_portfolio_15pairs_20261225.json
├── figures/                           — 6 графиков 300 DPI PNG для встройки в .docx
│   ├── fig1_ablation_and_baselines.png
│   ├── fig2_models_cross_asset_and_holdout.png
│   ├── fig3_fee_breakeven_and_horizons.png
│   ├── fig4_causal_equity_curves.png
│   ├── fig5_drift_ks_vs_oos_accuracy.png
│   └── fig6_commercial_portfolio_15pairs.png
└── Diplom_2026.docx                   — собранный документ ВКР (ГОСТ / КФУ)
```

## Сборка документа

```bash
node tools/build_diploma.js
```

Скрипт читает все 10 разделов из `docs/diploma/chapters/`, встраивает 5 рисунков PNG с сохранением пропорций и формирует `docs/diploma/Diplom_2026.docx` по требованиям КФУ (A4, поля 30/15/20/20 мм, Times New Roman 14 pt, межстрочный интервал 1.5, нумерация снизу по центру).
