# vt_holter

Отдельный исследовательский пакет для детекции эпизодов желудочковой тахикардии (VT)
в длинных Холтер-записях. Реализует концепцию из
`docs/Проектирование пайплайна анализа, валидации и поиска эпизодов желудочковой тахикардии…pdf`.

**Статус:** прототип. Система формирует *кандидатов* на VT для кардиолога, а не диагноз.

## Установка и запуск

```bash
pip install numpy scipy pandas scikit-learn torch wfdb xgboost pyyaml pytest
set CARDIO_DATA_ROOT=D:\ИТМО\...\ECG_detection\data\raw

python -m vt_holter.pipeline --input <wfdb_record> --output <report_dir>
pytest -q
```

## Что реализовано

- `config.py` — иммутабельная конфигурация (10 с, 500 Гц, шаг 50 %, τ_on = 0.85, 3 окна);
- `ontology.py` — онтология v1.2: SNOMED/WFDB/AAMI/SCP → VT, PVC, VF, SVT, артефакты;
  VF **не** объединяется с VT;
- `data/manifest.py` — 16 полей манифеста, patient-level split, dataset-wise holdout;
- `data/holter.py` — чтение длинных WFDB-записей и извлечение VT-интервалов;
- `preprocessing/` — антиалиасинг-ресемплинг, фильтр 0.5–40 Гц, 12-слотовая маска
  отведений, аугментации без инверсии сигнала, SQI с состояниями
  `usable / uncertain / unusable`;
- `detection/` — скользящие окна, гистерезис, правило 3 последовательных окон,
  сборка событий с абсолютными координатами;
- `models/` + `training/` — XGBoost-baseline, дилатированный 1D-ResNet, CNN-LSTM,
  сценарии `A_zero_shot / B_frozen / C_partial / D_full / E_uda / scratch`;
- `evaluation/` — window-метрики и event-метрики (event sensitivity/precision/F1,
  false alarms per hour, onset/offset error, latency, coverage);
- `mining.py`, `review.py` — поиск кандидатов и журнал экспертизы (псевдометки отдельно).

## Важные ограничения

1. Истинные VT: VFDB (93 event-level), MIT-BIH (64 event-level), CPSC2018_extra
   (1 record-level). В Chapman VT-кодов нет: то, что в основном проекте называлось
   VT (`111288001`, `17338001`, `713427006`), на самом деле VFL/PVC/BBB — сложные
   отрицательные примеры. Подробности: `research/vt_label_audit_report.md`.
   Единый корпус: `research/unified_vt_corpus.jsonl`.
2. Классификатор: `python -m vt_holter.training.build_vt_dataset --root <raw> --manifest research/unified_vt_corpus.jsonl --output <dir>`;
   майнинг: `vt_holter.mining.mine_holter_windows(record, weights, output, tau=0.85)`.
2. Все пороги (τ_on/τ_off, SQI, минимальная длительность) настраиваются на validation;
   тест не участвует в выборе порогов.
3. Экспертная верификация требует врача; автоматические предсказания не становятся
   эталонной разметкой.
4. Модели, обученные на коротких ЭКГ, не являются клинически валидированными.

Текущее состояние: **70 тестов проходят**; исправления после независимого ревью и
честный список нереализованных экспериментальных треков — в `docs/GAPS.md`.

Подробности: `docs/VT_HOLTER_DESIGN.md`, `research/literature_review_VT_Holter.md`,
`docs/superpowers/plans/2026-11-26-vt-holter.md`.
