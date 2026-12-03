# Аудит VT-меток в гетерогенных ЭКГ-данных (2026-11-26)

## 1. Проверенные пути

Оба указанных каталога существуют и **идентичны** по числу файлов и объёму:

- `ECG_detection\ECG_detection\data\raw`
- `ECG_detection_1\ECG_detection\data\raw`

Следовательно, VT не были «нечаянно удалены» в одной из копий: дело в **неверном коде**
в ранее написанном аудите и в ошибочной карте меток основного проекта.

## 2. Ключевая ошибка в предыдущем аудите и в конфиге основного проекта

Ранее VT искался только по коду `164895002`. В `ECG_detection/src/ecgdet/config.py`
(строки 66–69, 83) VT сопоставлялся с кодами `164895007`, `111288001`, `25569003`,
`17338001`, `713427006`. Проверка значений SNOMED CT:

| Код | Реальное значение | Можно ли считать VT |
|---|---|---|
| `164895002` | Ventricular tachycardia | **да** |
| `25569003` | Ventricular tachycardia | **да** |
| `164896001` | Ventricular fibrillation | нет (VF) |
| `111288001` | Ventricular **flutter** | нет (VFL) |
| `17338001` | Ventricular **premature beat** | нет (PVC) |
| `713427006` | Complete **right bundle branch block** | нет (BBB) |

То есть прежний «VT-класс» основного проекта был загрязнён типичными
VT-имитаторами: желудочковой экстрасистолией, блокадой ножки и трепетанием
желудочков. Это напрямую противоречит концепции (§3.1: PVC ≠ VT, VF ≠ VT).

## 3. Фактическое количество VT-меток

| Набор | VT-метки | Уровень | Комментарий |
|---|---:|---|---|
| Chapman | **0 истинных VT** | — | 111288001=7 (VFL), 17338001=294 (PVC), 713427006=1096 (BBB); кодов 164895002/25569003 нет |
| CPSC2018 | 0 | — | 9 кодов в `# Dx`, VT нет |
| CPSC2018 extra | **1** (`Q1083`, код 164895002) | record | границ эпизода нет |
| PTB-XL | 0 | — | 71 SCP-код; `SVTAC/PSVT` — наджелудочковые, `INVT` — инверсия T |
| PTBDB | 0 | — | в диагнозах только ventriculography/гипертрофия |
| MIT-BIH | **64** `(VT` | event | rhythm-change аннотации |
| VFDB | **93** `(VT` | event | 22 записи по 30 мин, 250 Гц, 2 канала |
| INCART / SVDB / SHDB-AF / NSRDB / EDB / QTDB / ARGO | 0 | — | VT-аннотаций нет |

**Итого истинных VT: 158** (157 event-level + 1 record-level) — точно в диапазоне
«150–250», указанном в концепции. Источник числа в концепции — VFDB + MIT-BIH,
а не Chapman.

## 4. Единый формат

Построен `research/unified_vt_corpus.jsonl` (122 721 строка) и
`research/unified_vt_corpus.summary.json`:

- поля: `source_dataset, record_id, patient_id, sampling_rate, lead_names, units,
  gain, raw_label, canonical_label, annotation_level, event_start, event_end,
  annotation_source, label_confidence, inclusion_status, cohort_split`;
- `canonical_label` v1.2: VT, VF, VFL, PVC, BBB, NSR, AF, AFL, SA, SB, ST, SVT,
  BIGEMINY, PACED, OTHER;
- record-level VT (Q1083) **не** превращается в событие; event-level VT сохраняет
  границы;
- VT-имитаторы из Chapman помечены как `PVC`/`BBB`/`VFL` и используются как
  сложные отрицательные примеры.

Команда воспроизведения:

```bash
$env:PYTHONPATH='.'
python research/build_unified_corpus.py
```

## 5. Классификатор и майнинг (по просьбе)

- `vt_holter/training/build_vt_dataset.py` — строит 10-с окна из event-level VT
  (VFDB/MIT-BIH), сложных отрицательных (VFL/VF/PVC/BBB) и нормальных фрагментов
  тех же Холтеров; split по `record_id`; обучает дилатированный 1D-ResNet.
- Smoke-прогон: 205 окон (60 VT + 145 Neg), 162 train / 21 val / 22 test,
  `pos_weight=1.82`, 2 эпохи, loss убывает 1.39 → 0.48; артефакт
  `research/vt_model/vt_classifier.pt`.
- `vt_holter/mining.py::mine_holter_windows` — сканирует Холтер окнами 10 с/5 с,
  применяет SQI-гейт и порог τ, объединяет одобренные окна в события и пишет
  `approved_windows.jsonl` + `mined_events.json`.
- Smoke на VFDB `420`: 419 окон; τ=0.85 → 0 одобрено; τ=0.40 → 2 одобрено
  (событий нет, т.к. нужно 3 подряд окна). Модель демонстрационная (2 эпохи),
  поэтому порог 0.85 ещё не достигается — это ожидаемо, а не ошибка пайплайна.

## 6. Что исправлено в проекте

1. `vt_holter/ontology.py`: VT = `164895002`/`25569003`; `111288001`→VFL,
   `17338001`→PVC, `713427006`→BBB; добавлены `nsVT`, `SVT_ABERRANT`, `NONVT`.
2. `vt_holter/data/builder.py`: все `# Dx`-коды, рекурсивный обход `.atr`,
   SCP-сканер PTB-XL, dedup с учётом `raw_label`.
3. `docs/VT_HOLTER_DESIGN.md`, `docs/GAPS.md`, `vt_holter/README.md` — обновлены.
4. Тесты: 63 passed.

## 7. Рекомендация

Частоты и отведения пока **не** меняем (как просил пользователь): следующий шаг —
полноценное обучение на всех 157 event-level VT с подбором τ на validation и
внешней проверкой на отложенных записях VFDB/MIT-BIH. Chapman используем только
как источник сложных отрицательных примеров (BBB/PVC/VFL), не как VT.
