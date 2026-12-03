# VT_detection_on_Holters

Исследовательский пакет `vt_holter` для детекции эпизодов желудочковой тахикардии
(VT) в гетерогенных ЭКГ и длинных Холтер-записях.

Основа: концептуальный документ `docs/Проектирование пайплайна анализа, валидации
и поиска эпизодов желудочковой тахикардии на основе гетерогенных ЭКГ-данных.pdf`
и 19 научных статей (обзор — `research/literature_review_VT_Holter.md`).

#### Текущая исследовательская гипотеза

Предварительное обучение на гетерогенных коротких ЭКГ с последующей адаптацией на ограниченном количестве Холтеровских записей повышает качество обнаружения эпизодов желудочковой тахикардии по сравнению с обучением исключительно на Холтеровских данных.

Я бы сохранил её в качестве центральной научной гипотезы проекта.

Её можно разложить на три проверяемых положения:

Предобученные ECG-энкодеры лучше используют ограниченное количество размеченных VT-эпизодов.
Унификация частот дискретизации и отведений уменьшает влияние междатасетного сдвига.
Комбинация оконного и beat-level детекторов улучшает обнаружение коротких эпизодов VT.

> Прототип формирует **кандидатов** на VT для кардиолога, а не клинический диагноз.

## Структура

- `vt_holter/` — основной пакет: онтология меток, манифест корпуса, WFDB-читатель,
  унификация сигнала, SQI, скользящие окна, детектор событий, модели (XGBoost,
  1D-ResNet, CNN-LSTM), сценарии переноса, метрики, CLI и журнал экспертизы.
- `vt_holter/pretrained/` — адаптер открытой модели ECG-FM (чистый PyTorch, 90.9M).
- `vt_holter/segment_vt.py` — протокол 7×256 @ 200 Гц, 8.96 с, τ ≥ 0.9.
- `vt_holter/dataset_vt.py` — построение оконного набора VT с split по записям.
- `docs/VT_HOLTER_DESIGN.md` — дизайн и ворота G1–G7;
  `docs/GAPS.md` — честный список нереализованных треков;
  `docs/EXPERIMENT_PLAN.md` — протоколы E01–E30, гипотезы, критерии принятия;
  `docs/figures/` — реальные графики по результатам экспериментов.
- `research/` — аудит меток, единый корпус, comparison-скрипты, отчёты и извлечённый текст статей.
- `tests/` — 70 тестов (`python -m pytest -q`).

## Корпус и разметка

| Датасет | VT-аннотаций |
|---|---:|
| VFDB | 93 (event-level) |
| MIT-BIH | 64 (event-level) |
| CPSC2018_extra | 1 (record-level) |
| **Итого** | **158** |

Единый манифест — 122 721 запись; окон: 608 (10 с) и 653 (5 с).
Chapman **не** источник истинных VT: коды `111288001`, `17338001`, `713427006`
обозначают VFL, PVC и BBB — они оставлены как сложные отрицательные примеры.
В PTB-XL VT-кодов нет (`SVTAC/PSVT` — наджелудочковые).

## Результаты экспериментов

### Длина окна (валидация)

| Окно | Val AUPRC | Event sensitivity |
|---:|---:|---:|
| 2 с | 0.927 | 0.00 |
| 5 с | 0.920 | 0.20 |
| 10 с | **0.933** | 0.20 |
| 20 с | 0.905 | 0.00 |
| 30 с | 0.850 | 0.00 |

См. `docs/figures/window_size_comparison.png`.

### Гибридный детектор (предварительно, 5 записей / 8 эпизодов)

| Подход | Обнаружено |
|---|---:|
| CNN, 10 с | 1/5 записей |
| Beat-level XGBoost | 5/8 эпизодов |
| Объединение | **6/8 эпизодов** |

Это предварительная оценка на маленькой выборке; официальный benchmark — в `docs/EXPERIMENT_PLAN.md` (Stage 4).

### ECG-FM

| Метрика | Замороженный | Partial FT |
|---|---:|---:|
| Val AUPRC | 0.805 | 0.912 |
| Precision при τ=0.9 | 1.00 | 1.00 |
| Recall при τ=0.9 | 0.19 | 0.57 |
| Эпизодов с одобренным окном (out-of-sample) | 3/8 (ансамбль) | 1/8 |

ECE после калибровки 0.131. Высокая уверенность в окне пока не означает точных границ
эпизода (ошибка начала до 12–160 с). Подробности — `research/VT_DATASET_README.md`.

### Графики

`docs/figures/`: `dataset_distribution.png`, `window_size_comparison.png`,
`false_alarms_per_hour.png`, `precision_recall_curves.png`, `confusion_matrices.png`,
`event_detection_examples.png`. Все построены из реальных результатов скриптом
`research/make_figures.py`.

## Метрики

- Window-level: precision, recall, specificity, F1, AUROC, AUPRC, Brier, ECE.
- Event-level: event sensitivity, event precision, event F1, FA/hour, FA/24h,
  onset/offset error, detection latency, coverage.

Главная цель — event sensitivity при FA/hour ≤ 1.0, а не F1 любой ценой.

## Дорожная карта

Stage 1 Data Harmonization → Stage 2 Reproducible Baselines → Stage 3 Transfer Learning →
Stage 4 Hybrid Detection → Stage 5 Event Optimization → Stage 6 External Validation →
Stage 7 Explainability & Expert Review. Детали и критерии — `docs/EXPERIMENT_PLAN.md`.

## Быстрый старт

```bash
git clone https://github.com/DanilkaCrazy/VT_detection_on_Holters.git
cd VT_detection_on_Holters
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
set CARDIO_DATA_ROOT=<путь к data/raw>
python -m pytest -q                # 70 passed
python -m vt_holter.pipeline --help
```

Крупные артефакты (веса ECG-FM ~1 ГБ, `X.npy`, корпус JSONL) не включены —
они воспроизводятся скриптами из `research/`.

## Воспроизводимость

Каждый эксперимент фиксирует версию корпуса, split по пациенту, seed, конфигурации
модели и предобработки, порог и обе группы метрик. Тест никогда не используется
для подбора порогов.

## Ограничения

- 157 event-level VT и 34 записи; 5 отложенных записей.
- Сильный domain shift; локализация границ требует улучшения.
- `E_uda` сейчас no-op; часть архитектур не реализована.
- Клиническая валидация не проводилась. Не медицинское изделие.

## Ссылки

1. Gendelman S. et al. (2024), *Eur Heart J Digit Health*, DOI 10.1093/ehjdh/ztae025.
2. Pelter M.M. et al. (2023), *Ann Noninvasive Electrocardiol*, DOI 10.1111/anec.13054.
3. Lehman L. et al. (2026), VTaC, PhysioNet, DOI 10.13026/jg2e-tf67.

Полный обзор: `research/literature_review_VT_Holter.md`.

**Author:** DanilkaCrazy — https://github.com/DanilkaCrazy
