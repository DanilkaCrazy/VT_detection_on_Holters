# Дизайн: подсистема VT → Holter («ЭЛТА-Кардио»)

Дата: 2026-11-26. Статус: **черновик на утверждение**.
Основа: концептуальный PDF `docs/Проектирование пайплайна…pdf` +
`research/literature_review_VT_Holter.md` (19 статей).

## 1. Намерение и почему

Создать исследовательский контур, который учит VT-детектор на гетерогенных
размеченных коротких ЭКГ, переносит его на длинные Холтер-записи, находит
потенциальные эпизоды VT с локализацией границ и передаёт их эксперту.
**Не** создаётся клинический диагностический прибор: выход — кандидаты на VT
со статусом `pending`, а не диагноз.

Научная гипотеза (из концепции): предварительное обучение на гетерогенных
коротких ЭКГ + адаптация на ограниченном Холтере повышает качество обнаружения
эпизодов VT по сравнению с обучением только на Холтере.

## 2. Цели / не-цели / анти-цели

** цели**
- воспроизводимый пайплайн от сырых данных до списка событий с метриками;
- аудит VT-разметки и единая онтология меток (VT ≠ PVC ≠ VF ≠ SVT);
- patient-level split + dataset-wise holdout без утечек;
- бенчмарк архитектур и стратегий переноса с event-level метриками;
- режим отказа (`unusable`/`uncertain`) и журнал экспертных решений.

**не-цели (первая итерация)**
- клиническая валидация, регистрация изделия, реальное время, продакшен-сервис;
- реконструкция отсутствующих отведений как самостоятельное исследование;
- обучение 90-млн SSL-моделей с нуля (используем открытые веса/линный зонд).

**анти-цели (что будет считаться провалом)**
- высокий window-AUROC при нулевой event-sensitivity;
- обучение на «чистых» сегментах с исключёнными переходами ритма;
- использование собственных псевдометок как эталона при оценке той же модели;
- попадание фрагментов одного пациента/Холтера в train и test одновременно.

## 3. Ограничения и предпосылки

- Данные: `ECG_detection/data/raw` — 14 датасетов, ~22 ГБ, частоты 100–1000 Гц,
  2–15 отведений, длительность 10 с … 24 ч (NSRDB).
- VT-метки (полный аудит `research/vt_label_audit_report.md`, 2026-11-26):
  VFDB — **93** event-level `(VT`; MIT-BIH — **64** event-level; CPSC2018_extra — **1**
  record-level (Q1083, код `164895002`). Итого **158** истинных VT, что совпадает с
  оценкой «150–250» в концепции. В Chapman истинных VT **нет**: коды `111288001`
  (VFL), `17338001` (PVC) и `713427006` (BBB), которые в `ECG_detection/src/ecgdet/config.py`
  ошибочно помечались как VT, фактически являются VT-имитаторами; они используются
  как сложные отрицательные примеры. PTB-XL VT-кодов не содержит (`SVTAC/PSVT` —
  наджелудочковые). Обе копии `data/raw` идентичны — VT не удалялись.
- Единый корпус: `research/unified_vt_corpus.jsonl` (122 721 запись), онтология v1.2.
- Метки уровня записи **не** дают точных границ эпизода и не должны
  автоматически считаться event-level ground truth.
- Окно: 10 с при 500 Гц = 5000 отсчётов; шаг 50 % = 2500 отсчётов.
- Библиотеки уже доступны: numpy, scipy, pandas, sklearn, torch, wfdb, xgboost,
  catboost, lightgbm, matplotlib, pyyaml, pytest.

## 4. Варианты реализации (выбор до написания кода)

### Вариант A — расширить проект `cardio` (рекомендуемый)
Добавить VT/Holter-контур в существующий репозиторий как новую область
`cardio/vt_holter/`, переиспользовав `ECGRecord`, `LabelMapper`, `patient_split`,
`metrics`, `bandpass_filter`, `resample_signal`, реестр датасетов и отчётность.

- **Плюсы**: нет дублирования онтологии меток и patient-split; уже есть инвентарь
  14 наборов и EDA; единая история实验; меньше кода.
- **Минусы**: нужно аккуратно не сломать текущий 8-классовый контур; часть кода
  `cardio` — скелетон (`pipeline.py` — placeholder).

### Вариант B — отдельный пакет в текущей папке `detection_class_vt_on_holter`
Создать самостоятельный пакет `vt_holter/` с собственными config/ontology/io,
ссылающийся на `cardio` только как на источник идей.

- **Плюсы**: полная изоляция от существующего кода; проще护卫 диссертационный
  контур VT→Holter как отдельную главу.
- **Минусы**: дублирование онтологии, сплитов и метрик; два репозитория данных.

### Вариант C — только дизайн и отчёты без кода
- **Плюсы**: быстро. **Минусы**: научная гипотеза остаётся непроверенной.

**Рекомендация:** вариант A (ядро в `cardio`, но вся VT-specific логика в
отдельном модуле `src/vt_holter/`); при желании пользователя — вариант B с
импортом общих утилит из `cardio`. Ниже описана структура для A.

## 5. Архитектура: соответствие модулям концепции

| Модуль концепции | Реализация | Что делает |
|---|---|---|
| VT Dataset Builder | `vt_holter/data/builder.py` | обход датасетов, извлечение записей и VT-интервалов |
| VT Label Mapper | `vt_holter/data/ontology.py` (+ `cardio.configs/label_mapping.yaml` v1.2) | SNOMED/WFDB/SCP → канонические метки, уровень разметки, confidence |
| VT Source Trainer | `vt_holter/training/source.py` | бинарный VT vs NonVT на коротких ЭКГ |
| VT Model Registry | `vt_holter/training/registry.py` | версия модели + конфиг + хэш данных + preprocessing |
| Holter Data Adapter | `vt_holter/data/holter.py` | загрузка длинных WFDB-записей, потоковый читатель |
| Lead Mapper | `vt_holter/preprocessing/leads.py` | 12-слотный тензор + бинарная маска доступности |
| Holter Preprocessor | `vt_holter/preprocessing/unify.py` | антиалиасинг-ресемплинг, фильтр 0.5–40 Гц, amplitude mode |
| Transfer Learning Engine | `vt_holter/training/transfer.py` | сценарии A–E + scratch + UDA |
| Holter Window Processor | `vt_holter/detection/window.py` | скользящее окно 10 с / шаг 5 с, координаты |
| VT Event Detector | `vt_holter/detection/detector.py` | вероятности VT по окнам + SQI-гейт |
| VT Event Merger | `vt_holter/detection/events.py` | медианное сглаживание, гистерезис, объединение, min duration |
| Quality Control | `vt_holter/preprocessing/quality.py` | SQI: flat/noise/drift/iScore; `usable/uncertain/unusable` |
| Candidate Mining | `vt_holter/mining.py` | поиск кандидатов в неразмеченных записях |
| Expert Review Interface | `vt_holter/review.py` | журнал подтверждений/отклонений, separate pseudo-label status |
| Dataset Versioning | `vt_holter/data/manifest.py` | JSONL-манифест + версия онтологии + exclusion reasons |

Первая итерация — логические модули в одном пакете, не микросервисы (по концепции).

## 6. Контракт данных (манифест корпуса)

Обязательные поля каждой записи/эпизода:

```
source_dataset, record_id, patient_id, sampling_rate, lead_names, units, gain,
raw_label, canonical_label, annotation_level, event_start, event_end,
annotation_source, label_confidence, inclusion_status, cohort_split
```

`annotation_level ∈ {record, rhythm_interval, event, beat}`;
`inclusion_status ∈ {included, excluded_ambiguous, excluded_duplicate, excluded_no_vt_label}`.
`cohort_split ∈ {train, val, test, holdout_dataset}` назначается **по пациенту**
и фиксируется в манифесте до обучения. `pseudo` метки имеют отдельный
`annotation_source = model_pseudo` и никогда не используются как эталон.

Онтология (v1.2): `NSR, PVC, nsVT, VT, VF, SVT_ABERRANT, PACED, BBB, ARTIFACT,
UNRESOLVED` + `NONVT` как бинарная цель. VF **не** объединяется с VT.
SNOMED `164895002` → VT (record-level), `164896001` → VF (forbidden для VT).
WFDB `(VT` → event-level; `(VFL`, `(VF` → отдельные состояния.

## 7. Предобработка и унификация

1. Чтение WFDB/MAT через `wfdb` и `scipy.io.loadmat`;物理量 из header (gain/units).
2. Ресемплинг в **500 Гц** polyphase (`scipy.signal.resample_poly`), с антиалиасингом;
   сравнить с «обучением на 100 Гц» как отдельный эксперимент (литература не даёт
   однозначного ответа).
3. Полосовой фильтр 0.5–40 Гц, zero-phase; **не** AED-полоса 1–30 Гц.
4. Амплитуда: два режима — `zscore` и `absolute+grand-mean-scale`; последний
   проверен в ECG-Mamba (отказ от z-score улучшил AUPRC).
5. Каналы: всегда 12 слотов; отсутствующие — нули + маска; Lead II/V5映射;
   аугментация Random Lead Masking p=0.5 и channel scaling 0.33–3.
6. Аугментации: time warping (1,10 %), masking 40–50 %, Gaussian/EMG шум;
   **исключить инверсию**; Non-Uniform-Mix (Beta(10,10), 20→80 % за 3–5 эпох)
   только как отдельный ablation для Mamba/Transformer.
7. СQI: дешёвые гейты (flat >1.5 с, `nzc >= 200`, `24 <= HR <= 240`, `QRSamp < 0.9`)
   + `iScore`/`aScore` (кластеризация 0.65/0.75). Порог HR ≤240 проверяется отдельно:
   VT может иметь ЧСС выше.

## 8. Модели и обучение

- **Бейзлайн**: XGBoost/CatBoost на RR- (Vratio, IALS, RMSSD, CV) и MOR-признаках
  (minRwave, QRSArea, QRS-ширина) + SQI.
- **Основная**: 1D-ResNet с дилатированными блоками, вход `(12, 5000)` + маска,
  `BCEWithLogitsLoss(pos_weight = N_neg/N_pos)`.
- **Challenger**: Mamba/Vim 5 блоков, d=384, bidirectional, Noam warm-up 4000.
- **SSL-трек**: открытые веса ECG-FM / 1dViT → linear probe → partial FT верхних
  блоков; сравнить `de novo` (нулевая гипотеза).
- **Экспериментальный**: CNN-LSTM после downsample до 100–250 Гц.
- Двухэтапный каскад: Stage 1 «опасное (VT/VF/SVT) vs неопасное», Stage 2 «VT vs
  VF/SVT-aberrant/PVC» — для снижения пропусков (по концепции и группе A).
- Seed фиксирован; все статистики нормализации считаются только на train.

## 9. Обнаружение событий и постобработка

- Скользящее окно 10 с, шаг 5 с; сохранение абсолютных координат.
- Медианный фильтр по вероятностям; гистерезис: `τ_on = 0.85`, `τ_off` подбирается
  на validation (старт 0.60); **3 подряд окна above τ_on** → событие ≥15–20 с.
- Объединение соседних положительных окон с допустимым разрывом; минимальная
  длительность настраивается; отдельно учитываются `unresolved`/`uncertain`.
- Схема события: `event_id, record_id, start_time, end_time, duration_seconds,
  max_probability, mean_probability, quality_status, model_version, review_status`.
- **Никаких HMM-фильтров, подавляющих короткие эпизоды**, без отдельного теста
  (риск из Fleury et al. 2024).

## 10. Оценка и ворота G1–G7

| Ворото | Условие |
|---|---|
| G1 Data Readiness | манифест VT corpus, аудит дубликатов/меток, онтология v1.2 |
| G2 Source Model | независимый тест по пациентам, AUPRC + per-class table |
| G3 Domain Bridge | проверены частоты, отведения, единицы, SQI-гейты |
| G4 Holter Adaptation | сравнение zero-shot/frozen/partial/full/scratch/UDA на одном тесте |
| G5 Long-record Detection | event sensitivity/precision/F1, FA/hour, onset/offset error, latency, coverage |
| G6 Expert Review | журнал верификации, pseudolabel отдельно |
| G7 Model Release | версия + Model Card + независимый отчёт |

Window-level: precision, recall, specificity, F1, AUROC, **AUPRC**, confusion matrix,
calibration (Brier/ECE). Event-level: event sensitivity (главная), event precision,
event F1 с толерантностью ±2–5 с, false alarms per hour и per 24 h, onset/offset error,
detection latency, coverage. Страты: подтип VT (mono/poly), sustained/nsVT, PVC-буря,
paced/BBB, artifact, SVT-aberrancy, VF, source dataset/устройство.

## 11. Экспертный контур

Модель → список кандидатов с границами/вероятностью/SQI → эксперт подтверждает или
отклоняет → результат пишется в журнал → подтверждённые события могут попасть в
target-набор **новой версии** с новым split. Предсказание не становится меткой
автоматически. Экспертная верификация опциональна и требует врача.

## 12. Структура каталогов (вариант A)

```
cardio/src/vt_holter/
  __init__.py  config.py  ontology.py  pipeline.py
  data/{builder,holter,manifest}.py
  preprocessing/{unify,leads,quality,window,augment}.py
  models/{classical,resnet1d,cnn_lstm,mamba,factory}.py
  training/{source,transfer,registry,calibration}.py
  detection/{detector,events,scanner}.py
  evaluation/{window_metrics,event_metrics,report}.py
  mining.py  review.py
cardio/configs/vt_holter.yaml
cardio/tests/vt_holter/{test_mask,test_resample,test_events,test_leakage,test_metrics}.py
cardio/reports/vt_holter/...
```

## 13. Риски и меры

| Риск | Мера |
|---|---|
| VT-метки только record-level | не использовать как event ground truth; VFDB как event-level эталон |
| Утечка по пациенту/Холтеру | patient-level split в манифесте, dataset-wise holdout |
| Дисбаланс <1 % | pos_weight, AUPRC, event metrics; accuracy не отчитывать как основную |
| Domain shift 100 → 500 Гц | polyphase resampling + frequency augmentation + сравнение «native 100 Гц» |
| SQI отбраковывает VT | iScore→aScore кластеризация; HR≤240 порог под проверкой |
| Негативный трансфер | control `scratch` и source-validation; RNN не основной энкодер |
| Псевдометки в тесте | отдельный `annotation_source`, замороженный test |

## 14. Что остаётся исполнителю (после утверждения)

1. Зафиксировать онтологию v1.2 и построить манифест (G1), включая полный аудит
   SNOMED/WFDB по всем 14 наборам.
2. Реализовать модули §5–§9 с unit-тестами на масках, ресемплинге, event merge,
   утечках и метриках.
3. Прогнать smoke-эксперимент на VFDB + подвыборке Chapman/CPSC, записать отчёт.
4. Провести матрицу экспериментов §8 и заполнить ворота G2–G5.
5. Сформировать Model Card и отчёт G7; EXPERT-контур остаётся ручным.

---

**Требуется решение пользователя:** approve дизайна и выбор варианта (A рекомендуется,
B — изолированный пакет), после чего можно переходить к написанию плана и коду.
