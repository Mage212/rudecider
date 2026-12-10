# RuDecider: Инференс-движок моделей принятия решений (System 1) на базе Qwen3.5

**RuDecider** — это открытый движок загрузки, fail-closed верификации и высокоскоростного инференса компактных моделей принятия решений (**System 1 Decision & Routing Models**) на базе гибридной архитектуры **`Qwen/Qwen3.5-0.8B`** (`Gated DeltaNet` + `Full Attention`). Репозиторий содержит инференс-движок с префикс-кэшем `Fork-Cache`, оконным чтением длинных документов `E0b v2` (`spike_mean_logit + W_joint`), HTTP-сервер с API спецификации System One и автотесты; пайплайн обучения и генерации данных не входит в этот пакет.

> **Текущий релиз: `RuDecider-0.8B-v3.2u2`** (обучение весов завершено **13.10.2026**, релизный харденинг движка и пакета — **08–09.12.2026**).
> Это проверенный **промежуточный чемпион** проекта: 20-слойный гибридный бэкбон (`670.8M`) + LoRA (`r=8`, `1.38M`) + FP32 `Set-Attention ChoiceHead` (`9.46M`; итого `680.2M` параметров), обученный на 100% локально на AMD Strix Halo (`gfx1151`, ROCm 7.14.1) на `45 000` train-строках Stage 3 (`mix_v32_long_v2`, `8 856` увиденных решений за Stage 3 / `50 239` кумулятивно) поверх чекпойнта Stage 1–2 `v3.1`. Последующие исследования следующего поколения (24L-профили и расширенные смеси) продолжаются, поэтому я публикую проверенную веху `v3.2u2` вместе с обновлённым движком (`spike_mean_logit`, `raw_logits`, fail-closed проверка SHA-256 весов, `calibration.json` и базовой модели).

Вместо медленной авторегрессионной генерации JSON-ответов **RuDecider** выполняет маршрутизацию (`choice`), бинарную верификацию (`noul`) и шкальную оценку (`score`) за **один прямой проход (single forward pass)** со строгой математической инвариантностью к порядку вариантов ответа (`0` semantic flips).

---

## Ключевые архитектурные особенности

1. **Топологическое усечение гибридного бэкбона (`24 → 20` слоёв, 5 макро-блоков `LLLF`):**
   * В `Qwen3.5-0.8B` каждые 4 слоя образуют гибридный макро-блок `[3× Gated DeltaNet + 1× Full Attention]` (индексы полного внимания: `3, 7, 11, 15, 19, 23`).
   * Я отсекаю 4 верхних генеративных слоя и замыкаю стек на собирающем слое полного внимания **№19**, сохраняя слои `0..7` замороженными и обучая `LoRA (r=8, alpha=16)` на слоях `8..19` по проекциям полного внимания (`q_proj`, `k_proj`, `v_proj`, `o_proj`) и `Gated DeltaNet` (`in_proj_qkv`, `in_proj_z`, `in_proj_b`, `in_proj_a`, `out_proj`) — суммарно **`1 378 560` (`1.38M`, `0.2055%`)** обучаемых параметров.
2. **`BranchSafeEncoder` (`ContextIndependentEncoder`, раскладка `v3.2`):**
   * В гибридной архитектуре с рекуррентными слоями `Gated DeltaNet` невозможно изолировать варианты ответа внутри одной плоской строки через 2D-маску внимания (в `Kev-0.8B` разворот списка опций менял ответ в **16% случаев**).
   * Кодировщик строит для каждого вопроса `1 + K` изолированных ветвей с общим префиксом документа:
     * **Ветка 0 (вопрос):** `[Задача: task_prompt] + [state] + [Вопрос: instruction] + \nОтвет:` → вектор вопроса `h_ans`.
     * **Ветки `1 .. K` (опции):** `[Задача: task_prompt] + [state] + [Вопрос: instruction] + <option> Опция i </option>` → векторы опций `h_opt,i`, полностью изолированные друг от друга.
3. **`Set-Attention ChoiceHead` (строго в FP32, `41` тензор, `9.46M` параметров):**
   * `task_embedding` + `input_norm` + **2 трансформерных слоя одноглавого двунаправленного Self-Attention (`head_dim = 512`, `MLP`) БЕЗ позиционных эмбеддингов** сопоставляют все `K` вариантов как неупорядоченное множество (`concept_gate = None`, `prefix_memory = "none"` в `v3.2u2`), завершаясь билинейным скорингом (`answer_proj`, `choice_proj`).
   * Вычисление в `FP32` (`torch.autocast(enabled=False)`) + серверная канонизация опций обеспечивают **`0` переключений ответа** при перестановке вариантов (`choice`: `0.0` в HTTP API, `~10⁻⁶` в самой FP32-голове).
4. **`ForkedInferenceRunner` (`Fork-Cache` по сетке 64-токенных чанков `DeltaNet`):**
   * Общий префикс `[Задача + state]` выравнивается кратно 64 токенам (`p_aligned = (P // 64) * 64`) и прогоняется через бэкбон один раз на группу вопросов; состояния `KV` и `DeltaNet` (`conv_states` / `recurrent_states`) клонируются на суффиксы (измеренный выигрыш на `K = 8`: `0.99×–1.22×` — одиночный длинный вопрос `0.99×` — и `−582 МБ` GTT; на `CLINC150 K = 151` против октябрьского прогона без `Fork-Cache`: `2.45×`, `883.5 с` vs `2 168.1 с`, и `−2.3 ГБ` GTT).
   * При `RUDECIDER_FORK_CACHE=1` сервер работает **fail-closed** (тихий откат в naive запрещён), а статус `fork_cache_active` явно публикуется в `/health` и `/v1/models`.
5. **Длинный контекст `E0b v2` (`spike_mean_logit + W_joint = 0.35`) и `raw_logits`:**
   * Документы длиннее одного окна (`2 048` токенов) читаются скользящими окнами (до `16` окон, `stride = 1536`, шапка `256` токенов, теоретическое сплошное покрытие до **`28 913` токенов** + совместное окно `W_joint = 0.35`; более длинные документы читаются разреженной сеткой окон с флагом `state_truncated = True`).
   * Агрегатор по умолчанию **`spike_mean_logit`** взвешивает окна по пиковому отклонению логита над межоконным средним (`max_k(Z_{m,k} - mean_m(Z_{m,k}))`), оставаясь полностью симметричным по ключам опций *(оговорка: выбор агрегатора сделан in-sample на `dev_stand`; `CV5` валидирует out-of-sample подбор `tau_oos`)*.
   * Эндпоинт `/v1/systemone` отдаёт для каждого вопроса `diagnostics[q]["raw_logits"]` в FP32 **до** температурного масштабирования (`T = 1.0`, `b = 0.0`) — это позволяет применять на клиенте калибруемый порог отказа `tau_oos` без потери точности округления вероятностей.
6. **Fail-closed криптографическая верификация при старте:**
   * `artifact_manifest.json` хранит SHA-256 всех артефактов чекпойнта (`rudecider_config.json`, `choice_head.pt`, `calibration.json`, дерево `lora_adapter/`) **и ключевых файлов базовой модели `Qwen/Qwen3.5-0.8B` (конфиг, токенизатор и все шарды весов `*.safetensors`, включая `model.safetensors-00001-of-00001.safetensors`)** (pinned revision `2fc06364715b967f1860aea9cf38778875588b17`). При любом расхождении или удалении секции `base_model` / `calibration` / `lora_adapter` сервер отказывается стартовать.

---

## Сравнительные ориентиры

### 1. Сравнение с западными моделями System 1 (`13 595` задач основных сплитов `lake_dev_v32` + `lake_final_blind`, октябрь 2026)

| Модель | Бэкбон | `lake_final_blind` Choice (`N = 5 142`) | `lake_final_blind` NOUL (`N = 1 862`) | `lake_dev_v32` Long Choice (`N = 2 640`) | `lake_dev_v32` Score nMAE (`N = 1 064`, ↓) | Order Defect (`N = 100`, ↓) | ZEBRA Д2 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `laya-typed-decisions` (421M) | `ModernBERT-large` | `31.87%` | `35.50%` | `19.51%` | `0.3159` | `0 / 100` | FAIL |
| `laya-multilingual` (322M) | `mmBERT-base` | `44.13%` | `65.15%` | `26.67%` | `0.3048` | `0 / 100` | FAIL |
| `Kev-0.8B` (760M) | `Qwen3.5-0.8B` (24L, `r=16`) | `48.15%` | `60.31%` | `40.04%` | `0.2437` | `16 / 100` ❌ | FAIL |
| **`RuDecider-0.8B-v3.2u2` (680M)** | **`Qwen3.5-0.8B` (20L, `r=8`)** | **`75.13%`** | **`82.33%`** | **`72.65%`** | **`0.1237`** | **`0 / 100`** ✅ | **PASS (`5/5`)** ✅ |

*Из общего октябрьского прогона `19 154` решений остальные `5 559` (`lake_calib_v32 1 500`, `ood_dev 831`, `ood_sealed 3 228`) приведены в карточке весов HF; на незнакомых OOD-правилах (`ood_dev` / `ood_sealed`) `Kev-0.8B` опережает `v3.2u2` по `Choice` (`40.89% vs 35.70%`) и калибровке `NOUL ECE` (`0.041 vs 0.257`).*

### 2. Перекрёстное сравнение с `FRIDA-Decisions v0.1.0`, `T-Decision-1-0.8B` и `FRIDA-Decisions-V2-1.8B` (декабрь 2026, `10 267` учтённых в сводках запросов на модель, `T = 1.0`, `b = 0.0`)

| Стенд / Метрика | `RuDecider-0.8B-v3.2u2` *(окт 2026, 0.68B, LoRA 1.38M, 45K St3)* | `FRIDA-Decisions v0.1.0` *(окт 2026, 0.82B, T5-enc, 512)* | `t-tech/T-Decision-1-0.8B` *(0.8B, full FT, 10.2M)* | `ai-forever/FRIDA-Decisions-V2-1.8B` *(1.76B, full FT)* |
| :--- | :---: | :---: | :---: | :---: |
| **`dev_stand`** (`2 048` RU+EN, OOS, до `6 091` ток.): `both_correct` (`fr ≤ 3%`) / `CV5` | **`60.31% / 61.09%`** *(fr short `1.56%` / long `8.59%`)* | `1.41% / 1.56%` *(short `0.98%`; отд. `tau_short` `69.53%`)* | `39.69% / 38.28%` | **`82.97% / 82.66%`** |
| • `NOUL Acc` / `ECE` (↓) / `Brier` (↓) / Когерентность | **`98.83%`** / **`0.0223`** / **`0.1660`** / **`PASS`** | `46.48%` / `0.1412` / `0.4556` / `PASS` | `98.05%` / `0.0868` / `0.2054` / `FAIL` | `97.27%` / `0.0396` / `0.1682` / `PASS` |
| • Latency `short 1q / 4q` → `long M=4 1q / 4q` | `69 / 297` → **`1175 / 2275 мс`** | **`26 / 72`** → `82 / 135 мс` *(512)* | `35 / 146` → `2178 / 8622 мс` | `406 / 1205` → `1987 / 2625 мс` |
| **`artemsnegirev/razvilka`** (`short`, `735` RU, 15 задач): полный / чистый | `62.59% / 62.38%`\* | `89.25% / 89.19%` | `84.35% / 84.27%` | **`90.48% / 90.42%`** |
| • Latency `p50 / p95` / Peak GTT | `47.6 / 111.0 мс` / **`2.82 ГБ`** | **`25.1 / 66.0 мс`** / `3.16 ГБ` | `39.7 / 168.9 мс` / `3.19 ГБ` | `296.6 / 667.5 мс` / `4.22 ГБ` |
| **`clinc150_test1500`** (`1 500` EN, `K = 151`): `in_scope_rank1` / `AUROC OOS` | `70.00%` / `0.8653` *(zero-shot EN)* | `70.25%` / `0.8455` | **`94.83%`** / `0.9614` | `91.67%` / **`0.9670`** |
| • `cv5@fr5% overall` / `ECE10` (↓) / Latency `p50` | `63.53%` / `0.0772` / `573.7 мс` | `62.20%` / **`0.0463`** / `167.0 мс` | **`89.20%`** / `0.0575` / **`124.9 мс`** | `87.93%` / `0.0855` / `1 072.6 мс`\*\* |
| **`RuDecisionBench v2 / v3 / v3.1`** (`2 326` запросов) | | | | |
| • `v2 CoreSkill` / `v2 robustness` / `v3 strict` / `v3 EN-mini` | `0.374 / 0.513 / 0.323 / 0.605` | `0.092 / 0.323 / 0.121 / 0.336` | **`0.724 / 0.757 / 0.661 / 0.796`** | `0.632 / 0.733 / 0.569 / 0.741` |
| • `v2` agreement (`perm / id`) / `v3` `XL..XXXL` / `Wide-K` valid | **`1.00 / 1.00`** / **`0.67/0.67/0.67`** / **`24/24`** | `0.64 / 0.80` / `0.50/0.33/0.17` / **`24/24`** | `0.96 / 1.00` / `0.50/0.67/0.50` / `18/24` | `0.94 / 0.96` / `0.67/0.50/0.67` / **`24/24`** |
| **`Decision Index Lite`** (`37` EN-банков, `3 658` задач) / покрытие | `15.67` / **`3658/3658`** | `7.44` / **`3658/3658`** | **`54.12`** / **`3658/3658`** | `46.41` / `3655/3658`\*\*\* |

*\*На `razvilka/relevance_list` `99.2%` пассажей длиннее лимита опции `64` токена у `v3.2u2`; по `choice` (`500` задач) у `v3.2u2` — `69.0%`.*

*\*\*Для `FRIDA-V2` на `K = 151` указана скорость с same-length бакетированием без паддинга (semantic parity `0/10` флипов, `max_abs_logit_diff = 0.1789`); нативный `model.decide()` — `4 100.1 мс`.*

*\*\*\*На `DI Lite` 3 документа `HoVeR` (`40 355–48 387` токенов) превышают жёсткий лимит контекста `FRIDA-V2` (`32 768` токенов); `RuDecider` (`E0b v2`), `FRIDA v0.1.0` (`state_max = 512`) и `T-Decision` обработали все `3658/3658` строк с `0` HTTP-ошибок (для `v3.2u2` документы длиннее сплошного лимита `28 913` токенов идут разреженной сеткой окон с флагом `state_truncated = True`).*

*Важная оговорка по `FRIDA-Decisions v0.1.0` (`state_max = 512`, `max_row_tokens = 1024` — лимит одной упакованной строки, не всего запроса): модель не предназначена для длинных текстов — вместо отказа с ошибкой она штатно обрезает `state` на 512-м токене (`state_truncated=True`), поэтому на длинных задачах (`dev_stand` long, `RU v3 long_context / XL..XXXL`, длинные банки `DI Lite`) деградирует к угадыванию и получает соответствующие низкие баллы скорера. В `dev_stand` при общем пороге `tau_oos = −5.69` её короткий срез даёт `0.98%` (`rank1 = 98.05%`); значение `69.53%` получается только при отдельном подборе `tau_short = +1.48` на коротком подмножестве. На `razvilka short` (`89.25%`) усечения затронули `23/735` запросов (`1` state, `22` опции; `22/23` решены верно). На коротких аналитических правилах `RU v2/v3` и `Wide-K` низкий результат связан уже не с окном `512`, а со скалярной головой без парного сравнения и чувствительностью к именам ключей (`option_permutation = 0.64`).*

---

## Установка и запуск

### 1. Окружение

Для гибридной архитектуры `Qwen3.5-0.8B` и `Fork-Cache` (`past_key_values`) требуется **`transformers>=5.14.1,<5.40.0`** (проверено на `5.14.1` и `5.24.1`; `5.14.1` — минимальная проверенная версия стека обучения/релиза, а `5.40.0` удаляет `past_key_values`).

Пакет не требует ROCm, Triton, FLA или `causal-conv1d`: на CPU и Apple MPS движок принудительно включает pure-PyTorch путь для `GatedDeltaNet` (даже если в окружении установлен `flash-linear-attention`).

*Матрица проверки платформ:* на реальном железе проверены **Linux ROCm 7.14.1** и **CPU FP32**; пути **CUDA**, **Apple MPS** и **Windows PowerShell** проверены юнит-тестами, но не прогонялись на соответствующем железе.

**Linux / macOS:**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
# Сначала установите PyTorch под своё устройство:
#   CPU:    python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
#   CUDA:   сборка из официального селектора https://pytorch.org/get-started/locally/
#   ROCm:   сборка из официального селектора https://pytorch.org/get-started/locally/
#   Apple MPS: обычная сборка PyTorch для macOS
python -m pip install -e .
# или, после установки PyTorch: python -m pip install -r requirements.txt
```

**Windows (PowerShell):**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
# Установите CPU/CUDA-сборку PyTorch по официальному селектору, затем:
python -m pip install -e .
```

Устройство выбирается автоматически: `CUDA` (включая ROCm-сборку PyTorch) →
`MPS` → `CPU`. Его можно задать явно переменной `DEVICE=cpu` (или алиасом `RUDECIDER_DEVICE=cpu`), `DEVICE=cuda` или
`DEVICE=mps`. Тип бэкбона управляется `RUDECIDER_DTYPE=fp32|fp16|bf16`; по умолчанию
CPU использует FP32, MPS — FP16, CUDA/ROCm — BF16 при его поддержке.

### 2. Запуск HTTP инференс-сервера (`:8008`) из произвольной директории

**Linux / macOS:**

```bash
export RUDECIDER_CHECKPOINT="/path/to/RuDecider-0.8B-v3.2u2"
# Можно указать Hugging Face ID (будет проверен по pinned revision и SHA-256) или локальный каталог:
export RUDECIDER_BASE_MODEL="Qwen/Qwen3.5-0.8B"
export DEVICE=cpu  # или cuda / mps; можно не задавать для автовыбора
export RUDECIDER_STRICT_CHECKPOINT=1
export RUDECIDER_FORK_CACHE=1
export RUDECIDER_MAX_STATE_CHARS=524288
export RUDECIDER_STATE_CHUNKING=1
export RUDECIDER_CHUNK_AGG=spike_mean_logit
export RUDECIDER_CHUNK_HEADER_TOKENS=256
export RUDECIDER_CHUNK_JOINT=1
export RUDECIDER_CHUNK_JOINT_WEIGHT=0.35
export RUDECIDER_MAX_STATE_WINDOWS=16

python -m uvicorn rudecider.serve.app:app --host 0.0.0.0 --port 8008
```

**Windows (PowerShell):**

```powershell
$env:RUDECIDER_CHECKPOINT = "C:\path\to\RuDecider-0.8B-v3.2u2"
$env:RUDECIDER_BASE_MODEL = "Qwen/Qwen3.5-0.8B"
$env:DEVICE = "cpu"  # или cuda
$env:RUDECIDER_STRICT_CHECKPOINT = "1"
$env:RUDECIDER_FORK_CACHE = "1"
$env:RUDECIDER_MAX_STATE_CHARS = "524288"
$env:RUDECIDER_STATE_CHUNKING = "1"
$env:RUDECIDER_CHUNK_AGG = "spike_mean_logit"
$env:RUDECIDER_CHUNK_HEADER_TOKENS = "256"
$env:RUDECIDER_CHUNK_JOINT = "1"
$env:RUDECIDER_CHUNK_JOINT_WEIGHT = "0.35"
$env:RUDECIDER_MAX_STATE_WINDOWS = "16"
python -m uvicorn rudecider.serve.app:app --host 0.0.0.0 --port 8008
```

Если конкретный бэкенд не проходит стартовую самопроверку `Fork-Cache`, запустите
явно с `RUDECIDER_FORK_CACHE=0`; это отключит оптимизацию, но сохранит fail-closed
проверку весов и обычный инференс.

Проверка готовности и статуса `Fork-Cache`:

```bash
curl -s http://localhost:8008/health | jq .
```

**Лимиты и параметры по умолчанию** (актуальные значения отдаёт `GET /v1/models`):

| Параметр | По умолчанию | Env-переменная |
| :--- | :--- | :--- |
| Опций на один `choice` | `255` | `RUDECIDER_MAX_CHOICES` |
| Вопросов на запрос | `128` | `RUDECIDER_MAX_QUESTIONS` |
| Суммарно опций на запрос | `1024` | `RUDECIDER_MAX_TOTAL_OPTIONS` |
| Длина `state`, символов (после рендера) | `524 288` | `RUDECIDER_MAX_STATE_CHARS` |
| Веток (`1 + K`) на GPU-проход | `96` | `RUDECIDER_MAX_BRANCHES_PASS` |
| Агрегатор длинного контекста (`E0b v2`) | `spike_mean_logit` (`W_joint = 0.35`) | `RUDECIDER_CHUNK_AGG` |

---

## Примеры использования

### Пример 1. Мульти-вопросный запрос `/v1/systemone` (`choice` + `noul` + `score`)

```bash
curl -s http://localhost:8008/v1/systemone \
  -H "Content-Type: application/json" \
  -d '{
    "state": "Срочно! Клиент ООО «Вектор» сообщает, что после ночного обновления шлюза не проходят возвраты по СБП (ошибка ERR_SBP_TIMEOUT). Реестр за вчера не закрыт, бухгалтерия ждёт исправления до 14:00 МСК, иначе грозят отключить эквайринг.",
    "questions": {
      "route": {
        "type": "choice",
        "instructions": "Выберите профильную линию для маршрутизации обращения.",
        "options": [
          "Первая линия поддержки (восстановление доступа и паролей)",
          "Дежурная смена платёжного шлюза и интеграции СБП",
          "Отдел продаж и подключения новых тарифов",
          "HR-департамент"
        ]
      },
      "urgent_24h": {
        "type": "noul",
        "instructions": "Содержит ли обращение жёсткий дедлайн реакции в пределах ближайших 24 часов?"
      },
      "severity": {
        "type": "score",
        "instructions": "Оцените степень критичности инцидента по шкале от 1 до 5 (от меньшего к большему).",
        "options": [
          "1 — Консультационный вопрос без сбоя",
          "2 — Косметический дефект интерфейса",
          "3 — Локальная задержка без блокировки операций",
          "4 — Сбой ключевой функции у клиента",
          "5 — Критический простой платежей и прямой риск оттока"
        ]
      }
    }
  }' | jq .
```

### Пример 2. Фильтр открытого каталога (`tau_oos`) по `diagnostics[q]["raw_logits"]`

Если в списке вариантов есть опция отказа (`oos_key`, например `"none"` — «Ни один из вариантов не подходит»), применяйте порог `tau_oos` к сырым FP32 логитам `raw_logits` из `diagnostics`:

```python
import urllib.request
import json

# Используйте полный float-midpoint из calibration.json (tau_oos_operating_points).
# Откалибровано на ROCm 7.14.1 BF16; при переносе на CPU FP32 / MPS / другой стек проверьте порог локально:
def decide_with_tau_oos(url: str, state: str, instructions: str, options: dict, oos_key: str, tau_oos: float = -3.1475765872387371):
    payload = {
        "state": state,
        "questions": {
            "route": {"type": "choice", "instructions": instructions, "options": options}
        },
    }
    req = urllib.request.Request(
        f"{url}/v1/systemone",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    raw = data["diagnostics"]["route"]["raw_logits"]
    non_oos_keys = [k for k in raw if k != oos_key]
    best_key = max(non_oos_keys, key=lambda k: raw[k])
    margin = raw[best_key] - raw[oos_key]
    decision = oos_key if margin < tau_oos else best_key
    return {"decision": decision, "best_non_oos": best_key, "margin": round(margin, 4), "tau_oos": tau_oos}
```

### Пример 3. Паттерн `fact_to_code` (извлечение фактов System 1 → детерминированный Python-код)

Для задач со взвешенными суммами, многоусловными таблицами и приоритетами исключений рекомендуется не требовать арифметику от одного прохода 0.8B, а извлекать атомарные факты через `RuDecider` и считать бизнес-правило в коде:

```python
import json
import urllib.request

def evaluate_refund_policy(url: str, ticket_text: str) -> dict:
    payload = {
        "state": ticket_text,
        "questions": {
            "is_sbp_failure": {
                "type": "noul",
                "instructions": "Упоминается ли технический сбой платежа или возврата по СБП?",
            },
            "has_deadline_today": {
                "type": "noul",
                "instructions": "Указан ли жёсткий срок решения в течение сегодняшнего дня?",
            },
            "churn_threat": {
                "type": "noul",
                "instructions": "Угрожает ли клиент отключением сервиса или расторжением договора?",
            },
        },
    }
    req = urllib.request.Request(
        f"{url}/v1/systemone",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        ans = json.loads(resp.read().decode("utf-8"))["answers"]

    facts = {k: (v["noul"] >= 0.5) for k, v in ans.items()}
    # Детерминированное правило эскалации (аудируемое и 100% воспроизводимое)
    score = 2 * int(facts["is_sbp_failure"]) + 2 * int(facts["has_deadline_today"]) + 3 * int(facts["churn_threat"])
    priority = "P0_INCIDENT" if score >= 5 else ("P1_HIGH" if score >= 2 else "P2_NORMAL")
    return {"priority": priority, "rule_score": score, "facts": facts}
```

---

## Лицензия

- **Код инференс-движка (`rudecider`):** **Apache 2.0** (`LICENSE`).
- **Базовая модель [`Qwen/Qwen3.5-0.8B`](https://huggingface.co/Qwen/Qwen3.5-0.8B):** **Apache 2.0** (Alibaba Cloud / Qwen Team).
- **Веса прототипа `RuDecider-0.8B-v3.2u2` (публикуются отдельно на HuggingFace):** **CC BY-NC-SA 4.0** (`NOTICE`), поскольку октябрьская обучающая смесь включала `ru_sentiment_score_v2` (содержит RuSentiment под `CC BY-NC-SA 4.0`) и `MultiNLI/XNLI` (`CC BY-SA 4.0`). Для следующего поколения (`v4`) планируется пересборка обучающей смеси без некоммерческих источников под чистый Apache 2.0.
