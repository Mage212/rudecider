"""Единый контракт данных RuDecider (Russian Foundation Decision Model).

Стандарт совместим со спецификацией TypeSafe Jev и BEV-decider:
- Поддерживает 3 контракта: CHOICE (выбор из K вариантов), NOUL (булево Yes/No), SCORE (порядковая шкала).
- Строгая валидация типов, изоляция пустых/битых значений по ml-best-practices.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
from enum import Enum
from typing import Any, Dict, List, Optional, Union


class TaskType(str, Enum):
    CHOICE = "choice"
    NOUL = "noul"
    SCORE = "score"


# Канонические системные подсказки для каждого типа задач (на русском языке)
TASK_PROMPTS = {
    TaskType.CHOICE: "Выберите наиболее подходящий вариант из предложенных.",
    TaskType.NOUL: "Ответьте да или нет на основе контекста.",
    TaskType.SCORE: "Оцените утверждение по предложенной шкале.",
}

# Специальное значение target для CHOICE (равномерный таргет 1/K) и NOUL (p_yes = 0.5) при missing_evidence
UNIFORM_TARGET: int = -1
UNIFORM_CHOICE_TARGET: int = UNIFORM_TARGET


@dataclasses.dataclass(frozen=True)
class DecisionSample:
    """Единая запись задачи принятия решений."""

    id: str
    task_type: TaskType
    instructions: str
    state: str
    options: List[str]
    # Дефолты для инференс-пути (пример быстрого старта из карточки модели);
    # тренировочные загрузчики озера всегда передают поля явно.
    target: Union[int, float] = 0
    source: str = "inference"
    domain: str = "general"
    task_prompt: Optional[str] = None
    target_key: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    # Ослабление контракта только для API-пути (спека System One разрешает пустой state);
    # тренировочные данные и датасеты продолжают требовать непустой state.
    allow_empty_state: bool = False
    # Тоже только API-путь: публичные бенчмарки содержат опции, различающиеся
    # лишь регистром (GPQA "10 mW"/"10 MW") и пустые опции-удаления (Humicroedit);
    # для модели это валидные ветки, 400 здесь — ложный отказ валидации.
    allow_loose_options: bool = False

    def __post_init__(self):
        # Автоматическая подстановка канонического промпта при отсутствии
        if self.task_prompt is None:
            object.__setattr__(self, "task_prompt", TASK_PROMPTS[self.task_type])
        self.validate()

    def validate(self) -> None:
        """Строгая проверка валидности по протоколу ml-best-practices."""
        if not self.id or not isinstance(self.id, str) or not self.id.strip():
            raise ValueError(f"Некорректный id: {self.id!r}")

        if not self.instructions or not isinstance(self.instructions, str) or not self.instructions.strip():
            raise ValueError(f"Пустая инструкция (question) в записи {self.id}")

        if not self.state or not isinstance(self.state, str) or not self.state.strip():
            if not (self.allow_empty_state and isinstance(self.state, str)):
                raise ValueError(f"Пустой контекст (state) в записи {self.id}")

        if not self.options or not isinstance(self.options, list):
            raise ValueError(f"Опции должны быть непустым списком в записи {self.id}")

        for i, opt in enumerate(self.options):
            if not isinstance(opt, str):
                raise ValueError(f"Пустая или нестроковая опция #{i} в записи {self.id}")
            if not opt.strip() and not self.allow_loose_options:
                raise ValueError(f"Пустая или нестроковая опция #{i} в записи {self.id}")

        # Проверка дублей среди опций (критический дефект данных)
        if not self.allow_loose_options:
            cleaned_opts = [o.strip().lower() for o in self.options]
            if len(cleaned_opts) != len(set(cleaned_opts)):
                raise ValueError(f"Обнаружены дубликаты среди опций в записи {self.id}: {self.options}")

        # Проверка соответствия целевого значения типу контракта
        if self.task_type == TaskType.CHOICE:
            if isinstance(self.target, bool) or not isinstance(self.target, int):
                raise ValueError(f"Цель для choice должна быть целочисленным индексом, получено: {type(self.target)} в {self.id}")
            is_uniform = bool(self.metadata and self.metadata.get("uniform_target") is True)
            if is_uniform:
                if self.target != UNIFORM_CHOICE_TARGET:
                    raise ValueError(
                        f"При uniform_target=True ожидается target={UNIFORM_CHOICE_TARGET}, получено: {self.target} в {self.id}"
                    )
            elif self.target < 0 or self.target >= len(self.options):
                raise ValueError(f"Индекс цели {self.target} вне диапазона [0, {len(self.options)-1}] в {self.id}")
            if len(self.options) < 2:
                raise ValueError(f"Для choice требуется как минимум 2 опции, получено {len(self.options)} в {self.id}")

        elif self.task_type == TaskType.NOUL:
            is_uniform = bool(self.metadata and self.metadata.get("uniform_target") is True)
            if is_uniform:
                if isinstance(self.target, bool) or self.target != UNIFORM_TARGET:
                    raise ValueError(
                        f"При uniform_target=True для noul ожидается target={UNIFORM_TARGET}, получено: {self.target} в {self.id}"
                    )
            elif isinstance(self.target, bool) or self.target not in (0, 1):
                raise ValueError(f"Цель для noul должна быть 0 или 1, получено: {self.target} в {self.id}")
            if len(self.options) != 2:
                raise ValueError(f"Для noul требуется ровно 2 опции (Нет/Да), получено {len(self.options)} в {self.id}")

        elif self.task_type == TaskType.SCORE:
            if isinstance(self.target, bool) or not isinstance(self.target, (int, float)):
                raise ValueError(f"Цель для score должна быть числом, получено: {self.target} в {self.id}")
            if len(self.options) < 2:
                raise ValueError(f"Для score требуется как минимум 2 опции шкалы, получено {len(self.options)} в {self.id}")
            max_score = float(len(self.options) - 1)
            if self.target < 0.0 or self.target > max_score:
                raise ValueError(f"Оценка {self.target} вне диапазона шкалы [0, {max_score}] в {self.id}")

    def to_dict(self) -> Dict[str, Any]:
        """Сериализация в словарь для JSONL / Parquet."""
        return {
            "id": self.id,
            "task_type": self.task_type.value,
            "task_prompt": self.task_prompt,
            "instructions": self.instructions,
            "state": self.state,
            "options": self.options,
            "target": self.target,
            "target_key": self.target_key,
            "source": self.source,
            "domain": self.domain,
            "metadata": self.metadata or {},
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> DecisionSample:
        """Десериализация из словаря."""
        sample = cls(
            id=data["id"],
            task_type=TaskType(data["task_type"]),
            task_prompt=data.get("task_prompt"),
            instructions=data["instructions"],
            state=data["state"],
            options=data["options"],
            target=data["target"],
            target_key=data.get("target_key"),
            source=data["source"],
            domain=data.get("domain", "general"),
            metadata=data.get("metadata"),
        )
        sample.validate()
        return sample

    @staticmethod
    def generate_id(source: str, content: str) -> str:
        """Генерация детерминированного хеш-идентификатора."""
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]
        return f"{source}_{digest}"


def render_option_text(value: Any) -> str:
    """Детерминированный рендер значения criteria/опции в текст для энкодера.

    Строки проходят как есть (байт-в-байт с прежним поведением); любые другие
    JSON-значения (числа, bool, None, списки, словари) рендерятся каноническим
    JSON (sort_keys — стабильность для канонизации опций и воспроизводимости),
    а не Python-``str()`` (который даёт repr с одинарными кавычками и "True").
    """
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(", ", ": "))


@dataclasses.dataclass(frozen=True)
class DecisionQuestion:
    """Один целевой вопрос в рамках состояния (BEV Question format)."""
    type: TaskType
    instructions: str
    options: List[str]
    target: Union[int, float]
    target_key: Optional[str] = None
    criteria: Optional[Union[Dict[str, str], List[str]]] = None
    metadata: Optional[Dict[str, Any]] = None

    @staticmethod
    def normalize_criteria_to_options(crit: Union[Dict[str, Any], List[str]]) -> tuple[List[str], List[str]]:
        """Преобразует criteria (словарь или список) в список опций и ключей.
        Возвращает: (options, keys)
        Ключи словаря используются только для обратного отображения ответа.
        В языковой encoder передаются исключительно описания вариантов: произвольный
        API key не должен менять семантику или скрытое представление option.

        Семантика System One (Jev, kev/api.py option_text): ключ словаря — ИМЯ
        опции, значение — описание (легально None/""). None/""-описание -> текст
        опции = сам ключ. Если значения нестроковые или конфликтуют (дубли
        после casefold — напр. одинаковые списки цветов у двух ключей в cfcolor),
        ключ включается в текст «ключ: значение»: модель видит, ЧТО выбирает,
        и ветки остаются различимыми. Уникальные строковые описания проходят
        как есть (байт-в-байт, прежнее поведение).
        """
        if isinstance(crit, dict):
            keys = [str(k) for k in crit.keys()]
            # (текст опции, bare — описание отсутствует, текст = голый ключ)
            pairs = [
                (str(k), True)
                if crit[k] is None or (isinstance(crit[k], str) and not crit[k].strip())
                else (render_option_text(crit[k]), False)
                for k in crit.keys()
            ]
            rendered = [p[0] for p in pairs]
            has_non_str = any(
                not isinstance(v, str) and v is not None for v in crit.values()
            )
            has_dup = len({r.strip().casefold() for r in rendered}) != len(rendered)
            if has_non_str or has_dup:
                rendered = [r if bare else f"{k}: {r}" for k, (r, bare) in zip(keys, pairs)]
            return rendered, keys
        elif isinstance(crit, list):
            keys = [str(i) for i in range(len(crit))]
            options = [render_option_text(opt) for opt in crit]
            return options, keys
        raise ValueError(f"Criteria должна быть dict или list, получено: {type(crit)}")

    @staticmethod
    def normalize_noul_criteria(
        crit: Optional[Union[Dict[str, Any], List[str]]],
    ) -> tuple[List[str], List[str]]:
        """Return NOUL options in canonical [false, true] semantic order.

        Lists are explicitly interpreted as ``[false, true]``.  Dictionaries
        use recognizable semantic keys; unknown dict keys are rejected to
        prevent silently swapping the meaning of ``P(true)``.

        Спека System One (kev/api.py): критерий может быть пустым словарём или
        содержать лишь часть семантических ключей; описание None/"" у ключа
        означает каноническую опцию («Нет»/«Да»). Отсутствующий ключ тоже
        даёт каноническую опцию (c.get("false") в эталоне).

        Строка-критерий (PhishNChips и другие сьюты шлют описание признака
        строкой) трактуется как описание проверяемого утверждения — Да-полюс:
        -> ["Нет", <строка>]; симметрично dict {"true": <описание>}.
        """
        if crit is None:
            return ["Нет", "Да"], ["0", "1"]

        def _noul_value(value: Any, default: str) -> str:
            if value is None or (isinstance(value, str) and not value.strip()):
                return default
            return render_option_text(value)

        if isinstance(crit, str):
            return (["Нет", crit] if crit.strip() else ["Нет", "Да"]), ["0", "1"]
        if isinstance(crit, list):
            if len(crit) != 2:
                raise ValueError("NOUL list criteria must contain exactly [false, true]")
            return [_noul_value(crit[0], "Нет"), _noul_value(crit[1], "Да")], ["0", "1"]
        if not isinstance(crit, dict):
            raise ValueError("NOUL criteria must be a two-element list or semantic dict")

        false_aliases = {"0", "false", "no", "нет", "negative"}
        true_aliases = {"1", "true", "yes", "да", "positive"}
        false_item = None
        true_item = None
        recognized = False
        for key, value in crit.items():
            normalized = str(key).strip().lower()
            if normalized in false_aliases:
                recognized = True
                false_item = (str(key), _noul_value(value, "Нет"))
            elif normalized in true_aliases:
                recognized = True
                true_item = (str(key), _noul_value(value, "Да"))
        if not recognized and crit:
            raise ValueError(
                "NOUL dict keys must identify false/true semantics "
                "(for example {'false': ..., 'true': ...})"
            )
        if false_item is None:
            false_item = ("0", "Нет")
        if true_item is None:
            true_item = ("1", "Да")
        return [false_item[1], true_item[1]], [false_item[0], true_item[0]]

    def validate(self, parent_id: str, q_name: str) -> None:
        if not self.instructions or not isinstance(self.instructions, str) or not self.instructions.strip():
            raise ValueError(f"Пустые инструкции в вопросе {q_name} (запись {parent_id})")
        if not self.options or not isinstance(self.options, list):
            raise ValueError(f"Опции должны быть списком в вопросе {q_name} (запись {parent_id})")
        for opt in self.options:
            if not isinstance(opt, str) or not opt.strip():
                raise ValueError(f"Пустая опция в вопросе {q_name} (запись {parent_id})")
        cleaned_opts = [o.strip().lower() for o in self.options]
        if len(cleaned_opts) != len(set(cleaned_opts)):
            raise ValueError(f"Дубликаты опций в вопросе {q_name} (запись {parent_id})")
        if self.type == TaskType.CHOICE:
            if len(self.options) < 2:
                raise ValueError(f"Для choice требуется как минимум 2 опции в {q_name} ({parent_id})")
            is_uniform = bool(self.metadata and self.metadata.get("uniform_target") is True)
            if is_uniform:
                if isinstance(self.target, bool) or self.target != UNIFORM_CHOICE_TARGET:
                    raise ValueError(f"Некорректный uniform target для choice в {q_name} ({parent_id}): {self.target}")
            elif isinstance(self.target, bool) or not isinstance(self.target, int) or self.target < 0 or self.target >= len(self.options):
                raise ValueError(f"Некорректный target для choice в {q_name} ({parent_id})")
        elif self.type == TaskType.NOUL:
            if len(self.options) != 2:
                raise ValueError(f"Для noul требуется ровно 2 опции (Нет/Да) в {q_name} ({parent_id})")
            is_uniform = bool(self.metadata and self.metadata.get("uniform_target") is True)
            if is_uniform:
                if isinstance(self.target, bool) or self.target != UNIFORM_TARGET:
                    raise ValueError(f"Некорректный uniform target для noul в {q_name} ({parent_id}): {self.target}")
            elif isinstance(self.target, bool) or self.target not in (0, 1):
                raise ValueError(f"Некорректный target для noul в {q_name} ({parent_id})")
        elif self.type == TaskType.SCORE:
            if len(self.options) < 2:
                raise ValueError(f"Для score требуется как минимум 2 опции шкалы в {q_name} ({parent_id})")
            max_score = float(len(self.options) - 1)
            if isinstance(self.target, bool) or not isinstance(self.target, (int, float)) or self.target < 0.0 or self.target > max_score:
                raise ValueError(f"Некорректный target для score в {q_name} ({parent_id}): {self.target} вне диапазона [0, {max_score}]")

    def to_dict(self) -> Dict[str, Any]:
        d = {
            "type": self.type.value,
            "instructions": self.instructions,
            "options": self.options,
            "target": self.target,
        }
        if self.target_key is not None:
            d["target_key"] = self.target_key
        if self.criteria is not None:
            d["criteria"] = self.criteria
        if self.metadata is not None:
            d["metadata"] = self.metadata
        return d

    @classmethod
    def from_dict(cls, data: Dict[str, Any], parent_id: str = "", q_name: str = "") -> DecisionQuestion:
        raw_options = data.get("options")
        raw_target = data.get("target", data.get("label"))
        raw_type = TaskType(data["type"])
        raw_instructions = data.get("instructions", "")

        if raw_options is None and "criteria" in data:
            crit = data["criteria"]
            if raw_type == TaskType.NOUL:
                raw_options, _ = cls.normalize_noul_criteria(crit)
            elif isinstance(crit, dict):
                raw_options, option_keys = cls.normalize_criteria_to_options(crit)
                if isinstance(raw_target, str) and raw_target in option_keys:
                    raw_target = option_keys.index(raw_target)
            elif isinstance(crit, list):
                raw_options = [render_option_text(x) for x in crit]

        if raw_type == TaskType.NOUL:
            if raw_options is None:
                raw_options = ["Нет", "Да"]
            if isinstance(raw_target, bool):
                raw_target = 1 if raw_target else 0

        metadata = dict(data.get("metadata") or {})
        if isinstance(data.get("criteria"), dict):
            metadata.setdefault("option_keys", [str(k) for k in data["criteria"].keys()])

        q = cls(
            type=raw_type,
            instructions=raw_instructions,
            options=raw_options or [],
            target=raw_target,
            target_key=data.get("target_key"),
            criteria=data.get("criteria"),
            metadata=metadata or None,
        )
        q.validate(parent_id, q_name)
        return q


@dataclasses.dataclass(frozen=True)
class DecisionStateRecord:
    """Единая мульти-вопросная запись состояния (BEV State Format)."""
    id: str
    state: str
    questions: Dict[str, DecisionQuestion]
    meta: Dict[str, Any]

    def validate(self) -> None:
        if not self.id:
            raise ValueError("Пустой id состояния")
        if not self.state or not isinstance(self.state, str):
            raise ValueError(f"Пустой контекст (state) в записи {self.id}")
        if not self.questions:
            raise ValueError(f"Отсутствуют вопросы в записи {self.id}")
        for q_name, q in self.questions.items():
            q.validate(self.id, q_name)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "state": self.state,
            "questions": {k: v.to_dict() for k, v in self.questions.items()},
            "meta": self.meta,
        }

    def to_decision_samples(self) -> List[DecisionSample]:
        """Преобразует мульти-вопросное состояние в плоские образцы DecisionSample."""
        samples = []
        extra_meta = {
            k: self.meta[k]
            for k in ("variant", "family", "pair_id", "twin_type", "threshold_side", "time_mode", "polarity")
            if self.meta.get(k) is not None
        }
        for q_name, q in self.questions.items():
            sample_id = f"{self.id}_{q_name}"
            sample = DecisionSample(
                id=sample_id,
                task_type=q.type,
                instructions=q.instructions,
                state=self.state,
                options=q.options,
                target=q.target,
                target_key=q.target_key,
                source=self.meta.get("source", "unknown"),
                domain=self.meta.get("domain", "general"),
                metadata={
                    "state_id": self.id,
                    "question_name": q_name,
                    "schema_family_id": self.meta.get("schema_family_id"),
                    "semantic_group_id": self.meta.get("semantic_group_id"),
                    **extra_meta,
                    **(self.meta.get("metadata") or {}),
                    **(q.metadata or {}),
                }
            )
            samples.append(sample)
        return samples

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> DecisionStateRecord:
        rec_id = data.get("id") or DecisionSample.generate_id(data.get("meta", {}).get("source", "state"), data["state"])
        questions = {
            k: DecisionQuestion.from_dict(v, parent_id=rec_id, q_name=k)
            for k, v in data["questions"].items()
        }
        rec = cls(
            id=rec_id,
            state=data["state"],
            questions=questions,
            meta=data.get("meta", {}),
        )
        rec.validate()
        return rec
