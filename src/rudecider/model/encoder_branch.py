"""Branch-Safe Option Encoder для RuDecider-0.8B (Фаза 2).

Обеспечивает физическую изоляцию опций на уровне бэкбона:
каждая опция кодируется как независимая строка в параллельном батче:
    Branch_k = [Prompt + State + Option_k + AnswerPrompt]

Это исключает взаимное загрязнение рекуррентных состояний DeltaNet и
причинных сверток Conv1D, гарантируя 100% математическую инвариантность
к порядку перечисления вариантов (Hard Gate B-P1).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import AutoTokenizer

from rudecider.contract import DecisionSample, TaskType
from rudecider.safe_tokenize import SafeTextEncoder

ANSWER_PROMPT = "Ответ:"


@dataclass(frozen=True)
class EncodedBranchSample:
    """Результат кодирования одного DecisionSample в независимые ветки."""
    sample_id: str
    task_type: int
    num_options: int
    branch_input_ids: List[List[int]]       # [K, L_k]
    branch_position_ids: List[List[int]]    # [K, L_k]
    choice_gather_indices: List[int]        # [K]
    answer_gather_indices: List[int]        # [K]
    target: float                           # целевое значение (int или float)
    source: str
    domain: str
    diagnostics: Dict[str, int | bool]


class BranchSafeEncoder:
    """Энкодер независимых параллельных веток опций для устранения Order Defect."""

    def __init__(
        self,
        tokenizer: AutoTokenizer,
        max_state_tokens: int = 1024,
        max_option_tokens: int = 64,
    ):
        self.tok = tokenizer
        self.max_state_tokens = max_state_tokens
        self.max_option_tokens = max_option_tokens
        # Служебные строки (`<|im_end|>`, `<think>` …) в тексте запроса не становятся управляющими токенами
        self._safe = SafeTextEncoder(tokenizer)

        # Маркеры границ опций и ответа
        self.option_begin = self._encode("<option>")
        self.option_end = self._encode("</option>")
        self.answer_tokens = self._encode(f"\n{ANSWER_PROMPT}")

    def _encode(self, text: str) -> List[int]:
        """Кодирует текст без добавления специальных токенов (с fallback для кастомных токенизаторов); служебные
        строки внутри текста — обычным BPE (`SafeTextEncoder`, флаг `RUDECIDER_SAFE_TOKENIZE`)."""
        return self._safe.encode(text)

    def truncate_text(self, text: str, max_tokens: int) -> str:
        """Мягкое усечение текста по токенам."""
        tokens = self._encode(text)
        if len(tokens) <= max_tokens:
            return text
        return self.tok.decode(tokens[:max_tokens])

    def tokenize_state_full(self, state: str) -> List[int]:
        """Токенизация контекста без однооконного усечения (для Sliding-Window Chunking в E0b)."""
        return self._encode(state)

    def sample_state_cap(self, sample: DecisionSample, truncate_instructions: bool = False) -> int:
        """Однооконный бюджет токенов state для конкретного вопроса sample."""
        return int(self.max_state_tokens)

    def encode_state(self, state: str) -> List[int]:
        """Кэшируемое кодирование контекста с усечением до max_state_tokens."""
        return self._encode(state)[: self.max_state_tokens]

    def encode_state_with_meta(self, state: str) -> Tuple[List[int], int]:
        """encode_state + честная исходная длина до усечения.

        Нужен API-диагностике: encode_sample(state_tokens=...) видит только уже
        усечённый список и не может отличить обрезанный контекст от полного.
        """
        raw = self._encode(state)
        return raw[: self.max_state_tokens], len(raw)

    def encode_sample(
        self,
        sample: DecisionSample,
        state_tokens: Optional[List[int]] = None,
    ) -> EncodedBranchSample:
        """Кодирует одну запись DecisionSample в K независимых параллельных веток."""
        # 1. Формируем общий префикс задачи
        # Прямое кодирование и срез токенов без промежуточного decode -> encode
        if state_tokens is None:
            state_tokens = self._encode(sample.state)[: self.max_state_tokens]
        prefix_header = f"{sample.task_prompt}\nВопрос: {sample.instructions}\n\n"
        prefix_tokens = self._encode(prefix_header)
        newline_tokens = self._encode("\n")
        prompt_tokens = prefix_tokens + state_tokens + newline_tokens

        # 2. Формируем независимые ветви для каждой опции
        branch_input_ids: List[List[int]] = []
        branch_position_ids: List[List[int]] = []
        choice_gather_indices: List[int] = []
        answer_gather_indices: List[int] = []

        for opt in sample.options:
            opt_raw = self._encode(opt)[: self.max_option_tokens]
            opt_toks = self.option_begin + opt_raw + self.option_end

            # Ветка = Префикс + Опция + Токен ответа
            branch_tokens = list(prompt_tokens) + opt_toks + self.answer_tokens
            L_k = len(branch_tokens)

            # Индекс считывания опции — последний содержательный токен перед </option>
            choice_idx = len(prompt_tokens) + len(opt_toks) - 1 - len(self.option_end)
            # Индекс ответа — последний токен последовательности
            ans_idx = L_k - 1

            branch_input_ids.append(branch_tokens)
            branch_position_ids.append(list(range(L_k)))
            choice_gather_indices.append(choice_idx)
            answer_gather_indices.append(ans_idx)

        # Тип задачи в целочисленном представлении (0: choice, 1: noul, 2: score)
        task_type_int = (
            0 if sample.task_type == TaskType.CHOICE
            else 1 if sample.task_type == TaskType.NOUL
            else 2
        )

        target_val = float(sample.target) if sample.target is not None else 0.0

        return EncodedBranchSample(
            sample_id=sample.id,
            task_type=task_type_int,
            num_options=len(sample.options),
            branch_input_ids=branch_input_ids,
            branch_position_ids=branch_position_ids,
            choice_gather_indices=choice_gather_indices,
            answer_gather_indices=answer_gather_indices,
            target=target_val,
            source=sample.source,
            domain=sample.domain,
            diagnostics={
                "state_tokens_used": len(state_tokens),
                "state_truncated": len(self._encode(sample.state)) > len(state_tokens),
                "max_option_tokens": self.max_option_tokens,
            },
        )

    def collate_batch(
        self,
        samples: List[EncodedBranchSample],
        pad_token_id: int = 0,
        pad_to_multiple_of: Optional[int] = 64,
    ) -> Dict[str, torch.Tensor]:
        """Упаковывает список EncodedBranchSample в тензоры плоского батча веток."""
        B = len(samples)
        if B == 0:
            raise ValueError("Пустой список сэмплов для collate_batch")

        total_branches = sum(s.num_options for s in samples)
        max_k = max(s.num_options for s in samples)

        # Определяем максимальную длину ветки в батче
        max_seq_len = 0
        for s in samples:
            for b_ids in s.branch_input_ids:
                if len(b_ids) > max_seq_len:
                    max_seq_len = len(b_ids)

        # Бакетирование длины (128, 256, 384, 512, 576) для исключения постоянного JIT-перебора hipBLASLt
        for b_step in (128, 256, 384, 512, 576):
            if max_seq_len <= b_step:
                max_seq_len = b_step
                break
        else:
            if pad_to_multiple_of is not None and pad_to_multiple_of > 0:
                max_seq_len = ((max_seq_len + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of

        # Выделяем тензоры для плоского батча [Total_Branches, max_seq_len]
        flat_input_ids = torch.full((total_branches, max_seq_len), pad_token_id, dtype=torch.long)
        flat_attention_mask = torch.zeros((total_branches, max_seq_len), dtype=torch.bool)
        flat_position_ids = torch.zeros((total_branches, max_seq_len), dtype=torch.long)

        choice_gather_idx = torch.zeros(total_branches, dtype=torch.long)
        answer_gather_idx = torch.zeros(total_branches, dtype=torch.long)
        branch_to_sample_idx = torch.zeros(total_branches, dtype=torch.long)
        branch_to_option_idx = torch.zeros(total_branches, dtype=torch.long)

        # Маски и метаданные на уровне батча сэмплов [B, ...]
        choice_mask = torch.zeros((B, max_k), dtype=torch.bool)
        task_types = torch.zeros(B, dtype=torch.long)
        targets = torch.zeros(B, dtype=torch.float32)

        branch_cursor = 0
        for b_idx, s in enumerate(samples):
            task_types[b_idx] = s.task_type
            targets[b_idx] = s.target
            choice_mask[b_idx, : s.num_options] = True

            for opt_idx in range(s.num_options):
                b_ids = s.branch_input_ids[opt_idx]
                b_pos = s.branch_position_ids[opt_idx]
                L = len(b_ids)

                flat_input_ids[branch_cursor, :L] = torch.tensor(b_ids, dtype=torch.long)
                flat_attention_mask[branch_cursor, :L] = True
                flat_position_ids[branch_cursor, :L] = torch.tensor(b_pos, dtype=torch.long)

                choice_gather_idx[branch_cursor] = s.choice_gather_indices[opt_idx]
                answer_gather_idx[branch_cursor] = s.answer_gather_indices[opt_idx]
                branch_to_sample_idx[branch_cursor] = b_idx
                branch_to_option_idx[branch_cursor] = opt_idx

                branch_cursor += 1

        return {
            "input_ids": flat_input_ids,
            "attention_mask": flat_attention_mask,
            "position_ids": flat_position_ids,
            "choice_gather_idx": choice_gather_idx,
            "answer_gather_idx": answer_gather_idx,
            "branch_to_sample_idx": branch_to_sample_idx,
            "branch_to_option_idx": branch_to_option_idx,
            "choice_mask": choice_mask,
            "task_type": task_types,
            "targets": targets,
            "sample_ids": [sample.sample_id for sample in samples],
            "sources": [sample.source for sample in samples],
            "domains": [sample.domain for sample in samples],
            "diagnostics": [sample.diagnostics for sample in samples],
        }

