"""Context-independent option encoder for RuDecider v3.1.

The v3 BranchSafeEncoder physically separates option rows, but derives the
sample-level answer/context vector by averaging answer vectors from those rows.
That vector can still drift with the option set and floating-point reduction.

This encoder adds one dedicated context row per sample:

    Context = [task + instruction + state + AnswerPrompt]
    Option_i = [task + instruction + state + <option> option_i </option>]

The decision head receives the context vector from the dedicated row and option
vectors from physically independent rows.  Therefore the context representation
is independent of option count and order by construction.

Layouts (``layout``):
  * ``v31`` — instruction BEFORE the state (shown above).  The shared prefix
    therefore includes the instruction and differs per question.
  * ``v32`` — instruction AFTER the state:

        Context = [task + state + Вопрос: instruction + AnswerPrompt]
        Option_i = [task + state + Вопрос: instruction + <option> ... </option>]

    The ``task + state`` head is identical for every question of the same task
    type asked over the same state.
  * ``v33`` — both ``task_prompt`` and ``instruction`` AFTER the state:

        Context = [state + task + Вопрос: instruction + AnswerPrompt]
        Option_i = [state + task + Вопрос: instruction + <option> ... </option>]

    The ``state`` head (``fork_prefix_len``) is identical for EVERY question
    asked over the same state regardless of task type (CHOICE, NOUL, SCORE),
    enabling cross-task prefix sharing in ``ForkedInferenceRunner``.

Option list (``option_list="sorted"``, только ``v33``; Step 2.3a, рукав B):
после вопроса добавляется общий для всех строк блок ``Варианты:`` со списком
опций, отсортированным по тексту (порядок подачи опций на него не влияет):

        Context = [state + task + Вопрос: instruction + Варианты: ... + AnswerPrompt]
        Option_i = [state + task + Вопрос: instruction + Варианты: ... + <option> ... </option>]

Общий форк-префикс (``state``) при этом не меняется. Блок ограничен
``max_option_list_tokens``; на ту же величину уменьшается кап state.
"""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch

from rudecider.contract import DecisionSample, TaskType
from rudecider.model.encoder_branch import ANSWER_PROMPT, BranchSafeEncoder


@dataclass(frozen=True)
class EncodedContextOptionSample:
    sample_id: str
    task_type: int
    num_options: int
    context_input_ids: List[int]
    context_position_ids: List[int]
    context_gather_index: int
    branch_input_ids: List[List[int]]
    branch_position_ids: List[List[int]]
    choice_gather_indices: List[int]
    target: float
    source: str
    domain: str
    diagnostics: Dict[str, int | bool]
    # Длина общего форк-префикса (state для v33; task + state для v32;
    # task + instruction + state для v31). 0 = «не отслежен» — форк-раннер
    # откатывается к границе «вся строка минус ответный хвост».
    fork_prefix_len: int = 0


class ContextIndependentEncoder(BranchSafeEncoder):
    """Encode one dedicated context row plus independent option rows."""

    def __init__(
        self,
        tokenizer,
        max_state_tokens: int = 512,
        max_option_tokens: int = 64,
        max_total_tokens: int = 768,
        layout: str = "v31",
        max_instruction_tokens: Optional[int] = None,
        num_concept_slots: int = 0,
        strict_dense_positions: bool = False,
        option_list: str = "none",
        max_option_list_tokens: int = 256,
    ):
        super().__init__(
            tokenizer=tokenizer,
            max_state_tokens=max_state_tokens,
            max_option_tokens=max_option_tokens,
        )
        if max_total_tokens < 32:
            raise ValueError("max_total_tokens must be at least 32")
        if layout not in ("v31", "v32", "v33"):
            raise ValueError(f"Unknown layout: {layout!r} (expected 'v31', 'v32', or 'v33')")
        self.max_total_tokens = int(max_total_tokens)
        self.layout = layout
        if max_instruction_tokens is None:
            self.max_instruction_tokens = 288 if layout == "v33" else 256
        else:
            self.max_instruction_tokens = int(max_instruction_tokens)
        if int(num_concept_slots) != 0:
            raise ValueError("Experimental concept slots (num_concept_slots > 0) are not supported in the release inference engine")
        self.num_concept_slots = 0
        self.strict_dense_positions = bool(strict_dense_positions)
        if option_list not in ("none", "sorted"):
            raise ValueError(f"Unknown option_list: {option_list!r} (expected 'none' or 'sorted')")
        if option_list != "none" and layout != "v33":
            raise ValueError("option_list поддерживается только для layout='v33'")
        self.option_list = option_list
        self.max_option_list_tokens = int(max_option_list_tokens) if option_list != "none" else 0

    def _truncate_tail(self, tokens: List[int], cap: int) -> List[int]:
        """Мягкое усечение блока до cap токенов с гарантированным терминальным
        переносом строки: обрезанный хвост не должен склеиваться вплотную с
        последующей разметкой строки (state / <option>)."""
        if len(tokens) <= cap:
            return tokens
        out = list(tokens[:cap])
        newline = self._encode("\n")
        if out[-len(newline):] != newline:
            out = out[: cap - len(newline)] + list(newline)
        return out

    def _protected_prefix(self, sample: DecisionSample, truncate_instructions: bool = False) -> tuple[List[int], bool]:
        # Task/instruction are protected from truncation.  If they alone exceed
        # the contract budget, reject instead of silently deleting semantics;
        # на API-пути (truncate_instructions=True) — мягкое усечение хвоста.
        text = f"{sample.task_prompt}\nВопрос: {sample.instructions}\n\n"
        tokens = self._encode(text)
        reserve = len(self.answer_tokens) + len(self.option_begin) + len(self.option_end) + self.max_option_tokens + 1
        if len(tokens) + reserve >= self.max_total_tokens:
            if not truncate_instructions:
                raise ValueError(
                    f"Protected task/instruction consumes {len(tokens)} tokens; "
                    f"cannot fit max_total_tokens={self.max_total_tokens}"
                )
            return self._truncate_tail(tokens, self.max_total_tokens - reserve - 1), True
        return tokens, False

    def _state_tokens(self, sample: DecisionSample, prefix_tokens: List[int]) -> tuple[List[int], int]:
        raw = self._encode(sample.state)
        # Reserve the maximum possible option branch.  The same state prefix is
        # then used in the context row and every option row.
        fixed = (
            len(prefix_tokens)
            + 1  # newline separator
            + len(self.option_begin)
            + self.max_option_tokens
            + len(self.option_end)
            + len(self.answer_tokens)
        )
        available = max(0, self.max_total_tokens - fixed)
        used_cap = min(self.max_state_tokens, available)
        return raw[:used_cap], len(raw)

    def sample_state_cap(self, sample: DecisionSample, truncate_instructions: bool = False) -> int:
        """Однооконный бюджет токенов state для конкретного вопроса в раскладках v31/v32/v33."""
        if self.layout == "v33":
            self._question_v33(sample, truncate_instructions)
            return int(self._state_cap_v33())
        if self.layout == "v32":
            prefix_tokens = self._task_prefix_v32(sample)
            self._question_v32(sample, truncate_instructions)
            return int(self._state_cap_v32(len(prefix_tokens)))
        prefix_tokens, _ = self._protected_prefix(sample, truncate_instructions)
        newline_tokens = self._encode("\n")
        fixed = (
            len(prefix_tokens)
            + len(newline_tokens)
            + len(self.option_begin)
            + self.max_option_tokens
            + len(self.option_end)
            + len(self.answer_tokens)
        )
        return int(min(self.max_state_tokens, max(0, self.max_total_tokens - fixed)))

    def encode_sample(
        self,
        sample: DecisionSample,
        state_tokens: Optional[List[int]] = None,
        truncate_instructions: bool = False,
    ) -> EncodedContextOptionSample:
        """``truncate_instructions`` (API-путь System One): длинные инструкции
        мягко усекаются до бюджета с флагом ``instruction_truncated`` в
        диагностика вместо ValueError; дефолт False сохраняет строгий контракт
        тренировочного пайплайна."""
        if self.layout == "v32":
            return self._encode_sample_v32(sample, state_tokens, truncate_instructions)
        if self.layout == "v33":
            return self._encode_sample_v33(sample, state_tokens, truncate_instructions)
        prefix_tokens, instr_truncated = self._protected_prefix(sample, truncate_instructions)
        newline_tokens = self._encode("\n")
        original_state_len: int
        if state_tokens is None:
            state_tokens, original_state_len = self._state_tokens(sample, prefix_tokens)
        else:
            original_state_len = len(state_tokens)
            # External caches still obey the same deterministic state cap.
            fixed = (
                len(prefix_tokens)
                + len(newline_tokens)
                + len(self.option_begin)
                + self.max_option_tokens
                + len(self.option_end)
                + len(self.answer_tokens)
            )
            state_tokens = list(state_tokens[: min(self.max_state_tokens, max(0, self.max_total_tokens - fixed))])

        common = list(prefix_tokens) + list(state_tokens) + list(newline_tokens)

        context_tokens = common + list(self.answer_tokens)
        if len(context_tokens) > self.max_total_tokens:
            raise RuntimeError("Internal context row exceeded max_total_tokens")
        context_gather_index = len(context_tokens) - 1

        branch_input_ids: List[List[int]] = []
        branch_position_ids: List[List[int]] = []
        choice_gather_indices: List[int] = []
        max_branch_len = 0

        for option in sample.options:
            option_raw = self._encode(option)[: self.max_option_tokens]
            option_tokens = list(self.option_begin) + option_raw + list(self.option_end)
            branch = common + option_tokens
            if len(branch) > self.max_total_tokens:
                raise RuntimeError("Internal option row exceeded max_total_tokens")
            choice_idx = len(common) + len(option_tokens) - 1 - len(self.option_end)
            branch_input_ids.append(branch)
            branch_position_ids.append(list(range(len(branch))))
            choice_gather_indices.append(choice_idx)
            max_branch_len = max(max_branch_len, len(branch))

        task_type_int = (
            0 if sample.task_type == TaskType.CHOICE
            else 1 if sample.task_type == TaskType.NOUL
            else 2
        )
        return EncodedContextOptionSample(
            sample_id=sample.id,
            task_type=task_type_int,
            num_options=len(sample.options),
            context_input_ids=context_tokens,
            context_position_ids=list(range(len(context_tokens))),
            context_gather_index=context_gather_index,
            branch_input_ids=branch_input_ids,
            branch_position_ids=branch_position_ids,
            choice_gather_indices=choice_gather_indices,
            target=float(sample.target) if sample.target is not None else 0.0,
            source=sample.source,
            domain=sample.domain,
            diagnostics={
                "state_truncated": len(state_tokens) < original_state_len,
                "state_tokens_original": original_state_len,
                "state_tokens_used": len(state_tokens),
                "prefix_tokens": len(prefix_tokens),
                "instruction_truncated": instr_truncated,
                "context_tokens": len(context_tokens),
                "max_option_branch_tokens": max_branch_len,
                "max_total_tokens": self.max_total_tokens,
            },
            fork_prefix_len=len(common),
        )

    def _encode_sample_v32(
        self,
        sample: DecisionSample,
        state_tokens: Optional[List[int]] = None,
        truncate_instructions: bool = False,
    ) -> EncodedContextOptionSample:
        """Layout v32: [task + state + Вопрос: instruction + suffix].

        Инструкция стоит ПОСЛЕ state, поэтому общий форк-префикс всех вопросов
        одного запроса — это task + state. Инструкция защищена отдельным
        бюджетом max_instruction_tokens (как защищённый префикс в v31) и НЕ
        входит в кап state — срез state стабилен от вопроса к вопросу.
        """
        prefix_tokens = self._task_prefix_v32(sample)
        question_tokens, instr_truncated = self._question_v32(sample, truncate_instructions)
        newline_tokens = self._encode("\n")
        original_state_len: int
        state_cap = self._state_cap_v32(len(prefix_tokens))
        if state_tokens is None:
            raw = self._encode(sample.state)
            state_tokens = raw[:state_cap]
            original_state_len = len(raw)
        else:
            original_state_len = len(state_tokens)
            state_tokens = list(state_tokens[: min(self.max_state_tokens, state_cap)])

        common = list(prefix_tokens) + list(state_tokens) + list(newline_tokens)

        context_tokens = common + list(question_tokens) + list(self.answer_tokens)
        if len(context_tokens) > self.max_total_tokens:
            raise RuntimeError("Internal context row exceeded max_total_tokens")
        context_gather_index = len(context_tokens) - 1

        branch_input_ids: List[List[int]] = []
        branch_position_ids: List[List[int]] = []
        choice_gather_indices: List[int] = []
        max_branch_len = 0

        for option in sample.options:
            option_raw = self._encode(option)[: self.max_option_tokens]
            option_tokens = list(self.option_begin) + option_raw + list(self.option_end)
            branch = common + list(question_tokens) + option_tokens
            if len(branch) > self.max_total_tokens:
                raise RuntimeError("Internal option row exceeded max_total_tokens")
            choice_idx = len(common) + len(question_tokens) + len(option_tokens) - 1 - len(self.option_end)
            branch_input_ids.append(branch)
            branch_position_ids.append(list(range(len(branch))))
            choice_gather_indices.append(choice_idx)
            max_branch_len = max(max_branch_len, len(branch))

        task_type_int = (
            0 if sample.task_type == TaskType.CHOICE
            else 1 if sample.task_type == TaskType.NOUL
            else 2
        )
        return EncodedContextOptionSample(
            sample_id=sample.id,
            task_type=task_type_int,
            num_options=len(sample.options),
            context_input_ids=context_tokens,
            context_position_ids=list(range(len(context_tokens))),
            context_gather_index=context_gather_index,
            branch_input_ids=branch_input_ids,
            branch_position_ids=branch_position_ids,
            choice_gather_indices=choice_gather_indices,
            target=float(sample.target) if sample.target is not None else 0.0,
            source=sample.source,
            domain=sample.domain,
            diagnostics={
                "state_truncated": len(state_tokens) < original_state_len,
                "state_tokens_original": original_state_len,
                "state_tokens_used": len(state_tokens),
                "prefix_tokens": len(prefix_tokens),
                "instruction_tokens": len(question_tokens),
                "instruction_truncated": instr_truncated,
                "fork_prefix_tokens": len(common),
                "context_tokens": len(context_tokens),
                "max_option_branch_tokens": max_branch_len,
                "max_total_tokens": self.max_total_tokens,
            },
            fork_prefix_len=len(common),
        )

    def _task_prefix_v32(self, sample: DecisionSample) -> List[int]:
        """Защищённый префикс задачи (без инструкции — она ниже по строке)."""
        tokens = self._encode(f"{sample.task_prompt}\n\n")
        reserve = len(self.answer_tokens) + len(self.option_begin) + len(self.option_end) + self.max_option_tokens + 1
        if len(tokens) + self.max_instruction_tokens + reserve >= self.max_total_tokens:
            raise ValueError(
                f"Protected task prefix consumes {len(tokens)} tokens; with instruction budget "
                f"{self.max_instruction_tokens} cannot fit max_total_tokens={self.max_total_tokens}"
            )
        return tokens

    def _question_v32(
        self, sample: DecisionSample, truncate_instructions: bool = False
    ) -> tuple[List[int], bool]:
        """Блок вопроса после state; защищён бюджетом max_instruction_tokens.
        Возвращает (токены, усечена ли инструкция)."""
        tokens = self._encode(f"Вопрос: {sample.instructions}\n")
        if len(tokens) > self.max_instruction_tokens:
            if not truncate_instructions:
                raise ValueError(
                    f"Instruction is {len(tokens)} tokens; exceeds max_instruction_tokens="
                    f"{self.max_instruction_tokens}"
                )
            return self._truncate_tail(tokens, self.max_instruction_tokens), True
        return tokens, False

    def _state_cap_v32(self, prefix_len: int) -> int:
        """Кап state: не зависит от инструкции — срез state стабилен по вопросам.

        Резервируется ПОЛНЫЙ бюджет инструкции (max_instruction_tokens), а не
        её фактическая длина: тогда cap одинаков для всех вопросов запроса и
        форк-префикс task + state побайтово совпадает.
        """
        reserve = (
            1  # newline-разделитель после state
            + len(self.option_begin) + self.max_option_tokens + len(self.option_end)
            + len(self.answer_tokens)
        )
        available = max(0, self.max_total_tokens - prefix_len - self.max_instruction_tokens - reserve)
        return min(self.max_state_tokens, available)

    def _encode_sample_v33(
        self,
        sample: DecisionSample,
        state_tokens: Optional[List[int]] = None,
        truncate_instructions: bool = False,
    ) -> EncodedContextOptionSample:
        """Layout v33: [state + \\n + task_prompt + \\nВопрос: instruction + suffix].

        В отличие от v32, task_prompt перенесён ПОСЛЕ state вместе с инструкцией.
        Общий форк-префикс (common = state + \\n) побайтово идентичен для вопросов
        ВСЕХ типов (choice, noul, score) над одним документом state.
        """
        question_tokens, instr_truncated = self._question_v33(sample, truncate_instructions)
        list_tokens, list_truncated = self._option_list_tokens(sample)
        question_tokens = list(question_tokens) + list_tokens
        newline_tokens = self._encode("\n")
        original_state_len: int
        state_cap = self._state_cap_v33()
        if state_tokens is None:
            raw = self._encode(sample.state)
            state_tokens = raw[:state_cap]
            original_state_len = len(raw)
        else:
            original_state_len = len(state_tokens)
            state_tokens = list(state_tokens[: min(self.max_state_tokens, state_cap)])

        common = list(state_tokens) + list(newline_tokens)

        context_tokens = common + list(question_tokens) + list(self.answer_tokens)
        if len(context_tokens) > self.max_total_tokens:
            raise RuntimeError("Internal context row exceeded max_total_tokens")
        context_gather_index = len(context_tokens) - 1

        branch_input_ids: List[List[int]] = []
        branch_position_ids: List[List[int]] = []
        choice_gather_indices: List[int] = []
        max_branch_len = 0

        for option in sample.options:
            option_raw = self._encode(option)[: self.max_option_tokens]
            option_tokens = list(self.option_begin) + option_raw + list(self.option_end)
            branch = common + list(question_tokens) + option_tokens
            if len(branch) > self.max_total_tokens:
                raise RuntimeError("Internal option row exceeded max_total_tokens")
            choice_idx = len(common) + len(question_tokens) + len(option_tokens) - 1 - len(self.option_end)
            branch_input_ids.append(branch)
            branch_position_ids.append(list(range(len(branch))))
            choice_gather_indices.append(choice_idx)
            max_branch_len = max(max_branch_len, len(branch))

        task_type_int = (
            0 if sample.task_type == TaskType.CHOICE
            else 1 if sample.task_type == TaskType.NOUL
            else 2
        )
        return EncodedContextOptionSample(
            sample_id=sample.id,
            task_type=task_type_int,
            num_options=len(sample.options),
            context_input_ids=context_tokens,
            context_position_ids=list(range(len(context_tokens))),
            context_gather_index=context_gather_index,
            branch_input_ids=branch_input_ids,
            branch_position_ids=branch_position_ids,
            choice_gather_indices=choice_gather_indices,
            target=float(sample.target) if sample.target is not None else 0.0,
            source=sample.source,
            domain=sample.domain,
            diagnostics={
                "state_truncated": len(state_tokens) < original_state_len,
                "state_tokens_original": original_state_len,
                "state_tokens_used": len(state_tokens),
                "prefix_tokens": 0,
                "instruction_tokens": len(question_tokens),
                "instruction_truncated": instr_truncated,
                "fork_prefix_tokens": len(common),
                "context_tokens": len(context_tokens),
                "max_option_branch_tokens": max_branch_len,
                "max_total_tokens": self.max_total_tokens,
                "option_list_tokens": len(list_tokens),
                "option_list_truncated": list_truncated,
            },
            fork_prefix_len=len(common),
        )

    def _option_list_tokens(self, sample: DecisionSample) -> tuple[List[int], bool]:
        """Блок «Варианты:» (опции по возрастанию текста) для option_list='sorted'; пустой при 'none'.

        Детерминирован и не зависит от порядка опций в sample. Если блок длиннее бюджета, опции добавляются по
        порядку сортировки, пока помещаются, затем строка «- …» (флаг truncated).
        """
        if self.option_list == "none":
            return [], False
        budget = self.max_option_list_tokens
        tokens = self._encode("Варианты:\n")
        ellipsis = self._encode("- …\n")
        opts = sorted(str(o) for o in sample.options)
        for i, opt in enumerate(opts):
            line = self._encode(f"- {opt}\n")
            tail = ellipsis if i + 1 < len(opts) else []
            if len(tokens) + len(line) + len(tail) > budget:
                if len(tokens) + len(ellipsis) <= budget:
                    tokens += ellipsis
                return tokens, True
            tokens += line
        return tokens, False

    def _question_v33(
        self, sample: DecisionSample, truncate_instructions: bool = False
    ) -> tuple[List[int], bool]:
        """Блок (task_prompt + Вопрос: instruction) после state для v33.
        Возвращает (токены, усечена ли инструкция)."""
        reserve = (
            len(self.answer_tokens) + len(self.option_begin) + len(self.option_end) + self.max_option_tokens + 1
            + self.max_option_list_tokens
        )
        if self.max_instruction_tokens + reserve >= self.max_total_tokens:
            raise ValueError(
                f"Instruction budget {self.max_instruction_tokens} + reserve {reserve} "
                f"cannot fit max_total_tokens={self.max_total_tokens}"
            )
        tokens = self._encode(f"{sample.task_prompt}\nВопрос: {sample.instructions}\n")
        if len(tokens) > self.max_instruction_tokens:
            if not truncate_instructions:
                raise ValueError(
                    f"Task+Instruction is {len(tokens)} tokens; exceeds max_instruction_tokens="
                    f"{self.max_instruction_tokens}"
                )
            return self._truncate_tail(tokens, self.max_instruction_tokens), True
        return tokens, False

    def _state_cap_v33(self) -> int:
        """Кап state для v33: зависит только от общих бюджетов (без prefix_len)."""
        reserve = (
            1  # newline-разделитель после state
            + len(self.option_begin) + self.max_option_tokens + len(self.option_end)
            + len(self.answer_tokens)
            + self.max_option_list_tokens
        )
        available = max(0, self.max_total_tokens - self.max_instruction_tokens - reserve)
        return min(self.max_state_tokens, available)

    @staticmethod
    def _context_prefix_len(sample: EncodedContextOptionSample) -> int:
        """Длина state + "\\n" в контекстной строке (память документа Step 2.3b); 0, если раскладка её не задаёт."""
        p = int(sample.fork_prefix_len)
        return p if 0 < p <= len(sample.context_input_ids) else 0

    @staticmethod
    def _bucket_length(length: int, multiple: Optional[int]) -> int:
        for bucket in (128, 256, 384, 512, 640, 768, 1024):
            if length <= bucket:
                return bucket
        if multiple and multiple > 0:
            return ((length + multiple - 1) // multiple) * multiple
        return length

    def collate_batch(
        self,
        samples: List[EncodedContextOptionSample],
        pad_token_id: int = 0,
        pad_to_multiple_of: Optional[int] = 64,
    ) -> Dict[str, Any]:
        if not samples:
            raise ValueError("Empty sample list")

        batch_size = len(samples)
        total_options = sum(sample.num_options for sample in samples)
        total_rows = batch_size + total_options
        max_k = max(sample.num_options for sample in samples)
        max_seq_len = max(
            max(len(sample.context_input_ids), *(len(row) for row in sample.branch_input_ids))
            for sample in samples
        )
        max_seq_len = self._bucket_length(max_seq_len, pad_to_multiple_of)

        input_ids = torch.full((total_rows, max_seq_len), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((total_rows, max_seq_len), dtype=torch.bool)
        position_ids = torch.zeros((total_rows, max_seq_len), dtype=torch.long)

        context_row_idx = torch.arange(batch_size, dtype=torch.long)
        context_gather_idx = torch.zeros(batch_size, dtype=torch.long)
        context_prefix_start = torch.zeros(batch_size, dtype=torch.long)  # паддинг правый: state с позиции 0
        context_prefix_len = torch.zeros(batch_size, dtype=torch.long)
        option_row_idx = torch.zeros(total_options, dtype=torch.long)
        choice_gather_idx = torch.zeros(total_options, dtype=torch.long)
        branch_to_sample_idx = torch.zeros(total_options, dtype=torch.long)
        branch_to_option_idx = torch.zeros(total_options, dtype=torch.long)

        choice_mask = torch.zeros((batch_size, max_k), dtype=torch.bool)
        task_type = torch.zeros(batch_size, dtype=torch.long)
        targets = torch.zeros(batch_size, dtype=torch.float32)

        # Dedicated context rows occupy [0, B); option rows [B, B+sum(K)).
        for sample_idx, sample in enumerate(samples):
            row = sample_idx
            ids = sample.context_input_ids
            positions = sample.context_position_ids
            length = len(ids)
            input_ids[row, :length] = torch.tensor(ids, dtype=torch.long)
            attention_mask[row, :length] = True
            position_ids[row, :length] = torch.tensor(positions, dtype=torch.long)
            context_gather_idx[sample_idx] = sample.context_gather_index
            context_prefix_len[sample_idx] = self._context_prefix_len(sample)
            choice_mask[sample_idx, : sample.num_options] = True
            task_type[sample_idx] = sample.task_type
            targets[sample_idx] = sample.target

        option_cursor = 0
        for sample_idx, sample in enumerate(samples):
            for option_idx in range(sample.num_options):
                row = batch_size + option_cursor
                ids = sample.branch_input_ids[option_idx]
                positions = sample.branch_position_ids[option_idx]
                length = len(ids)
                input_ids[row, :length] = torch.tensor(ids, dtype=torch.long)
                attention_mask[row, :length] = True
                position_ids[row, :length] = torch.tensor(positions, dtype=torch.long)
                option_row_idx[option_cursor] = row
                choice_gather_idx[option_cursor] = sample.choice_gather_indices[option_idx]
                branch_to_sample_idx[option_cursor] = sample_idx
                branch_to_option_idx[option_cursor] = option_idx
                option_cursor += 1

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
            "context_row_idx": context_row_idx,
            "context_gather_idx": context_gather_idx,
            "context_prefix_start": context_prefix_start,
            "context_prefix_len": context_prefix_len,
            "option_row_idx": option_row_idx,
            "choice_gather_idx": choice_gather_idx,
            "branch_to_sample_idx": branch_to_sample_idx,
            "branch_to_option_idx": branch_to_option_idx,
            "choice_mask": choice_mask,
            "task_type": task_type,
            "targets": targets,
            "num_backbone_rows": total_rows,
            "sample_ids": [sample.sample_id for sample in samples],
            "sources": [sample.source for sample in samples],
            "domains": [sample.domain for sample in samples],
            "diagnostics": [sample.diagnostics for sample in samples],
        }
