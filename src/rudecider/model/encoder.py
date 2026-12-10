"""Кодирование входных последовательностей и 2D-маски ветвления для RuDecider."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import AutoTokenizer

from rudecider.contract import DecisionSample, TaskType

TASK_TYPE_INT = {
    TaskType.CHOICE: 0,
    TaskType.NOUL: 1,
    TaskType.SCORE: 2,
}

ANSWER_PROMPT = "Ответ:"


class RuDeciderEncoder:
    """Преобразует DecisionSample в тензоры с 2D маской ветвления."""

    def __init__(
        self,
        tokenizer: AutoTokenizer,
        max_state_tokens: int = 1024,
        max_option_tokens: int = 64,
    ):
        self.tok = tokenizer
        self.max_state_tokens = max_state_tokens
        self.max_option_tokens = max_option_tokens

        # Специальные маркеры границ опций
        self.option_begin = self.tok.encode("<option>")
        self.option_end = self.tok.encode("</option>")
        self.answer_tokens = self.tok.encode(f"\n{ANSWER_PROMPT}")

    def truncate_text(self, text: str, max_tokens: int) -> str:
        tokens = self.tok.encode(text)
        if len(tokens) <= max_tokens:
            return text
        return self.tok.decode(tokens[:max_tokens])

    def encode_sample(self, sample: DecisionSample) -> Dict[str, Any]:
        """Кодирует одну запись в тензорные структуры."""
        # 1. Формируем префикс: [Task Prompt] + [Инструкция / Вопрос] + [Контекст / State]
        truncated_state = self.truncate_text(sample.state, self.max_state_tokens)
        prompt_text = (
            f"{sample.task_prompt}\n"
            f"Вопрос: {sample.instructions}\n\n"
            f"{truncated_state}\n"
        )
        prompt_tokens = self.tok.encode(prompt_text)

        # 2. Формируем токены опций
        option_token_list = []
        for opt in sample.options:
            trunc_opt = self.truncate_text(opt, self.max_option_tokens)
            opt_toks = self.option_begin + self.tok.encode(trunc_opt) + self.option_end
            option_token_list.append(opt_toks)

        # 3. Собираем параллельные координаты position_ids
        input_ids = list(prompt_tokens)
        position_ids = list(range(len(prompt_tokens)))
        spans: List[Tuple[int, int]] = []

        P = len(prompt_tokens)
        # Все опции начинаются с ОДНОГО И ТОГО ЖЕ position_id = P
        for opt_toks in option_token_list:
            start_pos = len(input_ids)
            end_pos = start_pos + len(opt_toks)
            spans.append((start_pos, end_pos))
            input_ids.extend(opt_toks)
            position_ids.extend(range(P, P + len(opt_toks)))

        # 4. Токен ответа идет в конце
        ans_start = len(input_ids)
        input_ids.extend(self.answer_tokens)
        max_pos = max(position_ids) if position_ids else 0
        position_ids.extend(range(max_pos + 1, max_pos + 1 + len(self.answer_tokens)))
        L = len(input_ids)

        # 5. Построение 2D Attention Mask (изоляция опций)
        mask = torch.zeros(L, L, dtype=torch.float32)
        # Prompt видит причинно сам себя
        mask[:P, :P] = torch.tril(torch.ones(P, P))

        # Каждая опция видит Prompt и только свои собственные токены
        for begin, end in spans:
            mask[begin:end, :P] = 1.0
            mask[begin:end, begin:end] = torch.tril(torch.ones(end - begin, end - begin))

        # Answer видит всё
        mask[ans_start:, :ans_start] = 1.0
        mask[ans_start:, ans_start:] = torch.tril(torch.ones(L - ans_start, L - ans_start))

        # Индексы считывания (последний содержательный токен перед </option>)
        choice_read_idx = [end - 1 - len(self.option_end) for _, end in spans]
        answer_end_idx = L - 1

        t_type = TASK_TYPE_INT[sample.task_type]

        return {
            "input_ids": input_ids,
            "position_ids": position_ids,
            "attention_mask": mask,
            "choice_read_idx": choice_read_idx,
            "answer_end_idx": answer_end_idx,
            "task_type": t_type,
            "target": sample.target,
        }

    def collate_batch(self, batch_examples: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """Объединяет примеры в выровненный батч."""
        B = len(batch_examples)
        max_len = max(len(ex["input_ids"]) for ex in batch_examples)
        max_choices = max(len(ex["choice_read_idx"]) for ex in batch_examples)

        pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0

        input_ids = torch.full((B, max_len), pad_id, dtype=torch.long)
        position_ids = torch.zeros((B, max_len), dtype=torch.long)

        # Для 2D масок: паддинговые строки видят только сами себя
        # В transformers 4D маска обычно [B, 1, L, L], где 0 = активно, -1e4 = замаскировано
        attention_mask = torch.eye(max_len).repeat(B, 1, 1)

        choice_read_idx = torch.zeros((B, max_choices), dtype=torch.long)
        choice_mask = torch.zeros((B, max_choices), dtype=torch.bool)
        answer_end_idx = torch.zeros(B, dtype=torch.long)
        task_types = torch.zeros(B, dtype=torch.long)
        targets = torch.zeros(B, dtype=torch.float32)

        for b, ex in enumerate(batch_examples):
            L = len(ex["input_ids"])
            C = len(ex["choice_read_idx"])

            input_ids[b, :L] = torch.tensor(ex["input_ids"], dtype=torch.long)
            position_ids[b, :L] = torch.tensor(ex["position_ids"], dtype=torch.long)
            attention_mask[b, :L, :L] = ex["attention_mask"]

            choice_read_idx[b, :C] = torch.tensor(ex["choice_read_idx"], dtype=torch.long)
            choice_mask[b, :C] = True
            answer_end_idx[b] = ex["answer_end_idx"]
            task_types[b] = ex["task_type"]
            targets[b] = float(ex["target"])

        # Конвертация маски в аддитивную форму для трансформера: 0.0 для разрешенных, -1e4 для запрещенных
        # attention_mask: [B, 1, max_len, max_len]
        additive_mask = torch.where(attention_mask == 0.0, -1e4, 0.0).unsqueeze(1)

        return {
            "input_ids": input_ids,
            "position_ids": position_ids,
            "attention_mask": additive_mask,
            "choice_read_idx": choice_read_idx,
            "choice_mask": choice_mask,
            "answer_end_idx": answer_end_idx,
            "task_type": task_types,
            "targets": targets,
        }
