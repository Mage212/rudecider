"""Полная инференс-модель RuDecider: гибридный бэкбон + FP32 Set-Attention ChoiceHead."""
from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from .backbone import RuDeciderBackbone
from .head import ChoiceHead, pool_prefix_chunks


class RuDeciderModel(nn.Module):
    """Объединяет усечённый бэкбон Qwen3.5 и решающую голову ChoiceHead для инференса."""

    def __init__(
        self,
        backbone: RuDeciderBackbone,
        head: ChoiceHead,
    ):
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        task_type: torch.Tensor,
        choice_gather_idx: Optional[torch.Tensor] = None,
        choice_mask: Optional[torch.Tensor] = None,
        answer_gather_idx: Optional[torch.Tensor] = None,
        targets: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Прямой проход legacy_1d, branch_safe или context_independent.

        Сигнатура намеренно совместима с ``collate_batch`` всех трёх энкодеров:
        context-independent не передаёт ``answer_gather_idx``, а legacy использует
        ``choice_read_idx`` / ``answer_end_idx`` вместо branch-индексов.
        """
        if kwargs.get("context_row_idx") is not None and kwargs.get("option_row_idx") is not None:
            if choice_gather_idx is None or choice_mask is None:
                raise ValueError("context_independent forward требует choice_gather_idx и choice_mask")
            return self.forward_context_independent(
                input_ids=input_ids,
                attention_mask=attention_mask,
                task_type=task_type,
                context_row_idx=kwargs["context_row_idx"],
                context_gather_idx=kwargs["context_gather_idx"],
                option_row_idx=kwargs["option_row_idx"],
                choice_gather_idx=choice_gather_idx,
                branch_to_sample_idx=kwargs["branch_to_sample_idx"],
                branch_to_option_idx=kwargs["branch_to_option_idx"],
                choice_mask=choice_mask,
                position_ids=kwargs.get("position_ids"),
                context_prefix_start=kwargs.get("context_prefix_start"),
                context_prefix_len=kwargs.get("context_prefix_len"),
            )

        if kwargs.get("branch_to_sample_idx") is not None:
            if choice_gather_idx is None or choice_mask is None or answer_gather_idx is None:
                raise ValueError("branch_safe forward требует choice_gather_idx, choice_mask и answer_gather_idx")
            return self.forward_branch(
                input_ids=input_ids,
                attention_mask=attention_mask,
                task_type=task_type,
                choice_gather_idx=choice_gather_idx,
                answer_gather_idx=answer_gather_idx,
                branch_to_sample_idx=kwargs["branch_to_sample_idx"],
                branch_to_option_idx=kwargs["branch_to_option_idx"],
                choice_mask=choice_mask,
                position_ids=kwargs.get("position_ids"),
            )

        choice_read_idx = kwargs.get("choice_read_idx")
        answer_end_idx = kwargs.get("answer_end_idx")
        if choice_read_idx is None or answer_end_idx is None or choice_mask is None:
            raise ValueError(
                "legacy_1d forward требует choice_read_idx, answer_end_idx и choice_mask"
            )
        hidden = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=kwargs.get("position_ids"),
        )
        batch_size = input_ids.shape[0]
        batch_idx = torch.arange(batch_size, device=input_ids.device)
        answer_embedding = hidden[batch_idx, answer_end_idx]
        choice_embeddings = hidden[batch_idx.unsqueeze(1), choice_read_idx]

        with torch.autocast(device_type=hidden.device.type, enabled=False):
            logits = self.head(
                choice_embeddings=choice_embeddings.float(),
                choice_mask=choice_mask,
                answer_embedding=answer_embedding.float(),
                task_type=task_type,
            )
            probs = self.head.compute_probabilities(logits, choice_mask, task_type)
        return {
            "logits": logits,
            "probabilities": probs["probabilities"],
            "noul_p_yes": probs["noul_p_yes"],
            "expected_score": probs["expected_score"],
            "loss": None,
        }

    def forward_context_independent(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        task_type: torch.Tensor,
        context_row_idx: torch.Tensor,
        context_gather_idx: torch.Tensor,
        option_row_idx: torch.Tensor,
        choice_gather_idx: torch.Tensor,
        branch_to_sample_idx: torch.Tensor,
        branch_to_option_idx: torch.Tensor,
        choice_mask: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        targets: Optional[torch.Tensor] = None,
        use_concepts: bool = True,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Прямой проход с полной изоляцией ветвей опций (`context_independent_v32`)."""
        hidden = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )
        device = hidden.device
        dtype = hidden.dtype
        batch_size, max_k = choice_mask.shape
        hidden_dim = hidden.shape[-1]

        answer_embedding = hidden[context_row_idx, context_gather_idx]
        option_vectors = hidden[option_row_idx, choice_gather_idx]
        choice_embeddings = torch.zeros(batch_size, max_k, hidden_dim, dtype=dtype, device=device)
        choice_embeddings[branch_to_sample_idx, branch_to_option_idx] = option_vectors

        prefix_memory, prefix_memory_mask = None, None
        if getattr(self.head, "prefix_memory", "none") != "none":
            starts = kwargs.get("context_prefix_start")
            lengths = kwargs.get("context_prefix_len")
            if starts is None or lengths is None:
                raise RuntimeError(
                    "prefix_memory: в батче нет context_prefix_start / context_prefix_len"
                )
            starts = starts.to(device=device)
            lengths = lengths.to(device=device)
            if bool((lengths <= 0).any()):
                raise RuntimeError("prefix_memory: у части примеров нет state в контекстной строке")
            max_len = int(lengths.max().item())
            offsets = torch.arange(max_len, device=device)
            memory_mask = offsets[None, :] < lengths[:, None]
            positions = (starts[:, None] + offsets[None, :]).clamp_max(hidden.shape[1] - 1)
            memory = hidden[context_row_idx.to(device=device)[:, None], positions]
            memory = memory * memory_mask[..., None].to(dtype)
            if self.head.prefix_memory == "chunk64":
                prefix_memory, prefix_memory_mask = pool_prefix_chunks(memory.float(), memory_mask)
            else:
                prefix_memory, prefix_memory_mask = memory.float(), memory_mask

        with torch.autocast(device_type=device.type, enabled=False):
            head_kwargs: Dict[str, Any] = {}
            if prefix_memory is not None:
                head_kwargs["prefix_memory"] = prefix_memory.float()
                head_kwargs["prefix_memory_mask"] = prefix_memory_mask
            logits = self.head(
                choice_embeddings=choice_embeddings.float(),
                choice_mask=choice_mask,
                answer_embedding=answer_embedding.float(),
                task_type=task_type,
                **head_kwargs,
            )
            probs = self.head.compute_probabilities(logits, choice_mask, task_type)
        return {
            "logits": logits,
            "probabilities": probs["probabilities"],
            "noul_p_yes": probs["noul_p_yes"],
            "expected_score": probs["expected_score"],
            "loss": None,
        }

    def forward_branch(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        task_type: torch.Tensor,
        choice_gather_idx: torch.Tensor,
        answer_gather_idx: torch.Tensor,
        branch_to_sample_idx: torch.Tensor,
        branch_to_option_idx: torch.Tensor,
        choice_mask: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
        targets: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> Dict[str, Any]:
        """Прямой проход раскладки `branch_safe` (по одной ветке на опцию)."""
        hidden = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
        )
        device = hidden.device
        dtype = hidden.dtype
        num_branches = input_ids.shape[0]
        batch_size, max_k = choice_mask.shape
        hidden_dim = hidden.shape[-1]

        branch_idx = torch.arange(num_branches, device=device)
        branch_vectors = hidden[branch_idx, choice_gather_idx]
        branch_answer_vectors = hidden[branch_idx, answer_gather_idx]
        choice_embeddings = torch.zeros(batch_size, max_k, hidden_dim, dtype=dtype, device=device)
        choice_embeddings[branch_to_sample_idx, branch_to_option_idx] = branch_vectors

        # Вектор вопроса усредняется по ответным токенам независимых ветвей в FP32.
        answer_sum = torch.zeros(batch_size, hidden_dim, dtype=torch.float32, device=device)
        answer_sum.index_add_(0, branch_to_sample_idx, branch_answer_vectors.float())
        answer_count = choice_mask.sum(dim=-1, keepdim=True).clamp(min=1).float()
        answer_embedding = (answer_sum / answer_count).to(dtype)

        with torch.autocast(device_type=device.type, enabled=False):
            logits = self.head(
                choice_embeddings=choice_embeddings.float(),
                choice_mask=choice_mask,
                answer_embedding=answer_embedding.float(),
                task_type=task_type,
            )
            probs = self.head.compute_probabilities(logits, choice_mask, task_type)
        return {
            "logits": logits,
            "probabilities": probs["probabilities"],
            "noul_p_yes": probs["noul_p_yes"],
            "expected_score": probs["expected_score"],
            "loss": None,
        }
