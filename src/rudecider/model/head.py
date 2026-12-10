"""Решающая голова RuDecider (ChoiceHead) на базе Set-Attention.

Обеспечивает математическую инвариантность к перестановке опций (order-invariance),
поддерживает 3 контракта решений (choice, noul, score) через обучаемый task_token.
Выполняется в FP32 для стабильности калибровки вероятностей.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class SelfAttention(nn.Module):
    """Одноглавый слой внимания между слотами опций, токеном задачи и ответом."""

    def __init__(self, hidden_dim: int, head_dim: int):
        super().__init__()
        self.head_dim = head_dim
        self.q = nn.Linear(hidden_dim, head_dim)
        self.k = nn.Linear(hidden_dim, head_dim)
        self.v = nn.Linear(hidden_dim, head_dim)
        self.o = nn.Linear(head_dim, hidden_dim)

    def forward(
        self,
        x: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        q = self.q(x)
        k = self.k(x)
        v = self.v(x)
        scores = torch.einsum("bqd,bkd->bqk", q, k) / math.sqrt(self.head_dim)
        if padding_mask.dim() == 2:
            scores = scores.masked_fill(~padding_mask[:, None, :], -float("inf"))
        else:
            scores = scores.masked_fill(~padding_mask, -float("inf"))
        attn_probs = torch.nan_to_num(torch.softmax(scores, dim=-1), nan=0.0)
        out = torch.einsum("bqk,bkd->bqd", attn_probs, v)
        return self.o(out)


class AttentionBlock(nn.Module):
    """Трансформерный блок Set-Attention без позиционных эмбеддингов."""

    def __init__(self, hidden_dim: int, head_dim: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.attn = SelfAttention(hidden_dim, head_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, head_dim * 2),
            nn.GELU(),
            nn.Linear(head_dim * 2, hidden_dim),
        )

    def forward(self, x: torch.Tensor, padding_mask: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), padding_mask)
        return x + self.mlp(self.norm2(x))


PREFIX_MEMORY_MODES = ("none", "chunk64", "token")
PREFIX_MEMORY_CHUNK = 64
PREFIX_MEMORY_INITS = ("zero_o", "tanh_gate")


def pool_prefix_chunks(memory: torch.Tensor, mask: torch.Tensor, chunk: int = PREFIX_MEMORY_CHUNK):
    """Усреднение памяти документа по выровненным от позиции 0 блокам `chunk` токенов."""
    B, P, H = memory.shape
    n = (P + chunk - 1) // chunk
    pad = n * chunk - P
    if pad:
        memory = F.pad(memory, (0, 0, 0, pad))
        mask = F.pad(mask, (0, pad))
    w = mask.view(B, n, chunk, 1).to(memory.dtype)
    s = (memory.view(B, n, chunk, H) * w).sum(2)
    cnt = w.sum(2)
    return s / cnt.clamp_min(1.0), cnt.squeeze(-1) > 0


class PrefixMemoryAttention(nn.Module):
    """Опциональное кросс-внимание токенов головы к памяти документа без позиционных кодировок."""

    def __init__(self, hidden_dim: int, num_heads: int = 8, head_dim: int = 64, init: str = "zero_o"):
        super().__init__()
        if init not in PREFIX_MEMORY_INITS:
            raise ValueError(f"init должен быть одним из {PREFIX_MEMORY_INITS}, получено {init!r}")
        self.num_heads = num_heads
        self.head_dim = head_dim
        inner = num_heads * head_dim
        self.norm_q = nn.LayerNorm(hidden_dim)
        self.norm_m = nn.LayerNorm(hidden_dim)
        self.q = nn.Linear(hidden_dim, inner)
        self.k = nn.Linear(hidden_dim, inner)
        self.v = nn.Linear(hidden_dim, inner)
        self.o = nn.Linear(inner, hidden_dim)
        if init == "tanh_gate":
            self.gate = nn.Parameter(torch.zeros(()))
        else:
            nn.init.zeros_(self.o.weight)
            nn.init.zeros_(self.o.bias)
            self.register_parameter("gate", None)

    def forward(self, x: torch.Tensor, memory: torch.Tensor, memory_mask: torch.Tensor) -> torch.Tensor:
        B, T, _ = x.shape
        M = memory.shape[1]
        h, d = self.num_heads, self.head_dim
        q = self.q(self.norm_q(x)).view(B, T, h, d).transpose(1, 2)
        m = self.norm_m(memory)
        k = self.k(m).view(B, M, h, d).transpose(1, 2)
        v = self.v(m).view(B, M, h, d).transpose(1, 2)
        scores = torch.einsum("bhtd,bhmd->bhtm", q, k) / math.sqrt(d)
        scores = scores.masked_fill(~memory_mask[:, None, None, :], -float("inf"))
        probs = torch.nan_to_num(torch.softmax(scores, dim=-1), nan=0.0)
        out = torch.einsum("bhtm,bhmd->bhtd", probs, v).transpose(1, 2).reshape(B, T, h * d)
        delta = self.o(out)
        return x + (torch.tanh(self.gate) * delta if self.gate is not None else delta)


class ChoiceHead(nn.Module):
    """Решающая голова: Transformer Self-Attention над [task, options..., answer]."""

    def __init__(
        self,
        hidden_dim: int,
        head_dim: int = 512,
        num_layers: int = 2,
        num_task_types: int = 3,
        num_concept_slots: int = 0,
        prefix_memory: str = "none",
        prefix_memory_init: str = "zero_o",
    ):
        super().__init__()
        if int(num_concept_slots) != 0:
            raise ValueError(
                "Experimental concept slots (num_concept_slots > 0) are not supported in the release inference engine"
            )
        if prefix_memory not in PREFIX_MEMORY_MODES:
            raise ValueError(f"prefix_memory должен быть одним из {PREFIX_MEMORY_MODES}, получено {prefix_memory!r}")

        self.hidden_dim = hidden_dim
        self.head_dim = head_dim
        self.num_task_types = num_task_types
        self.num_concept_slots = 0

        self.task_embedding = nn.Embedding(num_task_types, hidden_dim)
        self.input_norm = nn.LayerNorm(hidden_dim)
        self.layers = nn.ModuleList(
            [AttentionBlock(hidden_dim, head_dim) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(hidden_dim)

        self.answer_proj = nn.Linear(hidden_dim, head_dim)
        self.choice_proj = nn.Linear(hidden_dim, head_dim)
        self.concept_proj = None
        self.concept_gate = None

        self.prefix_memory = prefix_memory
        self.prefix_memory_init = prefix_memory_init
        self.prefix_memory_attn = (
            PrefixMemoryAttention(hidden_dim, init=prefix_memory_init) if prefix_memory != "none" else None
        )

    def forward(
        self,
        choice_embeddings: torch.Tensor,
        answer_embedding: torch.Tensor,
        choice_mask: torch.Tensor,
        task_type: torch.Tensor,
        prefix_memory: Optional[torch.Tensor] = None,
        prefix_memory_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, K, _ = choice_embeddings.shape
        device = choice_embeddings.device

        task_token = self.task_embedding(task_type).unsqueeze(1)
        always_valid = torch.ones(B, 1, dtype=torch.bool, device=device)
        base_valid = torch.cat([always_valid, choice_mask, always_valid], dim=1)

        seq = torch.cat([task_token, choice_embeddings, answer_embedding.unsqueeze(1)], dim=1)
        x = self.input_norm(seq)
        if self.prefix_memory_attn is not None:
            if prefix_memory is None or prefix_memory_mask is None:
                raise RuntimeError(
                    f"ChoiceHead(prefix_memory={self.prefix_memory!r}) вызвана без памяти документа"
                )
            x = self.prefix_memory_attn(x, prefix_memory.to(dtype=x.dtype), prefix_memory_mask)
        for layer in self.layers:
            x = layer(x, base_valid)
        x = self.final_norm(x)

        choice_out = x[:, 1 : 1 + K]
        answer_out = x[:, 1 + K]
        answer_repr = self.answer_proj(answer_out)
        choice_reprs = self.choice_proj(choice_out)

        logits = torch.einsum("bd,bkd->bk", answer_repr, choice_reprs) / math.sqrt(self.head_dim)
        return logits.masked_fill(~choice_mask, -1e9)

    def compute_probabilities(
        self,
        logits: torch.Tensor,
        choice_mask: torch.Tensor,
        task_type: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        """Превращает логиты в вероятности для контрактов choice, noul и score."""
        probs = torch.softmax(logits, dim=-1)
        probs = probs.masked_fill(~choice_mask, 0.0)
        sums = probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        probs = probs / sums

        noul_p_yes = probs[:, 1] if logits.shape[1] >= 2 else probs[:, 0]
        k_indices = torch.arange(logits.shape[1], device=logits.device, dtype=probs.dtype)
        expected_score = torch.sum(probs * k_indices.unsqueeze(0), dim=-1)

        return {
            "probabilities": probs,
            "noul_p_yes": noul_p_yes,
            "expected_score": expected_score,
        }


def load_choice_head_and_concepts(
    head: ChoiceHead,
    backbone: Optional[Any],
    state_dict: Dict[str, torch.Tensor],
    strict: bool = True,
) -> Dict[str, Any]:
    """Загружает FP32-веса ChoiceHead (отбрасывая служебные мета-ключи с ведущим подчёркиванием)."""
    del backbone
    state = {k: v for k, v in state_dict.items() if not k.startswith("_")}
    head.load_state_dict(state, strict=strict)
    return {"loaded_tensors": len(state)}
