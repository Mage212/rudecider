"""Регрессионные тесты диспетчеризации инференс-сетки standalone-экспорта.

Проверяют контракт ``collate_batch`` всех трёх энкодеров без загрузки весов:
context_independent_v32 не передаёт answer_gather_idx, branch_safe использует
плоские branch-индексы, legacy_1d — choice_read_idx / answer_end_idx.
"""

from __future__ import annotations

import os
import sys
import unittest

import torch
from torch import nn
from torch.nn import functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from rudecider.model.network import RuDeciderModel


class _DummyBackbone(nn.Module):
    hidden_size = 4

    def __init__(self) -> None:
        super().__init__()
        self._last_concept_embeddings = None
        self.num_concept_slots = 0
        self.last_position_ids = None

    def forward(self, input_ids, attention_mask=None, position_ids=None, **kwargs):
        self.last_position_ids = position_ids
        return F.one_hot(input_ids.remainder(self.hidden_size), self.hidden_size).float()


class _DummyHead(nn.Module):
    def __init__(self, prefix_memory: str = "none") -> None:
        super().__init__()
        self.prefix_memory = prefix_memory
        self.num_concept_slots = 0
        self.last_prefix_memory = None

    def forward(
        self,
        choice_embeddings,
        answer_embedding,
        choice_mask,
        task_type,
        prefix_memory=None,
        prefix_memory_mask=None,
        **kwargs,
    ):
        self.last_prefix_memory = prefix_memory
        logits = choice_embeddings.sum(dim=-1) + 0.1 * answer_embedding.sum(dim=-1, keepdim=True)
        return logits.masked_fill(~choice_mask, -1e9)

    def compute_probabilities(self, logits, choice_mask, task_type):
        probabilities = torch.softmax(logits, dim=-1)
        weights = torch.arange(logits.shape[-1], device=logits.device, dtype=logits.dtype)
        return {
            "probabilities": probabilities,
            "noul_p_yes": probabilities[..., 0],
            "expected_score": (probabilities * weights).sum(dim=-1),
        }


class TestNetworkForwardDispatch(unittest.TestCase):
    def setUp(self) -> None:
        self.backbone = _DummyBackbone()
        self.head = _DummyHead()
        self.model = RuDeciderModel(self.backbone, self.head).eval()

    def test_context_independent_without_answer_gather_idx(self) -> None:
        output = self.model(
            input_ids=torch.tensor([[0, 1, 2, 3], [0, 1, 4, 5], [0, 1, 6, 7]]),
            attention_mask=torch.ones(3, 4, dtype=torch.long),
            position_ids=torch.arange(4, dtype=torch.long).unsqueeze(0).expand(3, 4),
            task_type=torch.tensor([0]),
            choice_gather_idx=torch.tensor([2, 2]),
            choice_mask=torch.tensor([[True, True]]),
            context_row_idx=torch.tensor([0]),
            context_gather_idx=torch.tensor([1]),
            option_row_idx=torch.tensor([1, 2]),
            branch_to_sample_idx=torch.tensor([0, 0]),
            branch_to_option_idx=torch.tensor([0, 1]),
        )
        self.assertEqual(tuple(output["logits"].shape), (1, 2))
        self.assertTrue(torch.isfinite(output["logits"]).all())

    def test_branch_safe_uses_answer_gather_idx(self) -> None:
        output = self.model(
            input_ids=torch.tensor([[0, 1, 2, 3], [0, 1, 4, 5]]),
            attention_mask=torch.ones(2, 4, dtype=torch.long),
            position_ids=torch.arange(4, dtype=torch.long).unsqueeze(0).expand(2, 4),
            task_type=torch.tensor([0]),
            choice_gather_idx=torch.tensor([1, 1]),
            answer_gather_idx=torch.tensor([3, 3]),
            choice_mask=torch.tensor([[True, True]]),
            branch_to_sample_idx=torch.tensor([0, 0]),
            branch_to_option_idx=torch.tensor([0, 1]),
        )
        self.assertEqual(tuple(output["logits"].shape), (1, 2))
        self.assertTrue(torch.isfinite(output["logits"]).all())

    def test_legacy_1d_uses_read_and_end_indices(self) -> None:
        output = self.model(
            input_ids=torch.tensor([[0, 1, 2, 3]]),
            attention_mask=torch.ones(1, 4, dtype=torch.long),
            position_ids=torch.arange(4, dtype=torch.long).unsqueeze(0),
            task_type=torch.tensor([0]),
            choice_mask=torch.tensor([[True, True]]),
            choice_read_idx=torch.tensor([[1, 2]]),
            answer_end_idx=torch.tensor([3]),
        )
        self.assertEqual(tuple(output["logits"].shape), (1, 2))
        self.assertTrue(torch.isfinite(output["logits"]).all())

    def test_context_independent_prefix_memory(self) -> None:
        self.head.prefix_memory = "chunk64"
        output = self.model(
            input_ids=torch.tensor([[0, 1, 2, 3], [0, 1, 4, 5], [0, 1, 6, 7]]),
            attention_mask=torch.ones(3, 4, dtype=torch.long),
            position_ids=torch.arange(4, dtype=torch.long).unsqueeze(0).expand(3, 4),
            task_type=torch.tensor([0]),
            choice_gather_idx=torch.tensor([2, 2]),
            choice_mask=torch.tensor([[True, True]]),
            context_row_idx=torch.tensor([0]),
            context_gather_idx=torch.tensor([1]),
            option_row_idx=torch.tensor([1, 2]),
            branch_to_sample_idx=torch.tensor([0, 0]),
            branch_to_option_idx=torch.tensor([0, 1]),
            context_prefix_start=torch.tensor([0]),
            context_prefix_len=torch.tensor([2]),
        )
        self.assertEqual(tuple(output["logits"].shape), (1, 2))
        self.assertIsNotNone(self.head.last_prefix_memory)
        self.assertEqual(tuple(self.head.last_prefix_memory.shape), (1, 1, 4))

    def test_fork_runner_run_batch_default_and_rejects_compute_loss(self) -> None:
        from types import SimpleNamespace
        from rudecider.serve.prefix_cache import ContextIndependentEncoder, ForkedInferenceRunner

        class _InferenceOnlyModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.backbone = _DummyBackbone()
                self.backbone.transformer = object()
                self.head = _DummyHead()
                self._anchor = nn.Parameter(torch.zeros(1))

        enc = ContextIndependentEncoder.__new__(ContextIndependentEncoder)
        runner = ForkedInferenceRunner(
            model=_InferenceOnlyModel(),
            encoder=enc,
        )
        fake_out = {
            "logits": torch.tensor([[1.0, 2.0]]),
            "probabilities": torch.tensor([[0.27, 0.73]]),
            "noul_p_yes": torch.tensor([0.73]),
            "expected_score": torch.tensor([0.73]),
        }
        runner.run = lambda samples, **kwargs: [fake_out for _ in samples]  # type: ignore[method-assign]
        sample = SimpleNamespace(num_options=2, task_type=0, target=1, sample_id="s1", source="unit", domain="unit")

        # Дефолтный run_batch() работает без compute_loss на inference-only модели
        res = runner.run_batch([sample])
        self.assertIsNone(res["loss"])
        self.assertEqual(tuple(res["logits"].shape), (1, 2))

        # Явный compute_loss=True на inference-only модели даёт понятный RuntimeError
        with self.assertRaises(RuntimeError):
            runner.run_batch([sample], compute_loss=True)

    def test_force_torch_gated_deltanet_fallback_replaces_fla_kernels(self) -> None:
        from rudecider.model.backbone import _force_torch_gated_deltanet_fallback
        from transformers.models.qwen3_5 import modeling_qwen3_5 as q35
        from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig

        def _unwrap(f):
            return getattr(f, "__wrapped__", f)

        # 1. Legacy 5.14.x instance-attribute schema
        class _FakeDeltaNet(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.chunk_gated_delta_rule = lambda *a, **kw: None
                self.recurrent_gated_delta_rule = lambda *a, **kw: None
                self.causal_conv1d_fn = lambda *a, **kw: None
                self.causal_conv1d_update = lambda *a, **kw: None

        holder = nn.Sequential(_FakeDeltaNet())
        patched = _force_torch_gated_deltanet_fallback(holder)
        self.assertEqual(patched, 1)
        sub = holder[0]
        self.assertIs(sub.chunk_gated_delta_rule, _unwrap(q35.torch_chunk_gated_delta_rule))
        self.assertIs(sub.recurrent_gated_delta_rule, _unwrap(q35.torch_recurrent_gated_delta_rule))
        self.assertIsNone(sub.causal_conv1d_fn)

        # 2. Modern 5.24+ module-level @use_kernel_func_from_hub_with_fallback (__wrapped__) schema
        saved_fn = q35.torch_chunk_gated_delta_rule
        try:
            def _pure_torch_fn(x: torch.Tensor) -> str:
                return f"pure:{x.device.type}"

            def _broken_fla_wrapper(x: torch.Tensor) -> str:
                if x.device.type != "cuda":
                    raise RuntimeError("0 active drivers ([])")
                return "fla:cuda"

            _broken_fla_wrapper.__wrapped__ = _pure_torch_fn  # type: ignore[attr-defined]
            q35.torch_chunk_gated_delta_rule = _broken_fla_wrapper  # type: ignore[assignment]
            _force_torch_gated_deltanet_fallback(nn.Sequential())
            self.assertTrue(getattr(q35.torch_chunk_gated_delta_rule, "_rudecider_cpu_guarded", False))
            self.assertEqual(q35.torch_chunk_gated_delta_rule(torch.zeros(2)), "pure:cpu")
        finally:
            q35.torch_chunk_gated_delta_rule = saved_fn  # type: ignore[assignment]

        # 3. Real Qwen3_5GatedDeltaNet layer from installed transformers: patched == 1 + live CPU forward
        cfg = Qwen3_5TextConfig(
            hidden_size=64,
            intermediate_size=128,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_conv_kernel_dim=4,
            layer_types=["linear_attention", "full_attention"],
        )
        real_gdn = q35.Qwen3_5GatedDeltaNet(cfg, layer_idx=0).eval()
        real_patched = _force_torch_gated_deltanet_fallback(real_gdn)
        self.assertEqual(real_patched, 1)
        with torch.no_grad():
            out = real_gdn(torch.randn(1, 8, 64))
        self.assertEqual(tuple(out.shape), (1, 8, 64))


if __name__ == "__main__":
    unittest.main()
