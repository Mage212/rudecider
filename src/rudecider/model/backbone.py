"""Кросс-платформенный инференс-бэкбон RuDecider: усечённый Qwen3.5 с LoRA.

Не требует кастомных C++/Triton-расширений: работает на чистом PyTorch + transformers>=5.14.1,<5.40.0
на NVIDIA CUDA, AMD ROCm, Apple MPS и CPU.
"""
from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM


def _force_torch_gated_deltanet_fallback(module: nn.Module) -> int:
    """Гарантирует pure-PyTorch путь GatedDeltaNet вне CUDA/ROCm на transformers 5.14..5.39.

    - В transformers 5.24+ Qwen3_5GatedDeltaNet.forward вызывает module-level функции,
      обёрнутые декоратором @use_kernel_func_from_hub_with_fallback (с чистой PyTorch-
      реализацией в __wrapped__). Оборачиваем их идемпотентным device-aware диспетчером:
      тензоры вне CUDA/ROCm идут в __wrapped__, GPU-тензоры сохраняют fast-path.
    - В transformers 5.14.x GatedDeltaNet хранит ядра в instance-атрибутах — заменяем их
      на чистые torch_* функции.
    Возвращает число защищённых слоёв GatedDeltaNet.
    """
    import functools

    try:
        from transformers.models.qwen3_5 import modeling_qwen3_5 as q35
    except Exception:
        return 0

    module_guarded = False
    for fn_name in (
        "torch_chunk_gated_delta_rule",
        "torch_recurrent_gated_delta_rule",
        "causal_conv1d_fn",
        "causal_conv1d_update",
    ):
        fn = getattr(q35, fn_name, None)
        if callable(fn) and hasattr(fn, "__wrapped__"):
            if not getattr(fn, "_rudecider_cpu_guarded", False):
                pure_fn = fn.__wrapped__
                orig_fn = fn

                @functools.wraps(orig_fn)
                def _dispatch(*args, _orig=orig_fn, _pure=pure_fn, **kwargs):
                    first = args[0] if args else None
                    if not isinstance(first, torch.Tensor):
                        first = next((v for v in kwargs.values() if isinstance(v, torch.Tensor)), None)
                    if isinstance(first, torch.Tensor) and first.device.type != "cuda":
                        return _pure(*args, **kwargs)
                    return _orig(*args, **kwargs)

                _dispatch.__wrapped__ = pure_fn  # type: ignore[attr-defined]
                _dispatch._rudecider_cpu_guarded = True  # type: ignore[attr-defined]
                setattr(q35, fn_name, _dispatch)
            module_guarded = True

    def _unwrap(f):
        return getattr(f, "__wrapped__", f) if f is not None else None

    torch_chunk = _unwrap(getattr(q35, "torch_chunk_gated_delta_rule", None))
    torch_rec = _unwrap(getattr(q35, "torch_recurrent_gated_delta_rule", None))
    torch_conv_upd = _unwrap(getattr(q35, "torch_causal_conv1d_update", None)) or _unwrap(
        getattr(q35, "causal_conv1d_update", None)
    )
    gdn_cls = getattr(q35, "Qwen3_5GatedDeltaNet", None)

    patched = 0
    for sub in module.modules():
        if hasattr(sub, "chunk_gated_delta_rule") and hasattr(sub, "recurrent_gated_delta_rule"):
            if torch_chunk is not None:
                sub.chunk_gated_delta_rule = torch_chunk
            if torch_rec is not None:
                sub.recurrent_gated_delta_rule = torch_rec
            if hasattr(sub, "causal_conv1d_fn"):
                sub.causal_conv1d_fn = None
            if hasattr(sub, "causal_conv1d_update") and torch_conv_upd is not None:
                sub.causal_conv1d_update = torch_conv_upd
            patched += 1
        elif module_guarded and gdn_cls is not None and isinstance(sub, gdn_cls):
            patched += 1
    return patched


class RuDeciderBackbone(nn.Module):
    """Усечённый гибридный бэкбон Qwen3.5 (Gated DeltaNet + Full Attention) с LoRA."""

    def __init__(
        self,
        model_path: str = "Qwen/Qwen3.5-0.8B",
        num_layers: int = 20,
        lora_r: int = 8,
        lora_alpha: int = 16,
        lora_start_layer: int = 8,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        dtype: torch.dtype = torch.bfloat16,
        num_concept_slots: int = 0,
        lora_include_mlp: bool = False,
    ):
        super().__init__()
        self.model_path = model_path
        self.num_layers = int(num_layers)
        self.lora_r = int(lora_r)
        self.lora_alpha = int(lora_alpha)
        self.lora_start_layer = int(lora_start_layer)
        self.lora_include_mlp = bool(lora_include_mlp)
        self.device = str(device)
        self.dtype = dtype
        self.num_concept_slots = int(num_concept_slots)
        if self.num_concept_slots != 0:
            raise ValueError(
                "Experimental concept slots (num_concept_slots > 0) are not supported in the release inference engine"
            )

        base_model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=dtype,
        )
        base_model = base_model.to(device=self.device)
        if not self.device.strip().lower().startswith("cuda"):
            _force_torch_gated_deltanet_fallback(base_model)

        # Топологическое усечение слоёв по границе макро-блоков LLLF (24 -> num_layers)
        if hasattr(base_model, "model") and hasattr(base_model.model, "layers"):
            total_orig_layers = len(base_model.model.layers)
            if self.num_layers < total_orig_layers:
                base_model.model.layers = base_model.model.layers[: self.num_layers]
                if hasattr(base_model.config, "text_config"):
                    base_model.config.text_config.num_hidden_layers = self.num_layers
                base_model.config.num_hidden_layers = self.num_layers

        if hasattr(base_model.config, "text_config"):
            self.hidden_size = int(base_model.config.text_config.hidden_size)
        else:
            self.hidden_size = int(base_model.config.hidden_size)

        for param in base_model.parameters():
            param.requires_grad = False

        if self.lora_r > 0:
            target_layers = list(range(self.lora_start_layer, self.num_layers))
            target_modules = [
                "q_proj", "k_proj", "v_proj", "o_proj",
                "in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj",
            ]
            if self.lora_include_mlp:
                target_modules.extend(["gate_proj", "up_proj", "down_proj"])
            lcfg = LoraConfig(
                r=self.lora_r,
                lora_alpha=self.lora_alpha,
                target_modules=target_modules,
                layers_to_transform=target_layers,
                lora_dropout=0.0,
                bias="none",
            )
            self.model = get_peft_model(base_model, lcfg)
        else:
            self.model = base_model

    @property
    def transformer(self) -> nn.Module:
        """Внутренний декодер трансформера без lm_head."""
        m = self.model
        if hasattr(m, "get_base_model"):
            m = m.get_base_model()
        if hasattr(m, "model") and hasattr(m.model, "layers"):
            return m.model
        if hasattr(m, "transformer"):
            return m.transformer
        if hasattr(m, "layers"):
            return m
        raise RuntimeError(f"Cannot extract transformer module from {type(self.model).__name__}")

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        """Возвращает скрытые состояния последнего активного слоя [B, T, H] без lm_head."""
        outputs = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            output_hidden_states=False,
            return_dict=True,
            use_cache=False,
        )
        if hasattr(outputs, "last_hidden_state"):
            return outputs.last_hidden_state
        return outputs[0]
