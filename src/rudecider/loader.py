"""Загрузка и fail-closed верификация чекпойнтов RuDecider (CUDA / ROCm / MPS / CPU)."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Optional, Tuple

import torch
from transformers import AutoTokenizer

from rudecider.artifacts import verify_base_model_identity, verify_checkpoint_manifest
from rudecider.model.backbone import RuDeciderBackbone
from rudecider.model.encoder import RuDeciderEncoder
from rudecider.model.encoder_branch import BranchSafeEncoder
from rudecider.model.encoder_context import ContextIndependentEncoder
from rudecider.model.head import ChoiceHead, load_choice_head_and_concepts
from rudecider.model.network import RuDeciderModel


def resolve_default_device() -> str:
    """Автоматически выбирает лучший доступный ускоритель: CUDA/ROCm -> MPS -> CPU."""
    env_dev = os.environ.get("RUDECIDER_DEVICE", "").strip() or os.environ.get("DEVICE", "").strip()
    if env_dev:
        return env_dev
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def resolve_inference_dtype(
    device: str,
    dtype: Optional[torch.dtype] = None,
) -> torch.dtype:
    """Подбирает безопасный dtype бэкбона под конкретное устройство.

    - CUDA/ROCm с нативным BF16 (Ampere/Ada/Hopper/RDNA3+) -> `torch.bfloat16`;
    - CUDA без BF16 (например, NVIDIA T4/V100) -> `torch.float16`;
    - Apple MPS -> `torch.float16`;
    - CPU -> `torch.float32`.
    Переопределение: аргумент `dtype` или env `RUDECIDER_DTYPE=bf16|fp16|fp32`.
    """
    if dtype is not None:
        return dtype
    raw_env = os.environ.get("RUDECIDER_DTYPE", "").strip().lower()
    if raw_env in ("bf16", "bfloat16"):
        return torch.bfloat16
    if raw_env in ("fp16", "float16"):
        return torch.float16
    if raw_env in ("fp32", "float32"):
        return torch.float32

    dev = str(device).strip().lower()
    if dev.startswith("cuda") and torch.cuda.is_available():
        is_bf16 = getattr(torch.cuda, "is_bf16_supported", None)
        if callable(is_bf16):
            try:
                return torch.bfloat16 if is_bf16() else torch.float16
            except Exception:
                return torch.bfloat16
        return torch.bfloat16
    if dev.startswith("mps"):
        return torch.float16
    return torch.float32


def load_model(
    checkpoint_dir: str | Path,
    base_model_path: Optional[str | Path] = None,
    num_layers: Optional[int] = None,
    device: Optional[str] = None,
    encoder_mode: str = "auto",
    strict: bool = True,
    dtype: Optional[torch.dtype] = None,
) -> Tuple[RuDeciderModel, AutoTokenizer, Any]:
    """Загружает и криптографически проверяет (fail-closed) чекпойнт RuDecider."""
    ckpt_path = Path(checkpoint_dir)
    if not ckpt_path.is_dir():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {ckpt_path}")

    target_device = device or resolve_default_device()
    target_dtype = resolve_inference_dtype(target_device, dtype=dtype)

    manifest = verify_checkpoint_manifest(
        ckpt_path,
        strict=strict,
        require_calibration=strict,
        require_lora_adapter=strict,
    )
    cfg_file = ckpt_path / "rudecider_config.json"
    if not cfg_file.is_file():
        raise FileNotFoundError(f"Missing checkpoint config: {cfg_file}")
    with cfg_file.open("r", encoding="utf-8") as handle:
        cfg = json.load(handle)

    resolved_base = str(base_model_path or cfg.get("model_path") or "Qwen/Qwen3.5-0.8B")
    if strict:
        verified_base = verify_base_model_identity(
            manifest,
            resolved_base,
            strict=True,
            allow_download=True,
            require_base_identity=True,
        )
        if verified_base.get("resolved_dir"):
            resolved_base = str(verified_base["resolved_dir"])

    if num_layers is None:
        num_layers = int(cfg.get("num_layers", 20))
    lora_r = int(cfg.get("lora_r", 8))
    lora_alpha = int(cfg.get("lora_alpha", 16))
    lora_start_layer = int(cfg.get("lora_start_layer", 8))

    lora_dir = ckpt_path / "lora_adapter"
    adapter_cfg_path = lora_dir / "adapter_config.json"
    adapter_has_mlp: Optional[bool] = None
    if adapter_cfg_path.is_file():
        with adapter_cfg_path.open("r", encoding="utf-8") as handle:
            adapter_cfg = json.load(handle)
        target_mods = adapter_cfg.get("target_modules") or []
        adapter_has_mlp = "gate_proj" in target_mods

    if "lora_include_mlp" in cfg and cfg["lora_include_mlp"] is not None:
        lora_include_mlp = bool(cfg["lora_include_mlp"])
        if adapter_has_mlp is not None and lora_include_mlp != adapter_has_mlp:
            raise ValueError(
                f"Checkpoint lora_include_mlp mismatch between rudecider_config.json ({lora_include_mlp}) "
                f"and adapter_config.json ({adapter_has_mlp}) in {ckpt_path}"
            )
    else:
        lora_include_mlp = bool(adapter_has_mlp) if adapter_has_mlp is not None else False

    num_concept_slots = int(cfg.get("num_concept_slots", 0) or 0)
    if num_concept_slots != 0:
        raise ValueError(
            "Experimental concept-slot checkpoints are not supported by the release inference engine"
        )
    configured_mode = str(cfg.get("encoder_mode", "branch_safe"))
    if encoder_mode == "auto":
        encoder_mode = configured_mode
    elif strict and configured_mode and encoder_mode != configured_mode:
        raise RuntimeError(
            f"Encoder mode mismatch: checkpoint={configured_mode!r}, requested={encoder_mode!r}"
        )

    tok = AutoTokenizer.from_pretrained(resolved_base)
    max_state_tokens = int(cfg.get("max_state_tokens", 512))
    max_option_tokens = int(cfg.get("max_option_tokens", 64))
    if encoder_mode == "context_independent_v31":
        encoder = ContextIndependentEncoder(
            tok,
            max_state_tokens=max_state_tokens,
            max_option_tokens=max_option_tokens,
            max_total_tokens=int(cfg.get("max_total_tokens", 768)),
            num_concept_slots=num_concept_slots,
        )
    elif encoder_mode in ("context_independent_v32", "context_independent_v33"):
        layout_name = "v33" if encoder_mode == "context_independent_v33" else "v32"
        default_inst = 288 if layout_name == "v33" else 256
        encoder = ContextIndependentEncoder(
            tok,
            max_state_tokens=max_state_tokens,
            max_option_tokens=max_option_tokens,
            max_total_tokens=int(cfg.get("max_total_tokens", 2432)),
            layout=layout_name,
            max_instruction_tokens=int(cfg.get("max_instruction_tokens") or default_inst),
            option_list=str(cfg.get("option_list") or "none"),
            max_option_list_tokens=int(cfg.get("max_option_list_tokens") or 256),
        )
    elif encoder_mode == "branch_safe":
        encoder = BranchSafeEncoder(
            tok, max_state_tokens=max_state_tokens, max_option_tokens=max_option_tokens
        )
    elif encoder_mode == "legacy_1d":
        encoder = RuDeciderEncoder(
            tok, max_state_tokens=max_state_tokens, max_option_tokens=max_option_tokens
        )
    else:
        raise ValueError(f"Unsupported encoder_mode: {encoder_mode}")

    backbone = RuDeciderBackbone(
        model_path=resolved_base,
        num_layers=num_layers,
        lora_r=lora_r,
        lora_alpha=lora_alpha,
        lora_start_layer=lora_start_layer,
        lora_include_mlp=lora_include_mlp,
        num_concept_slots=num_concept_slots,
        device=target_device,
        dtype=target_dtype,
    )

    head_weights = ckpt_path / "choice_head.pt"
    if not lora_dir.is_dir():
        raise FileNotFoundError(f"Missing LoRA adapter directory: {lora_dir}")
    if not head_weights.is_file():
        raise FileNotFoundError(f"Missing ChoiceHead weights: {head_weights}")
    backbone.model.load_adapter(str(lora_dir), adapter_name="default")

    prefix_memory = str(cfg.get("prefix_memory") or "none")
    prefix_memory_init = str(cfg.get("prefix_memory_init") or "tanh_gate")
    head = ChoiceHead(
        hidden_dim=backbone.hidden_size,
        head_dim=int(cfg.get("head_dim", 512)),
        num_layers=int(cfg.get("head_num_layers", 2) or 2),
        num_task_types=3,
        num_concept_slots=0,
        prefix_memory=prefix_memory,
        prefix_memory_init=prefix_memory_init,
    ).to(target_device)

    state = torch.load(head_weights, map_location=target_device, weights_only=True)
    load_choice_head_and_concepts(head, backbone, state, strict=True)

    model = RuDeciderModel(backbone=backbone, head=head)
    model.eval()
    model.artifact_manifest = manifest
    model.rudecider_config = cfg
    return model, tok, encoder
