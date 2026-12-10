"""RuDecider: System 1 decision and routing inference engine on Qwen3.5."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .contract import DecisionQuestion, DecisionSample, TASK_PROMPTS, TaskType

if TYPE_CHECKING:
    from .loader import load_model as load_model
    from .loader import resolve_default_device as resolve_default_device
    from .loader import resolve_inference_dtype as resolve_inference_dtype
    from .serve.prefix_cache import ForkedInferenceRunner as ForkedInferenceRunner

__version__ = "3.2.2"

__all__ = [
    "DecisionQuestion",
    "DecisionSample",
    "ForkedInferenceRunner",
    "TASK_PROMPTS",
    "TaskType",
    "__version__",
    "load_model",
    "resolve_default_device",
    "resolve_inference_dtype",
]


def __getattr__(name: str) -> Any:
    if name in ("load_model", "resolve_default_device", "resolve_inference_dtype"):
        from . import loader

        return getattr(loader, name)
    if name == "ForkedInferenceRunner":
        from .serve.prefix_cache import ForkedInferenceRunner

        return ForkedInferenceRunner
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
