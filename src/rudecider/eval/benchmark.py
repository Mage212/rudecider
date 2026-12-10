"""Обратно-совместимый реэкспорт `load_model` из `rudecider.loader`."""
from rudecider.loader import load_model, resolve_default_device, resolve_inference_dtype

__all__ = ["load_model", "resolve_default_device", "resolve_inference_dtype"]
