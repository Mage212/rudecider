"""Тесты автоматического выбора устройства и dtype без запуска GPU."""

from __future__ import annotations

import os
import sys
import unittest
from unittest import mock

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

try:
    from rudecider.loader import resolve_default_device, resolve_inference_dtype
except ModuleNotFoundError as exc:
    # В основном репозитории модуля loader нет; в standalone его отсутствие —
    # ошибка упаковки, а не повод молча пропускать тесты.
    if exc.name != "rudecider.loader":
        raise
    resolve_default_device = None  # type: ignore[assignment]
    resolve_inference_dtype = None  # type: ignore[assignment]


@unittest.skipIf(
    resolve_default_device is None,
    "rudecider.loader доступен только в standalone GitHub-экспорте",
)
class TestLoaderDeviceSelection(unittest.TestCase):
    def test_explicit_device_env_has_priority(self) -> None:
        with mock.patch.dict(os.environ, {"DEVICE": "cpu"}, clear=False), \
             mock.patch("torch.cuda.is_available", return_value=True):
            os.environ.pop("RUDECIDER_DEVICE", None)
            self.assertEqual(resolve_default_device(), "cpu")

    def test_rudecider_device_env_alias_has_priority(self) -> None:
        with mock.patch.dict(os.environ, {"RUDECIDER_DEVICE": "cpu", "DEVICE": "cuda"}, clear=False), \
             mock.patch("torch.cuda.is_available", return_value=True):
            self.assertEqual(resolve_default_device(), "cpu")

    def test_cuda_is_preferred(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False), \
             mock.patch("torch.cuda.is_available", return_value=True):
            os.environ.pop("DEVICE", None)
            os.environ.pop("RUDECIDER_DEVICE", None)
            self.assertEqual(resolve_default_device(), "cuda")

    def test_mps_is_used_without_cuda(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False), \
             mock.patch("torch.cuda.is_available", return_value=False), \
             mock.patch.object(torch.backends, "mps") as mps:
            os.environ.pop("DEVICE", None)
            os.environ.pop("RUDECIDER_DEVICE", None)
            mps.is_available.return_value = True
            self.assertEqual(resolve_default_device(), "mps")

    def test_cpu_fallback(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False), \
             mock.patch("torch.cuda.is_available", return_value=False), \
             mock.patch.object(torch.backends, "mps") as mps:
            os.environ.pop("DEVICE", None)
            os.environ.pop("RUDECIDER_DEVICE", None)
            mps.is_available.return_value = False
            self.assertEqual(resolve_default_device(), "cpu")

    def test_default_dtypes(self) -> None:
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("RUDECIDER_DTYPE", None)
            self.assertEqual(resolve_inference_dtype("cpu"), torch.float32)
            self.assertEqual(resolve_inference_dtype("mps"), torch.float16)
            with mock.patch("torch.cuda.is_available", return_value=True), \
                 mock.patch("torch.cuda.is_bf16_supported", return_value=True):
                self.assertEqual(resolve_inference_dtype("cuda"), torch.bfloat16)
            with mock.patch("torch.cuda.is_available", return_value=True), \
                 mock.patch("torch.cuda.is_bf16_supported", return_value=False):
                self.assertEqual(resolve_inference_dtype("cuda"), torch.float16)

    def test_dtype_env_override(self) -> None:
        with mock.patch.dict(os.environ, {"RUDECIDER_DTYPE": "fp16"}, clear=False):
            self.assertEqual(resolve_inference_dtype("cpu"), torch.float16)


if __name__ == "__main__":
    unittest.main()
