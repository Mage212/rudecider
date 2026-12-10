"""Безопасное кодирование пользовательского текста (п. 1.2, docs/INFERENCE_OPT_DEEPINFER_VLLM_REVIEW.md).

HF-токенизатор распознаёт строки добавленных токенов (`<|im_end|>`, `<think>`, `<tool_call>` …) прямо внутри
текста, поэтому state/instructions/options могут внедрить управляющие токены. `split_special_tokens=True` не
спасает: в Qwen3.5 12 из 33 добавленных токенов имеют special=False и не разбиваются.

Решение: «чистый» токенизатор — тот же BPE и словарь из `backend_tokenizer.to_str()`, но без `added_tokens`.
Он используется только для текстов, в которых встречается хотя бы одна служебная строка; остальные тексты идут
прежним путём `tok.encode(text, add_special_tokens=False)`, поэтому их токенизация совпадает побитово.

Флаг `RUDECIDER_SAFE_TOKENIZE` (`1` по умолчанию, `0` — прежнее поведение для отката и A/B) читается при создании
кодировщика при инициализации кодировщика.

`encode_template` — то же для промптов, собранных шаблоном (chat-template буквенного пути): служебные токены
шаблона остаются управляющими, а служебные строки из полей пользователя кодируются обычным BPE.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Callable, List, Optional, Sequence

# Метки служебных строк в полях при сборке шаблона (Private Use Area); сама U+E000 в поле тоже заменяется меткой
_MARK_OPEN, _MARK_CLOSE = "\ue000", "\ue001"
_MARK_RE = re.compile(f"{_MARK_OPEN}(\\d+){_MARK_CLOSE}")


def safe_tokenize_enabled() -> bool:
    value = os.environ.get("RUDECIDER_SAFE_TOKENIZE", "1").strip()
    if value not in ("0", "1"):
        raise ValueError(f"RUDECIDER_SAFE_TOKENIZE={value!r}: допустимы 0 или 1")
    return value == "1"


class SafeTextEncoder:
    """Кодирует пользовательский текст так, что служебные строки становятся обычными BPE-токенами."""

    def __init__(self, tokenizer: Any, enabled: Optional[bool] = None):
        self.tok = tokenizer
        self._clean = None
        self._pattern: Optional[re.Pattern] = None
        self._field_pattern: Optional[re.Pattern] = None
        if enabled is None:
            enabled = safe_tokenize_enabled()
        self._backend = getattr(tokenizer, "backend_tokenizer", None) if enabled else None
        if self._backend is None:
            # Моки без backend_tokenizer (DummyTokenizer в CPU-тестах) и enabled=False — прежний путь
            return
        strings = set(getattr(tokenizer, "get_added_vocab", dict)())
        strings |= set(getattr(tokenizer, "all_special_tokens", []) or [])
        strings = {s for s in strings if s}
        if strings:
            # Длинные строки первыми, чтобы `</think>` не матчился как часть другого токена
            alts = "|".join(re.escape(s) for s in sorted(strings, key=len, reverse=True))
            self._pattern = re.compile(alts)
            self._field_pattern = re.compile(f"{alts}|{_MARK_OPEN}")

    def _clean_tokenizer(self):
        """Тот же BPE без `added_tokens`; собирается при первом тексте со служебной строкой (~1 с, ~0.4 ГБ пика)."""
        if self._clean is None:
            from tokenizers import Tokenizer

            spec = json.loads(self._backend.to_str())
            spec["added_tokens"] = []
            self._clean = Tokenizer.from_str(json.dumps(spec))
        return self._clean

    @property
    def active(self) -> bool:
        return self._backend is not None and self._pattern is not None

    def has_control_strings(self, text: str) -> bool:
        return bool(self._pattern is not None and self._pattern.search(text))

    def _encode_plain(self, text: str) -> List[int]:
        try:
            return self.tok.encode(text, add_special_tokens=False)
        except TypeError:
            return self.tok.encode(text)

    def encode(self, text: str) -> List[int]:
        """Быстрый путь — прежний encode; чистый BPE — только если в тексте есть служебная строка."""
        if not self.active or not self._pattern.search(text):
            return self._encode_plain(text)
        return list(self._clean_tokenizer().encode(text, add_special_tokens=False).ids)

    def encode_template(self, render: Callable[[Sequence[str]], str], fields: Sequence[str]) -> List[int]:
        """Кодирует `render(fields)`: служебные токены самого шаблона — как обычно, служебные строки полей — BPE.

        Если ни одно поле не содержит служебных строк — прежний `tok.encode(render(fields))` (побитово).
        Иначе каждое вхождение в полях заменяется меткой до рендера (шаблон, включая trim, работает с теми же
        границами и пробелами), текст режется по меткам, куски шаблона кодируются обычным путём, а исходные строки
        меток — чистым BPE. Склейка кусков совпадает со строкой `render(fields)`; это проверяется.
        """
        if not self.active or not any(self._pattern.search(f) for f in fields):
            return self._encode_plain(render(fields))
        found: List[str] = []

        def mark(m: re.Match) -> str:
            found.append(m.group(0))
            return f"{_MARK_OPEN}{len(found) - 1}{_MARK_CLOSE}"

        text = render([self._field_pattern.sub(mark, f) for f in fields])
        ids: List[int] = []
        rebuilt: List[str] = []
        for i, part in enumerate(_MARK_RE.split(text)):
            if i % 2:
                value = found[int(part)]
                ids.extend(self._clean_tokenizer().encode(value, add_special_tokens=False).ids)
                rebuilt.append(value)
            elif part:
                ids.extend(self._encode_plain(part))
                rebuilt.append(part)
        if "".join(rebuilt) != render(fields):
            raise ValueError("шаблон изменил поля со служебными строками — безопасная сборка промпта невозможна")
        return ids
