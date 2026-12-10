"""Многослотовое хранилище префиксов для fork-инференса.

``ForkedInferenceRunner`` помнит один последний префикс (``_last_group_key`` /
``_last_pv``): запросы А→Б→А дают промах на каждом шаге. Здесь кэш префиксов
хранится в LRU-словаре с бюджетом по байтам и по числу слотов.

Ключ — токены ВЫРОВНЕННОГО префикса (``head``, кратен 64), потому что
префиксный проход зависит только от них: два state, различающиеся лишь в
хвосте (< 64 токенов), делят один слот. Токены сверяются побайтово (хэш — лишь
индекс), так что коллизия не может подменить префикс.

Контракт: сохранённый кэш НЕЛЬЗЯ мутировать. Раннер читает его только через
``replicate_cache`` (копия на каждый суффиксный проход), поэтому клонировать
при ``put`` не нужно.

"""
from __future__ import annotations

import hashlib
import threading
from array import array
from collections import OrderedDict
from typing import Dict, Optional, Sequence, Tuple

import torch

from rudecider.serve.prefix_cache import ForkedInferenceRunner


def pv_nbytes(pv) -> int:
    """Байты тензоров кэша (KV full-attention + conv/recurrent состояния).

    Общее хранилище (storage) учитывается один раз.
    """
    seen: set = set()
    total = 0

    def walk(obj) -> None:
        nonlocal total
        if torch.is_tensor(obj):
            ptr = obj.untyped_storage().data_ptr()
            if ptr not in seen:
                seen.add(ptr)
                total += obj.untyped_storage().nbytes()
        elif isinstance(obj, dict):
            for v in obj.values():
                walk(v)
        elif isinstance(obj, (list, tuple)):
            for v in obj:
                walk(v)
        elif hasattr(obj, "__dict__"):
            for v in vars(obj).values():
                walk(v)

    walk(pv)
    return total


class PrefixStore:
    """LRU-хранилище ``токены префикса -> кэш`` с бюджетом по байтам и слотам.

    Потокобезопасно (внутренний замок): серверный путь и так идёт под
    ``gpu_lock``, но хранилище не должно на это полагаться.
    """

    def __init__(self, max_bytes: int, max_entries: Optional[int] = None, tag: str = ""):
        if max_bytes <= 0:
            raise ValueError("max_bytes должен быть > 0")
        self.max_bytes = int(max_bytes)
        self.max_entries = None if max_entries is None else max(1, int(max_entries))
        # tag — идентификатор весов (чекпойнт): другой tag = другой кэш
        self.tag = str(tag)
        self._entries: "OrderedDict[bytes, Tuple[bytes, object, int]]" = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.rejected = 0

    @staticmethod
    def _tokens_bytes(tokens: Sequence[int]) -> bytes:
        return array("q", tokens).tobytes()

    def _key(self, raw: bytes) -> bytes:
        h = hashlib.blake2b(digest_size=16)
        h.update(self.tag.encode("utf-8"))
        h.update(b"\x00")
        h.update(raw)
        return h.digest()

    def get(self, tokens: Sequence[int]):
        raw = self._tokens_bytes(tokens)
        key = self._key(raw)
        with self._lock:
            entry = self._entries.get(key)
            if entry is not None and entry[0] == raw:
                self._entries.move_to_end(key)
                self.hits += 1
                return entry[1]
            self.misses += 1
            return None

    def put(self, tokens: Sequence[int], pv) -> bool:
        """Сохранить кэш; вернуть False, если запись не влезает в бюджет."""
        raw = self._tokens_bytes(tokens)
        key = self._key(raw)
        size = pv_nbytes(pv)
        with self._lock:
            if size > self.max_bytes:
                self.rejected += 1
                return False
            old = self._entries.pop(key, None)
            if old is not None:
                self._bytes -= old[2]
            while self._entries and (
                self._bytes + size > self.max_bytes
                or (self.max_entries is not None and len(self._entries) >= self.max_entries)
            ):
                _, (_, _, evicted_size) = self._entries.popitem(last=False)
                self._bytes -= evicted_size
                self.evictions += 1
            self._entries[key] = (raw, pv, size)
            self._bytes += size
            return True

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._bytes = 0

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {
                "entries": len(self._entries),
                "bytes": self._bytes,
                "max_bytes": self.max_bytes,
                "hits": self.hits,
                "misses": self.misses,
                "evictions": self.evictions,
                "rejected": self.rejected,
            }


class StoredForkedInferenceRunner(ForkedInferenceRunner):
    """``ForkedInferenceRunner`` с многослотовым хранилищем вместо одного слота.

    Подмена точечная: ``_prefix_pass`` сначала смотрит в хранилище. Однослотовый
    кэш родителя отключён (свойства-заглушки), иначе он перехватывал бы
    попадания и хранилище не видело бы их в LRU-порядке.
    """

    def __init__(self, model, encoder, store: PrefixStore, **kwargs):
        self.store = store
        super().__init__(model, encoder, **kwargs)

    # родитель пишет/читает _last_group_key и _last_pv в run(); здесь — no-op
    @property
    def _last_group_key(self):
        return None

    @_last_group_key.setter
    def _last_group_key(self, value) -> None:
        pass

    @property
    def _last_pv(self):
        return None

    @_last_pv.setter
    def _last_pv(self, value) -> None:
        pass

    def clear_cache(self) -> None:
        self.store.clear()

    def _prefix_pass(self, g: dict):
        pv = self.store.get(g["head"])
        if pv is not None:
            return pv
        pv = super()._prefix_pass(g)
        self.store.put(g["head"], pv)
        return pv
