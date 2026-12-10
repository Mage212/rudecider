"""Fork-инференс для энкодера context_independent (v3.1 и v3.2).

Энкодер строит для каждого семпла (1 + K) строк, и все строки начинаются
общим префиксом common (~90% токенов строки). Внимание каузальное, состояния
DeltaNet рекуррентны ⇒ вычисления префикса ИДЕНТИЧНЫ для всех строк. Здесь
префикс считается один раз, а короткие суффиксы (контекст-хвост + K опций)
гоняются батчем на реплицированном кэше (KV full-attention слоёв +
conv/recurrent состояния линейных слоёв).

Граница общего префикса — ``fork_prefix_len`` семпла:
  * v31: common = [task + инструкция + state] — инструкция внутри, поэтому
    группа вырождается в один семпл (вопросы одного запроса не делят префикс);
  * v32: common = [task + state] — инструкция ПОСЛЕ state, поэтому все вопросы
    одного запроса над одним state попадают в одну группу: префиксный проход
    один на запрос, а не один на вопрос.

Эквивалентность наивному пути — математическая (та же рекурсия), численная
— в пределах переупорядочивания суммирования ядер bf16 (~единицы ULP;
наивный путь сам даёт ~1 ULP при повторе строки в батче). Гейт
эквивалентности на уровне логитов — tests/test_serve_app.py;
startups-самопроверка с фоллбэком — src/rudecider/serve/app.py.
"""
from __future__ import annotations

import copy
import os
from typing import Dict, List, Optional, Tuple

import torch

from rudecider.model.encoder_context import ContextIndependentEncoder, EncodedContextOptionSample


def replicate_cache(pv, n: int):
    """Реплицировать кэш одного префикса на батч из n строк-суффиксов.

    DynamicLayer: keys/values (1, H, T, D) -> (n, H, T, D).
    LinearAttentionLayer: conv_states/recurrent_states — словари «номер
    состояния -> тензор с батч-измерением»; реплицируется ТЕНЗОР внутри
    записи (словарь НЕ индексируется по батчу).
    """
    cloned = copy.copy(pv)
    cloned.layers = []
    for layer in pv.layers:
        l2 = copy.copy(layer)
        for name, value in vars(layer).items():
            if torch.is_tensor(value) and value.dim() >= 1 and value.shape[0] == 1:
                setattr(l2, name, value.repeat(n, *([1] * (value.dim() - 1))))
            elif isinstance(value, dict):
                repl = {
                    k: (v.repeat(n, *([1] * (v.dim() - 1)))
                        if isinstance(v, torch.Tensor) and v.dim() >= 1 and v.shape[0] == 1 else v)
                    for k, v in value.items()
                }
                setattr(l2, name, repl)
        cloned.layers.append(l2)
    return cloned


def fork_split(s: EncodedContextOptionSample, encoder, chunk: int = 64) -> int:
    """Граница общего форк-префикса семпла (выровненная вниз не здесь).

    По умолчанию — ``fork_prefix_len`` из энкодера; для семплов без метки
    (0) — фоллбэк «вся строка минус ответный хвост» (старое поведение v31).
    """
    min_tail = len(encoder.answer_tokens)
    p_default = max(0, len(s.context_input_ids) - min_tail)
    if 0 < s.fork_prefix_len <= p_default:
        return s.fork_prefix_len
    return p_default


def fork_group_key(s: EncodedContextOptionSample, encoder) -> Tuple[int, ...]:
    """Ключ группы совместного префикса: сами токены common (длина внутри).

    Семплы с одинаковым ключом разделяют один префиксный проход. Для v31
    (инструкция в префиксе) ключ различается у вопросов с разными
    инструкциями — группы вырождаются в посемплные, как до v32.
    """
    return tuple(s.context_input_ids[: fork_split(s, encoder)])


def build_fork_tensors(s: EncodedContextOptionSample, encoder, chunk: int = 64,
                       reset_positions: bool = False, split_at: int | None = None) -> dict:
    """Геометрия fork для одного семпла (чистая функция, тестируется без GPU).

    ``split_at`` — граница общего префикса (по умолчанию fork_split(s)).
    Возвращает: head (префикс до границы чанка), tail (остаток префикса),
    suffixes ([tail+answer, tail+opt_i...]), позиционную сетку и индексы
    сбора. Инвариант: для reset_positions=False позиция суффиксного токена в
    строке + p_aligned == абсолютной позиции в полной строке энкодера.
    """
    P = fork_split(s, encoder) if split_at is None else split_at
    p_aligned = (P // chunk) * chunk
    head = list(s.context_input_ids[:p_aligned])
    tail = list(s.context_input_ids[p_aligned:P])  # строго до P: без дивергентной части
    suffixes = [tail + list(s.context_input_ids[P:])] + [tail + list(row[P:]) for row in s.branch_input_ids]
    # Суффикс строки r — это row[p_aligned:], поэтому относительный индекс
    # сбора = абсолютный индекс энкодера - p_aligned (не зависит от раскладки).
    gather_ctx = s.context_gather_index - p_aligned
    gather_opts = [c - p_aligned for c in s.choice_gather_indices]
    return {
        "P": P, "p_aligned": p_aligned, "head": head, "tail": tail,
        "suffixes": suffixes, "gather_ctx": gather_ctx, "gather_opts": gather_opts,
        "positions_start": 0 if reset_positions else p_aligned,
    }


class ForkedInferenceRunner:
    """Префикс один раз НА ГРУППУ + суффиксы опций батчем на форкнутом кэше.

    Работает с ContextIndependentEncoder (v3.1 и v3.2). Группы собираются по
    общему префиксу (fork_group_key): для v3.1 это вырождается в посемплный
    форк (инструкция внутри префикса), для v3.2 все вопросы одного запроса
    над одним state делят ОДИН префиксный проход.

    Чанк-выравнивание: DeltaNet (fla) считает чанками по 64 токена. Граница
    форка ставится на кратную 64 позицию, остаток префикса (0–63 токена)
    включается в начало каждой суффиксной строки — тогда внутричанковая
    математика суффиксных токенов структурно совпадает с наивным проходом
    (state передаётся ровно на границе чанка). Без выравнивания суффикс
    считается отдельным чанком от initial_state — математически то же, но
    численно другой путь: хвост |Δp| до 0.16; с выравниванием — уровень
    шума ядер (см. tests/test_serve_app.py).
    """

    CHUNK = 64

    def __init__(self, model, encoder, min_fork_prefix_tokens: int = 64,
                 max_branches_pass: Optional[int] = None):
        if not isinstance(encoder, ContextIndependentEncoder):
            raise TypeError("ForkedInferenceRunner требует ContextIndependentEncoder")
        self.model = model
        self.encoder = encoder
        self.transformer = model.backbone.transformer
        self.device = next(model.parameters()).device
        self.min_fork_prefix_tokens = max(self.CHUNK, int(min_fork_prefix_tokens))
        # Суффиксы одного семпла (1+K строк) нарезаются на проходы: кэш
        # реплицируется на каждый проход — защита памяти при K=255 (спека
        # System One). Тот же env, что и лимит чанков соло-пути app.py.
        if max_branches_pass is None:
            try:
                max_branches_pass = int(os.environ.get("RUDECIDER_MAX_BRANCHES_PASS", "96"))
            except ValueError:
                max_branches_pass = 96
        self.max_branches_pass = max(1, int(max_branches_pass))
        self._last_group_key: Tuple[int, ...] | None = None
        self._last_pv = None

    def clear_cache(self) -> None:
        """Сбросить межбатчевый кэш последнего префикса (например, перед новым циклом eval)."""
        self._last_group_key = None
        self._last_pv = None

    @torch.inference_mode()
    def run(
        self,
        samples: List[EncodedContextOptionSample],
        reset_positions: bool = False,
        drop_cache: bool = False,
        compute_loss: bool = False,
    ) -> List[dict]:
        """Инференс списка семплов; возвращает dict как forward_context_independent.

        Семплы группируются по общему префиксу; порядок результатов совпадает
        с порядком входа. reset_positions=True — отрицательный контроль
        «позиции с нуля»: для этой архитектуры СЛАБЫЙ (RoPE только в
        full-attention слоях, DeltaNet позициям почти безразличен).
        drop_cache=True — сильный контроль «сломанный fork» (суффиксы без
        состояния префикса): обязан сильно разойтись с наивным; используется
        эквивалентность-гейтом.
        """
        results: List[dict] = [None] * len(samples)  # type: ignore[list-item]
        groups: Dict[Tuple[int, ...], List[int]] = {}
        for idx, s in enumerate(samples):
            groups.setdefault(fork_group_key(s, self.encoder), []).append(idx)
        for key, idxs in groups.items():
            # Ключ — сами токены common: head у всей группы побайтово один.
            raw_p = fork_split(samples[idxs[0]], self.encoder)
            effective_p = (
                0
                if (not drop_cache and (raw_p // self.CHUNK) * self.CHUNK < self.min_fork_prefix_tokens)
                else raw_p
            )
            g0 = build_fork_tensors(
                samples[idxs[0]],
                self.encoder,
                chunk=self.CHUNK,
                reset_positions=reset_positions,
                split_at=effective_p,
            )
            pv = None
            if g0["head"] and not drop_cache:
                if not reset_positions and key == self._last_group_key and self._last_pv is not None:
                    pv = self._last_pv
                else:
                    pv = self._prefix_pass(g0)
                    if not reset_positions:
                        self._last_group_key = key
                        self._last_pv = pv
            for idx in idxs:
                g = build_fork_tensors(samples[idx], self.encoder, chunk=self.CHUNK,
                                       reset_positions=reset_positions, split_at=g0["P"])
                results[idx] = self._suffix_pass(samples[idx], g, pv, compute_loss=compute_loss)
        return results

    @torch.inference_mode()
    def run_batch(
        self,
        samples: List[EncodedContextOptionSample],
        compute_loss: bool = False,
    ) -> dict:
        """Пакетный запуск для evaluate() и benchmark.py с агрегацией в формат батча."""
        if not samples:
            raise ValueError("Empty sample list")
        if compute_loss:
            raise RuntimeError("compute_loss=True is not supported by inference-only RuDeciderModel")
        per_sample = self.run(samples, compute_loss=False)
        batch_size = len(samples)
        max_k = max(s.num_options for s in samples)

        logits = torch.full((batch_size, max_k), -1e9, dtype=torch.float32, device=self.device)
        probabilities = torch.zeros((batch_size, max_k), dtype=torch.float32, device=self.device)
        noul_p_yes = torch.zeros(batch_size, dtype=torch.float32, device=self.device)
        expected_score = torch.zeros(batch_size, dtype=torch.float32, device=self.device)
        choice_mask = torch.zeros((batch_size, max_k), dtype=torch.bool, device=self.device)
        task_type = torch.zeros(batch_size, dtype=torch.long, device=self.device)
        targets = torch.zeros(batch_size, dtype=torch.float32, device=self.device)

        for i, (s, out) in enumerate(zip(samples, per_sample)):
            k = s.num_options
            logits[i, :k] = out["logits"][0, :k].float()
            probabilities[i, :k] = out["probabilities"][0, :k].float()
            noul_p_yes[i] = out["noul_p_yes"][0].float()
            expected_score[i] = out["expected_score"][0].float()
            choice_mask[i, :k] = True
            task_type[i] = s.task_type
            targets[i] = float(s.target) if s.target is not None else 0.0

        return {
            "logits": logits,
            "probabilities": probabilities,
            "noul_p_yes": noul_p_yes,
            "expected_score": expected_score,
            "loss": None,
            "choice_mask": choice_mask,
            "task_type": task_type,
            "targets": targets,
            "sample_ids": [s.sample_id for s in samples],
            "sources": [s.source for s in samples],
            "domains": [s.domain for s in samples],
            "encoder_mode": f"context_independent_{getattr(self.encoder, 'layout', 'v31')}_fork",
        }

    def _prefix_pass(self, g: dict):
        """Выровненный префикс — один проход, кэш включён."""
        ids = torch.tensor([g["head"]], dtype=torch.long, device=self.device)
        pos = torch.arange(g["p_aligned"], device=self.device)[None]
        rotary_emb = getattr(self.transformer, "rotary_emb", None)
        prev_hint = getattr(rotary_emb, "_max_pos_hint", None) if rotary_emb is not None else None
        if rotary_emb is not None:
            rotary_emb._max_pos_hint = int(g["p_aligned"])
        try:
            out_pre = self.transformer(input_ids=ids, position_ids=pos,
                                       use_cache=True, return_dict=True)
        finally:
            if rotary_emb is not None:
                rotary_emb._max_pos_hint = prev_hint
        return out_pre.past_key_values

    def _suffix_rows(
        self,
        rows: List[List[int]],
        g: dict,
        pv,
    ) -> torch.Tensor:
        """Прогон блока строк-суффиксов через бэкбон на реплицированном кэше."""
        R = len(rows)
        max_l = max(len(x) for x in rows)
        p_aligned = g["p_aligned"]
        start = g["positions_start"]
        rotary_emb = getattr(self.transformer, "rotary_emb", None)
        prev_hint = getattr(rotary_emb, "_max_pos_hint", None) if rotary_emb is not None else None
        if rotary_emb is not None:
            rotary_emb._max_pos_hint = int(start + max_l)
        try:
            s_ids = torch.zeros((R, max_l), dtype=torch.long, device=self.device)
            s_pos = torch.zeros((R, max_l), dtype=torch.long, device=self.device)
            mask_width = p_aligned + max_l if pv is not None else max_l
            s_mask = torch.zeros((R, mask_width), dtype=torch.long, device=self.device)
            for r, x in enumerate(rows):
                L = len(x)
                s_ids[r, :L] = torch.tensor(x, dtype=torch.long, device=self.device)
                s_pos[r, :L] = torch.arange(start, start + L, device=self.device)
                if pv is not None:
                    s_mask[r, : p_aligned + L] = 1
                else:
                    s_mask[r, :L] = 1
            return self.transformer(
                input_ids=s_ids,
                attention_mask=s_mask,
                position_ids=s_pos,
                past_key_values=replicate_cache(pv, R) if pv is not None else None,
                use_cache=False,
                return_dict=True,
            ).last_hidden_state
        finally:
            if rotary_emb is not None:
                rotary_emb._max_pos_hint = prev_hint

    def _suffix_pass(
        self,
        s: EncodedContextOptionSample,
        g: dict,
        pv,
        compute_loss: bool = False,
    ) -> dict:
        if compute_loss:
            raise RuntimeError("compute_loss=True is not supported by inference-only RuDeciderModel")
        enc = self.encoder
        P = g["P"]
        for i, row in enumerate(s.branch_input_ids):
            if row[:P] != s.context_input_ids[:P]:
                raise RuntimeError(
                    f"suffix {i} не начинается с общего префикса — fork неприменим (sample {s.sample_id})"
                )

        suffixes = g["suffixes"]
        R = len(suffixes)
        answer_vec: torch.Tensor | None = None
        choice_vecs: List[torch.Tensor] = []
        for c0 in range(0, R, self.max_branches_pass):
            rows = suffixes[c0 : c0 + self.max_branches_pass]
            hidden = self._suffix_rows(rows, g, pv)
            for r_local in range(len(rows)):
                row_global = c0 + r_local
                if row_global == 0:
                    answer_vec = hidden[r_local, g["gather_ctx"]].clone()
                else:
                    choice_vecs.append(hidden[r_local, g["gather_opts"][row_global - 1]].clone())

        assert answer_vec is not None
        choice_embeddings = torch.stack(choice_vecs, dim=0)[None]
        answer_embedding = answer_vec[None]
        task_type = torch.tensor([s.task_type], dtype=torch.long, device=self.device)
        choice_mask = torch.ones((1, len(choice_vecs)), dtype=torch.bool, device=self.device)

        with torch.autocast(device_type=self.device.type, enabled=False):
            logits = self.model.head(
                choice_embeddings=choice_embeddings.float(),
                answer_embedding=answer_embedding.float(),
                choice_mask=choice_mask,
                task_type=task_type,
            )
            probs = self.model.head.compute_probabilities(logits, choice_mask, task_type)

        return {
            "logits": logits,
            "probabilities": probs["probabilities"],
            "noul_p_yes": probs["noul_p_yes"],
            "expected_score": probs["expected_score"],
            "loss": None,
            "encoder_mode": f"context_independent_{getattr(enc, 'layout', 'v31')}_fork",
        }
