"""FastAPI HTTP Inference Server для RuDecider-0.8B (v3 batch & zero-shot).

Совместим со спецификацией SystemOne API (/v1/systemone, /v1/batch, /v1/models, /health):
- Задачи: choice (k вариантов), noul (yes/no), score (порядковая шкала).
- Поддерживает criteria как dict {"opt_0": ...} или list ["...", ...],
  а также обратную совместимость с полем options.
- Эндпоинт /v1/batch поддерживает пакетную обработку с динамическим чанкингом до 96 веток.
- Работает на усеченном Qwen3.5-0.8B (20 слоев) + LoRA + ChoiceHead.
- Потокобезопасный GPU-инференс с подробным логированием каждого запроса.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import threading
import time
import unicodedata
import uuid
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from rudecider.contract import DecisionSample, DecisionQuestion, TaskType, TASK_PROMPTS, render_option_text
from rudecider.model.encoder import RuDeciderEncoder
from rudecider.model.encoder_branch import BranchSafeEncoder
from rudecider.model.encoder_context import ContextIndependentEncoder
from rudecider.loader import load_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("rudecider.serve")

# Параметры окружения
CHECKPOINT_DIR = os.environ.get("RUDECIDER_CHECKPOINT", "")
BASE_MODEL_PATH = os.environ.get("RUDECIDER_BASE_MODEL", "Qwen/Qwen3.5-0.8B")
MODEL_NAME = os.environ.get("RUDECIDER_MODEL_NAME", "rudecider-0.8b-v3.2u2")
_mps_backend = getattr(torch.backends, "mps", None)
_default_device = (
    "cuda"
    if torch.cuda.is_available()
    else ("mps" if (_mps_backend is not None and _mps_backend.is_available()) else "cpu")
)
DEVICE = os.environ.get("RUDECIDER_DEVICE", "").strip() or os.environ.get("DEVICE", "").strip() or _default_device
MAX_STATE_TOKENS = int(os.environ.get("MAX_STATE_TOKENS", "512"))
MAX_OPTION_TOKENS = int(os.environ.get("MAX_OPTION_TOKENS", "64"))
ENCODER_MODE = os.environ.get("RUDECIDER_ENCODER_MODE", "auto")
STRICT_CHECKPOINT = os.environ.get("RUDECIDER_STRICT_CHECKPOINT", "1") not in {"0", "false", "False"}
MAX_PENDING_REQUESTS = int(os.environ.get("RUDECIDER_MAX_PENDING", "8"))
# Fork-инференс (префикс один раз + суффиксы опций на форкнутом кэше): ВКЛЮЧЁН
# по умолчанию — это штатный боевой режим (эквивалентность подтверждена на
# v3.2u2/v3.3 гейтом tests/test_serve_app.py; калибровочный хвост
# |Δp| известен и учтён в У2). Отключение — RUDECIDER_FORK_CACHE=0 (debug).
FORK_CACHE_ENABLED = os.environ.get("RUDECIDER_FORK_CACHE", "1") == "1"
# Многослотовое хранилище префиксов: вместо одного слота
# fork-раннера — LRU по МиБ и по слотам. ВЫКЛЮЧЕНО по умолчанию (0 МиБ): на
# трафике бенчмарков прирост над однослотовым кэшем небольшой (§14.1).
# Запись ≈ 18,8 МиБ + 12 КиБ/токен state; 20 слотов по 2048 токенов ≈ 0,9 ГиБ.
PREFIX_STORE_MB = int(os.environ.get("RUDECIDER_PREFIX_STORE_MB", "0") or 0)
PREFIX_STORE_SLOTS = int(os.environ.get("RUDECIDER_PREFIX_STORE_SLOTS", "20") or 20)
# Post-hoc температурная калибровка (У2): calibration.json рядом с чекпойнтом
# (T_choice/T_noul/T_score, подобраны на предзарегистрированном lake_calib_v32).
# Применяется к вероятностям и confidence (Д1); argmax/решения НЕ меняет.
CALIBRATION_ENABLED = os.environ.get("RUDECIDER_CALIBRATION", "1") != "0"


def _env_int(name: str, default: int, lo: int, hi: int) -> int:
    try:
        value = int(os.environ.get(name, str(default)))
    except ValueError:
        value = default
    return max(lo, min(hi, value))


# Лимиты совместимости со спецификацией System One (Jev): до 255 опций на choice
#, вопросы и суммарные опции — с запасом над требованиями сьютов.
MAX_CHOICES = _env_int("RUDECIDER_MAX_CHOICES", 255, 2, 255)
MAX_QUESTIONS = _env_int("RUDECIDER_MAX_QUESTIONS", 128, 1, 1024)
MAX_TOTAL_OPTIONS = _env_int("RUDECIDER_MAX_TOTAL_OPTIONS", 1024, 16, 65535)
# Чанкование веток (1+K строк) на проходы — защита памяти при больших K
# (соло-путь и fork-суффиксы; batch уже режет по max_branches_per_batch).
MAX_BRANCHES_PASS = _env_int("RUDECIDER_MAX_BRANCHES_PASS", 96, 8, 1024)
# Верхняя граница ОТРЕНДЕРЕННОГО state в символах (спека разрешает и объекты).
MAX_STATE_CHARS = _env_int("RUDECIDER_MAX_STATE_CHARS", 524288, 1024, 16 * 1024 * 1024)

# E0b: Sliding-Window Chunking для длинных state (> sample_state_cap токенов).
# По умолчанию ВЫКЛЮЧЕНО (RUDECIDER_STATE_CHUNKING=0); дефолтный агрегатор при включении —
# spike_mean_logit (tau=1.0), устраняющий ложную логику «ИЛИ» на OOS в длинных документах.
STATE_CHUNKING_ENABLED = os.environ.get("RUDECIDER_STATE_CHUNKING", "0") == "1"
CHUNK_STRIDE_TOKENS = _env_int("RUDECIDER_CHUNK_STRIDE_TOKENS", 1536, 64, 8192)
MAX_STATE_WINDOWS = _env_int("RUDECIDER_MAX_STATE_WINDOWS", 16, 1, 64)
CHUNK_HEADER_TOKENS = _env_int("RUDECIDER_CHUNK_HEADER_TOKENS", 0, 0, 1024)
CHUNK_JOINT_ENABLED = os.environ.get("RUDECIDER_CHUNK_JOINT", "0") == "1"
try:
    CHUNK_JOINT_WEIGHT = min(max(float(os.environ.get("RUDECIDER_CHUNK_JOINT_WEIGHT", "0.35")), 0.0), 1.0)
except ValueError:
    CHUNK_JOINT_WEIGHT = 0.35
_VALID_CHUNK_AGG_MODES = {
    "mean_logit",
    "inv_sqrt_m_logit",
    "sum_logit",
    "logsumexp_logit",
    "logsumexp_veto_logit",
    "spike_mean_logit",
}
_raw_chunk_agg = os.environ.get("RUDECIDER_CHUNK_AGG", "spike_mean_logit").strip().lower()
CHUNK_AGG_MODE = _raw_chunk_agg if _raw_chunk_agg in _VALID_CHUNK_AGG_MODES else "spike_mean_logit"
try:
    CHUNK_LSE_TAU = max(1e-3, float(os.environ.get("RUDECIDER_CHUNK_LSE_TAU", "1.0")))
except ValueError:
    CHUNK_LSE_TAU = 1.0

# Global runtime state. Readiness becomes true only after attested load and warmup.
model = None
tokenizer = None
encoder = None
fork_runner = None
calibration: Optional[Dict[str, Any]] = None
runtime_ready = False
runtime_error: Optional[str] = None
gpu_lock = threading.Lock()
inference_slots = threading.BoundedSemaphore(MAX_PENDING_REQUESTS)


def _validate_and_extract_calibration(
    cal: Any,
    *,
    cal_sha: str,
    strict: bool = True,
) -> Dict[str, Any]:
    """Строгая проверка схемы calibration.json (T для choice/noul/score и Platt bias)."""
    required_tasks = ("choice", "noul", "score")
    if not isinstance(cal, dict):
        raise RuntimeError("calibration.json root must be a JSON object")
    raw_t = cal.get("T")
    if not isinstance(raw_t, dict) or not raw_t:
        raise RuntimeError("calibration.json missing non-empty 'T' dictionary")
    if strict and set(raw_t.keys()) != set(required_tasks):
        raise RuntimeError(
            f"calibration.json 'T' must define exact keys {list(required_tasks)}, got {sorted(raw_t.keys())}"
        )
    if not strict and not set(raw_t.keys()).issubset(required_tasks):
        raise RuntimeError(f"calibration.json 'T' contains unknown task keys: {sorted(raw_t.keys())}")

    t_dict: Dict[str, float] = {}
    for k, v in raw_t.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) <= 0.0:
            raise RuntimeError(f"calibration.json 'T[{k!r}]' must be a finite positive float, got {v!r}")
        t_dict[str(k)] = float(v)

    bias_dict: Dict[str, float] = {}
    if "bias" in cal and cal["bias"] is not None:
        raw_bias = cal["bias"]
        if not isinstance(raw_bias, dict):
            raise RuntimeError("calibration.json 'bias' must be a JSON object")
        for k, v in raw_bias.items():
            if k not in required_tasks:
                raise RuntimeError(f"calibration.json 'bias' contains unknown task key {k!r}")
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
                raise RuntimeError(f"calibration.json 'bias[{k!r}]' must be a finite float, got {v!r}")
            fval = float(v)
            if strict and fval != 0.0:
                raise RuntimeError(
                    f"calibration.json non-zero bias[{k!r}]={fval} is disallowed in strict mode (contract requires b = 0.0)"
                )
            if fval != 0.0:
                bias_dict[str(k)] = fval

    return {
        "T": t_dict,
        "bias": bias_dict,
        "sha256": cal_sha,
    }


@contextmanager
def inference_slot():
    acquired = inference_slots.acquire(blocking=False)
    if not acquired:
        raise HTTPException(status_code=429, detail="Inference queue is full")
    try:
        yield
    finally:
        inference_slots.release()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Fail-closed model initialization and warmup."""
    global model, tokenizer, encoder, fork_runner, calibration, runtime_ready, runtime_error
    runtime_ready = False
    runtime_error = None
    logger.info("==================================================")
    logger.info("Starting RuDecider inference server")
    logger.info("checkpoint=%s base=%s device=%s model=%s", CHECKPOINT_DIR, BASE_MODEL_PATH, DEVICE, MODEL_NAME)
    logger.info("==================================================")

    try:
        t0 = time.time()
        loaded_model, tok, loaded_encoder = load_model(
            checkpoint_dir=CHECKPOINT_DIR,
            base_model_path=BASE_MODEL_PATH,
            device=DEVICE,
            encoder_mode=ENCODER_MODE,
            strict=STRICT_CHECKPOINT,
        )
        model = loaded_model
        tokenizer = tok
        encoder = loaded_encoder
        model.eval()

        dummy_sample = DecisionSample(
            id="warmup",
            task_type=TaskType.CHOICE,
            instructions="Выберите вариант",
            state="Тестовый текст для прогрева ядра.",
            options=["Вариант А", "Вариант Б"],
            target=0,
            source="warmup",
            domain="warmup",
        )
        batch = encoder.collate_batch([encoder.encode_sample(dummy_sample)])
        batch = {
            key: value.to(DEVICE) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()
        }
        batch.pop("targets", None)
        with torch.no_grad():
            output = model(**batch)
        if not torch.isfinite(output["logits"]).all():
            raise RuntimeError("Warmup produced non-finite logits")
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        # Fork-инференс: включается флагом, подтверждается самопроверкой на
        # прогревочном семпле (совпадение top-1 и конечные вероятности).
        # При RUDECIDER_FORK_CACHE=1 и совместимом ContextIndependentEncoder
        # тихий откат в naive запрещён (fail-closed).
        fork_runner = None
        if FORK_CACHE_ENABLED:
            if isinstance(encoder, ContextIndependentEncoder):
                from rudecider.serve.prefix_cache import ForkedInferenceRunner
                if PREFIX_STORE_MB > 0:
                    from rudecider.serve.prefix_store import PrefixStore, StoredForkedInferenceRunner
                    # tag = модель + чекпойнт: другие веса не должны видеть чужие префиксы
                    store = PrefixStore(PREFIX_STORE_MB * 2**20, max_entries=PREFIX_STORE_SLOTS,
                                        tag=f"{MODEL_NAME}|{CHECKPOINT_DIR}")
                    candidate = StoredForkedInferenceRunner(
                        model, encoder, store, max_branches_pass=MAX_BRANCHES_PASS)
                else:
                    candidate = ForkedInferenceRunner(model, encoder, max_branches_pass=MAX_BRANCHES_PASS)
                enc_w = encoder.encode_sample(dummy_sample)
                naive_logits = output["logits"][0].float()
                fork_out = candidate.run([enc_w])[0]
                k = naive_logits.shape[0]
                pa = output["probabilities"][0][:k].float()
                pf = fork_out["probabilities"][0].float()
                dp = float((pa - pf).abs().max())
                same_top = int(pa.argmax()) == int(pf.argmax())
                if torch.isfinite(fork_out["logits"]).all() and same_top and dp < 0.05:
                    fork_runner = candidate
                    logger.info("Fork-cache inference ENABLED (self-check: top1 ok, dp=%.5f)", dp)
                    if PREFIX_STORE_MB > 0:
                        # самопроверка заполнила хранилище прогревочным префиксом — сбросить счётчики
                        candidate.store.clear()
                        candidate.store.hits = candidate.store.misses = 0
                        logger.info("Prefix store ENABLED: %d MiB, %d slots", PREFIX_STORE_MB, PREFIX_STORE_SLOTS)
                else:
                    raise RuntimeError(
                        f"Fork-cache self-check FAILED (top1={same_top}, dp={dp:.4f}); "
                        "set RUDECIDER_FORK_CACHE=0 to run naive inference explicitly."
                    )
            else:
                logger.info("Fork-cache requested but encoder is %s — not applicable", type(encoder).__name__)

        # У2: post-hoc температуры (не меняют решения — только вероятности
        # и confidence). Отключается RUDECIDER_CALIBRATION=0 или удалением
        # calibration.json из чекпойнта (в нестрогом режиме).
        calibration = None
        cal_path = Path(CHECKPOINT_DIR) / "calibration.json"
        if STRICT_CHECKPOINT and CALIBRATION_ENABLED and not cal_path.is_file():
            raise FileNotFoundError(f"Missing required calibration.json in strict mode: {cal_path}")
        if CALIBRATION_ENABLED and cal_path.is_file():
            try:
                from rudecider.artifacts import sha256_file
                cal_sha_full = sha256_file(cal_path)
                cal = json.loads(cal_path.read_text(encoding="utf-8"))
                calibration = _validate_and_extract_calibration(
                    cal,
                    cal_sha=cal_sha_full,
                    strict=STRICT_CHECKPOINT,
                )
                logger.info(
                    "Calibration ENABLED: T=%s, bias=%s (calib sha %s…)",
                    calibration["T"],
                    calibration["bias"],
                    cal_sha_full[:12],
                )
            except Exception as exc:  # noqa: BLE001
                if STRICT_CHECKPOINT:
                    raise
                logger.error("Calibration load failed (%s) — serving uncalibrated", exc)

        runtime_ready = True
        logger.info("Model loaded, attested and warmed up in %.2fs", time.time() - t0)
        if not (CALIBRATION_ENABLED and cal_path.is_file()):
            logger.info("Calibration absent/disabled — serving uncalibrated probabilities")
    except Exception as exc:
        runtime_error = f"{type(exc).__name__}: {exc}"
        logger.critical("RuDecider startup failed: %s", runtime_error, exc_info=True)
        model = None
        tokenizer = None
        encoder = None
        raise

    yield

    runtime_ready = False
    logger.info("Stopping RuDecider inference server")


app = FastAPI(
    title="RuDecider Inference Server",
    description="HTTP API для модели RuDecider-0.8B (Russian Foundation Decision Model)",
    version="3.2.2",
    lifespan=lifespan,
)


def _render_text(value: Optional[Union[str, Dict[str, Any], List[Any]]]) -> str:
    """Рендер инструкций/state в текст по спеке System One: строка как есть,
    объект — каноническим JSON (детерминированность важна для канонизации
    опций, sha256-логов и воспроизводимости ответов), null — пустая строка
    (дефолт спеки JSONContent = None)."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return render_option_text(value)


class QuestionSpec(BaseModel):
    type: str  # choice, noul, score
    # Спека System One: instructions — строка, объект ИЛИ null (дефолт спеки).
    instructions: Optional[Union[str, Dict[str, Any], List[Any]]] = ""
    criteria: Optional[Union[Dict[str, str], List[str], Any]] = None
    options: Optional[Union[Dict[str, str], List[str], Any]] = None


class SystemOneRequest(BaseModel):
    # Спека System One: state — строка (может быть пустой), объект ИЛИ null.
    # Длина проверяется по ОТРЕНДЕРЕННОЙ строке в обработчике (422).
    state: Optional[Union[str, Dict[str, Any], List[Any]]] = Field(..., description="Контекст (строка, объект или null; по умолчанию до 512 КБ текста, RUDECIDER_MAX_STATE_CHARS)")
    questions: Dict[str, QuestionSpec] = Field(
        default_factory=dict,
        max_length=MAX_QUESTIONS,
        description=f"Вопросы (до {MAX_QUESTIONS} шт.)",
    )


class BatchSystemOneRequest(BaseModel):
    requests: List[SystemOneRequest] = Field(..., min_length=1, max_length=128, description="Пакет запросов (до 128 шт.)")
    max_branches_per_batch: int = Field(default=96, ge=16, le=256, description="Лимит параллельных веток на GPU проход")


@app.get("/")
def root():
    return {
        "name": MODEL_NAME,
        "status": "running",
        "device": DEVICE,
        "endpoints": ["/health", "/v1/models", "/v1/systemone", "/v1/decide", "/v1/batch"],
    }


@app.get("/health")
def health():
    if not runtime_ready or model is None or encoder is None:
        raise HTTPException(status_code=503, detail=runtime_error or "Model is not ready")
    return {
        "status": "ok",
        "device": DEVICE,
        "model_loaded": True,
        "encoder_mode": type(encoder).__name__,
        "fork_cache_active": bool(fork_runner is not None),
        "max_state_chars": MAX_STATE_CHARS,
        "state_chunking": STATE_CHUNKING_ENABLED,
        "chunk_agg": CHUNK_AGG_MODE,
        "calibration": {"enabled": calibration is not None, "T": (calibration or {}).get("T")},
        "prefix_store": getattr(getattr(fork_runner, "store", None), "stats", lambda: None)(),
        "version": "3.2.2",
    }


def _detect_runtime_precision(model_obj: Any, device_str: str) -> str:
    """Возвращает фактическую точность бэкбона и головы для /v1/models."""
    backbone = getattr(model_obj, "backbone", None)
    params_fn = getattr(backbone, "parameters", None)
    dtype = None
    if callable(params_fn):
        try:
            first_param = next(iter(params_fn()), None)
            if first_param is not None:
                dtype = getattr(first_param, "dtype", None)
        except Exception:
            dtype = None
    if dtype == torch.float32:
        return "fp32_encoder_fp32_head"
    if dtype == torch.float16:
        return "fp16_encoder_fp32_head"
    if dtype == torch.bfloat16:
        return "bf16_encoder_fp32_head"
    dev_lower = str(device_str or "").lower()
    if dev_lower == "cpu":
        return "fp32_encoder_fp32_head"
    if dev_lower == "mps":
        return "fp16_encoder_fp32_head"
    return "bf16_encoder_fp32_head"


@app.get("/v1/models")
def list_models():
    if not runtime_ready or model is None or encoder is None:
        raise HTTPException(status_code=503, detail=runtime_error or "Model is not ready")
    cfg = getattr(model, "rudecider_config", {})
    manifest = getattr(model, "artifact_manifest", {})
    return {
        "models": [{
            "name": MODEL_NAME,
            "base_model": BASE_MODEL_PATH,
            "num_layers": cfg.get("num_layers"),
            "device": DEVICE,
            "precision": _detect_runtime_precision(model, DEVICE),
            "encoder_mode": cfg.get("encoder_mode", type(encoder).__name__),
            "fork_cache_active": bool(fork_runner is not None),
            "checkpoint": CHECKPOINT_DIR,
            "max_choices": MAX_CHOICES,
            "max_questions": MAX_QUESTIONS,
            "max_total_options": MAX_TOTAL_OPTIONS,
            "max_state_chars": MAX_STATE_CHARS,
            "max_state_tokens": getattr(encoder, "max_state_tokens", None),
            "max_option_tokens": getattr(encoder, "max_option_tokens", None),
            "max_total_tokens": getattr(encoder, "max_total_tokens", None),
            "state_chunking": STATE_CHUNKING_ENABLED,
            "chunk_agg": CHUNK_AGG_MODE,
            "chunk_lse_tau": CHUNK_LSE_TAU,
            "chunk_stride_tokens": CHUNK_STRIDE_TOKENS,
            "chunk_header_tokens": CHUNK_HEADER_TOKENS,
            "chunk_joint": CHUNK_JOINT_ENABLED,
            "chunk_joint_weight": CHUNK_JOINT_WEIGHT,
            "chunk_score_agg": "logit",
            "max_state_windows": MAX_STATE_WINDOWS,
            "choice_head_sha256": manifest.get("choice_head", {}).get("sha256"),
            "lora_adapter_tree_sha256": manifest.get("lora_adapter", {}).get("tree_sha256"),
        }]
    }


def _canonicalize_choice_options(
    options: List[str], keys: List[str]
) -> Tuple[List[str], List[str]]:
    """Canonicalize unordered choice sets while preserving output-key mapping.

    Score levels are never passed here: their order defines the scale.
    """
    pairs = list(zip(options, keys))
    pairs.sort(
        key=lambda pair: (
            unicodedata.normalize("NFKC", pair[0]).casefold().strip(),
            str(pair[1]),
        )
    )
    return [pair[0] for pair in pairs], [pair[1] for pair in pairs]


def _parse_request_samples(
    req: SystemOneRequest,
    req_id: str,
    state_text: str,
) -> Tuple[List[DecisionSample], List[Tuple[str, str, List[str], bool]]]:
    """Валидирует и парсит вопросы SystemOneRequest в плоские DecisionSample и метаданные.

    ``state_text`` — state запроса, уже отрендеренный в строку (_render_text):
    спека System One разрешает строку (вкл. пустую) или объект."""
    samples: List[DecisionSample] = []
    meta: List[Tuple[str, str, List[str], bool]] = []

    for q_name, q_spec in req.questions.items():
        raw_type = q_spec.type.lower().strip()
        if raw_type not in ("choice", "noul", "score"):
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported question type '{q_spec.type}' for question '{q_name}'. Must be 'choice', 'noul', or 'score'.",
            )

        rendered_instructions = _render_text(q_spec.instructions).strip()
        # Пустые инструкции (вкл. пустые объекты {} / []) = «не заданы» —
        # используется канонический промпт задачи, а не 422.
        if rendered_instructions not in ("", "{}", "[]"):
            instructions = rendered_instructions
        else:
            instructions = TASK_PROMPTS[TaskType(raw_type)]

        crit = q_spec.criteria if q_spec.criteria is not None else q_spec.options
        is_dict = isinstance(crit, dict)

        if raw_type == "noul":
            try:
                options, keys = DecisionQuestion.normalize_noul_criteria(crit)
            except Exception as exc:
                raise HTTPException(status_code=400, detail=f"Invalid NOUL criteria for '{q_name}': {exc}")
        elif raw_type in ("choice", "score"):
            if crit is None:
                raise HTTPException(
                    status_code=400,
                    detail=f"Field 'criteria' or 'options' is required for task type '{raw_type}' in question '{q_name}'.",
                )
            try:
                options, keys = DecisionQuestion.normalize_criteria_to_options(crit)
                if raw_type == "choice":
                    options, keys = _canonicalize_choice_options(options, keys)
            except Exception as e:
                raise HTTPException(
                    status_code=400,
                    detail=f"Criteria for '{q_name}' must be dict or list: {e}",
                )

            if len(options) < 2:
                # Текст содержит маркер движка бенчмарк-харнессов ("a choice needs at least two options"),
                # чтобы сверхлимитные запросы классифицировались как unsupported, а не error.
                raise HTTPException(
                    status_code=422,
                    detail=f"a choice needs at least two options (got {len(options)}) for question '{q_name}'.",
                )
            if len(options) > MAX_CHOICES:
                raise HTTPException(
                    status_code=422,
                    detail=(
                        f"options per choice exceed the server limit of {MAX_CHOICES} "
                        f"for question '{q_name}' (spec maximum 255)."
                    ),
                )
        else:
            options = ["Нет", "Да"]
            keys = ["0", "1"]

        try:
            s = DecisionSample(
                id=f"{req_id}_{q_name}",
                task_type=TaskType(raw_type),
                instructions=instructions,
                state=state_text,
                options=options,
                target=0,
                source="api",
                domain="systemone",
                allow_empty_state=True,
                # Спека допускает опции-дубли по регистру и пустые (GPQA,
                # Humicroedit): строгий дубль-контракт — свойство обучающих
                # данных, а не API.
                allow_loose_options=True,
            )
            s.validate()
        except ValueError as e:
            raise HTTPException(
                status_code=400,
                detail=f"Validation failed for question '{q_name}': {e}",
            )

        samples.append(s)
        meta.append((q_name, raw_type, keys, is_dict))

    return samples, meta


def _format_prediction(
    task_type: str,
    keys: List[str],
    logits_i: torch.Tensor,
    probs_i: torch.Tensor,
    noul_p_val: Optional[float],
    exp_score_val: Optional[float],
    temperature: Optional[float] = None,
    logit_bias: Optional[float] = None,
) -> Tuple[Dict[str, Any], Any]:
    """Форматирует предсказание одной задачи.

    ``temperature`` (У2): если задана, вероятности пересчитываются из сырых
    логитов как softmax(logits/T); argmax/решения не меняются.
    ``logit_bias`` (Platt-калибровка для NOUL): сдвиг разности логитов
    dz' = (z_1 - z_0) - b перед делением на T, эквивалентно порогу
    p_thr = sigmoid(b / T).
    Confidence (Д1) = (pmax − 1/K)/(1 − 1/K) на откалиброванных вероятностях.
    Score: «score» = непрерывное E[s] на T=1 (стабильный внешний контракт,
    сглаживание T тянет E[s] к центру шкалы); «score_class» = кумулятивная
    медиана откалиброванных p (min{k: cumsum>=0.5}) — лучший дискретный
    рид-аут на calib.
    """
    num_opts = len(keys)
    T = float(temperature) if temperature else 1.0
    b = float(logit_bias) if logit_bias else 0.0
    if temperature or b != 0.0:
        z = logits_i[:num_opts].clone()
        if task_type == "noul" and b != 0.0 and num_opts >= 2:
            z[1] = z[1] - b
        z = z / T
        z = z - z.max()
        probs_task = torch.softmax(z, dim=-1)
    else:
        probs_task = probs_i[:num_opts]

    def _confidence(p: torch.Tensor, k: int) -> float:
        pmax = float(p.max())
        return round((pmax - 1.0 / k) / (1.0 - 1.0 / k), 4) if k > 1 else round(pmax, 4)

    if task_type == "choice":
        pred_idx = torch.argmax(logits_i[:num_opts]).item()
        chosen_key = keys[pred_idx]
        prob_dict = {keys[k]: round(probs_task[k].item(), 4) for k in range(num_opts)}
        return {
            "type": "choice",
            "choice": chosen_key,
            "probabilities": prob_dict,
            "confidence": _confidence(probs_task, num_opts),
        }, chosen_key

    elif task_type == "noul":
        if temperature or b != 0.0:
            p_yes_raw = float(probs_task[1].item())
        else:
            p_yes_raw = min(max(float(noul_p_val), 0.0), 1.0)
        p_yes = round(p_yes_raw, 4)
        return {
            "type": "noul",
            "noul": p_yes,
            "probabilities": {
                keys[0]: round(1.0 - p_yes_raw, 4),
                keys[1]: p_yes,
            },
            "confidence": round(abs(p_yes_raw - 0.5) * 2.0, 4),
        }, p_yes

    elif task_type == "score":
        # E[s] на НЕразмытых вероятностях (T=1): сглаживание T=1.8 тянет
        # E[s] к середине шкалы и ухудшает MAE (calib: 0.358 -> 0.385).
        # Внешний контракт «score» остаётся непрерывным как до калибровки.
        score_raw = float(exp_score_val)
        if not torch.isfinite(torch.tensor(score_raw)) or score_raw < -1e-6 or score_raw > (num_opts - 1) + 1e-6:
            raise RuntimeError(f"Invalid score {score_raw} for K={num_opts}")
        score_val = round(min(max(score_raw, 0.0), float(num_opts - 1)), 4)
        # Дискретный рид-аут: кумулятивная медиана на откалиброванных
        # вероятностях — min{k: sum_{j<=k} p_j >= 0.5}; на calib лучший
        # MAE 0.333 (мода 0.351, E[s] 0.358).
        csum = torch.cumsum(probs_task, dim=0)
        med_val = float(
            torch.searchsorted(csum, torch.tensor(0.5, device=probs_task.device))
            .clamp(max=num_opts - 1).item()
        )
        prob_dict = {keys[k]: round(probs_task[k].item(), 4) for k in range(num_opts)}
        return {
            "type": "score",
            "score": score_val,
            "score_class": round(med_val, 4),
            "probabilities": prob_dict,
            "confidence": _confidence(probs_task, num_opts),
        }, score_val

    raise ValueError(f"Unknown task type: {task_type}")


def _merge_intervals_length(intervals: List[Tuple[int, int]]) -> int:
    """Точная длина объединения полуинтервалов [start, end) в токенах."""
    valid = [(int(a), int(b)) for a, b in intervals if int(b) > int(a)]
    if not valid:
        return 0
    valid.sort(key=lambda x: (x[0], x[1]))
    total = 0
    cur_a, cur_b = valid[0]
    for a, b in valid[1:]:
        if a <= cur_b:
            if b > cur_b:
                cur_b = b
        else:
            total += cur_b - cur_a
            cur_a, cur_b = a, b
    total += cur_b - cur_a
    return total


def _build_state_windows(
    full_state_tokens: List[int],
    window_tokens: int,
    stride_tokens: int = CHUNK_STRIDE_TOKENS,
    max_windows: int = MAX_STATE_WINDOWS,
    chunking_enabled: bool = STATE_CHUNKING_ENABLED,
    header_tokens: int = CHUNK_HEADER_TOKENS,
    separator_tokens: Optional[List[int]] = None,
) -> Tuple[List[List[int]], int, int]:
    """Строит равномерную бездубликатную сетку окон длины <= window_tokens (E0b v2 linspace-minimal-k).

    Возвращает кортеж:
        (windows, state_tokens_covered, effective_header_tokens)
    Гарантирует:
      - при L <= W или chunking_enabled=False или max_windows <= 1: ровно 1 окно full_state_tokens[:W];
      - минимальное число окон k = min(max_windows, k_needed) без лишних хвостов-дубликатов;
      - при k_tail == 1 и tail_span <= W_body (например L=2069..3584 при W=2048, H=256):
        второе окно имеет точную длину H + len(sep) + tail_span без 98%-го дублирования окна 0;
      - при k_tail >= 2: все хвостовые окна имеют одинаковую длину тела B <= W_body и равномерное
        перекрытие (~overlap_target +/- 1 токен) со 100% покрытием без слепых дыр вплоть до
        L <= W + (max_windows - 1) * W_body.
    """
    L = len(full_state_tokens)
    W = max(1, int(window_tokens))
    max_w = max(1, int(max_windows))
    if not chunking_enabled or max_w <= 1 or L <= W:
        return [list(full_state_tokens[:W])], min(L, W), 0

    sep = list(separator_tokens) if separator_tokens is not None else []
    raw_h = max(0, int(header_tokens))
    H = raw_h if (0 < raw_h and (raw_h + len(sep)) <= W // 2) else 0

    if H == 0:
        stride_base = max(1, min(int(stride_tokens), W))
        overlap_target = max(0, W - stride_base)
        k_needed = 1 + int(math.ceil((L - W) / float(stride_base)))
        k = min(max_w, max(2, k_needed))

        if k == 2 and (L - max(1, W - overlap_target)) <= W:
            s1 = max(1, W - overlap_target)
            windows = [
                list(full_state_tokens[:W]),
                list(full_state_tokens[s1:L]),
            ]
            intervals = [(0, W), (s1, L)]
        else:
            B = min(W, int(math.ceil((L + (k - 1) * overlap_target) / float(k))))
            B = max(1, B)
            last_s = max(1, L - B)
            starts = [int(round(j * last_s / float(k - 1))) for j in range(k)]
            windows = [list(full_state_tokens[s : min(L, s + B)]) for s in starts]
            intervals = [(s, min(L, s + B)) for s in starts]

        covered = _merge_intervals_length(intervals)
        return windows, covered, 0

    # H > 0 (header_plus_window, E0b v2):
    # Окно m=0 — полный сплошной срез [0:W] без искусственного разрыва после H.
    first_window = list(full_state_tokens[:W])
    header_slice = list(full_state_tokens[:H])
    W_body = max(1, W - H - len(sep))
    max_tail = max_w - 1
    stride_base = max(1, min(int(stride_tokens), W_body))
    overlap_target = max(0, W_body - stride_base)
    tail_origin = max(H, min(W, max(W - overlap_target, L - max_tail * W_body)))
    tail_span = max(1, L - tail_origin)

    if tail_span <= W_body:
        k_needed = 1
    else:
        k_needed = 1 + int(math.ceil((tail_span - W_body) / float(stride_base)))
    k_tail = min(max_tail, max(1, k_needed))

    windows = [first_window]
    intervals: List[Tuple[int, int]] = [(0, min(L, W))]

    if k_tail == 1:
        bs = tail_origin if tail_span <= W_body else max(H, L - W_body)
        be = min(L, bs + W_body)
        windows.append(header_slice + sep + list(full_state_tokens[bs:be]))
        intervals.append((bs, be))
    else:
        B = min(W_body, int(math.ceil((tail_span + (k_tail - 1) * overlap_target) / float(k_tail))))
        B = max(1, B)
        last_bs = max(tail_origin, L - B)
        body_starts = [
            int(round(tail_origin + j * (last_bs - tail_origin) / float(k_tail - 1)))
            for j in range(k_tail)
        ]
        for bs in body_starts:
            be = min(L, bs + B)
            windows.append(header_slice + sep + list(full_state_tokens[bs:be]))
            intervals.append((bs, be))

    covered = _merge_intervals_length(intervals)
    return windows, covered, H


_SALIENT_WORD_RE = re.compile(r"[0-9a-zA-Zа-яА-ЯёЁ_./:-]{2,}")
_SALIENT_STOPWORDS: Set[str] = {
    "или", "что", "как", "при", "для", "без", "под", "над", "это", "все", "вся",
    "всех", "они", "оно", "она", "его", "ему", "них", "ним", "быть", "был", "была",
    "были", "будет", "если", "когда", "чтобы", "также", "только", "между", "после",
    "перед", "через", "около", "среди", "который", "которая", "которые", "которого",
    "которой", "которых", "данный", "данная", "данные", "данного", "данной", "данных",
    "следующий", "следующая", "следующие", "какой", "какая", "какие", "какое",
    "выберите", "укажите", "определите", "вариант", "варианты", "ответ", "ответа",
    "текст", "тексте", "документ", "документе", "согласно", "вопрос", "вопроса",
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "which", "what", "when", "where", "who", "how",
}


def _extract_salient_features(text: str, token_ids: Optional[List[int]] = None) -> Set[str]:
    """Извлекает детерминированный набор признаков (стемы 4/5/6, числа/коды, BPE ID) устойчиво к падежам."""
    feats: Set[str] = set()
    if text:
        for w in _SALIENT_WORD_RE.findall(text.lower()):
            if any(c.isdigit() for c in w):
                feats.add(f"num:{w}")
                for d in re.findall(r"\d+", w):
                    if len(d) >= 2:
                        feats.add(f"num:{d}")
            elif w not in _SALIENT_STOPWORDS and len(w) >= 3:
                feats.add(f"w:{w}")
                if len(w) >= 4:
                    feats.add(f"s4:{w[:4]}")
                if len(w) >= 5:
                    feats.add(f"s5:{w[:5]}")
                if len(w) >= 6:
                    feats.add(f"s6:{w[:6]}")
    if token_ids:
        for tid in token_ids:
            if isinstance(tid, int) and tid >= 0:
                feats.add(f"t:{tid}")
    return feats


def _decode_tokens_safe(enc: Any, token_ids: List[int]) -> str:
    """Безопасно декодирует список token_ids в строку (возвращает '' при отсутствии токенизатора)."""
    if not token_ids or enc is None:
        return ""
    for attr in ("tokenizer", "tok"):
        tok = getattr(enc, attr, None)
        if tok is not None and hasattr(tok, "decode"):
            try:
                res = tok.decode(token_ids, skip_special_tokens=True)
                if isinstance(res, str):
                    return res
            except Exception:
                pass
    if hasattr(enc, "_decode"):
        try:
            res = enc._decode(token_ids)
            if isinstance(res, str):
                return res
        except Exception:
            pass
    return ""


def _build_joint_salient_window(
    full_state_tokens: List[int],
    window_tokens: int,
    header_tokens: int = CHUNK_HEADER_TOKENS,
    separator_tokens: Optional[List[int]] = None,
    samples: Optional[List[DecisionSample]] = None,
    enc: Any = None,
    window_outputs: Optional[List[List[Dict[str, Any]]]] = None,
    block_size: int = 64,
) -> List[int]:
    """Собирает детерминированное сводное окно W_joint из наиболее релевантных блоков документа.

    Алгоритм (E0b v2):
      1. Сохраняет шапку документа full_state_tokens[:H] + sep.
      2. Делит хвост full_state_tokens[H:L] на блоки по block_size токенов (по умолчанию 64).
      3. Строит целочисленные IDF-веса признаков (стемы s4/s5/s6, числа/коды num:, токены t:)
         и взвешивает запрос (вопросы/инструкции вес 2, union top-2 опций из Pass-1 окон вес 3,
         остальные опции вес 1).
      4. Считает целочисленный скор каждого блока + 1-блочное сглаживание окрестности
         halo_score[j] = 4 * score[j] + score[j-1] + score[j+1].
      5. Выбирает по 1 лучшему блоку из каждой четверти документа (section-stratified quota),
         а оставшийся бюджет добирает глобальным top-K со строгим tie-break (-halo_score[j], j).
      6. Склеивает выбранные блоки строго в хронологическом порядке (sorted(selected)).
    """
    L = len(full_state_tokens)
    W = max(1, int(window_tokens))
    if L <= W:
        return list(full_state_tokens[:W])

    sep = list(separator_tokens) if separator_tokens is not None else []
    raw_h = max(0, int(header_tokens))
    H = raw_h if (0 < raw_h and (raw_h + len(sep)) <= W // 2) else 0
    header_slice = list(full_state_tokens[:H])
    W_body = max(1, W - H - len(sep))

    b_size = max(16, min(int(block_size), W_body))
    body_tokens = full_state_tokens[H:L]
    blocks: List[List[int]] = [
        list(body_tokens[i : i + b_size]) for i in range(0, len(body_tokens), b_size)
    ]
    n_blocks = len(blocks)
    k_budget = max(1, W_body // b_size)
    if n_blocks <= k_budget:
        return header_slice + sep + list(body_tokens[:W_body])

    # Определяем union top-2 кандидатов по окнам первого прохода (если есть)
    top2_by_sample: Dict[int, Set[int]] = {}
    if window_outputs:
        for m_out in window_outputs:
            for s_idx, item_out in enumerate(m_out):
                logits_t = item_out.get("logits")
                if isinstance(logits_t, torch.Tensor) and logits_t.numel() > 0:
                    k_top = min(2, int(logits_t.numel()))
                    top_idxs = torch.topk(logits_t.to(dtype=torch.float32), k=k_top).indices.tolist()
                    top2_by_sample.setdefault(s_idx, set()).update(int(x) for x in top_idxs)

    # Извлекаем признаки запроса с целочисленными весами
    query_weights: Dict[str, int] = {}
    if samples:
        for s_idx, s in enumerate(samples):
            q_parts = [
                getattr(s, "task_prompt", None) or "",
                getattr(s, "instructions", None) or getattr(s, "question", None) or "",
            ]
            q_text = " ".join(p for p in q_parts if p)
            q_toks = enc._encode(q_text) if (enc is not None and hasattr(enc, "_encode") and q_text) else []
            q_tok_list = list(q_toks) if isinstance(q_toks, list) else []
            for f in _extract_salient_features(q_text, q_tok_list):
                if query_weights.get(f, 0) < 2:
                    query_weights[f] = 2

            top_set = top2_by_sample.get(s_idx, set())
            for opt_idx, opt_text in enumerate(getattr(s, "options", None) or []):
                if not opt_text:
                    continue
                w_opt = 3 if (not top_set or opt_idx in top_set) else 1
                opt_toks = enc._encode(opt_text) if (enc is not None and hasattr(enc, "_encode")) else []
                opt_tok_list = list(opt_toks) if isinstance(opt_toks, list) else []
                for f in _extract_salient_features(opt_text, opt_tok_list):
                    if query_weights.get(f, 0) < w_opt:
                        query_weights[f] = w_opt

    # Извлекаем признаки каждого блока и считаем DF
    block_feats: List[Set[str]] = []
    block_has_num: List[bool] = []
    df_counts: Dict[str, int] = {}
    for b_toks in blocks:
        b_text = _decode_tokens_safe(enc, b_toks)
        feats = _extract_salient_features(b_text, b_toks)
        block_feats.append(feats)
        block_has_num.append(any(f.startswith("num:") for f in feats))
        for f in feats:
            if f in query_weights:
                df_counts[f] = df_counts.get(f, 0) + 1

    idf_int: Dict[str, int] = {
        f: max(1, int(round(100.0 * math.log(1.0 + float(n_blocks) / (1.0 + float(df_counts.get(f, 0)))))))
        for f in query_weights
    }

    raw_scores: List[int] = []
    for j in range(n_blocks):
        sc = 0
        for f in block_feats[j]:
            w_f = query_weights.get(f, 0)
            if w_f > 0:
                sc += w_f * idf_int[f]
        if block_has_num[j]:
            sc += 5
        raw_scores.append(sc)

    # 1-блочное сглаживание окрестности (сохраняет соседний факт рядом с заголовком/правилом)
    halo_scores: List[int] = []
    for j in range(n_blocks):
        left = raw_scores[j - 1] if j > 0 else 0
        right = raw_scores[j + 1] if (j + 1) < n_blocks else 0
        halo_scores.append(4 * raw_scores[j] + left + right)

    selected: Set[int] = set()
    # Section-stratified quota: гарантируем представительство каждой четверти документа
    n_sections = min(4, k_budget, n_blocks)
    for sec in range(n_sections):
        sec_start = (sec * n_blocks) // n_sections
        sec_end = ((sec + 1) * n_blocks) // n_sections
        if sec_end > sec_start:
            best_in_sec = min(range(sec_start, sec_end), key=lambda j: (-halo_scores[j], j))
            selected.add(best_in_sec)

    # Добираем оставшийся бюджет глобальным рейтингом со строгим tie-break (-halo_score[j], j)
    ranked_all = sorted(range(n_blocks), key=lambda j: (-halo_scores[j], j))
    for j in ranked_all:
        if len(selected) >= k_budget:
            break
        selected.add(j)

    ordered_blocks = sorted(selected)
    joint_body: List[int] = []
    for j in ordered_blocks:
        joint_body.extend(blocks[j])
    return header_slice + sep + joint_body[:W_body]


def _aggregate_window_outputs(
    window_outputs: List[List[Dict[str, Any]]],
    samples: List[DecisionSample],
    agg_mode: str = CHUNK_AGG_MODE,
    lse_tau: float = CHUNK_LSE_TAU,
    joint_window_output: Optional[List[Dict[str, Any]]] = None,
    joint_weight: float = CHUNK_JOINT_WEIGHT,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Агрегирует выходы M окон по каждому вопросу с единым симметричным центрированием.

    Единое правило центрирования:
        z_tilde_{m,i} = z_{m,i} - mean_k(z_{m,i,k})
    Для всех типов задач (choice, noul, score) вычитание среднего внутри окна:
      - не меняет внутриоконный softmax(z_{m,i});
      - для NOUL (K=2) автоматически даёт [-Δz/2, +Δz/2], обеспечивая строгую
        зеркальную симметрию logsumexp между разрешающими ('Да') и запрещающими ('Нет') иголками.
    При передаче joint_window_output (E0b v2 W_joint) смешивает агрегированный скользящий
    логит с центрированным логитом сводного окна с весом joint_weight.
    """
    M = len(window_outputs)
    if M == 0:
        raise ValueError("window_outputs must not be empty")
    if M == 1 and joint_window_output is None:
        return window_outputs[0], [{} for _ in samples]

    mode = agg_mode if agg_mode in _VALID_CHUNK_AGG_MODES else "mean_logit"
    tau = max(1e-3, float(lse_tau))
    w_joint = max(0.0, min(1.0, float(joint_weight)))
    aggregated: List[Dict[str, Any]] = []
    per_window_diags: List[Dict[str, Any]] = []

    for i, sample in enumerate(samples):
        K = len(sample.options)
        centered_per_win: List[torch.Tensor] = []
        win_argmax: List[int] = []
        win_margins: List[float] = []

        for m in range(M):
            raw_z = window_outputs[m][i]["logits"][:K].to(dtype=torch.float32)
            pred_m = int(torch.argmax(raw_z).item())
            win_argmax.append(pred_m)
            if K >= 2:
                top2 = torch.topk(raw_z, k=2).values
                margin_m = round(float((top2[0] - top2[1]).item()), 4)
            else:
                margin_m = 0.0
            win_margins.append(margin_m)
            centered_z = raw_z - raw_z.mean(dim=-1, keepdim=True)
            centered_per_win.append(centered_z)

        Z = torch.stack(centered_per_win, dim=0)  # [M, K], fp32
        if mode == "mean_logit":
            agg_z = Z.mean(dim=0)
        elif mode == "inv_sqrt_m_logit":
            agg_z = Z.sum(dim=0) / math.sqrt(float(M))
        elif mode == "sum_logit":
            agg_z = Z.sum(dim=0)
        elif mode == "logsumexp_logit":
            agg_z = tau * (torch.logsumexp(Z / tau, dim=0) - math.log(float(M)))
            agg_z = agg_z - agg_z.mean(dim=-1, keepdim=True)
        elif mode == "logsumexp_veto_logit":
            pos_e = tau * (torch.logsumexp(Z / tau, dim=0) - math.log(float(M)))
            neg_e = tau * (torch.logsumexp(-Z / tau, dim=0) - math.log(float(M)))
            mean_e = Z.mean(dim=0)
            agg_z = pos_e - 0.35 * neg_e + 0.25 * mean_e
            agg_z = agg_z - agg_z.mean(dim=-1, keepdim=True)
        elif mode == "spike_mean_logit":
            # Ключе-независимая взвешенная агрегация окон по максимальному всплеску
            # над средним окном: w_m = softmax((4.0 / tau) * max_k(Z[m, k] - mean_m Z[m, k])).
            # Сохраняет масштаб M=1 (выпуклая комбинация окон), перестановочную инвариантность
            # опций/шкалы и строгую зеркальную симметрию NOUL (включая ничью при M=2).
            mean_k = Z.mean(dim=0, keepdim=True)
            spike_scores = (Z - mean_k).max(dim=-1).values
            win_weights = torch.softmax((4.0 / tau) * spike_scores, dim=0)
            agg_z = (win_weights.unsqueeze(-1) * Z).sum(dim=0)
            agg_z = agg_z - agg_z.mean(dim=-1, keepdim=True)
        else:
            agg_z = Z.mean(dim=0)

        confident_preds = {win_argmax[m] for m in range(M) if win_margins[m] >= 0.5}
        window_conflict = len(confident_preds) >= 2

        diag_entry: Dict[str, Any] = {
            "window_argmax": win_argmax,
            "window_margins": win_margins,
            "window_conflict": window_conflict,
        }

        if joint_window_output is not None and i < len(joint_window_output) and w_joint > 0.0:
            raw_j = joint_window_output[i]["logits"][:K].to(dtype=torch.float32)
            pred_j = int(torch.argmax(raw_j).item())
            if K >= 2:
                top2_j = torch.topk(raw_j, k=2).values
                margin_j = round(float((top2_j[0] - top2_j[1]).item()), 4)
            else:
                margin_j = 0.0
            centered_j = raw_j - raw_j.mean(dim=-1, keepdim=True)
            agg_z = (1.0 - w_joint) * agg_z + w_joint * centered_j
            agg_z = agg_z - agg_z.mean(dim=-1, keepdim=True)
            diag_entry["chunk_joint_used"] = True
            diag_entry["joint_argmax"] = pred_j
            diag_entry["joint_margin"] = margin_j
        else:
            diag_entry["chunk_joint_used"] = False

        pred_k = int(torch.argmax(agg_z).item())
        winning_win = int(torch.argmax(Z[:, pred_k]).item())
        diag_entry["winning_window"] = winning_win

        agg_probs = torch.softmax(agg_z, dim=-1)
        agg_noul_p = agg_probs[1] if K >= 2 else agg_probs[0]

        levels = torch.arange(K, device=agg_probs.device, dtype=agg_probs.dtype)
        agg_exp_score = (agg_probs * levels).sum(dim=-1)

        aggregated.append(
            {
                "logits": agg_z,
                "probabilities": agg_probs,
                "noul_p_yes": agg_noul_p,
                "expected_score": agg_exp_score,
            }
        )
        per_window_diags.append(diag_entry)

    return aggregated, per_window_diags


def _resolve_window_budget(enc: Any, samples: List[DecisionSample], call_sample_cap: bool = True) -> int:
    """Возвращает однооконный бюджет токенов state (int), устойчиво к MagicMock в тестах."""
    if call_sample_cap and hasattr(enc, "sample_state_cap") and samples:
        caps = [enc.sample_state_cap(s, truncate_instructions=True) for s in samples]
        if caps and all(isinstance(c, int) and not isinstance(c, bool) for c in caps):
            return int(min(caps))
    max_st = getattr(enc, "max_state_tokens", MAX_STATE_TOKENS)
    if isinstance(max_st, int) and not isinstance(max_st, bool):
        return int(max_st)
    return int(MAX_STATE_TOKENS)


@app.post("/v1/systemone")
@app.post("/v1/decide")
def systemone_inference(req: SystemOneRequest):
    req_id = uuid.uuid4().hex[:8]
    t0 = time.perf_counter()

    if not runtime_ready or model is None or encoder is None:
        raise HTTPException(status_code=503, detail=runtime_error or "Model is not ready yet")

    # Спека System One: state — строка (может быть пустой) или объект;
    # рендерим и проверяем лимит ДО fast-path пустого questions.
    state_text = _render_text(req.state)
    if len(state_text) > MAX_STATE_CHARS:
        raise HTTPException(
            status_code=422,
            detail=(
                f"input exceeds maximum context length: rendered state exceeds "
                f"the server limit of {MAX_STATE_CHARS} characters "
                f"(got {len(state_text)})."
            ),
        )

    if not req.questions:
        return {
            "model": MODEL_NAME,
            "latency_ms": 0.0,
            "answers": {},
        }

    # Обезличенный лог входящего запроса (PII-safe) с явной меткой модели
    state_hash = hashlib.sha256(state_text.encode("utf-8")).hexdigest()[:8]
    q_keys = list(req.questions.keys())
    logger.info(f"[REQ {req_id}] state_len={len(state_text)} sha256={state_hash} | fields: {q_keys} | model={MODEL_NAME}")

    samples, meta = _parse_request_samples(req, req_id, state_text)

    total_options = sum(len(s.options) for s in samples)
    if total_options > MAX_TOTAL_OPTIONS:
        raise HTTPException(
            status_code=422,
            detail=(
                f"total options across all questions exceed the server limit of "
                f"{MAX_TOTAL_OPTIONS} (per-question options per choice limit is "
                f"{MAX_CHOICES}; got {total_options})."
            ),
        )

    # Токенизация контекста и определение однооконного бюджета W
    try:
        if STATE_CHUNKING_ENABLED and hasattr(encoder, "tokenize_state_full"):
            window_budget = _resolve_window_budget(encoder, samples, call_sample_cap=True)
            full_state_tokens = encoder.tokenize_state_full(state_text)
            if not isinstance(full_state_tokens, list):
                cached_state_tokens, true_state_len = encoder.encode_state_with_meta(state_text)
                full_state_tokens = list(cached_state_tokens)
            else:
                true_state_len = len(full_state_tokens)
                max_st = _resolve_window_budget(encoder, samples, call_sample_cap=False)
                cached_state_tokens = full_state_tokens[:max_st]
        else:
            cached_state_tokens, true_state_len = encoder.encode_state_with_meta(state_text)
            full_state_tokens = cached_state_tokens
            window_budget = _resolve_window_budget(
                encoder, samples, call_sample_cap=isinstance(encoder, BranchSafeEncoder)
            )
    except ValueError as e:
        # protected-prefix переполнение: задача+инструкция не влезают в бюджет
        # строки — это некорректный ВХОД, а не внутренняя ошибка
        logger.warning(f"[REQ {req_id}] Input exceeds token budget: {e}")
        raise HTTPException(
            status_code=422,
            detail={
                "error": "input_exceeds_token_budget",
                # capacity-маркер харнессов: несъёмные отказы -> unsupported, не error
                "message": f"input exceeds maximum context length (token budget): {e}",
                "encoder_mode": getattr(encoder, "layout", None),
                "max_state_tokens": getattr(encoder, "max_state_tokens", None),
                "max_option_tokens": getattr(encoder, "max_option_tokens", None),
                "max_total_tokens": getattr(encoder, "max_total_tokens", None),
                "max_instruction_tokens": getattr(encoder, "max_instruction_tokens", None),
                "reference_id": req_id,
            },
        )
    except Exception as e:
        logger.error(f"[REQ {req_id}] Encoding failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Internal inference error. Reference ID: {req_id}",
        )

    use_multi_window = (
        STATE_CHUNKING_ENABLED
        and MAX_STATE_WINDOWS > 1
        and true_state_len > window_budget
    )
    sep_tokens: List[int] = []
    if use_multi_window:
        raw_sep = encoder._encode("\n") if hasattr(encoder, "_encode") else []
        sep_tokens = list(raw_sep) if isinstance(raw_sep, list) else []
        state_windows, state_tokens_covered, effective_header_tokens = _build_state_windows(
            full_state_tokens=full_state_tokens,
            window_tokens=window_budget,
            stride_tokens=CHUNK_STRIDE_TOKENS,
            max_windows=MAX_STATE_WINDOWS,
            chunking_enabled=True,
            header_tokens=CHUNK_HEADER_TOKENS,
            separator_tokens=sep_tokens,
        )
    else:
        state_windows = [cached_state_tokens]
        state_tokens_covered = min(true_state_len, window_budget)
        effective_header_tokens = 0

    num_windows = len(state_windows)

    # Нарезка задач на проходы <= MAX_BRANCHES_PASS веток — защита памяти в
    # NAIVE-пути (без fork): v32-строка = 1+K полных строк на вопрос.
    # Fork-путь внешней нарезки НЕ использует (см. ниже): run() сам группирует
    # вопросы по общему префиксу, а память ограничивает внутреннее чанкование
    # _suffix_pass (<= max_branches_pass).
    extra_branches = 1 if isinstance(encoder, ContextIndependentEncoder) else 0
    sample_chunks: List[List[DecisionSample]] = []
    cur_chunk: List[DecisionSample] = []
    cur_branches = 0
    for s in samples:
        k = len(s.options) + extra_branches
        if cur_branches + k > MAX_BRANCHES_PASS and cur_chunk:
            sample_chunks.append(cur_chunk)
            cur_chunk = [s]
            cur_branches = k
        else:
            cur_chunk.append(s)
            cur_branches += k
    if cur_chunk:
        sample_chunks.append(cur_chunk)

    per_sample: List[Dict[str, Any]] = []
    request_diagnostics: List[Dict[str, Any]] = []
    per_window_extra_diags: List[Dict[str, Any]] = []

    def _encode_chunk(
        samples_chunk: List[DecisionSample],
        window_state_tokens: List[int],
        record_diagnostics: bool = True,
    ) -> list:
        try:
            encoded = [
                encoder.encode_sample(
                    s, state_tokens=window_state_tokens, truncate_instructions=True
                )
                for s in samples_chunk
            ]
        except ValueError as e:
            logger.warning(f"[REQ {req_id}] Input exceeds token budget: {e}")
            raise HTTPException(
                status_code=422,
                detail={
                    # «maximum context length» — capacity-маркер бенчмарк-харнессов:
                    # несъёмные усечением ёмкостные отказы уходят в unsupported, не error
                    "error": "input_exceeds_token_budget",
                    "message": f"input exceeds maximum context length (token budget): {e}",
                    "encoder_mode": getattr(encoder, "layout", None),
                    "max_state_tokens": getattr(encoder, "max_state_tokens", None),
                    "max_option_tokens": getattr(encoder, "max_option_tokens", None),
                    "max_total_tokens": getattr(encoder, "max_total_tokens", None),
                    "max_instruction_tokens": getattr(encoder, "max_instruction_tokens", None),
                    "reference_id": req_id,
                },
            )
        if record_diagnostics:
            request_diagnostics.extend(
                d if isinstance(d, dict) else {}
                for d in (getattr(item, "diagnostics", {}) for item in encoded)
            )
        return encoded

    def _run_single_window(
        window_state_tokens: List[int],
        record_diagnostics: bool = True,
    ) -> List[Dict[str, Any]]:
        win_per_sample: List[Dict[str, Any]] = []
        if fork_runner is not None:
            # Все вопросы ОДНИМ run(): группировка по префиксам внутри
            # раннера считает префикс по одному разу на тип задачи (v32:
            # task_prompt различает типы); внешняя нарезка теряла бы
            # эти группы и пересчитывала бы префиксы на каждый чанк.
            encoded = _encode_chunk(samples, window_state_tokens, record_diagnostics=record_diagnostics)
            with gpu_lock:
                with torch.no_grad():
                    outs = fork_runner.run(encoded)
                    win_per_sample.extend(
                        {
                            "logits": o["logits"][0],
                            "probabilities": o["probabilities"][0] if o["probabilities"] is not None else None,
                            "noul_p_yes": o["noul_p_yes"][0] if o["noul_p_yes"] is not None else None,
                            "expected_score": o["expected_score"][0] if o["expected_score"] is not None else None,
                        }
                        for o in outs
                    )
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
        else:
            if len(sample_chunks) > 1 and record_diagnostics:
                logger.info(
                    f"[REQ {req_id}] naive-путь: {len(samples)} задач нарезано на "
                    f"{len(sample_chunks)} проходов (лимит {MAX_BRANCHES_PASS} веток)."
                )
            for chunk in sample_chunks:
                encoded = _encode_chunk(chunk, window_state_tokens, record_diagnostics=record_diagnostics)
                with gpu_lock:
                    with torch.no_grad():
                        batch = encoder.collate_batch(encoded)
                        batch = {
                            k: v.to(DEVICE) if isinstance(v, torch.Tensor) else v
                            for k, v in batch.items()
                        }
                        batch.pop("targets", None)
                        chunk_out = model(**batch)
                        win_per_sample.extend(
                            {
                                "logits": chunk_out["logits"][i],
                                "probabilities": chunk_out["probabilities"][i] if chunk_out.get("probabilities") is not None else None,
                                "noul_p_yes": chunk_out["noul_p_yes"][i] if chunk_out.get("noul_p_yes") is not None else None,
                                "expected_score": chunk_out["expected_score"][i] if chunk_out.get("expected_score") is not None else None,
                            }
                            for i in range(len(chunk))
                        )
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
        return win_per_sample

    # GPU Инференс под мьютексом
    try:
        with inference_slot():
            if num_windows == 1:
                # Строгий однооконный путь (побитовый no-op, 0.0 ULP)
                per_sample = _run_single_window(cached_state_tokens, record_diagnostics=True)
            else:
                logger.info(
                    f"[REQ {req_id}] E0b state chunking: {true_state_len} токенов -> "
                    f"{num_windows} окон по {window_budget} (agg={CHUNK_AGG_MODE}, H={effective_header_tokens}, joint={CHUNK_JOINT_ENABLED})."
                )
                window_outputs: List[List[Dict[str, Any]]] = []
                for win_idx, win_tokens in enumerate(state_windows):
                    window_outputs.append(
                        _run_single_window(win_tokens, record_diagnostics=(win_idx == 0))
                    )
                joint_out: Optional[List[Dict[str, Any]]] = None
                if CHUNK_JOINT_ENABLED:
                    joint_win_tokens = _build_joint_salient_window(
                        full_state_tokens=full_state_tokens,
                        window_tokens=window_budget,
                        header_tokens=effective_header_tokens,
                        separator_tokens=sep_tokens,
                        samples=samples,
                        enc=encoder,
                        window_outputs=window_outputs,
                    )
                    joint_out = _run_single_window(joint_win_tokens, record_diagnostics=False)
                per_sample, per_window_extra_diags = _aggregate_window_outputs(
                    window_outputs=window_outputs,
                    samples=samples,
                    agg_mode=CHUNK_AGG_MODE,
                    lse_tau=CHUNK_LSE_TAU,
                    joint_window_output=joint_out,
                    joint_weight=CHUNK_JOINT_WEIGHT,
                )
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[REQ {req_id}] GPU inference failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Internal inference error. Reference ID: {req_id}",
        )

    # encode_sample(state_tokens=...) не знает исходную длину — восстанавливаем
    # честные значения и дополняем диагностику E0b.
    coverage_ratio = (
        1.0
        if true_state_len == 0
        else round(min(1.0, float(state_tokens_covered) / float(true_state_len)), 4)
    )
    for idx_d, diag in enumerate(request_diagnostics):
        if isinstance(diag, dict) and "state_tokens_used" in diag:
            diag["state_tokens_original"] = true_state_len
            if num_windows > 1:
                diag["state_tokens_used"] = state_tokens_covered
            diag["state_truncated"] = true_state_len > diag["state_tokens_used"]
            diag["state_window_tokens"] = window_budget
            diag["state_windows"] = num_windows
            diag["state_chunked"] = num_windows > 1
            diag["state_chunk_agg"] = CHUNK_AGG_MODE if num_windows > 1 else "none"
            diag["state_header_tokens"] = effective_header_tokens if num_windows > 1 else 0
            diag["state_coverage_ratio"] = coverage_ratio
            diag["calibrated"] = bool(calibration is not None)
            diag["calibrated_single_window_scale"] = bool(calibration is not None and num_windows == 1)
            if num_windows > 1 and idx_d < len(per_window_extra_diags):
                diag.update(per_window_extra_diags[idx_d])

    # Склейка результатов проходов в посэмпловый формат (как до чанкования).
    # Логиты паддятся -inf: наружу срезается [:num_opts], но при случайном
    # использовании паддинга softmax(-inf) даёт честный ноль, а не 1/K+1.
    out = {
        "logits": torch.nn.utils.rnn.pad_sequence(
            [p["logits"] for p in per_sample], batch_first=True, padding_value=float("-inf")),
        "probabilities": torch.nn.utils.rnn.pad_sequence(
            [p["probabilities"] for p in per_sample], batch_first=True)
        if per_sample[0]["probabilities"] is not None else None,
        "noul_p_yes": torch.stack([p["noul_p_yes"] for p in per_sample])
        if per_sample[0]["noul_p_yes"] is not None else None,
        "expected_score": torch.stack([p["expected_score"] for p in per_sample])
        if per_sample[0]["expected_score"] is not None else None,
    }

    latency_ms = (time.perf_counter() - t0) * 1000.0

    answers: Dict[str, Any] = {}
    answers_summary: Dict[str, Any] = {}
    diagnostics_out: Dict[str, Dict[str, Any]] = {}

    for i, (q_name, task_type, keys, is_dict) in enumerate(meta):
        num_opts = len(keys)
        logits_i = out["logits"][i][:num_opts]
        probs_i = out["probabilities"][i][:num_opts]
        noul_p = out["noul_p_yes"][i].item() if "noul_p_yes" in out and out["noul_p_yes"] is not None else 0.0
        exp_score = out["expected_score"][i].item() if "expected_score" in out and out["expected_score"] is not None else 0.0

        ans_dict, summary_val = _format_prediction(
            task_type=task_type,
            keys=keys,
            logits_i=logits_i,
            probs_i=probs_i,
            noul_p_val=noul_p,
            exp_score_val=exp_score,
            temperature=(calibration or {}).get("T", {}).get(task_type),
            logit_bias=(calibration or {}).get("bias", {}).get(task_type),
        )
        answers[q_name] = ans_dict
        answers_summary[q_name] = summary_val

        q_diag = dict(request_diagnostics[i]) if i < len(request_diagnostics) and isinstance(request_diagnostics[i], dict) else {}
        q_diag["raw_logits"] = {
            keys[k]: float(logits_i[k].float().item())
            for k in range(num_opts)
        }
        diagnostics_out[q_name] = q_diag

    logger.info(f"[RES {req_id}] ({latency_ms:.1f}ms) answers: {answers_summary} | model={MODEL_NAME}")

    return {
        "model": MODEL_NAME,
        "latency_ms": round(latency_ms, 2),
        "answers": answers,
        "diagnostics": diagnostics_out,
    }


@app.post("/v1/batch")
def batch_inference(req: BatchSystemOneRequest):
    """Пакетный инференс группы SystemOneRequest с динамической группировкой до max_branches."""
    batch_id = uuid.uuid4().hex[:8]
    t0 = time.perf_counter()

    if not runtime_ready or model is None or encoder is None:
        raise HTTPException(status_code=503, detail=runtime_error or "Model is not ready yet")

    logger.info(f"[BATCH {batch_id}] Получен пакет из {len(req.requests)} запросов (лимит веток: {req.max_branches_per_batch}) | model={MODEL_NAME}")

    # Сбор и валидация всех сэмплов пакета
    parsed_items: List[Tuple[int, DecisionSample, Tuple[str, str, List[str], bool]]] = []
    # (req_idx, sample, meta_tuple)

    for req_idx, sub_req in enumerate(req.requests):
        # Спека System One: state — строка или объект; рендерим до парсинга
        sub_state = _render_text(sub_req.state)
        if len(sub_state) > MAX_STATE_CHARS:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"input exceeds maximum context length: rendered state exceeds "
                    f"the server limit of {MAX_STATE_CHARS} characters "
                    f"(got {len(sub_state)}) in request #{req_idx}."
                ),
            )
        sub_samples, sub_meta = _parse_request_samples(sub_req, f"{batch_id}_{req_idx}", sub_state)
        for s, m in zip(sub_samples, sub_meta):
            parsed_items.append((req_idx, s, m))

    # Подготовка контейнеров для ответов
    results_by_request: List[Dict[str, Any]] = [{"request_index": i, "model": MODEL_NAME, "answers": {}} for i in range(len(req.requests))]

    if not parsed_items:
        return {
            "model": MODEL_NAME,
            "total_requests": len(req.requests),
            "latency_ms": 0.0,
            "results": results_by_request,
        }

    # Суммарный лимит опций на ВЕСЬ пакет (как в соло-запросе): без него
    # 128 подзапросов x 128 вопросов x 255 опций легально проходили валидацию
    batch_total_options = sum(len(s.options) for _, s, _ in parsed_items)
    if batch_total_options > MAX_TOTAL_OPTIONS:
        raise HTTPException(
            status_code=422,
            detail=(
                f"total options across all questions exceed the server limit of "
                f"{MAX_TOTAL_OPTIONS} (per-question options per choice limit is "
                f"{MAX_CHOICES}; got {batch_total_options})."
            ),
        )

    # Кэширование контекстов для уникальных состояний и определение многооконных подзапросов
    unique_states = {s.state for _, s, _ in parsed_items}
    state_cache: Dict[str, List[int]] = {}
    multi_window_states: Dict[str, List[List[int]]] = {}
    multi_window_meta: Dict[str, Tuple[List[int], int, int]] = {}
    sep_tokens: List[int] = []

    if not STATE_CHUNKING_ENABLED or MAX_STATE_WINDOWS <= 1 or not hasattr(encoder, "tokenize_state_full"):
        state_cache = {st: encoder.encode_state_with_meta(st)[0] for st in unique_states}
    else:
        raw_sep = encoder._encode("\n") if hasattr(encoder, "_encode") else []
        sep_tokens = list(raw_sep) if isinstance(raw_sep, list) else []
        for st in unique_states:
            full_toks = encoder.tokenize_state_full(st)
            st_samples = [s for _, s, _ in parsed_items if s.state == st]
            w_budget = _resolve_window_budget(encoder, st_samples, call_sample_cap=True)
            if not isinstance(full_toks, list):
                state_cache[st] = encoder.encode_state_with_meta(st)[0]
            elif len(full_toks) <= w_budget:
                max_st = _resolve_window_budget(encoder, st_samples, call_sample_cap=False)
                state_cache[st] = full_toks[:max_st]
            else:
                wins, _cov, eff_h = _build_state_windows(
                    full_state_tokens=full_toks,
                    window_tokens=w_budget,
                    stride_tokens=CHUNK_STRIDE_TOKENS,
                    max_windows=MAX_STATE_WINDOWS,
                    chunking_enabled=True,
                    header_tokens=CHUNK_HEADER_TOKENS,
                    separator_tokens=sep_tokens,
                )
                multi_window_states[st] = wins
                multi_window_meta[st] = (full_toks, w_budget, eff_h)

    single_window_items = [item for item in parsed_items if item[1].state not in multi_window_states]
    multi_window_items = [item for item in parsed_items if item[1].state in multi_window_states]

    # Группировка однооконных сэмплов в чанки по числу веток; серверный MAX_BRANCHES_PASS
    # ограничивает и клиентский max_branches_per_batch (единый потолок памяти)
    effective_branch_limit = min(req.max_branches_per_batch, MAX_BRANCHES_PASS)
    chunks: List[List[Tuple[int, DecisionSample, Tuple[str, str, List[str], bool]]]] = []
    current_chunk: List[Tuple[int, DecisionSample, Tuple[str, str, List[str], bool]]] = []
    current_branches = 0

    for item in single_window_items:
        k = len(item[1].options) + (1 if isinstance(encoder, ContextIndependentEncoder) else 0)
        if current_branches + k > effective_branch_limit and current_chunk:
            chunks.append(current_chunk)
            current_chunk = [item]
            current_branches = k
        else:
            current_chunk.append(item)
            current_branches += k

    if current_chunk:
        chunks.append(current_chunk)

    logger.info(f"[BATCH {batch_id}] {len(parsed_items)} задач разбито на {len(chunks)} GPU чанков.")

    # Последовательный инференс чанков на GPU под gpu_lock.
    # inference_slot() держится ВЕСЬ запрос (а не чанк): семантика лимита
    # RUDECIDER_MAX_PENDING — конкурентные ЗАПРОСЫ, батч из 128 подзапросов
    # не должен занимать слот на каждый чанк и «проталкиваться» между ними.
    with inference_slot():
        for c_idx, chunk in enumerate(chunks):
                try:
                    encoded_samples = [
                        encoder.encode_sample(
                            s, state_tokens=state_cache[s.state], truncate_instructions=True
                        )
                        for _, s, _ in chunk
                    ]
                except ValueError as e:
                    logger.warning(f"[BATCH {batch_id}] Input exceeds token budget at chunk {c_idx}: {e}")
                    raise HTTPException(
                        status_code=422,
                        detail={
                            "error": "input_exceeds_token_budget",
                            # capacity-маркер харнессов: несъёмные отказы -> unsupported, не error
                            "message": f"input exceeds maximum context length (token budget): {e}",
                            "encoder_mode": getattr(encoder, "layout", None),
                            "max_total_tokens": getattr(encoder, "max_total_tokens", None),
                            "max_instruction_tokens": getattr(encoder, "max_instruction_tokens", None),
                            "reference_id": batch_id,
                        },
                    )
                batch = encoder.collate_batch(encoded_samples)
                batch = {
                    k: v.to(DEVICE) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()
                }

                try:
                    with gpu_lock:
                        with torch.no_grad():
                            batch.pop("targets", None)
                            out = model(**batch)
                        if torch.cuda.is_available():
                            torch.cuda.synchronize()
                except HTTPException:
                    raise
                except Exception as e:
                    logger.error(f"[BATCH {batch_id}] Chunk {c_idx} GPU inference failed: {e}", exc_info=True)
                    raise HTTPException(
                        status_code=500,
                        detail=f"Internal batch inference error at chunk {c_idx}. Reference ID: {batch_id}",
                    )

                # Раскладка результатов чанка
                for i, (req_idx, _, (q_name, task_type, keys, _)) in enumerate(chunk):
                    num_opts = len(keys)
                    logits_i = out["logits"][i][:num_opts]
                    probs_i = out["probabilities"][i][:num_opts]
                    noul_p = out["noul_p_yes"][i].item() if "noul_p_yes" in out and out["noul_p_yes"] is not None else 0.0
                    exp_score = out["expected_score"][i].item() if "expected_score" in out and out["expected_score"] is not None else 0.0

                    ans_dict, _ = _format_prediction(
                        task_type=task_type,
                        keys=keys,
                        logits_i=logits_i,
                        probs_i=probs_i,
                        noul_p_val=noul_p,
                        exp_score_val=exp_score,
                        temperature=(calibration or {}).get("T", {}).get(task_type),
                        logit_bias=(calibration or {}).get("bias", {}).get(task_type),
                    )
                    results_by_request[req_idx]["answers"][q_name] = ans_dict

        # Обработка многооконных подзапросов (при STATE_CHUNKING_ENABLED=1 и L > W)
        # с обязательным соблюдением effective_branch_limit
        if multi_window_items:
            items_by_state: Dict[str, List[Tuple[int, DecisionSample, Tuple[str, str, List[str], bool]]]] = {}
            for item in multi_window_items:
                items_by_state.setdefault(item[1].state, []).append(item)

            for st, st_items in items_by_state.items():
                wins = multi_window_states[st]
                st_samples = [it[1] for it in st_items]
                # Разбиваем st_samples на чанки по effective_branch_limit (защита памяти при больших K)
                st_sample_chunks: List[List[DecisionSample]] = []
                cur_s_chunk: List[DecisionSample] = []
                cur_s_branches = 0
                for s in st_samples:
                    k_b = len(s.options) + (1 if isinstance(encoder, ContextIndependentEncoder) else 0)
                    if cur_s_branches + k_b > effective_branch_limit and cur_s_chunk:
                        st_sample_chunks.append(cur_s_chunk)
                        cur_s_chunk = [s]
                        cur_s_branches = k_b
                    else:
                        cur_s_chunk.append(s)
                        cur_s_branches += k_b
                if cur_s_chunk:
                    st_sample_chunks.append(cur_s_chunk)

                def _run_batch_state_window(win_toks: List[int]) -> List[Dict[str, Any]]:
                    win_per_sample: List[Dict[str, Any]] = []
                    for s_chunk in st_sample_chunks:
                        try:
                            enc_win = [
                                encoder.encode_sample(s, state_tokens=win_toks, truncate_instructions=True)
                                for s in s_chunk
                            ]
                        except ValueError as e:
                            raise HTTPException(
                                status_code=422,
                                detail={
                                    "error": "input_exceeds_token_budget",
                                    "message": f"input exceeds maximum context length (token budget): {e}",
                                    "encoder_mode": getattr(encoder, "layout", None),
                                    "max_total_tokens": getattr(encoder, "max_total_tokens", None),
                                    "max_instruction_tokens": getattr(encoder, "max_instruction_tokens", None),
                                    "reference_id": batch_id,
                                },
                            )
                        batch_w = encoder.collate_batch(enc_win)
                        batch_w = {
                            k: v.to(DEVICE) if isinstance(v, torch.Tensor) else v
                            for k, v in batch_w.items()
                        }
                        try:
                            with gpu_lock:
                                with torch.no_grad():
                                    batch_w.pop("targets", None)
                                    out_w = model(**batch_w)
                                if torch.cuda.is_available():
                                    torch.cuda.synchronize()
                        except HTTPException:
                            raise
                        except Exception as e:
                            logger.error(f"[BATCH {batch_id}] Multi-window GPU inference failed: {e}", exc_info=True)
                            raise HTTPException(
                                status_code=500,
                                detail=f"Internal batch inference error. Reference ID: {batch_id}",
                            )
                        win_per_sample.extend(
                            {
                                "logits": out_w["logits"][i],
                                "probabilities": out_w["probabilities"][i] if out_w.get("probabilities") is not None else None,
                                "noul_p_yes": out_w["noul_p_yes"][i] if out_w.get("noul_p_yes") is not None else None,
                                "expected_score": out_w["expected_score"][i] if out_w.get("expected_score") is not None else None,
                            }
                            for i in range(len(s_chunk))
                        )
                    return win_per_sample

                win_outputs: List[List[Dict[str, Any]]] = [
                    _run_batch_state_window(win_toks) for win_toks in wins
                ]
                joint_out_batch: Optional[List[Dict[str, Any]]] = None
                if CHUNK_JOINT_ENABLED and st in multi_window_meta:
                    full_toks_st, w_budget_st, eff_h_st = multi_window_meta[st]
                    joint_toks_st = _build_joint_salient_window(
                        full_state_tokens=full_toks_st,
                        window_tokens=w_budget_st,
                        header_tokens=eff_h_st,
                        separator_tokens=sep_tokens,
                        samples=st_samples,
                        enc=encoder,
                        window_outputs=win_outputs,
                    )
                    joint_out_batch = _run_batch_state_window(joint_toks_st)

                agg_per_sample, _ = _aggregate_window_outputs(
                    window_outputs=win_outputs,
                    samples=st_samples,
                    agg_mode=CHUNK_AGG_MODE,
                    lse_tau=CHUNK_LSE_TAU,
                    joint_window_output=joint_out_batch,
                    joint_weight=CHUNK_JOINT_WEIGHT,
                )
                for i, (req_idx, _, (q_name, task_type, keys, _)) in enumerate(st_items):
                    num_opts = len(keys)
                    logits_i = agg_per_sample[i]["logits"][:num_opts]
                    probs_i = agg_per_sample[i]["probabilities"][:num_opts]
                    noul_p = agg_per_sample[i]["noul_p_yes"].item()
                    exp_score = agg_per_sample[i]["expected_score"].item()
                    ans_dict, _ = _format_prediction(
                        task_type=task_type,
                        keys=keys,
                        logits_i=logits_i,
                        probs_i=probs_i,
                        noul_p_val=noul_p,
                        exp_score_val=exp_score,
                        temperature=(calibration or {}).get("T", {}).get(task_type),
                        logit_bias=(calibration or {}).get("bias", {}).get(task_type),
                    )
                    results_by_request[req_idx]["answers"][q_name] = ans_dict

    total_latency_ms = (time.perf_counter() - t0) * 1000.0
    logger.info(f"[BATCH {batch_id}] Завершен за {total_latency_ms:.1f}ms ({len(req.requests)} запросов, {len(parsed_items)} задач).")

    return {
        "model": MODEL_NAME,
        "total_requests": len(req.requests),
        "latency_ms": round(total_latency_ms, 2),
        "results": results_by_request,
    }
