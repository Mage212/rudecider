"""Fail-closed artifact manifests for RuDecider checkpoints."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable


MANIFEST_NAME = "artifact_manifest.json"

BASE_MODEL_SENSITIVE_FILENAMES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "tokenizer.model",
    "chat_template.json",
    "model.safetensors.index.json",
    "pytorch_model.bin.index.json",
)

BASE_MODEL_WEIGHT_OR_CODE_SUFFIXES = (
    ".safetensors",
    ".bin",
    ".pt",
    ".pth",
    ".gguf",
    ".h5",
    ".ot",
    ".msgpack",
    ".py",
)


def _is_valid_sha256_hex(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in "0123456789abcdef" for ch in value.lower())
    )


def sha256_file(path: str | Path) -> str:
    p = Path(path)
    digest = hashlib.sha256()
    with p.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def iter_files(root: str | Path) -> Iterable[Path]:
    base = Path(root)
    for path in sorted(base.rglob("*"), key=lambda p: p.as_posix()):
        if path.is_file():
            yield path


def tree_manifest(root: str | Path) -> Dict[str, Any]:
    base = Path(root)
    if not base.is_dir():
        raise FileNotFoundError(f"Required artifact directory is missing: {base}")
    files = []
    total = 0
    tree_digest = hashlib.sha256()
    for path in iter_files(base):
        rel = path.relative_to(base).as_posix()
        size = path.stat().st_size
        checksum = sha256_file(path)
        files.append({"path": rel, "size_bytes": size, "sha256": checksum})
        total += size
        tree_digest.update(rel.encode("utf-8"))
        tree_digest.update(b"\0")
        tree_digest.update(str(size).encode("ascii"))
        tree_digest.update(b"\0")
        tree_digest.update(checksum.encode("ascii"))
        tree_digest.update(b"\n")
    if not files:
        raise RuntimeError(f"Required artifact directory is empty: {base}")
    return {
        "tree_sha256": tree_digest.hexdigest(),
        "file_count": len(files),
        "total_size_bytes": total,
        "files": files,
    }


def _detect_hf_revision(model_dir: Path) -> str | None:
    """Извлекает 40-символьный commit SHA из локального кэша huggingface_hub, если он есть."""
    dl_dir = model_dir / ".cache" / "huggingface" / "download"
    if not dl_dir.is_dir():
        return None
    for meta_name in ("config.json.metadata", "model.safetensors.index.json.metadata"):
        meta_path = dl_dir / meta_name
        if meta_path.is_file():
            try:
                first_line = meta_path.read_text(encoding="utf-8").splitlines()[0].strip()
            except Exception:
                continue
            if len(first_line) == 40 and all(c in "0123456789abcdef" for c in first_line.lower()):
                return first_line.lower()
    return None


def _optional_model_identity(
    model_path: str | Path | None,
    *,
    hf_revision: str | None = None,
) -> Dict[str, Any]:
    if model_path is None:
        return {}
    base = Path(model_path)
    identity: Dict[str, Any] = {"path": str(model_path)}
    revision = hf_revision
    if base.is_dir():
        if revision is None:
            revision = _detect_hf_revision(base)
        selected: Dict[str, Dict[str, Any]] = {}
        for name in BASE_MODEL_SENSITIVE_FILENAMES:
            path = base / name
            if path.is_file():
                selected[name] = {
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
        for path in sorted(base.glob("*.safetensors"), key=lambda p: p.name):
            if path.is_file() and path.name not in selected:
                selected[path.name] = {
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                }
        identity["identity_files"] = selected
    if revision:
        identity["revision"] = revision
    return identity


def resolve_local_model_dir(
    model_path: str | Path,
    *,
    revision: str | None = None,
    allow_download: bool = False,
) -> Path | None:
    """Возвращает локальный каталог базовой модели (на диске или в кэше Hugging Face)."""
    candidate = Path(model_path)
    if candidate.is_dir():
        return candidate
    repo_id = str(model_path).strip()
    if not repo_id or "/" not in repo_id:
        return None
    try:
        from huggingface_hub import snapshot_download
    except Exception:
        return None
    try:
        snap = snapshot_download(
            repo_id=repo_id,
            revision=revision,
            local_files_only=True,
        )
        snap_path = Path(snap)
        if snap_path.is_dir():
            return snap_path
    except Exception:
        if not allow_download:
            return None
    if allow_download:
        snap = snapshot_download(
            repo_id=repo_id,
            revision=revision,
            local_files_only=False,
        )
        snap_path = Path(snap)
        if snap_path.is_dir():
            return snap_path
    return None


def verify_base_model_identity(
    manifest: Dict[str, Any],
    base_model_path: str | Path | None,
    *,
    strict: bool = True,
    allow_download: bool = False,
    require_base_identity: bool = False,
) -> Dict[str, Any]:
    """Fail-closed проверка ключевых файлов базовой модели (конфиг, токенизатор, *.safetensors) по манифесту."""
    is_release_manifest = bool(
        isinstance(manifest.get("extra"), dict) and manifest["extra"].get("weights_only") is True
    )
    must_enforce = bool(strict and (require_base_identity or is_release_manifest))

    base_section = manifest.get("base_model")
    if not isinstance(base_section, dict):
        if must_enforce:
            raise RuntimeError("Manifest missing required 'base_model' identity section")
        return {}
    expected_files = base_section.get("identity_files")
    if not isinstance(expected_files, dict) or not expected_files:
        if must_enforce:
            raise RuntimeError("Manifest missing required 'base_model.identity_files' hashes")
        return {}
    if must_enforce:
        if "config.json" not in expected_files:
            raise RuntimeError("Manifest 'base_model.identity_files' missing required 'config.json'")
        if "tokenizer.json" not in expected_files and "tokenizer_config.json" not in expected_files:
            raise RuntimeError(
                "Manifest 'base_model.identity_files' missing required tokenizer identity ('tokenizer.json' / 'tokenizer_config.json')"
            )
        if not any(str(name).endswith(".safetensors") for name in expected_files):
            raise RuntimeError(
                "Manifest 'base_model.identity_files' missing required *.safetensors weight hash"
            )
        if "model.safetensors" not in expected_files and "model.safetensors.index.json" not in expected_files:
            raise RuntimeError(
                "Manifest 'base_model.identity_files' must attest either 'model.safetensors' or 'model.safetensors.index.json'"
            )
    if base_model_path is None:
        if must_enforce:
            raise FileNotFoundError("Base model path is required for fail-closed identity verification")
        return {}

    expected_revision = base_section.get("revision")
    if must_enforce and not Path(base_model_path).is_dir():
        if (
            not isinstance(expected_revision, str)
            or len(expected_revision) != 40
            or not all(ch in "0123456789abcdef" for ch in expected_revision.lower())
        ):
            raise RuntimeError(
                f"Manifest 'base_model.revision' must be a pinned 40-char commit SHA for remote model {base_model_path!r}"
            )
    local_dir = resolve_local_model_dir(
        base_model_path,
        revision=expected_revision if isinstance(expected_revision, str) and expected_revision else None,
        allow_download=allow_download,
    )
    if local_dir is None:
        if strict:
            raise FileNotFoundError(
                f"Base model directory could not be resolved for identity verification: {base_model_path}"
            )
        return {}

    verified_count = 0
    verified_safetensors: set[str] = set()
    for rel_name, meta in expected_files.items():
        if not isinstance(meta, dict) or not _is_valid_sha256_hex(meta.get("sha256")):
            if strict or must_enforce:
                raise RuntimeError(
                    f"Base model identity entry {rel_name!r} missing valid 64-char hex sha256"
                )
            continue
        rel_p = Path(str(rel_name))
        if rel_p.is_absolute() or ".." in rel_p.parts:
            raise RuntimeError(f"Unsafe path in base_model.identity_files: {rel_name!r}")
        file_path = local_dir / rel_p
        if not file_path.is_file():
            if strict:
                raise FileNotFoundError(
                    f"Missing required base model identity file: {file_path}"
                )
            return {}
        expected_size = meta.get("size_bytes")
        actual_size = file_path.stat().st_size
        if expected_size is not None:
            if isinstance(expected_size, bool) or not isinstance(expected_size, int) or expected_size < 0:
                if strict:
                    raise RuntimeError(f"Invalid size_bytes for base model file {rel_name!r}: {expected_size!r}")
                return {}
            if expected_size != actual_size:
                if strict:
                    raise RuntimeError(
                        f"Base model size mismatch for {rel_name}: {actual_size} != {expected_size}"
                    )
                return {}
        actual_sha = sha256_file(file_path)
        expected_sha = str(meta["sha256"]).lower()
        if actual_sha != expected_sha:
            if strict:
                raise RuntimeError(
                    f"Base model hash mismatch for {rel_name}: {actual_sha} != {expected_sha}"
                )
            return {}
        verified_count += 1
        if str(rel_name).endswith(".safetensors"):
            verified_safetensors.add(str(rel_name))

    if strict:
        # Двусторонняя проверка: ни один критичный конфиг/токенизатор/индекс или шард весов/кода
        # на диске не может быть исключён из base_model.identity_files.
        for sensitive_name in BASE_MODEL_SENSITIVE_FILENAMES:
            if (local_dir / sensitive_name).is_file() and sensitive_name not in expected_files:
                raise RuntimeError(
                    f"Unverified base model file present on disk but missing from manifest: {sensitive_name!r}"
                )
        for disk_entry in sorted(local_dir.iterdir(), key=lambda p: p.name):
            if not disk_entry.is_file():
                continue
            if disk_entry.name.endswith(BASE_MODEL_WEIGHT_OR_CODE_SUFFIXES) and disk_entry.name not in expected_files:
                raise RuntimeError(
                    f"Unverified weight or code file present in base model directory: {disk_entry.name!r}"
                )

        # Проверка замкнутости model.safetensors.index.json: все шарды weight_map обязаны входить
        # в криптографически проверенный набор verified_safetensors.
        index_file = local_dir / "model.safetensors.index.json"
        if "model.safetensors.index.json" in expected_files or index_file.is_file():
            if "model.safetensors.index.json" not in expected_files:
                raise RuntimeError("model.safetensors.index.json present on disk but missing from manifest")
            try:
                idx_payload = json.loads(index_file.read_text(encoding="utf-8"))
            except Exception as exc:
                raise RuntimeError(f"Malformed model.safetensors.index.json: {exc}") from exc
            weight_map = idx_payload.get("weight_map") if isinstance(idx_payload, dict) else None
            if not isinstance(weight_map, dict) or not weight_map:
                raise RuntimeError("model.safetensors.index.json missing non-empty 'weight_map'")
            referenced_shards = {str(shard) for shard in weight_map.values()}
            unverified_refs = sorted(referenced_shards - verified_safetensors)
            if unverified_refs:
                raise RuntimeError(
                    f"model.safetensors.index.json references unverified shard(s): {unverified_refs}"
                )
            orphan_shards = sorted(verified_safetensors - referenced_shards)
            if orphan_shards:
                raise RuntimeError(
                    f"Manifest contains safetensors shard(s) not referenced by model.safetensors.index.json: {orphan_shards}"
                )

    if must_enforce and not verified_safetensors:
        raise RuntimeError(
            "Manifest 'base_model.identity_files' verified 0 *.safetensors weight files"
        )

    return {
        "resolved_dir": str(local_dir),
        "verified_files": verified_count,
        "revision": expected_revision,
    }


def write_checkpoint_manifest(
    checkpoint_dir: str | Path,
    *,
    base_model_path: str | Path | None = None,
    base_model_revision: str | None = None,
    extra: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    checkpoint = Path(checkpoint_dir)
    config_path = checkpoint / "rudecider_config.json"
    head_path = checkpoint / "choice_head.pt"
    adapter_path = checkpoint / "lora_adapter"
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    if not head_path.is_file():
        raise FileNotFoundError(head_path)

    try:
        cfg_data = json.loads(config_path.read_text(encoding="utf-8"))
    except Exception:
        cfg_data = {}
    num_concept_slots = int(cfg_data.get("num_concept_slots", 0) or 0)

    calibration_path = checkpoint / "calibration.json"
    manifest = {
        "format_version": 1,
        "checkpoint_dir": checkpoint.name,
        "config": {
            "path": config_path.name,
            "size_bytes": config_path.stat().st_size,
            "sha256": sha256_file(config_path),
        },
        "choice_head": {
            "path": head_path.name,
            "size_bytes": head_path.stat().st_size,
            "sha256": sha256_file(head_path),
            "num_concept_slots": num_concept_slots,
        },
        "lora_adapter": tree_manifest(adapter_path) if adapter_path.is_dir() else {
            "tree_sha256": None,
            "file_count": 0,
            "total_size_bytes": 0,
            "files": [],
        },
        "base_model": _optional_model_identity(
            base_model_path, hf_revision=base_model_revision
        ),
        "extra": extra or {},
    }
    if calibration_path.is_file():
        manifest["calibration"] = {
            "path": calibration_path.name,
            "size_bytes": calibration_path.stat().st_size,
            "sha256": sha256_file(calibration_path),
        }
    manifest_path = checkpoint / MANIFEST_NAME
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return manifest


def verify_checkpoint_manifest(
    checkpoint_dir: str | Path,
    *,
    strict: bool = True,
    base_model_path: str | Path | None = None,
    allow_download: bool = False,
    require_base_identity: bool = False,
    require_calibration: bool = False,
    require_lora_adapter: bool = False,
) -> Dict[str, Any]:
    checkpoint = Path(checkpoint_dir)
    manifest_path = checkpoint / MANIFEST_NAME
    if not manifest_path.is_file():
        if strict:
            raise FileNotFoundError(
                f"Missing mandatory checkpoint manifest: {manifest_path}"
            )
        return {}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    canonical_sections = [
        ("config", "rudecider_config.json"),
        ("choice_head", "choice_head.pt"),
    ]
    is_release_manifest = bool(
        isinstance(manifest.get("extra"), dict) and manifest["extra"].get("weights_only") is True
    )
    if isinstance(manifest.get("calibration"), dict):
        canonical_sections.append(("calibration", "calibration.json"))
    elif strict and (is_release_manifest or require_calibration):
        raise RuntimeError(
            "Checkpoint manifest missing required 'calibration' hash"
        )

    for section, canonical_name in canonical_sections:
        sec_obj = manifest.get(section)
        if not isinstance(sec_obj, dict) or not _is_valid_sha256_hex(sec_obj.get("sha256")):
            raise RuntimeError(f"Checkpoint manifest missing valid 64-char hex sha256 for '{section}'")
        declared_name = sec_obj.get("path")
        if declared_name != canonical_name:
            raise RuntimeError(
                f"Checkpoint manifest '{section}' uses non-canonical path {declared_name!r} (expected {canonical_name!r})"
            )
        path = checkpoint / canonical_name
        if not path.is_file():
            raise FileNotFoundError(f"Missing checkpoint artifact: {path}")
        expected_size = sec_obj.get("size_bytes")
        actual_size = path.stat().st_size
        if strict and expected_size is not None:
            if isinstance(expected_size, bool) or not isinstance(expected_size, int) or expected_size != actual_size:
                raise RuntimeError(
                    f"Checkpoint size mismatch for {section}: {actual_size} != {expected_size}"
                )
        actual = sha256_file(path)
        expected = str(sec_obj["sha256"]).lower()
        if actual != expected:
            raise RuntimeError(
                f"Checkpoint hash mismatch for {section}: {actual} != {expected}"
            )

    adapter_path = checkpoint / "lora_adapter"
    lora_sec = manifest.get("lora_adapter")
    expected_adapter = lora_sec.get("tree_sha256") if isinstance(lora_sec, dict) else None
    if expected_adapter is not None:
        if not _is_valid_sha256_hex(expected_adapter):
            raise RuntimeError("Checkpoint manifest 'lora_adapter.tree_sha256' is not a valid 64-char hex sha256")
        if not adapter_path.is_dir():
            raise FileNotFoundError(f"Missing checkpoint adapter directory: {adapter_path}")
        actual_adapter = tree_manifest(adapter_path)
        if actual_adapter["tree_sha256"] != expected_adapter.lower():
            raise RuntimeError(
                "Checkpoint hash mismatch for lora_adapter: "
                f"{actual_adapter['tree_sha256']} != {expected_adapter}"
            )
        if strict and (is_release_manifest or require_lora_adapter):
            for req_lora_file in ("adapter_config.json", "adapter_model.safetensors"):
                if not (adapter_path / req_lora_file).is_file():
                    raise FileNotFoundError(f"Missing required LoRA file: {adapter_path / req_lora_file}")
    elif strict and (is_release_manifest or require_lora_adapter or adapter_path.is_dir()):
        raise RuntimeError(
            "Checkpoint manifest missing required 'lora_adapter' tree_sha256"
        )

    if base_model_path is not None or require_base_identity:
        verify_base_model_identity(
            manifest,
            base_model_path,
            strict=strict,
            allow_download=allow_download,
            require_base_identity=require_base_identity,
        )
    return manifest
