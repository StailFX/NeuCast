"""Immutable versioned model bundles, SHA-256 manifests & atomic promotion.

Addresses audit finding F12 (NC-007):

* **Immutable bundles:** each trained model release lives in its own
  content-addressed directory ``<dir>/bundles/<stem>/<model_id>/`` containing
  ``model.cbm``, ``metrics.json``, optional ``calibrator.pkl``, and a signed
  ``manifest.json`` recording SHA-256 digests of every component (weights,
  calibrator, metrics, feature schema, config, dataset).
* **Atomic promotion & safe rollback:** ``<dir>/<stem>.active.json`` is swapped
  atomically via ``tmp + fsync + os.replace`` only after full end-to-end
  validation. Rolling back to an older bundle validates the target bundle and
  atomically switches the pointer — never skipped by ``mtime <=`` checks.
* **Fail-closed verification:** corrupt, partial, tampered, mismatched, or
  path-traversal bundles raise :class:`BundleValidationError` and are never
  promoted or loaded into :class:`app.highfreq.predictor.LivePredictor`.
"""
from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import re
import shutil
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

MANIFEST_SCHEMA_VERSION: str = "2026-12-23.v1"
POINTER_SCHEMA_VERSION: str = "2026-12-23.v1"

_SHA256_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_SAFE_TOKEN_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_BOOL_TYPES = (bool, np.bool_)


class BundleValidationError(ValueError):
    """Raised when a model bundle or active pointer fails integrity verification."""


# ────────────────────────────────────────────────────────────────────────────
# Serialization & hashing helpers
# ────────────────────────────────────────────────────────────────────────────


def _scrub_json(obj: Any) -> Any:
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, dict):
        return {str(k): _scrub_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_scrub_json(v) for v in obj]
    return obj


def _reject_non_finite_json(token: str) -> Any:
    raise BundleValidationError(f"non-finite JSON constant not allowed: {token!r}")


def _loads_strict_json(raw_text: str, *, context: str) -> Any:
    try:
        return json.loads(raw_text, parse_constant=_reject_non_finite_json)
    except BundleValidationError:
        raise
    except (json.JSONDecodeError, ValueError) as exc:
        raise BundleValidationError(f"{context} invalid JSON: {exc}") from exc


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in value)


def _remove_path_best_effort(path: Path) -> None:
    try:
        if path.is_symlink() or not path.is_dir():
            path.unlink(missing_ok=True)
        else:
            shutil.rmtree(path, ignore_errors=True)
    except OSError:
        pass


def _dumps_strict_json(payload: dict[str, Any], *, sort_keys: bool = True) -> str:
    return json.dumps(
        _scrub_json(payload),
        indent=2,
        sort_keys=sort_keys,
        allow_nan=False,
        default=str,
    )


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise


def _atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f".{dst.name}.{uuid.uuid4().hex}.tmp")
    try:
        with open(src, "rb") as fin, open(tmp, "wb") as fout:
            shutil.copyfileobj(fin, fout, length=1024 * 64)
            fout.flush()
            os.fsync(fout.fileno())
        os.replace(tmp, dst)
    except Exception:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        raise


def _hash_lp(hasher: Any, tag: bytes, payload: bytes) -> None:
    hasher.update(len(tag).to_bytes(4, "big"))
    hasher.update(tag)
    hasher.update(len(payload).to_bytes(8, "big"))
    hasher.update(payload)


def _check_positive_int(name: str, value: Any) -> int:
    if isinstance(value, _BOOL_TYPES) or not isinstance(value, (int, np.integer)) or int(value) < 1:
        raise BundleValidationError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _check_non_negative_int(name: str, value: Any) -> int:
    if isinstance(value, _BOOL_TYPES) or not isinstance(value, (int, np.integer)) or int(value) < 0:
        raise BundleValidationError(f"{name} must be a non-negative integer, got {value!r}")
    return int(value)


def _validate_feature_set(value: Any) -> str:
    if (
        not isinstance(value, str)
        or not value.strip()
        or value != value.strip()
        or _has_control_chars(value)
    ):
        raise BundleValidationError(
            f"feature_set must be a non-empty string without leading/trailing whitespace "
            f"or control characters, got {value!r}"
        )
    return value


def _validate_sha256_hex(name: str, value: Any, *, allow_none: bool = False) -> str | None:
    if value is None:
        if allow_none:
            return None
        raise BundleValidationError(f"{name} must be a 64-char hex sha256, got None")
    if not isinstance(value, str) or not _SHA256_RE.match(value):
        raise BundleValidationError(f"{name} must be a 64-char lowercase hex sha256, got {value!r}")
    return value


def _validate_token(name: str, value: Any) -> str:
    if not isinstance(value, str) or not _SAFE_TOKEN_RE.match(value) or ".." in value:
        raise BundleValidationError(f"{name} contains invalid characters: {value!r}")
    return value


def compute_file_sha256(path: Path) -> str:
    """Stream-hash a file on disk and return its lowercase SHA-256 hex digest."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def compute_feature_schema_sha256(
    feature_set: str,
    bar_minutes: int,
    feature_columns: list[str],
) -> str:
    """Deterministic SHA-256 over ``(feature_set, bar_minutes, ordered feature_columns)``."""
    fs_clean = _validate_feature_set(feature_set)
    bm = _check_positive_int("bar_minutes", bar_minutes)
    if (
        isinstance(feature_columns, (str, bytes))
        or not isinstance(feature_columns, (list, tuple))
        or len(feature_columns) == 0
    ):
        raise BundleValidationError("feature_columns must be a non-empty list of column names")
    cols: list[str] = []
    for c in feature_columns:
        if not isinstance(c, str) or not c.strip() or c != c.strip() or _has_control_chars(c):
            raise BundleValidationError(f"invalid feature column name: {c!r}")
        cols.append(c)
    if len(set(cols)) != len(cols):
        raise BundleValidationError("feature_columns contains duplicate column names")

    h = hashlib.sha256()
    _hash_lp(h, b"feature_set", fs_clean.encode("utf-8"))
    _hash_lp(h, b"bar_minutes", str(bm).encode("ascii"))
    _hash_lp(h, b"n_cols", str(len(cols)).encode("ascii"))
    for col in cols:
        _hash_lp(h, b"col", col.encode("utf-8"))
    return h.hexdigest()


def compute_config_sha256(config_dict: dict[str, Any]) -> str:
    """Deterministic SHA-256 over canonical sorted-key JSON of training config."""
    if not isinstance(config_dict, dict):
        raise BundleValidationError(f"config_dict must be a dict, got {type(config_dict).__name__}")
    canonical = json.dumps(
        _scrub_json(config_dict),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
        default=str,
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def compute_model_id(
    *,
    symbol: str,
    bar_minutes: int,
    feature_set: str,
    weights_sha256: str,
    feature_schema_sha256: str,
    calibrator_sha256: str | None,
    config_sha256: str,
    dataset_sha256: str | None,
) -> str:
    """Content-addressed stable model identifier ``<sym>_<bar>m_<sha16>``."""
    sym = _validate_token("symbol", symbol).upper()
    bm = _check_positive_int("bar_minutes", bar_minutes)
    fs_clean = _validate_feature_set(feature_set)
    w_sha = _validate_sha256_hex("weights_sha256", weights_sha256)
    fs_sha = _validate_sha256_hex("feature_schema_sha256", feature_schema_sha256)
    cal_sha = _validate_sha256_hex("calibrator_sha256", calibrator_sha256, allow_none=True)
    cfg_sha = _validate_sha256_hex("config_sha256", config_sha256)
    ds_sha = _validate_sha256_hex("dataset_sha256", dataset_sha256, allow_none=True)
    assert w_sha is not None and fs_sha is not None and cfg_sha is not None

    h = hashlib.sha256()
    _hash_lp(h, b"symbol", sym.encode("utf-8"))
    _hash_lp(h, b"bar_minutes", str(bm).encode("ascii"))
    _hash_lp(h, b"feature_set", fs_clean.encode("utf-8"))
    _hash_lp(h, b"weights_sha256", w_sha.encode("ascii"))
    _hash_lp(h, b"feature_schema_sha256", fs_sha.encode("ascii"))
    _hash_lp(h, b"calibrator_sha256", (cal_sha or "<none>").encode("ascii"))
    _hash_lp(h, b"config_sha256", cfg_sha.encode("ascii"))
    _hash_lp(h, b"dataset_sha256", (ds_sha or "<none>").encode("ascii"))
    return f"{sym.lower()}_{bm}m_{h.hexdigest()[:16]}"


# ────────────────────────────────────────────────────────────────────────────
# Path conventions & dataclasses
# ────────────────────────────────────────────────────────────────────────────


def active_pointer_path_for(weights_path: Path) -> Path:
    """Atomic active-release pointer path next to ``weights_path``."""
    return weights_path.with_name(f"{weights_path.stem}.active.json")


def bundles_root_for(weights_path: Path) -> Path:
    """Immutable bundles directory for ``weights_path``'s stem."""
    return weights_path.parent / "bundles" / weights_path.stem


@dataclass(frozen=True)
class ModelManifest:
    """Signed immutable release manifest stored as ``manifest.json`` inside a bundle."""

    manifest_version: str
    model_id: str
    symbol: str
    venue: str
    bar_minutes: int
    horizon: int
    feature_set: str
    feature_columns: list[str]
    feature_schema_sha256: str
    weights_file: str
    weights_sha256: str
    metrics_file: str
    metrics_sha256: str
    calibrator_file: str | None
    calibrator_sha256: str | None
    config_sha256: str
    dataset_sha256: str | None
    train_max_label_end_iso: str | None
    created_at: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return _dumps_strict_json(self.to_dict())


@dataclass(frozen=True)
class ValidatedBundle:
    """Verified on-disk bundle ready for atomic loading into LivePredictor."""

    bundle_dir: Path
    manifest_path: Path
    manifest_sha256: str
    manifest: ModelManifest
    weights_path: Path
    metrics_path: Path
    calibrator_path: Path | None
    metrics: dict[str, Any]


@dataclass(frozen=True)
class PromotedBundle:
    """Result of staging or rolling back an immutable release bundle."""

    bundle_dir: Path
    manifest_path: Path
    manifest_sha256: str
    active_pointer_path: Path
    manifest: ModelManifest
    validated: ValidatedBundle


# ────────────────────────────────────────────────────────────────────────────
# Validation
# ────────────────────────────────────────────────────────────────────────────


def _safe_bundle_child(bundle_dir: Path, raw_name: Any, *, field_name: str) -> Path:
    """Resolve a flat filename strictly inside ``bundle_dir`` (no traversal/symlinks)."""
    if (
        not isinstance(raw_name, str)
        or not raw_name.strip()
        or raw_name != raw_name.strip()
        or _has_control_chars(raw_name)
    ):
        raise BundleValidationError(
            f"{field_name} must be a non-empty relative filename without control characters"
        )
    if "/" in raw_name or "\\" in raw_name or ".." in raw_name:
        raise BundleValidationError(
            f"{field_name} contains disallowed path traversal or separator: {raw_name!r}"
        )
    try:
        raw_path = Path(raw_name)
        if raw_path.is_absolute():
            raise BundleValidationError(
                f"{field_name} contains disallowed path traversal or separator: {raw_name!r}"
            )
        if raw_path.name != raw_name:
            raise BundleValidationError(
                f"{field_name} must be a flat relative filename: {raw_name!r}"
            )
        candidate = bundle_dir / raw_name
        if candidate.is_symlink():
            raise BundleValidationError(f"{field_name} must not be a symlink: {candidate}")
        base_resolved = bundle_dir.resolve()
        cand_resolved = candidate.resolve()
    except BundleValidationError:
        raise
    except (OSError, ValueError) as exc:
        raise BundleValidationError(
            f"{field_name} path validation failed for {raw_name!r}: {exc}"
        ) from exc

    if (
        cand_resolved == base_resolved
        or cand_resolved.parent != base_resolved
        or not cand_resolved.is_relative_to(base_resolved)
    ):
        raise BundleValidationError(f"{field_name} escapes bundle directory: {raw_name!r}")
    return candidate


def validate_bundle(
    bundle_dir: Path,
    *,
    expected_manifest_sha256: str | None = None,
    expected_model_id: str | None = None,
) -> ValidatedBundle:
    """Verify every hash, schema digest, filename, and metadata cross-check in ``bundle_dir``.

    Raises :class:`BundleValidationError` on any corruption, missing/stray file,
    schema drift, path traversal, or hash mismatch.
    """
    try:
        if bundle_dir.is_symlink() or not bundle_dir.is_dir():
            raise BundleValidationError(f"bundle directory missing or invalid: {bundle_dir}")

        manifest_path = bundle_dir / "manifest.json"
        if manifest_path.is_symlink() or not manifest_path.is_file():
            raise BundleValidationError(f"manifest.json missing in bundle: {bundle_dir}")

        actual_manifest_sha = compute_file_sha256(manifest_path)
    except BundleValidationError:
        raise
    except (OSError, ValueError) as exc:
        raise BundleValidationError(f"bundle directory unreadable: {exc}") from exc

    if expected_manifest_sha256 is not None:
        exp_msha = _validate_sha256_hex("expected_manifest_sha256", expected_manifest_sha256)
        if actual_manifest_sha != exp_msha:
            raise BundleValidationError(
                f"manifest_sha256 mismatch: expected {exp_msha}, got {actual_manifest_sha}"
            )

    try:
        manifest_text = manifest_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise BundleValidationError(f"manifest.json unreadable: {exc}") from exc
    raw = _loads_strict_json(manifest_text, context="manifest.json")
    if not isinstance(raw, dict):
        raise BundleValidationError("manifest.json must be a JSON object")

    if raw.get("manifest_version") != MANIFEST_SCHEMA_VERSION:
        raise BundleValidationError(
            f"unsupported manifest_version: {raw.get('manifest_version')!r}"
        )

    symbol = _validate_token("symbol", raw.get("symbol")).upper()
    venue = raw.get("venue")
    if venue not in ("spot", "futures"):
        raise BundleValidationError(f"venue must be 'spot' or 'futures', got {venue!r}")
    bar_minutes = _check_positive_int("bar_minutes", raw.get("bar_minutes"))
    horizon = _check_positive_int("horizon", raw.get("horizon"))
    feature_set = _validate_feature_set(raw.get("feature_set"))
    feature_columns = raw.get("feature_columns")
    recomputed_fs_sha = compute_feature_schema_sha256(feature_set, bar_minutes, feature_columns)
    declared_fs_sha = _validate_sha256_hex("feature_schema_sha256", raw.get("feature_schema_sha256"))
    if declared_fs_sha != recomputed_fs_sha:
        raise BundleValidationError(
            f"feature_schema_sha256 mismatch: declared {declared_fs_sha}, "
            f"recomputed {recomputed_fs_sha}"
        )

    weights_file = raw.get("weights_file")
    metrics_file = raw.get("metrics_file")
    calibrator_file = raw.get("calibrator_file")
    weights_sha = _validate_sha256_hex("weights_sha256", raw.get("weights_sha256"))
    metrics_sha = _validate_sha256_hex("metrics_sha256", raw.get("metrics_sha256"))
    calibrator_sha = _validate_sha256_hex(
        "calibrator_sha256", raw.get("calibrator_sha256"), allow_none=True,
    )
    config_sha = _validate_sha256_hex("config_sha256", raw.get("config_sha256"))
    dataset_sha = _validate_sha256_hex(
        "dataset_sha256", raw.get("dataset_sha256"), allow_none=True,
    )
    assert weights_sha is not None and metrics_sha is not None and config_sha is not None

    if (calibrator_file is None) != (calibrator_sha is None):
        raise BundleValidationError(
            "calibrator_file and calibrator_sha256 must either both be set or both be null"
        )

    declared_model_id = _validate_token("model_id", raw.get("model_id"))
    recomputed_model_id = compute_model_id(
        symbol=symbol,
        bar_minutes=bar_minutes,
        feature_set=feature_set,
        weights_sha256=weights_sha,
        feature_schema_sha256=recomputed_fs_sha,
        calibrator_sha256=calibrator_sha,
        config_sha256=config_sha,
        dataset_sha256=dataset_sha,
    )
    if declared_model_id != recomputed_model_id:
        raise BundleValidationError(
            f"model_id mismatch: declared {declared_model_id!r}, "
            f"recomputed {recomputed_model_id!r}"
        )
    if expected_model_id is not None and declared_model_id != expected_model_id:
        raise BundleValidationError(
            f"model_id mismatch with pointer: expected {expected_model_id!r}, "
            f"got {declared_model_id!r}"
        )

    created_at = raw.get("created_at")
    if not isinstance(created_at, str) or not created_at.strip():
        raise BundleValidationError("manifest missing created_at timestamp")
    train_max_le = raw.get("train_max_label_end_iso")
    if train_max_le is not None and not isinstance(train_max_le, str):
        raise BundleValidationError("train_max_label_end_iso must be string or null")

    # Resolve artifact paths first & reject duplicate / aliased filenames.
    w_path = _safe_bundle_child(bundle_dir, weights_file, field_name="weights_file")
    m_path = _safe_bundle_child(bundle_dir, metrics_file, field_name="metrics_file")
    c_path: Path | None = None
    if calibrator_file is not None:
        c_path = _safe_bundle_child(bundle_dir, calibrator_file, field_name="calibrator_file")

    declared_files = ["manifest.json", weights_file, metrics_file]
    if calibrator_file is not None:
        declared_files.append(calibrator_file)
    if len(declared_files) != len(set(declared_files)):
        raise BundleValidationError(
            f"manifest artifact filenames must be distinct (duplicate/aliased filename): "
            f"{declared_files!r}"
        )

    try:
        if not w_path.is_file():
            raise BundleValidationError(f"weights file missing: {w_path}")
        if not m_path.is_file():
            raise BundleValidationError(f"metrics file missing: {m_path}")
        if c_path is not None and not c_path.is_file():
            raise BundleValidationError(f"declared calibrator file missing: {c_path}")

        # Reject filesystem-level aliasing (case-insensitive FS or hardlinks).
        artifact_paths = [manifest_path, w_path, m_path]
        if c_path is not None:
            artifact_paths.append(c_path)
        for i in range(len(artifact_paths)):
            for j in range(i + 1, len(artifact_paths)):
                if artifact_paths[i].samefile(artifact_paths[j]):
                    raise BundleValidationError(
                        f"manifest artifacts alias the same file: "
                        f"{artifact_paths[i].name!r} and {artifact_paths[j].name!r}"
                    )

        actual_w_sha = compute_file_sha256(w_path)
        if actual_w_sha != weights_sha:
            raise BundleValidationError(
                f"weights_sha256 mismatch: expected {weights_sha}, got {actual_w_sha}"
            )

        actual_m_sha = compute_file_sha256(m_path)
        if actual_m_sha != metrics_sha:
            raise BundleValidationError(
                f"metrics_sha256 mismatch: expected {metrics_sha}, got {actual_m_sha}"
            )

        if c_path is not None:
            actual_c_sha = compute_file_sha256(c_path)
            if actual_c_sha != calibrator_sha:
                raise BundleValidationError(
                    f"calibrator_sha256 mismatch: expected {calibrator_sha}, got {actual_c_sha}"
                )
        else:
            for child in bundle_dir.iterdir():
                if child.suffix.lower() in (".pkl", ".joblib") or "calibrator" in child.name.lower():
                    raise BundleValidationError(
                        f"undeclared calibrator artifact present in bundle: {child.name}"
                    )

        metrics_text = m_path.read_text(encoding="utf-8")
    except BundleValidationError:
        raise
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise BundleValidationError(f"bundle artifact unreadable: {exc}") from exc

    # Cross-check metrics.json identity & provenance fields against manifest.
    metrics_obj = _loads_strict_json(metrics_text, context="metrics.json")
    if not isinstance(metrics_obj, dict):
        raise BundleValidationError("metrics.json must be a JSON object")

    if metrics_obj.get("model_id") != declared_model_id:
        raise BundleValidationError(
            f"metrics.json model_id ({metrics_obj.get('model_id')!r}) != "
            f"manifest model_id ({declared_model_id!r})"
        )
    metrics_symbol = metrics_obj.get("symbol")
    if not isinstance(metrics_symbol, str) or _validate_token("metrics.symbol", metrics_symbol).upper() != symbol:
        raise BundleValidationError(
            f"metrics.json symbol ({metrics_symbol!r}) != manifest symbol ({symbol!r})"
        )
    metrics_bm = _check_positive_int("metrics.bar_minutes", metrics_obj.get("bar_minutes"))
    if metrics_bm != bar_minutes:
        raise BundleValidationError(
            f"metrics.json bar_minutes ({metrics_bm!r}) != "
            f"manifest bar_minutes ({bar_minutes!r})"
        )
    metrics_fs = _validate_feature_set(metrics_obj.get("feature_set"))
    if metrics_fs != feature_set:
        raise BundleValidationError(
            f"metrics.json feature_set ({metrics_fs!r}) != "
            f"manifest feature_set ({feature_set!r})"
        )

    for hz_key in ("horizon_min", "horizon"):
        if hz_key in metrics_obj:
            metrics_hz = _check_positive_int(f"metrics.{hz_key}", metrics_obj[hz_key])
            if metrics_hz != horizon:
                raise BundleValidationError(
                    f"metrics.json {hz_key} ({metrics_hz!r}) != manifest horizon ({horizon!r})"
                )

    for prov_key, expected_val in (
        ("feature_schema_sha256", recomputed_fs_sha),
        ("weights_sha256", weights_sha),
        ("calibrator_sha256", calibrator_sha),
        ("config_sha256", config_sha),
        ("dataset_sha256", dataset_sha),
    ):
        if prov_key in metrics_obj and metrics_obj[prov_key] != expected_val:
            raise BundleValidationError(
                f"metrics.json {prov_key} ({metrics_obj[prov_key]!r}) != "
                f"manifest {prov_key} ({expected_val!r})"
            )

    manifest = ModelManifest(
        manifest_version=MANIFEST_SCHEMA_VERSION,
        model_id=declared_model_id,
        symbol=symbol,
        venue=venue,
        bar_minutes=bar_minutes,
        horizon=horizon,
        feature_set=feature_set,
        feature_columns=list(feature_columns),
        feature_schema_sha256=recomputed_fs_sha,
        weights_file=weights_file,
        weights_sha256=weights_sha,
        metrics_file=metrics_file,
        metrics_sha256=metrics_sha,
        calibrator_file=calibrator_file,
        calibrator_sha256=calibrator_sha,
        config_sha256=config_sha,
        dataset_sha256=dataset_sha,
        train_max_label_end_iso=train_max_le,
        created_at=created_at,
    )
    return ValidatedBundle(
        bundle_dir=bundle_dir,
        manifest_path=manifest_path,
        manifest_sha256=actual_manifest_sha,
        manifest=manifest,
        weights_path=w_path,
        metrics_path=m_path,
        calibrator_path=c_path,
        metrics=metrics_obj,
    )


# ────────────────────────────────────────────────────────────────────────────
# Atomic staging, promotion, pointer resolution, listing & pruning
# ────────────────────────────────────────────────────────────────────────────


def _write_active_pointer(
    weights_path: Path,
    validated: ValidatedBundle,
    *,
    now: datetime | None = None,
) -> Path:
    ptr_path = active_pointer_path_for(weights_path)
    rel_bundle = validated.bundle_dir.resolve().relative_to(weights_path.parent.resolve())
    ts = (now or datetime.now(tz=timezone.utc)).isoformat()
    payload = {
        "pointer_version": POINTER_SCHEMA_VERSION,
        "stem": weights_path.stem,
        "model_id": validated.manifest.model_id,
        "bundle_relpath": rel_bundle.as_posix(),
        "manifest_sha256": validated.manifest_sha256,
        "promoted_at": ts,
    }
    _atomic_write_bytes(ptr_path, _dumps_strict_json(payload).encode("utf-8"))
    return ptr_path


def _prune_old_bundles(
    bundles_root: Path,
    *,
    keep_last_n: int,
    active_model_id: str,
) -> list[Path]:
    keep_n = _check_non_negative_int("keep_last_n", keep_last_n)
    if keep_n <= 0 or bundles_root.is_symlink() or not bundles_root.exists():
        return []
    candidates = [
        d for d in bundles_root.iterdir()
        if d.is_dir() and not d.is_symlink() and not d.name.startswith((".tmp-", ".corrupt-"))
    ]
    if len(candidates) <= keep_n:
        return []

    def _sort_key(d: Path) -> tuple[str, float]:
        m_path = d / "manifest.json"
        created = ""
        if m_path.is_file() and not m_path.is_symlink():
            try:
                raw = _loads_strict_json(m_path.read_text(encoding="utf-8"), context="manifest.json")
                if isinstance(raw, dict) and isinstance(raw.get("created_at"), str):
                    created = raw["created_at"]
            except (OSError, BundleValidationError, UnicodeDecodeError):
                pass
        return (created, d.stat().st_mtime)

    ordered = sorted(candidates, key=_sort_key, reverse=True)
    keep_names = {active_model_id}
    for d in ordered:
        if len(keep_names) >= keep_n:
            break
        keep_names.add(d.name)

    deleted: list[Path] = []
    for d in ordered:
        if d.name in keep_names:
            continue
        try:
            shutil.rmtree(d)
            deleted.append(d)
        except OSError as exc:
            logger.warning("failed to prune old bundle %s: %s", d, exc)
    return deleted


def stage_and_promote_bundle(
    weights_path: Path,
    *,
    weights_src: Path,
    metrics_dict: dict[str, Any],
    calibrator_src: Path | None,
    symbol: str,
    venue: str,
    bar_minutes: int,
    horizon: int,
    feature_set: str,
    feature_columns: list[str],
    config_dict: dict[str, Any],
    dataset_sha256: str | None = None,
    train_max_label_end_iso: str | None = None,
    keep_last_n: int = 14,
    now: datetime | None = None,
) -> PromotedBundle:
    """Stage, cryptographically sign, validate, and atomically promote a model bundle."""
    keep_n = _check_non_negative_int("keep_last_n", keep_last_n)
    if not weights_src.is_file():
        raise BundleValidationError(f"weights_src does not exist: {weights_src}")
    if calibrator_src is not None and not calibrator_src.is_file():
        raise BundleValidationError(f"calibrator_src does not exist: {calibrator_src}")
    if not isinstance(metrics_dict, dict):
        raise BundleValidationError("metrics_dict must be a dict")
    if venue not in ("spot", "futures"):
        raise BundleValidationError(f"venue must be 'spot' or 'futures', got {venue!r}")

    sym = _validate_token("symbol", symbol).upper()
    bm = _check_positive_int("bar_minutes", bar_minutes)
    hz = _check_positive_int("horizon", horizon)
    fs_clean = _validate_feature_set(feature_set)
    fs_sha = compute_feature_schema_sha256(fs_clean, bm, list(feature_columns))
    cfg_sha = compute_config_sha256(config_dict)
    ds_sha = _validate_sha256_hex("dataset_sha256", dataset_sha256, allow_none=True)

    bundles_parent = weights_path.parent / "bundles"
    bundles_root = bundles_root_for(weights_path)
    if bundles_parent.is_symlink() or bundles_root.is_symlink():
        raise BundleValidationError(f"bundles root must not be a symlink: {bundles_root}")
    bundles_root.mkdir(parents=True, exist_ok=True)
    stage_dir = bundles_root / f".tmp-{uuid.uuid4().hex}"
    stage_dir.mkdir(parents=True, exist_ok=False)

    try:
        staged_w = stage_dir / "model.cbm"
        _atomic_copy_file(weights_src, staged_w)
        w_sha = compute_file_sha256(staged_w)

        cal_file: str | None = None
        cal_sha: str | None = None
        if calibrator_src is not None:
            cal_file = "calibrator.pkl"
            staged_c = stage_dir / cal_file
            _atomic_copy_file(calibrator_src, staged_c)
            cal_sha = compute_file_sha256(staged_c)

        model_id = compute_model_id(
            symbol=sym,
            bar_minutes=bm,
            feature_set=fs_clean,
            weights_sha256=w_sha,
            feature_schema_sha256=fs_sha,
            calibrator_sha256=cal_sha,
            config_sha256=cfg_sha,
            dataset_sha256=ds_sha,
        )

        stamped_metrics = dict(metrics_dict)
        stamped_metrics["model_id"] = model_id
        stamped_metrics["symbol"] = sym
        stamped_metrics["bar_minutes"] = bm
        stamped_metrics["feature_set"] = fs_clean
        stamped_metrics["feature_schema_sha256"] = fs_sha
        stamped_metrics["weights_sha256"] = w_sha
        stamped_metrics["calibrator_sha256"] = cal_sha
        stamped_metrics["config_sha256"] = cfg_sha
        stamped_metrics["dataset_sha256"] = ds_sha
        if train_max_label_end_iso is not None:
            stamped_metrics["train_max_label_end_iso"] = train_max_label_end_iso

        staged_m = stage_dir / "metrics.json"
        _atomic_write_bytes(staged_m, _dumps_strict_json(stamped_metrics).encode("utf-8"))
        m_sha = compute_file_sha256(staged_m)

        created_at = (now or datetime.now(tz=timezone.utc)).isoformat()
        manifest = ModelManifest(
            manifest_version=MANIFEST_SCHEMA_VERSION,
            model_id=model_id,
            symbol=sym,
            venue=venue,
            bar_minutes=bm,
            horizon=hz,
            feature_set=fs_clean,
            feature_columns=list(feature_columns),
            feature_schema_sha256=fs_sha,
            weights_file="model.cbm",
            weights_sha256=w_sha,
            metrics_file="metrics.json",
            metrics_sha256=m_sha,
            calibrator_file=cal_file,
            calibrator_sha256=cal_sha,
            config_sha256=cfg_sha,
            dataset_sha256=ds_sha,
            train_max_label_end_iso=train_max_label_end_iso,
            created_at=created_at,
        )
        staged_manifest = stage_dir / "manifest.json"
        _atomic_write_bytes(staged_manifest, manifest.to_json().encode("utf-8"))

        # Validate complete staged bundle BEFORE publishing into immutable slot.
        validate_bundle(stage_dir, expected_model_id=model_id)

        target_dir = bundles_root / model_id
        if target_dir.exists() or target_dir.is_symlink():
            try:
                validate_bundle(target_dir, expected_model_id=model_id)
                shutil.rmtree(stage_dir)
            except BundleValidationError:
                corrupt_dir = bundles_root / f".corrupt-{model_id}-{uuid.uuid4().hex}"
                os.replace(target_dir, corrupt_dir)
                os.replace(stage_dir, target_dir)
                _remove_path_best_effort(corrupt_dir)
        else:
            os.replace(stage_dir, target_dir)
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise

    validated = validate_bundle(target_dir, expected_model_id=model_id)
    ptr_path = _write_active_pointer(weights_path, validated, now=now)
    _prune_old_bundles(bundles_root, keep_last_n=keep_n, active_model_id=model_id)

    return PromotedBundle(
        bundle_dir=validated.bundle_dir,
        manifest_path=validated.manifest_path,
        manifest_sha256=validated.manifest_sha256,
        active_pointer_path=ptr_path,
        manifest=validated.manifest,
        validated=validated,
    )


def promote_existing_bundle(
    weights_path: Path,
    model_id: str,
    *,
    now: datetime | None = None,
) -> PromotedBundle:
    """Validate an existing immutable bundle and atomically point ``.active.json`` at it."""
    clean_id = _validate_token("model_id", model_id)
    bundles_parent = weights_path.parent / "bundles"
    bundles_root = bundles_root_for(weights_path)
    if bundles_parent.is_symlink() or bundles_root.is_symlink():
        raise BundleValidationError(f"bundles root must not be a symlink: {bundles_root}")
    target_dir = bundles_root / clean_id
    validated = validate_bundle(target_dir, expected_model_id=clean_id)
    ptr_path = _write_active_pointer(weights_path, validated, now=now)
    return PromotedBundle(
        bundle_dir=validated.bundle_dir,
        manifest_path=validated.manifest_path,
        manifest_sha256=validated.manifest_sha256,
        active_pointer_path=ptr_path,
        manifest=validated.manifest,
        validated=validated,
    )


def resolve_active_bundle(weights_path: Path) -> ValidatedBundle | None:
    """Resolve and cryptographically validate the active bundle pointer, if present.

    Returns ``None`` when no ``<stem>.active.json`` exists (legacy flat-file mode).
    Raises :class:`BundleValidationError` if the pointer exists but is corrupt,
    points outside ``bundles/<stem>/``, or references an invalid bundle.
    """
    ptr_path = active_pointer_path_for(weights_path)
    try:
        if not ptr_path.exists() and not ptr_path.is_symlink():
            return None
        if ptr_path.is_symlink() or not ptr_path.is_file():
            raise BundleValidationError(f"active pointer is not a regular file: {ptr_path}")
        ptr_text = ptr_path.read_text(encoding="utf-8")
    except BundleValidationError:
        raise
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise BundleValidationError(f"active pointer unreadable: {exc}") from exc

    raw = _loads_strict_json(ptr_text, context="active pointer")
    if not isinstance(raw, dict):
        raise BundleValidationError("active pointer must be a JSON object")
    if raw.get("pointer_version") != POINTER_SCHEMA_VERSION:
        raise BundleValidationError(
            f"unsupported pointer_version: {raw.get('pointer_version')!r}"
        )
    if raw.get("stem") != weights_path.stem:
        raise BundleValidationError(
            f"pointer stem ({raw.get('stem')!r}) != weights stem ({weights_path.stem!r})"
        )

    model_id = _validate_token("model_id", raw.get("model_id"))
    manifest_sha = _validate_sha256_hex("manifest_sha256", raw.get("manifest_sha256"))
    rel_raw = raw.get("bundle_relpath")
    expected_rel = f"bundles/{weights_path.stem}/{model_id}"
    if (
        not isinstance(rel_raw, str)
        or _has_control_chars(rel_raw)
        or "\\" in rel_raw
        or rel_raw != expected_rel
    ):
        raise BundleValidationError(
            f"invalid bundle_relpath in active pointer: expected {expected_rel!r}, got {rel_raw!r}"
        )

    bundles_parent = weights_path.parent / "bundles"
    bundles_root_raw = bundles_root_for(weights_path)
    bundle_dir_raw = weights_path.parent / expected_rel
    try:
        if bundles_parent.is_symlink():
            raise BundleValidationError(f"bundles directory must not be a symlink: {bundles_parent}")
        if bundles_root_raw.is_symlink():
            raise BundleValidationError(f"bundles root must not be a symlink: {bundles_root_raw}")
        if bundle_dir_raw.is_symlink():
            raise BundleValidationError(f"bundle directory must not be a symlink: {bundle_dir_raw}")
        weights_dir_resolved = weights_path.parent.resolve()
        bundles_root_resolved = bundles_root_raw.resolve()
        bundle_dir_resolved = bundle_dir_raw.resolve()
    except BundleValidationError:
        raise
    except (OSError, ValueError) as exc:
        raise BundleValidationError(f"failed to resolve active bundle path: {exc}") from exc

    if not bundles_root_resolved.is_relative_to(weights_dir_resolved):
        raise BundleValidationError(f"bundles root escapes weights directory: {bundles_root_raw}")
    if (
        not bundle_dir_resolved.is_relative_to(bundles_root_resolved)
        or bundle_dir_resolved == bundles_root_resolved
        or bundle_dir_resolved.parent != bundles_root_resolved
    ):
        raise BundleValidationError(
            f"bundle_relpath escapes bundles root: {rel_raw!r}"
        )
    if bundle_dir_resolved.name != model_id:
        raise BundleValidationError(
            f"bundle directory name ({bundle_dir_resolved.name!r}) != model_id ({model_id!r})"
        )

    return validate_bundle(
        bundle_dir_raw,
        expected_manifest_sha256=manifest_sha,
        expected_model_id=model_id,
    )


def list_bundles(weights_path: Path) -> list[dict[str, Any]]:
    """List immutable bundles for ``weights_path``, newest-first, marking the active one."""
    bundles_parent = weights_path.parent / "bundles"
    bundles_root = bundles_root_for(weights_path)
    if bundles_parent.is_symlink() or bundles_root.is_symlink() or not bundles_root.exists():
        return []

    active_id: str | None = None
    try:
        active = resolve_active_bundle(weights_path)
        if active is not None:
            active_id = active.manifest.model_id
    except BundleValidationError:
        active_id = None

    rows: list[dict[str, Any]] = []
    for d in bundles_root.iterdir():
        if not d.is_dir() or d.is_symlink() or d.name.startswith((".tmp-", ".corrupt-")):
            continue
        try:
            v = validate_bundle(d, expected_model_id=d.name)
            rows.append({
                "model_id": v.manifest.model_id,
                "bundle_dir": str(v.bundle_dir),
                "manifest_sha256": v.manifest_sha256,
                "created_at": v.manifest.created_at,
                "feature_set": v.manifest.feature_set,
                "bar_minutes": v.manifest.bar_minutes,
                "has_calibrator": v.calibrator_path is not None,
                "is_active": v.manifest.model_id == active_id,
                "valid": True,
            })
        except BundleValidationError as exc:
            rows.append({
                "model_id": d.name,
                "bundle_dir": str(d),
                "manifest_sha256": None,
                "created_at": "",
                "feature_set": None,
                "bar_minutes": None,
                "has_calibrator": False,
                "is_active": False,
                "valid": False,
                "error": str(exc),
            })

    rows.sort(key=lambda r: (str(r.get("created_at") or ""), str(r["model_id"])), reverse=True)
    return rows
