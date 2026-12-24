"""Immutable Thesis Experiment Manifest, Cryptographic Signing & Verification (NC-012).

Implements the tamper-evident experiment provenance contract specified in
Section 4–6 of the NeuCast architectural audit:

* Captures ``git_commit`` + ``dirty_diff_sha256`` (covering BOTH tracked diff
  and untracked non-ignored files), data time bounds, symbols,
  ``dataset_sha256``, ``raw_segment_ids``, ``source_semantics``, Gate G1
  ``quality_policy`` + verdict, ``feature_schema_sha256``, ``label_spec``,
  ``split_spec``, ``random_seed``, ``library_versions``, ``hyperparams`` +
  ``config_sha256``, model/calibrator/manifest hashes, ``oos_predictions_sha256``,
  ``simulator_config_sha256``, ``fee_policy_id``/version, ``predictive_summary``,
  ``economic_summary``, G1–G5 ``gate_statuses``, and ``outcome``.
* **Anti-cherry-picking guarantee:** failed and negative experiments are always
  persisted, verified, and listed with ``negative_results_retained=True``.
* **Fail-closed verification:** rejects symlinks (including ancestor directories),
  control characters, duplicate JSON keys, non-RFC-7159 ``NaN``/``Infinity``,
  trailing-newline hash bypasses (``\\A...\\Z``), tampered fields, schema drift,
  renamed experiment directories, and missing/tampered ``oos_predictions.parquet``.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
import platform
import re
import shutil
import subprocess
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from app.highfreq.data_quality import _to_utc_ns_coerce
from app.highfreq.model_manifest import (
    compute_config_sha256,
    compute_feature_schema_sha256,
)

EXPERIMENT_MANIFEST_SCHEMA_VERSION: str = "2026-12-24.v1"

ExperimentOutcome = Literal["positive", "negative", "inconclusive", "failed"]
_VALID_OUTCOMES = frozenset({"positive", "negative", "inconclusive", "failed"})
_VALID_VENUES = frozenset({"spot", "futures"})
_SHA256_RE = re.compile(r"\A[0-9a-f]{64}\Z")
_GIT_SHA_RE = re.compile(r"\A[0-9a-f]{40}\Z")
_EXP_ID_RE = re.compile(r"\Aexp_[0-9a-f]{16}\Z")
_SAFE_TOKEN_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]{0,127}\Z")
_BOOL_TYPES = (bool, np.bool_)
_OS_ROOT_SYMLINKS = frozenset({"/var", "/tmp", "/etc"})


class ExperimentManifestError(ValueError):
    """Raised when an experiment manifest fails cryptographic or schema verification."""


# ────────────────────────────────────────────────────────────────────────────
# Strict JSON, type validation, symlink & hashing primitives
# ────────────────────────────────────────────────────────────────────────────


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in value)


def _reject_non_finite_json(token: str) -> Any:
    raise ExperimentManifestError(f"non-finite JSON constant not allowed: {token!r}")


def _reject_duplicate_json_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ExperimentManifestError(f"duplicate JSON key not allowed: {k!r}")
        out[k] = v
    return out


def _loads_strict_json(raw_text: str, *, context: str) -> Any:
    try:
        return json.loads(
            raw_text,
            parse_constant=_reject_non_finite_json,
            object_pairs_hook=_reject_duplicate_json_keys,
        )
    except ExperimentManifestError:
        raise
    except (json.JSONDecodeError, ValueError) as exc:
        raise ExperimentManifestError(f"{context} invalid JSON: {exc}") from exc


def _scrub_json(obj: Any) -> Any:
    if isinstance(obj, _BOOL_TYPES):
        return bool(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, datetime):
        dt = obj.replace(tzinfo=timezone.utc) if obj.tzinfo is None else obj.astimezone(timezone.utc)
        return dt.isoformat()
    if isinstance(obj, dict):
        return {str(k): _scrub_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_scrub_json(v) for v in obj]
    return obj


def _canonical_json(obj: Any) -> str:
    return json.dumps(
        _scrub_json(obj),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _validate_no_symlinks(path: Path) -> None:
    raw = str(path)
    if _has_control_chars(raw):
        raise ExperimentManifestError(f"path contains control characters: {raw!r}")
    try:
        for comp in (path, *path.parents):
            if str(comp) in _OS_ROOT_SYMLINKS:
                continue
            if comp.is_symlink():
                raise ExperimentManifestError(
                    f"path or ancestor directory must not be a symlink: {comp}"
                )
    except ExperimentManifestError:
        raise
    except (OSError, ValueError) as exc:
        raise ExperimentManifestError(f"invalid path {path!r}: {exc}") from exc


def _validate_token(name: str, value: Any) -> str:
    if (
        not isinstance(value, str)
        or _has_control_chars(value)
        or value != value.strip()
        or ".." in value
        or not _SAFE_TOKEN_RE.match(value)
    ):
        raise ExperimentManifestError(f"invalid {name} token: {value!r}")
    return value


def _validate_sha256(name: str, value: Any, *, allow_none: bool = False) -> str | None:
    if value is None:
        if allow_none:
            return None
        raise ExperimentManifestError(f"{name} must be a 64-char hex sha256, got None")
    if not isinstance(value, str) or not _SHA256_RE.match(value):
        raise ExperimentManifestError(
            f"{name} must be a 64-char lowercase hex sha256, got {value!r}"
        )
    return value


def _validate_git_commit(value: Any) -> str:
    if not isinstance(value, str):
        raise ExperimentManifestError(f"git_commit must be 40-char hex or 'untracked', got {value!r}")
    if value == "untracked":
        return value
    if not _GIT_SHA_RE.match(value):
        raise ExperimentManifestError(
            f"git_commit must be 40-char lowercase hex or 'untracked', got {value!r}"
        )
    return value


def _require_dict(name: str, value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ExperimentManifestError(f"{name} must be a dict, got {type(value).__name__}")
    return dict(value)


def _require_str_dict(name: str, value: Any) -> dict[str, str]:
    d = _require_dict(name, value)
    out: dict[str, str] = {}
    for k, v in d.items():
        if not isinstance(k, str) or not isinstance(v, str) or _has_control_chars(k) or _has_control_chars(v):
            raise ExperimentManifestError(f"{name} must map str->str without control chars")
        out[k] = v
    return out


def _require_str_list(name: str, value: Any, *, non_empty: bool = False) -> list[str]:
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ExperimentManifestError(f"{name} must be a list of strings, got {type(value).__name__}")
    if non_empty and len(value) == 0:
        raise ExperimentManifestError(f"{name} must be a non-empty list of strings")
    out: list[str] = []
    for item in value:
        if not isinstance(item, str) or _has_control_chars(item):
            raise ExperimentManifestError(f"{name} elements must be strings without control chars, got {item!r}")
        out.append(item)
    return out


def _require_optional_str(name: str, value: Any) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip() or _has_control_chars(value):
        raise ExperimentManifestError(
            f"{name} must be a non-empty string without control chars or None, got {value!r}"
        )
    return value


def _check_positive_int(name: str, value: Any) -> int:
    if isinstance(value, _BOOL_TYPES) or not isinstance(value, (int, np.integer)) or int(value) < 1:
        raise ExperimentManifestError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _check_non_negative_int(name: str, value: Any) -> int:
    if isinstance(value, _BOOL_TYPES) or not isinstance(value, (int, np.integer)) or int(value) < 0:
        raise ExperimentManifestError(f"{name} must be a non-negative integer, got {value!r}")
    return int(value)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    _validate_no_symlinks(path)
    try:
        if path.exists() and not path.is_file():
            raise ExperimentManifestError(f"target exists and is not a regular file: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
    except ExperimentManifestError:
        raise
    except (OSError, ValueError) as exc:
        raise ExperimentManifestError(f"failed to prepare directory for {path}: {exc}") from exc

    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception as exc:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass
        if isinstance(exc, ExperimentManifestError):
            raise
        raise ExperimentManifestError(f"atomic write failed for {path}: {exc}") from exc


def _hash_lp(hasher: Any, tag: bytes, payload: bytes) -> None:
    hasher.update(len(tag).to_bytes(4, "big"))
    hasher.update(tag)
    hasher.update(len(payload).to_bytes(8, "big"))
    hasher.update(payload)


def compute_oos_predictions_sha256(oos_df: pd.DataFrame) -> str:
    """Deterministic, order- & timestamp-unit-invariant SHA-256 of OOS predictions.

    Canonicalizes every row across sorted columns with strict type tags
    (``datetime_ns``, ``bool``, ``float64``, ``str``/``null``) and sorts the
    canonical row digests so identical multisets of rows (regardless of input
    order, tie order, or ``us``/``ns`` Parquet timestamp unit) yield the exact
    same SHA-256.
    """
    if not isinstance(oos_df, pd.DataFrame):
        raise ExperimentManifestError(
            f"oos_df must be a pandas DataFrame, got {type(oos_df).__name__}"
        )
    if oos_df.columns.duplicated().any():
        dups = list(oos_df.columns[oos_df.columns.duplicated()].unique())
        raise ExperimentManifestError(f"oos_df contains duplicate column names: {dups!r}")
    if not all(isinstance(c, str) for c in oos_df.columns):
        bad_cols = [c for c in oos_df.columns if not isinstance(c, str)]
        raise ExperimentManifestError(f"oos_df column names must be strings, got {bad_cols!r}")

    h = hashlib.sha256()
    cols = sorted(oos_df.columns)
    _hash_lp(h, b"oos_schema", EXPERIMENT_MANIFEST_SCHEMA_VERSION.encode("utf-8"))
    _hash_lp(h, b"n_rows", str(len(oos_df)).encode("ascii"))
    for c in cols:
        _hash_lp(h, b"col", c.encode("utf-8"))
    if oos_df.empty:
        return h.hexdigest()

    n_rows = len(oos_df)
    col_cells: list[tuple[bytes, list[bytes]]] = []

    for c in cols:
        s = oos_df[c]
        if c in ("minute", "ts", "label_end", "window_close_ts") or (
            pd.api.types.is_datetime64_any_dtype(s)
            or (isinstance(s.dtype, pd.ArrowDtype) and "timestamp" in str(s.dtype))
        ):
            ns = _to_utc_ns_coerce(s).astype("int64").to_numpy(dtype="<i8")
            cells = [int(ns[i]).to_bytes(8, "little", signed=True) for i in range(n_rows)]
            col_cells.append((b"datetime_ns", cells))
        elif pd.api.types.is_bool_dtype(s):
            cells = [
                b"\x02" if pd.isna(v) else (b"\x01" if bool(v) else b"\x00")
                for v in s.tolist()
            ]
            col_cells.append((b"bool", cells))
        elif pd.api.types.is_numeric_dtype(s):
            arr = np.asarray(s.to_numpy(dtype=np.float64, na_value=np.nan), dtype="<f8")
            arr = np.where(arr == 0.0, 0.0, arr)
            arr = np.where(np.isnan(arr), np.nan, arr)
            cells = [arr[i:i + 1].tobytes() for i in range(n_rows)]
            col_cells.append((b"float64", cells))
        else:
            cells = []
            for v in s.tolist():
                if pd.isna(v):
                    cells.append(b"\x00")
                elif isinstance(v, _BOOL_TYPES):
                    cells.append(b"\x02" + (b"\x01" if bool(v) else b"\x00"))
                else:
                    raw_s = str(v).strip().upper() if c == "symbol" else str(v)
                    enc = raw_s.encode("utf-8")
                    cells.append(b"\x01" + len(enc).to_bytes(4, "big") + enc)
            col_cells.append((b"str", cells))

    for col_type, _ in col_cells:
        _hash_lp(h, b"col_type", col_type)

    row_digests: list[bytes] = []
    for i in range(n_rows):
        rh = hashlib.sha256()
        for col_type, cells in col_cells:
            _hash_lp(rh, col_type, cells[i])
        row_digests.append(rh.digest())
    row_digests.sort()
    for rd in row_digests:
        h.update(rd)
    return h.hexdigest()


def capture_library_versions() -> dict[str, str]:
    """Capture deterministic Python & core ML library versions for provenance."""
    out: dict[str, str] = {"python": platform.python_version()}
    for pkg in ("numpy", "pandas", "scipy", "scikit-learn", "catboost", "pyarrow"):
        try:
            out[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            out[pkg] = "not_installed"
    return out


def capture_git_provenance(repo_dir: Path) -> tuple[str, str | None]:
    """Read ``(git_commit_sha40, dirty_diff_sha256_or_None)`` from ``repo_dir``.

    Includes BOTH tracked modifications (``git diff HEAD``) AND non-ignored
    untracked files (``git ls-files --others --exclude-standard -z``) in
    ``dirty_diff_sha256``. Returns ``("untracked", None)`` when ``repo_dir`` is
    not inside a Git repo or git inspection fails.
    """
    try:
        head = subprocess.run(
            ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
            capture_output=True, text=True, check=False, timeout=5,
        )
        if head.returncode != 0:
            return "untracked", None
        commit = head.stdout.strip().lower()
        if not _GIT_SHA_RE.match(commit):
            return "untracked", None
        diff = subprocess.run(
            ["git", "-C", str(repo_dir), "diff", "HEAD"],
            capture_output=True, check=False, timeout=10,
        )
        untracked = subprocess.run(
            ["git", "-C", str(repo_dir), "ls-files", "--others", "--exclude-standard", "-z"],
            capture_output=True, check=False, timeout=10,
        )
        if diff.returncode != 0 or untracked.returncode != 0:
            return "untracked", None

        untracked_paths = sorted(
            p.decode("utf-8", errors="surrogateescape")
            for p in untracked.stdout.split(b"\x00")
            if p
        )
        if not diff.stdout and not untracked_paths:
            return commit, None

        h = hashlib.sha256()
        _hash_lp(h, b"tracked_diff", diff.stdout)
        base = Path(repo_dir)
        for rel in untracked_paths:
            _hash_lp(h, b"untracked_path", rel.encode("utf-8", errors="surrogateescape"))
            p = base / rel
            if p.is_symlink():
                _hash_lp(h, b"untracked_symlink", os.readlink(p).encode("utf-8", errors="surrogateescape"))
            elif p.is_file():
                _hash_lp(h, b"untracked_body", p.read_bytes())
            else:
                _hash_lp(h, b"untracked_other", b"")
        return commit, h.hexdigest()
    except (OSError, subprocess.SubprocessError):
        return "untracked", None


# ────────────────────────────────────────────────────────────────────────────
# Manifest dataclass, builder, writer & fail-closed validator
# ────────────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class ExperimentManifest:
    """Immutable tamper-evident thesis experiment manifest."""

    manifest_version: str
    experiment_id: str
    manifest_sha256: str
    created_at: str
    git_commit: str
    dirty_diff_sha256: str | None
    symbols: list[str]
    venue: str
    data_start_iso: str | None
    data_end_iso: str | None
    dataset_sha256: str
    raw_segment_ids: list[str]
    source_semantics: str
    quality_policy: dict[str, Any]
    quality_admitted: bool
    quality_rejection_reasons: list[str]
    feature_set: str
    bar_minutes: int
    feature_columns: list[str]
    feature_schema_sha256: str
    label_spec: dict[str, Any]
    split_spec: dict[str, Any]
    random_seed: int
    library_versions: dict[str, str]
    hyperparams: dict[str, Any]
    config_sha256: str
    model_id: str | None
    weights_sha256: str | None
    calibrator_sha256: str | None
    model_manifest_sha256: str | None
    oos_predictions_sha256: str | None
    simulator_config_sha256: str | None
    fee_policy_id: str | None
    fee_policy_version: str | None
    predictive_summary: dict[str, Any]
    economic_summary: dict[str, Any]
    gate_statuses: dict[str, Any]
    outcome: ExperimentOutcome
    negative_results_retained: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(
            _scrub_json(self.to_dict()),
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )


def _compute_experiment_id_and_sha(body: dict[str, Any]) -> tuple[str, str]:
    """Compute content-addressed ``experiment_id`` and full-body ``manifest_sha256``."""
    id_body = {
        k: v for k, v in body.items()
        if k not in ("experiment_id", "manifest_sha256", "created_at")
    }
    id_hash = hashlib.sha256(_canonical_json(id_body).encode("utf-8")).hexdigest()
    exp_id = f"exp_{id_hash[:16]}"
    signed_body = dict(body)
    signed_body["experiment_id"] = exp_id
    signed_body.pop("manifest_sha256", None)
    manifest_sha = hashlib.sha256(_canonical_json(signed_body).encode("utf-8")).hexdigest()
    return exp_id, manifest_sha


def build_experiment_manifest(
    *,
    git_commit: str,
    dirty_diff_sha256: str | None,
    symbols: list[str],
    venue: str,
    data_start_iso: str | None,
    data_end_iso: str | None,
    dataset_sha256: str,
    raw_segment_ids: list[str],
    source_semantics: str,
    quality_policy: dict[str, Any],
    quality_admitted: bool,
    quality_rejection_reasons: list[str],
    feature_set: str,
    bar_minutes: int,
    feature_columns: list[str],
    label_spec: dict[str, Any],
    split_spec: dict[str, Any],
    random_seed: int,
    hyperparams: dict[str, Any],
    model_id: str | None,
    weights_sha256: str | None,
    calibrator_sha256: str | None,
    model_manifest_sha256: str | None,
    oos_predictions_sha256: str | None,
    simulator_config_sha256: str | None,
    fee_policy_id: str | None,
    fee_policy_version: str | None,
    predictive_summary: dict[str, Any],
    economic_summary: dict[str, Any],
    gate_statuses: dict[str, Any],
    outcome: ExperimentOutcome,
    library_versions: dict[str, str] | None = None,
    created_at: datetime | None = None,
    negative_results_retained: bool = True,
) -> ExperimentManifest:
    """Build and cryptographically sign an immutable :class:`ExperimentManifest`."""
    gc = _validate_git_commit(git_commit)
    dd_sha = _validate_sha256("dirty_diff_sha256", dirty_diff_sha256, allow_none=True)

    raw_syms = _require_str_list("symbols", symbols, non_empty=True)
    clean_syms = sorted({_validate_token("symbol", s).upper() for s in raw_syms})

    if venue not in _VALID_VENUES:
        raise ExperimentManifestError(f"venue must be 'spot' or 'futures', got {venue!r}")
    data_start = _require_optional_str("data_start_iso", data_start_iso)
    data_end = _require_optional_str("data_end_iso", data_end_iso)
    ds_sha = _validate_sha256("dataset_sha256", dataset_sha256)
    assert ds_sha is not None
    raw_segs = _require_str_list("raw_segment_ids", raw_segment_ids)

    if (
        not isinstance(source_semantics, str)
        or not source_semantics.strip()
        or source_semantics != source_semantics.strip()
        or _has_control_chars(source_semantics)
    ):
        raise ExperimentManifestError(f"invalid source_semantics: {source_semantics!r}")

    q_pol = _require_dict("quality_policy", quality_policy)
    if not isinstance(quality_admitted, _BOOL_TYPES):
        raise ExperimentManifestError("quality_admitted must be bool")
    q_reasons = _require_str_list("quality_rejection_reasons", quality_rejection_reasons)

    if not isinstance(negative_results_retained, _BOOL_TYPES) or not bool(negative_results_retained):
        raise ExperimentManifestError("negative_results_retained must be True (anti-cherry-picking policy)")
    if outcome not in _VALID_OUTCOMES:
        raise ExperimentManifestError(f"outcome must be one of {sorted(_VALID_OUTCOMES)}, got {outcome!r}")

    bm = _check_positive_int("bar_minutes", bar_minutes)
    seed = _check_non_negative_int("random_seed", random_seed)
    f_cols = _require_str_list("feature_columns", feature_columns, non_empty=True)
    lbl_spec = _require_dict("label_spec", label_spec)
    spl_spec = _require_dict("split_spec", split_spec)
    hparams = _require_dict("hyperparams", hyperparams)
    pred_sum = _require_dict("predictive_summary", predictive_summary)
    econ_sum = _require_dict("economic_summary", economic_summary)
    gates = _require_dict("gate_statuses", gate_statuses)

    try:
        fs_sha = compute_feature_schema_sha256(feature_set, bm, f_cols)
        cfg_sha = compute_config_sha256(
            {"hyperparams": hparams, "label_spec": lbl_spec, "split_spec": spl_spec, "random_seed": seed}
        )
    except ValueError as exc:
        raise ExperimentManifestError(str(exc)) from exc

    clean_mid = _validate_token("model_id", model_id) if model_id is not None else None
    w_sha = _validate_sha256("weights_sha256", weights_sha256, allow_none=True)
    cal_sha = _validate_sha256("calibrator_sha256", calibrator_sha256, allow_none=True)
    mm_sha = _validate_sha256("model_manifest_sha256", model_manifest_sha256, allow_none=True)
    oos_sha = _validate_sha256("oos_predictions_sha256", oos_predictions_sha256, allow_none=True)
    sim_sha = _validate_sha256("simulator_config_sha256", simulator_config_sha256, allow_none=True)
    fp_id = _require_optional_str("fee_policy_id", fee_policy_id)
    fp_ver = _require_optional_str("fee_policy_version", fee_policy_version)

    if created_at is None:
        created_utc = datetime.now(tz=timezone.utc)
    elif not isinstance(created_at, datetime):
        raise ExperimentManifestError(f"created_at must be datetime or None, got {type(created_at).__name__}")
    elif created_at.tzinfo is None:
        created_utc = created_at.replace(tzinfo=timezone.utc)
    else:
        created_utc = created_at.astimezone(timezone.utc)

    lib_vers = (
        _require_str_dict("library_versions", library_versions)
        if library_versions is not None
        else capture_library_versions()
    )

    body: dict[str, Any] = _scrub_json({
        "manifest_version": EXPERIMENT_MANIFEST_SCHEMA_VERSION,
        "created_at": created_utc.isoformat(),
        "git_commit": gc,
        "dirty_diff_sha256": dd_sha,
        "symbols": clean_syms,
        "venue": venue,
        "data_start_iso": data_start,
        "data_end_iso": data_end,
        "dataset_sha256": ds_sha,
        "raw_segment_ids": raw_segs,
        "source_semantics": source_semantics,
        "quality_policy": q_pol,
        "quality_admitted": bool(quality_admitted),
        "quality_rejection_reasons": q_reasons,
        "feature_set": feature_set,
        "bar_minutes": bm,
        "feature_columns": f_cols,
        "feature_schema_sha256": fs_sha,
        "label_spec": lbl_spec,
        "split_spec": spl_spec,
        "random_seed": seed,
        "library_versions": lib_vers,
        "hyperparams": hparams,
        "config_sha256": cfg_sha,
        "model_id": clean_mid,
        "weights_sha256": w_sha,
        "calibrator_sha256": cal_sha,
        "model_manifest_sha256": mm_sha,
        "oos_predictions_sha256": oos_sha,
        "simulator_config_sha256": sim_sha,
        "fee_policy_id": fp_id,
        "fee_policy_version": fp_ver,
        "predictive_summary": pred_sum,
        "economic_summary": econ_sum,
        "gate_statuses": gates,
        "outcome": outcome,
        "negative_results_retained": True,
    })
    exp_id, manifest_sha = _compute_experiment_id_and_sha(body)
    return ExperimentManifest(
        experiment_id=exp_id,
        manifest_sha256=manifest_sha,
        **body,
    )


def write_experiment_manifest(
    experiments_root: Path,
    manifest: ExperimentManifest,
    *,
    oos_predictions_df: pd.DataFrame | None = None,
) -> Path:
    """Persist an immutable experiment bundle under ``<experiments_root>/<experiment_id>/``."""
    root = Path(experiments_root)
    _validate_no_symlinks(root)
    try:
        if root.exists() and not root.is_dir():
            raise ExperimentManifestError(
                f"experiments_root exists and is not a directory: {root}"
            )
    except ExperimentManifestError:
        raise
    except (OSError, ValueError) as exc:
        raise ExperimentManifestError(f"cannot inspect experiments_root {root}: {exc}") from exc

    if not _EXP_ID_RE.match(manifest.experiment_id):
        raise ExperimentManifestError(f"invalid experiment_id: {manifest.experiment_id!r}")

    if manifest.oos_predictions_sha256 is not None and oos_predictions_df is None:
        raise ExperimentManifestError(
            "oos_predictions_df is required when manifest.oos_predictions_sha256 is set"
        )
    if manifest.oos_predictions_sha256 is None and oos_predictions_df is not None:
        raise ExperimentManifestError(
            "manifest.oos_predictions_sha256 must be set when oos_predictions_df is supplied"
        )
    if oos_predictions_df is not None:
        actual_oos_sha = compute_oos_predictions_sha256(oos_predictions_df)
        if manifest.oos_predictions_sha256 != actual_oos_sha:
            raise ExperimentManifestError(
                f"oos_predictions_sha256 mismatch: manifest={manifest.oos_predictions_sha256!r}, "
                f"computed={actual_oos_sha!r}"
            )

    exp_dir = root / manifest.experiment_id
    manifest_file = exp_dir / "experiment_manifest.json"
    _validate_no_symlinks(exp_dir)
    _validate_no_symlinks(manifest_file)

    try:
        exp_exists = exp_dir.exists()
        exp_is_dir = exp_dir.is_dir()
    except (OSError, ValueError) as exc:
        raise ExperimentManifestError(f"cannot inspect experiment slot {exp_dir}: {exc}") from exc

    if exp_exists:
        if not exp_is_dir:
            raise ExperimentManifestError(
                f"experiment slot exists and is not a directory: {exp_dir}"
            )
        existing = validate_experiment_manifest(exp_dir)
        if existing.manifest_sha256 != manifest.manifest_sha256:
            raise ExperimentManifestError(
                f"conflicting manifest already exists at {manifest_file} "
                f"(existing={existing.manifest_sha256}, new={manifest.manifest_sha256})"
            )
        return manifest_file

    try:
        root.mkdir(parents=True, exist_ok=True)
        stage_dir = root / f".tmp-{manifest.experiment_id}-{uuid.uuid4().hex}"
        stage_dir.mkdir(parents=True, exist_ok=False)
    except (OSError, ValueError) as exc:
        raise ExperimentManifestError(f"failed to create staging directory under {root}: {exc}") from exc

    try:
        if oos_predictions_df is not None:
            oos_path = stage_dir / "oos_predictions.parquet"
            try:
                oos_predictions_df.to_parquet(oos_path, index=False)
            except Exception as exc:
                raise ExperimentManifestError(f"failed to write oos_predictions.parquet: {exc}") from exc
        staged_manifest = stage_dir / "experiment_manifest.json"
        _atomic_write_bytes(staged_manifest, manifest.to_json().encode("utf-8"))
        # Validate staged artifact BEFORE promoting into immutable directory slot.
        validate_experiment_manifest(stage_dir)
        try:
            os.replace(stage_dir, exp_dir)
        except OSError as exc:
            raise ExperimentManifestError(
                f"failed to promote staged experiment into {exp_dir}: {exc}"
            ) from exc
    except Exception:
        shutil.rmtree(stage_dir, ignore_errors=True)
        raise

    validate_experiment_manifest(exp_dir)
    return manifest_file


def validate_experiment_manifest(manifest_dir_or_file: Path) -> ExperimentManifest:
    """Cryptographically verify an on-disk experiment manifest (+ OOS parquet contract)."""
    target = Path(manifest_dir_or_file)
    _validate_no_symlinks(target)
    try:
        if target.is_dir():
            exp_dir = target
            manifest_file = exp_dir / "experiment_manifest.json"
        else:
            manifest_file = target
            exp_dir = manifest_file.parent
        _validate_no_symlinks(manifest_file)
        if not manifest_file.is_file():
            raise ExperimentManifestError(f"experiment manifest not found: {manifest_file}")
        raw_text = manifest_file.read_text(encoding="utf-8")
    except ExperimentManifestError:
        raise
    except (OSError, UnicodeDecodeError, ValueError) as exc:
        raise ExperimentManifestError(f"failed to read experiment manifest: {exc}") from exc

    raw = _loads_strict_json(raw_text, context="experiment_manifest.json")
    if not isinstance(raw, dict):
        raise ExperimentManifestError("experiment manifest must be a JSON object")
    if raw.get("manifest_version") != EXPERIMENT_MANIFEST_SCHEMA_VERSION:
        raise ExperimentManifestError(
            f"unsupported manifest_version: {raw.get('manifest_version')!r}"
        )

    declared_exp_id = raw.get("experiment_id")
    if not isinstance(declared_exp_id, str) or not _EXP_ID_RE.match(declared_exp_id):
        raise ExperimentManifestError(f"invalid experiment_id: {declared_exp_id!r}")
    declared_msha = _validate_sha256("manifest_sha256", raw.get("manifest_sha256"))

    created_raw = raw.get("created_at")
    if not isinstance(created_raw, str) or not created_raw.strip() or _has_control_chars(created_raw):
        raise ExperimentManifestError("manifest missing valid created_at")
    try:
        created_dt = datetime.fromisoformat(created_raw.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ExperimentManifestError(f"invalid created_at: {created_raw!r}") from exc

    rebuilt = build_experiment_manifest(
        git_commit=raw.get("git_commit"),  # type: ignore[arg-type]
        dirty_diff_sha256=raw.get("dirty_diff_sha256"),
        symbols=raw.get("symbols"),  # type: ignore[arg-type]
        venue=raw.get("venue"),  # type: ignore[arg-type]
        data_start_iso=raw.get("data_start_iso"),
        data_end_iso=raw.get("data_end_iso"),
        dataset_sha256=raw.get("dataset_sha256"),  # type: ignore[arg-type]
        raw_segment_ids=raw.get("raw_segment_ids"),  # type: ignore[arg-type]
        source_semantics=raw.get("source_semantics"),  # type: ignore[arg-type]
        quality_policy=raw.get("quality_policy"),  # type: ignore[arg-type]
        quality_admitted=raw.get("quality_admitted"),  # type: ignore[arg-type]
        quality_rejection_reasons=raw.get("quality_rejection_reasons"),  # type: ignore[arg-type]
        feature_set=raw.get("feature_set"),  # type: ignore[arg-type]
        bar_minutes=raw.get("bar_minutes"),  # type: ignore[arg-type]
        feature_columns=raw.get("feature_columns"),  # type: ignore[arg-type]
        label_spec=raw.get("label_spec"),  # type: ignore[arg-type]
        split_spec=raw.get("split_spec"),  # type: ignore[arg-type]
        random_seed=raw.get("random_seed"),  # type: ignore[arg-type]
        hyperparams=raw.get("hyperparams"),  # type: ignore[arg-type]
        model_id=raw.get("model_id"),
        weights_sha256=raw.get("weights_sha256"),
        calibrator_sha256=raw.get("calibrator_sha256"),
        model_manifest_sha256=raw.get("model_manifest_sha256"),
        oos_predictions_sha256=raw.get("oos_predictions_sha256"),
        simulator_config_sha256=raw.get("simulator_config_sha256"),
        fee_policy_id=raw.get("fee_policy_id"),
        fee_policy_version=raw.get("fee_policy_version"),
        predictive_summary=raw.get("predictive_summary"),  # type: ignore[arg-type]
        economic_summary=raw.get("economic_summary"),  # type: ignore[arg-type]
        gate_statuses=raw.get("gate_statuses"),  # type: ignore[arg-type]
        outcome=raw.get("outcome"),  # type: ignore[arg-type]
        library_versions=raw.get("library_versions"),
        created_at=created_dt,
        negative_results_retained=raw.get("negative_results_retained"),  # type: ignore[arg-type]
    )

    if raw.get("feature_schema_sha256") != rebuilt.feature_schema_sha256:
        raise ExperimentManifestError(
            f"feature_schema_sha256 mismatch: declared={raw.get('feature_schema_sha256')!r}, "
            f"recomputed={rebuilt.feature_schema_sha256!r}"
        )
    if raw.get("config_sha256") != rebuilt.config_sha256:
        raise ExperimentManifestError(
            f"config_sha256 mismatch: declared={raw.get('config_sha256')!r}, "
            f"recomputed={rebuilt.config_sha256!r}"
        )
    if declared_exp_id != rebuilt.experiment_id:
        raise ExperimentManifestError(
            f"experiment_id mismatch: declared={declared_exp_id!r}, recomputed={rebuilt.experiment_id!r}"
        )
    if _EXP_ID_RE.match(exp_dir.name) and exp_dir.name != rebuilt.experiment_id:
        raise ExperimentManifestError(
            f"experiment directory name ({exp_dir.name!r}) != experiment_id ({rebuilt.experiment_id!r})"
        )

    expected_full_sha = hashlib.sha256(
        _canonical_json({k: v for k, v in raw.items() if k != "manifest_sha256"}).encode("utf-8")
    ).hexdigest()
    if declared_msha != rebuilt.manifest_sha256 or declared_msha != expected_full_sha:
        raise ExperimentManifestError(
            f"manifest_sha256 checksum mismatch: declared={declared_msha!r}, "
            f"recomputed={rebuilt.manifest_sha256!r}"
        )

    # Strict OOS parquet presence & digest verification (CRITICAL-1).
    oos_pq = exp_dir / "oos_predictions.parquet"
    _validate_no_symlinks(oos_pq)
    try:
        pq_exists = oos_pq.exists()
        pq_is_file = oos_pq.is_file()
    except (OSError, ValueError) as exc:
        raise ExperimentManifestError(f"failed to inspect oos_predictions.parquet: {exc}") from exc

    if rebuilt.oos_predictions_sha256 is not None:
        if not pq_exists or not pq_is_file:
            raise ExperimentManifestError(
                f"missing required oos_predictions.parquet for manifest: {oos_pq}"
            )
        try:
            oos_df = pd.read_parquet(oos_pq)
        except Exception as exc:
            raise ExperimentManifestError(f"failed to read oos_predictions.parquet: {exc}") from exc
        actual_oos_sha = compute_oos_predictions_sha256(oos_df)
        if rebuilt.oos_predictions_sha256 != actual_oos_sha:
            raise ExperimentManifestError(
                f"oos_predictions_sha256 mismatch: manifest={rebuilt.oos_predictions_sha256!r}, "
                f"parquet={actual_oos_sha!r}"
            )
    elif pq_exists:
        raise ExperimentManifestError(
            f"undeclared oos_predictions.parquet present when oos_predictions_sha256 is null: {oos_pq}"
        )

    return rebuilt


def list_experiment_manifests(experiments_root: Path) -> list[dict[str, Any]]:
    """List ALL persisted experiments (positive, negative, inconclusive, and failed)."""
    root = Path(experiments_root)
    _validate_no_symlinks(root)
    try:
        if not root.exists():
            return []
        if not root.is_dir():
            raise ExperimentManifestError(
                f"experiments_root exists and is not a directory: {root}"
            )
        children = list(root.iterdir())
    except ExperimentManifestError:
        raise
    except (OSError, ValueError) as exc:
        raise ExperimentManifestError(f"cannot list experiments_root {root}: {exc}") from exc

    rows: list[dict[str, Any]] = []
    for child in children:
        if not child.is_dir() or child.is_symlink() or child.name.startswith((".tmp-", ".corrupt-")):
            continue
        try:
            m = validate_experiment_manifest(child)
            rows.append({
                "experiment_id": m.experiment_id,
                "created_at": m.created_at,
                "symbols": m.symbols,
                "venue": m.venue,
                "feature_set": m.feature_set,
                "outcome": m.outcome,
                "quality_admitted": m.quality_admitted,
                "gate_statuses": {k: v.get("status") for k, v in m.gate_statuses.items() if isinstance(v, dict)},
                "manifest_path": str(child / "experiment_manifest.json"),
                "valid": True,
            })
        except ExperimentManifestError as exc:
            rows.append({
                "experiment_id": child.name,
                "created_at": "",
                "outcome": "invalid",
                "manifest_path": str(child / "experiment_manifest.json"),
                "valid": False,
                "error": str(exc),
            })
    rows.sort(key=lambda r: (str(r.get("created_at") or ""), str(r["experiment_id"])), reverse=True)
    return rows
