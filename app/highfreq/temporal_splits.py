"""Purged temporal splitting, fixed UTC holdout bounds, and checkpoint provenance.

Single source of truth for all high-frequency training and evaluation splits
(F06 / NC-006B). Every split enforces the non-overlapping label invariant:

    label_end_train <= eval_start - (embargo_bars + purge_bars) * bar_duration
    minute_train    <  eval_start

simultaneously across all symbols, bar sizes, and horizons.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import pandas as pd


def _validate_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not pd.api.types.is_integer(value) or int(value) <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _validate_non_negative_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not pd.api.types.is_integer(value) or int(value) < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return int(value)


def to_utc_timestamp(
    value: pd.Timestamp | datetime | str,
    *,
    name: str = "timestamp",
) -> pd.Timestamp:
    """Parse ``value`` as a timezone-aware UTC ``pd.Timestamp``; reject naive inputs."""
    ts = pd.Timestamp(value)
    if pd.isna(ts):
        raise ValueError(f"{name} must not be null/NaT")
    if ts.tzinfo is None:
        raise ValueError(f"{name} must be timezone-aware UTC (got naive {value!r})")
    return ts.tz_convert("UTC")


def resolve_label_end(
    meta: pd.DataFrame,
    *,
    bar_minutes: int = 1,
    horizon: int = 1,
) -> pd.Series:
    """Return UTC ``label_end`` timestamps aligned to ``meta.index``.

    Uses ``meta["label_end"]`` when present (validating no NaTs and
    ``label_end > minute``). For legacy 4-column ``meta`` frames without
    ``label_end``, derives ``minute + (horizon + 1) * bar_minutes``.
    """
    bm = _validate_positive_int(bar_minutes, "bar_minutes")
    h = _validate_positive_int(horizon, "horizon")
    if meta.empty:
        return pd.Series(dtype="datetime64[ns, UTC]", index=meta.index, name="label_end")

    minutes = pd.to_datetime(meta["minute"], utc=True)
    if minutes.isna().any():
        raise ValueError("meta['minute'] contains missing timestamps")

    if "label_end" in meta.columns:
        label_end = pd.to_datetime(meta["label_end"], utc=True)
        if label_end.isna().any():
            raise ValueError("meta['label_end'] contains missing timestamps")
        if (label_end <= minutes).any():
            raise ValueError("meta['label_end'] must be strictly after meta['minute']")
        return label_end.rename("label_end")

    dur = pd.Timedelta(minutes=bm)
    return (minutes + (h + 1) * dur).rename("label_end")


def purged_train_mask(
    meta: pd.DataFrame,
    *,
    eval_start: pd.Timestamp | datetime | str,
    bar_minutes: int = 1,
    horizon: int = 1,
    embargo_bars: int = 0,
    purge_bars: int = 0,
) -> pd.Series:
    """Boolean mask of training rows whose entire label interval precedes ``eval_start``.

    Guarantees ``minute < eval_start`` and
    ``label_end <= eval_start - (embargo_bars + purge_bars) * bar_minutes``.
    """
    bm = _validate_positive_int(bar_minutes, "bar_minutes")
    h = _validate_positive_int(horizon, "horizon")
    emb = _validate_non_negative_int(embargo_bars, "embargo_bars")
    prg = _validate_non_negative_int(purge_bars, "purge_bars")
    eval_ts = to_utc_timestamp(eval_start, name="eval_start")

    if meta.empty:
        return pd.Series(dtype=bool, index=meta.index)

    minutes = pd.to_datetime(meta["minute"], utc=True)
    label_ends = resolve_label_end(meta, bar_minutes=bm, horizon=h)
    extra_gap = pd.Timedelta(minutes=bm * (emb + prg))
    max_label_end = eval_ts - extra_gap
    return (minutes < eval_ts) & (label_ends <= max_label_end)


def resolve_holdout_bounds(
    *,
    holdout_cutoff_iso: str | None = None,
    holdout_end_iso: str | None = None,
    frozen_holdout_days: int = 0,
    now: datetime | None = None,
) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
    """Resolve explicit or relative UTC holdout bounds ``(cutoff, end)``.

    Explicit ``holdout_cutoff_iso`` always takes precedence over
    ``frozen_holdout_days`` so evaluations stay pinned to a fixed UTC clock.
    """
    cutoff: pd.Timestamp | None = None
    holdout_days = _validate_non_negative_int(frozen_holdout_days, "frozen_holdout_days")
    if holdout_cutoff_iso is not None and str(holdout_cutoff_iso).strip():
        cutoff = to_utc_timestamp(holdout_cutoff_iso, name="holdout_cutoff_iso")
    elif holdout_days > 0:
        ref_now = (
            to_utc_timestamp(now, name="now")
            if now is not None
            else pd.Timestamp.now(tz="UTC")
        )
        cutoff = ref_now - pd.Timedelta(days=holdout_days)

    end: pd.Timestamp | None = None
    if holdout_end_iso is not None and str(holdout_end_iso).strip():
        end = to_utc_timestamp(holdout_end_iso, name="holdout_end_iso")
        if cutoff is None:
            raise ValueError("holdout_end_iso requires a holdout cutoff")
        if end <= cutoff:
            raise ValueError(
                f"holdout_end_iso ({end.isoformat()}) must be strictly after "
                f"holdout cutoff ({cutoff.isoformat()})"
            )

    return cutoff, end


@dataclass(frozen=True)
class HoldoutSplit:
    """Disjoint partition of ``meta`` into purged train, boundary-purged, and holdout rows."""

    cutoff: pd.Timestamp
    end: pd.Timestamp | None
    train_mask: pd.Series
    holdout_mask: pd.Series
    purged_mask: pd.Series
    n_train: int
    n_holdout: int
    n_purged: int
    train_max_label_end: pd.Timestamp | None


def split_holdout_by_label_end(
    meta: pd.DataFrame,
    *,
    cutoff: pd.Timestamp | datetime | str,
    end: pd.Timestamp | datetime | str | None = None,
    bar_minutes: int = 1,
    horizon: int = 1,
    embargo_bars: int = 0,
    purge_bars: int = 0,
) -> HoldoutSplit:
    """Partition ``meta`` at ``cutoff`` with label-interval purging.

    * ``train_mask``: ``minute < cutoff`` and ``label_end <= cutoff - extra_gap``
    * ``purged_mask``: ``minute < cutoff`` and excluded by label-interval overlap/embargo
    * ``holdout_mask``: ``minute >= cutoff`` (and ``label_end <= end`` if ``end`` is given)
    """
    bm = _validate_positive_int(bar_minutes, "bar_minutes")
    h = _validate_positive_int(horizon, "horizon")
    emb = _validate_non_negative_int(embargo_bars, "embargo_bars")
    prg = _validate_non_negative_int(purge_bars, "purge_bars")
    cutoff_ts = to_utc_timestamp(cutoff, name="cutoff")
    end_ts = to_utc_timestamp(end, name="end") if end is not None else None
    if end_ts is not None and end_ts <= cutoff_ts:
        raise ValueError(
            f"end ({end_ts.isoformat()}) must be strictly after cutoff ({cutoff_ts.isoformat()})"
        )

    if meta.empty:
        empty = pd.Series(dtype=bool, index=meta.index)
        return HoldoutSplit(
            cutoff=cutoff_ts,
            end=end_ts,
            train_mask=empty,
            holdout_mask=empty,
            purged_mask=empty,
            n_train=0,
            n_holdout=0,
            n_purged=0,
            train_max_label_end=None,
        )

    minutes = pd.to_datetime(meta["minute"], utc=True)
    label_ends = resolve_label_end(meta, bar_minutes=bm, horizon=h)
    train_mask = purged_train_mask(
        meta,
        eval_start=cutoff_ts,
        bar_minutes=bm,
        horizon=h,
        embargo_bars=emb,
        purge_bars=prg,
    )
    purged_mask = (minutes < cutoff_ts) & (~train_mask)
    holdout_mask = minutes >= cutoff_ts
    if end_ts is not None:
        holdout_mask = holdout_mask & (label_ends <= end_ts)

    train_max_le = label_ends.loc[train_mask].max() if train_mask.any() else None
    return HoldoutSplit(
        cutoff=cutoff_ts,
        end=end_ts,
        train_mask=train_mask,
        holdout_mask=holdout_mask,
        purged_mask=purged_mask,
        n_train=int(train_mask.sum()),
        n_holdout=int(holdout_mask.sum()),
        n_purged=int(purged_mask.sum()),
        train_max_label_end=train_max_le,
    )


def split_chronological_holdout_purged(
    meta: pd.DataFrame,
    *,
    test_fraction: float,
    bar_minutes: int = 1,
    horizon: int = 1,
    embargo_bars: int = 0,
    purge_bars: int = 0,
) -> HoldoutSplit:
    """Chronological fraction split snapped to a timestamp boundary with label purging."""
    if not (0.0 < test_fraction < 1.0):
        raise ValueError(f"test_fraction must be in (0, 1), got {test_fraction}")
    if meta.empty:
        raise ValueError("cannot split empty meta")

    minutes = pd.to_datetime(meta["minute"], utc=True).reset_index(drop=True)
    if not minutes.is_monotonic_increasing:
        raise ValueError("meta['minute'] must be monotonically non-decreasing")

    target_idx = int(len(minutes) * (1.0 - test_fraction))
    target_idx = min(max(1, target_idx), len(minutes) - 1)
    cutoff_ts = minutes.iloc[target_idx]
    # Snap forward if the target index landed inside a multi-symbol timestamp group
    # and earlier rows share the exact same timestamp, so the entire timestamp stays
    # on the holdout side rather than splitting a timestamp across train/test.
    return split_holdout_by_label_end(
        meta,
        cutoff=cutoff_ts,
        bar_minutes=bar_minutes,
        horizon=horizon,
        embargo_bars=embargo_bars,
        purge_bars=purge_bars,
    )


@dataclass(frozen=True)
class PurgedFold:
    """One expanding-window walk-forward fold with strictly purged training indices."""

    fold_idx: int
    train_idx: np.ndarray
    test_idx: np.ndarray
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    train_max_label_end: pd.Timestamp
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def _timestamp_groups(minutes: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(group_starts, group_ends)`` for contiguous identical UTC timestamps."""
    ts_ns = minutes.astype("int64").to_numpy()
    n = len(ts_ns)
    if n == 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
    changes = np.flatnonzero(ts_ns[1:] != ts_ns[:-1]) + 1
    starts = np.concatenate(([0], changes)).astype(np.int64)
    ends = np.concatenate((changes, [n])).astype(np.int64)
    return starts, ends


def iter_purged_walk_forward_folds(
    meta: pd.DataFrame,
    *,
    initial_train_bars: int,
    test_fold_bars: int,
    step_bars: int,
    min_train_samples: int = 1,
    bar_minutes: int = 1,
    horizon: int = 1,
    embargo_bars: int = 0,
    purge_bars: int = 0,
) -> Iterator[PurgedFold]:
    """Yield expanding-window walk-forward folds aligned to timestamp boundaries.

    Guarantees:
    * Simultaneous rows (e.g. multi-symbol joint bars at the same ``minute``) are
      never split across train and test or across adjacent test folds.
    * Every training row satisfies ``minute < test_start`` and
      ``label_end <= test_start - (embargo_bars + purge_bars) * bar_minutes``.
    """
    init_bars = _validate_positive_int(initial_train_bars, "initial_train_bars")
    test_bars = _validate_positive_int(test_fold_bars, "test_fold_bars")
    step = _validate_positive_int(step_bars, "step_bars")
    min_train = _validate_positive_int(min_train_samples, "min_train_samples")
    bm = _validate_positive_int(bar_minutes, "bar_minutes")
    h = _validate_positive_int(horizon, "horizon")
    emb = _validate_non_negative_int(embargo_bars, "embargo_bars")
    prg = _validate_non_negative_int(purge_bars, "purge_bars")

    n = len(meta)
    if n < init_bars + test_bars:
        return

    meta_reset = meta.reset_index(drop=True)
    minutes = pd.to_datetime(meta_reset["minute"], utc=True)
    if not minutes.is_monotonic_increasing:
        raise ValueError("meta['minute'] must be monotonically non-decreasing for walk-forward CV")
    label_ends = resolve_label_end(meta_reset, bar_minutes=bm, horizon=h)
    extra_gap = pd.Timedelta(minutes=bm * (emb + prg))

    starts, ends = _timestamp_groups(minutes)
    n_groups = len(starts)

    g_test = int(np.searchsorted(starts, init_bars, side="left"))
    fold_idx = 0
    while g_test < n_groups:
        test_pos_start = int(starts[g_test])
        if n - test_pos_start < test_bars:
            break

        # Expand test fold to whole timestamp groups covering >= test_bars rows.
        g_end = int(np.searchsorted(ends, test_pos_start + test_bars, side="left"))
        if g_end >= n_groups:
            break
        test_pos_end = int(ends[g_end])

        test_start = minutes.iloc[test_pos_start]
        test_end = minutes.iloc[test_pos_end - 1]
        max_label_end = test_start - extra_gap

        tr_mask = (
            (minutes.iloc[:test_pos_start] < test_start)
            & (label_ends.iloc[:test_pos_start] <= max_label_end)
        )
        train_idx = np.flatnonzero(tr_mask.to_numpy())
        if len(train_idx) >= min_train:
            test_idx = np.arange(test_pos_start, test_pos_end, dtype=np.int64)
            yield PurgedFold(
                fold_idx=fold_idx,
                train_idx=train_idx,
                test_idx=test_idx,
                train_start=minutes.iloc[int(train_idx[0])],
                train_end=minutes.iloc[int(train_idx[-1])],
                train_max_label_end=label_ends.iloc[train_idx].max(),
                test_start=test_start,
                test_end=test_end,
            )
            fold_idx += 1

        next_target = (
            max(test_pos_start + step, test_pos_end)
            if step >= test_bars
            else test_pos_start + step
        )
        g_next = int(np.searchsorted(starts, next_target, side="left"))
        if g_next <= g_test:
            g_next = g_test + 1
        g_test = g_next


def split_calibration_and_conformal(
    preds: pd.DataFrame,
    *,
    bar_minutes: int = 1,
    horizon: int = 1,
    cal_fraction: float = 0.5,
    embargo_bars: int = 0,
    purge_bars: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronologically split OOS predictions into purged calibrator-fit and conformal sets.

    Ensures the calibrator fits strictly before the conformal evaluation set
    with no overlapping label intervals (``cal.label_end <= conf.minute.min()``).
    """
    if not (0.0 < cal_fraction < 1.0):
        raise ValueError(f"cal_fraction must be in (0, 1), got {cal_fraction}")
    if preds.empty or len(preds) < 2:
        return preds.iloc[0:0].copy(), preds.iloc[0:0].copy()

    ordered = preds.copy()
    ordered["minute"] = pd.to_datetime(ordered["minute"], utc=True)
    ordered = ordered.sort_values("minute", kind="stable").reset_index(drop=True)
    split = split_chronological_holdout_purged(
        ordered,
        test_fraction=1.0 - cal_fraction,
        bar_minutes=bar_minutes,
        horizon=horizon,
        embargo_bars=embargo_bars,
        purge_bars=purge_bars,
    )
    cal_df = ordered.loc[split.train_mask].reset_index(drop=True)
    conf_df = ordered.loc[split.holdout_mask].reset_index(drop=True)
    return cal_df, conf_df


def _find_checkpoint_metadata_path(init_path: Path) -> Path | None:
    """Locate sibling JSON metadata written by ``pretrain.py`` or ``trainer.py``."""
    candidates = (
        init_path.with_suffix(".json"),
        init_path.with_name(init_path.stem + "_metrics.json"),
    )
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def validate_init_checkpoint(
    init_from: str | Path,
    *,
    max_allowed_label_end: pd.Timestamp | datetime | str | None = None,
    expected_feature_set: str | None = None,
    expected_bar_minutes: int | None = None,
    require_provenance: bool = False,
) -> dict[str, Any] | None:
    """Validate ``--init-from`` checkpoint provenance, schema, and temporal boundary.

    When a sibling metadata JSON exists (or ``require_provenance=True``), verifies:
    * ``feature_set`` and ``bar_minutes`` match the fine-tuning run;
    * checkpoint ``max_label_end_iso`` / ``train_max_label_end_iso`` does not
      exceed ``max_allowed_label_end`` (preventing holdout leakage through transfer
      learning).
    """
    init_path = Path(init_from)
    if not init_path.exists():
        raise FileNotFoundError(
            f"--init-from points to {init_path} but the file is missing"
        )

    meta_path = _find_checkpoint_metadata_path(init_path)
    if meta_path is None:
        if require_provenance:
            raise ValueError(
                f"--init-from checkpoint {init_path} is missing provenance metadata JSON "
                f"(expected {init_path.with_suffix('.json')} or "
                f"{init_path.with_name(init_path.stem + '_metrics.json')})"
            )
        return None

    try:
        metadata = json.loads(meta_path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(
            f"--init-from checkpoint metadata {meta_path} is unreadable: {exc}"
        ) from exc

    if not isinstance(metadata, dict):
        raise ValueError(f"--init-from checkpoint metadata {meta_path} must be a JSON object")

    if expected_feature_set is not None and metadata.get("feature_set") is not None:
        ckpt_fs = str(metadata["feature_set"])
        if ckpt_fs != str(expected_feature_set):
            raise ValueError(
                f"--init-from checkpoint feature_set={ckpt_fs!r} does not match "
                f"expected feature_set={expected_feature_set!r}"
            )

    if expected_bar_minutes is not None and metadata.get("bar_minutes") is not None:
        exp_bm = _validate_positive_int(expected_bar_minutes, "expected_bar_minutes")
        ckpt_bm = _validate_positive_int(metadata["bar_minutes"], "checkpoint bar_minutes")
        if ckpt_bm != exp_bm:
            raise ValueError(
                f"--init-from checkpoint bar_minutes={ckpt_bm} does not match "
                f"expected bar_minutes={exp_bm}"
            )

    if max_allowed_label_end is not None:
        allowed_ts = to_utc_timestamp(max_allowed_label_end, name="max_allowed_label_end")
        ckpt_end_raw = (
            metadata.get("max_label_end_iso")
            or metadata.get("train_max_label_end_iso")
        )
        if not ckpt_end_raw:
            if require_provenance:
                raise ValueError(
                    f"--init-from checkpoint metadata {meta_path} lacks provenance "
                    f"max_label_end_iso / train_max_label_end_iso; cannot prove no holdout leak"
                )
        else:
            ckpt_end_ts = to_utc_timestamp(ckpt_end_raw, name="checkpoint max_label_end_iso")
            if ckpt_end_ts > allowed_ts:
                raise ValueError(
                    f"--init-from checkpoint {init_path} trained up to "
                    f"label_end={ckpt_end_ts.isoformat()} which exceeds holdout "
                    f"cutoff {allowed_ts.isoformat()}"
                )

    return metadata
