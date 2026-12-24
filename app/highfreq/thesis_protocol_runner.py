"""Offline End-to-End Thesis Research Protocol Runner (NC-012 / Gates G1–G5).

Binds all remediated NeuCast HFT subsystems into one deterministic, zero-network,
zero-DB reproducible pipeline that verifies Gates G1 through G5 in strict causal
order and always emits a cryptographically signed :class:`ExperimentManifest` —
retaining positive, negative, inconclusive, and failed outcomes alike:

* **G1 (Data Readiness):** ``audit_seconds_quality`` + ``check_source_semantics_transfer``,
  strict target-symbol presence & single-symbol provenance alignment.
* **G2 (Research Correctness):** causal feature computation BEFORE target
  filtering via ``select_supervised_rows``, exact timestamp targets with
  ``label_end``, full-column prefix-invariance perturbation check, and strict
  purged temporal split + frozen holdout separation.
* **G3 (Predictive Evidence):** ``run_benchmark_suite`` (causal baselines &
  feature-group ablations on identical purged walk-forward folds, circular
  block-bootstrap CI, ESS, paired lift vs ``train_majority`` CI, block-length
  sensitivity) plus optional untouched frozen-holdout evaluation.
* **G4 (Economic Evidence):** ``compare_execution_scenarios`` across
  ``frictionless_reference``, ``realistic_taker``, and ``conservative_maker``
  with canonical ``FeePolicy`` and periodic equity Sharpe / drawdown / turnover.
* **G5 (Paper Reliability):** offline crash-and-restart replay equivalence and
  duplicate-tick idempotency verification via ``PaperTrader`` + ``PaperStateStore``.
"""
from __future__ import annotations

import math
import re
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from app.highfreq.data_quality import (
    LIVE_ORDERBOOK_SOURCE_SEMANTICS,
    DataQualityPolicy,
    _normalize_symbol_series,
    _to_utc_ns_coerce,
    audit_seconds_quality,
    check_source_semantics_transfer,
)
from app.highfreq.evaluation import (
    _extract_feature_matrix,
    _fit_estimator,
    _predict_proba_pos,
    _proba_to_predictions,
    circular_block_bootstrap_mean_ci,
    compute_classification_metrics,
    recommended_block_length,
    run_benchmark_suite,
)
from app.highfreq.execution_simulator import compare_execution_scenarios
from app.highfreq.experiment_manifest import (
    ExperimentManifest,
    ExperimentOutcome,
    build_experiment_manifest,
    capture_git_provenance,
    compute_oos_predictions_sha256,
    write_experiment_manifest,
)
from app.highfreq.feature_pipeline import (
    FEATURE_COLUMNS,
    aggregate_to_minute,
    build_features,
    build_target,
    select_supervised_rows,
)
from app.highfreq.fee_policy import default_fee_policy, get_fee_policy
from app.highfreq.model_manifest import compute_config_sha256
from app.highfreq.paper_state_store import PaperStateStore, default_state_path
from app.highfreq.paper_trader import PaperTrader, PaperTraderConfig, RiskCaps
from app.highfreq.trainer import (
    WalkForwardConfig,
    _exponential_sample_weights,
    iter_purged_walk_forward_folds,
    resolve_label_end,
)

_BOOL_TYPES = (bool, np.bool_)
_SAFE_SYMBOL_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]{0,31}\Z")
_SUPPORTED_FEATURE_SETS = frozenset({"microstructure"})


def _check_pos_int(name: str, value: Any) -> int:
    if isinstance(value, _BOOL_TYPES) or not isinstance(value, (int, np.integer)) or int(value) < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _check_nonneg_int(name: str, value: Any) -> int:
    if isinstance(value, _BOOL_TYPES) or not isinstance(value, (int, np.integer)) or int(value) < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return int(value)


def _check_finite_float(
    name: str,
    value: Any,
    *,
    min_val: float | None = None,
    max_val: float | None = None,
    strict_min: bool = False,
    strict_max: bool = False,
) -> float:
    if isinstance(value, _BOOL_TYPES) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if min_val is not None:
        if (strict_min and v <= min_val) or (not strict_min and v < min_val):
            raise ValueError(f"{name} out of range (min={min_val}): got {v!r}")
    if max_val is not None:
        if (strict_max and v >= max_val) or (not strict_max and v > max_val):
            raise ValueError(f"{name} out of range (max={max_val}): got {v!r}")
    return v


@dataclass(frozen=True)
class ThesisProtocolConfig:
    """Validated configuration for a reproducible offline G1–G5 research run."""

    symbol: str = "BTCUSDT"
    venue: str = "spot"
    source_semantics: str = LIVE_ORDERBOOK_SOURCE_SEMANTICS
    serve_source_semantics: str = LIVE_ORDERBOOK_SOURCE_SEMANTICS
    feature_set: str = "microstructure"
    bar_minutes: int = 1
    horizon: int = 1
    neutral_band_bps: float = 2.0
    initial_train_minutes: int = 120
    test_fold_minutes: int = 30
    step_minutes: int = 30
    min_train_samples: int = 60
    embargo_bars: int = 1
    holdout_fraction: float = 0.2
    n_bootstrap_resamples: int = 200
    block_lengths: tuple[int, ...] = (1, 5, 15)
    random_seed: int = 42
    fee_policy_id: str | None = None
    confidence_threshold: float = 0.55
    decision_latency_ms: int = 250
    initial_capital_usd: float = 10_000.0
    notional_per_trade_usd: float = 1_000.0
    quality_policy: DataQualityPolicy = DataQualityPolicy()

    def __post_init__(self) -> None:
        if (
            not isinstance(self.symbol, str)
            or not _SAFE_SYMBOL_RE.match(self.symbol.strip())
            or ".." in self.symbol
        ):
            raise ValueError(f"invalid symbol: {self.symbol!r}")
        if self.venue not in ("spot", "futures"):
            raise ValueError(f"venue must be 'spot' or 'futures', got {self.venue!r}")
        if not isinstance(self.feature_set, str) or self.feature_set not in _SUPPORTED_FEATURE_SETS:
            raise ValueError(
                f"unsupported feature_set={self.feature_set!r}; supported: {sorted(_SUPPORTED_FEATURE_SETS)}"
            )
        for sem_name, sem_val in (
            ("source_semantics", self.source_semantics),
            ("serve_source_semantics", self.serve_source_semantics),
        ):
            if (
                not isinstance(sem_val, str)
                or not sem_val.strip()
                or sem_val != sem_val.strip()
                or any(ord(ch) < 32 or ord(ch) == 127 for ch in sem_val)
            ):
                raise ValueError(f"invalid {sem_name}: {sem_val!r}")
        bm = _check_pos_int("bar_minutes", self.bar_minutes)
        hz = _check_pos_int("horizon", self.horizon)
        nb = _check_finite_float("neutral_band_bps", self.neutral_band_bps, min_val=0.0)
        it = _check_pos_int("initial_train_minutes", self.initial_train_minutes)
        tf = _check_pos_int("test_fold_minutes", self.test_fold_minutes)
        st = _check_pos_int("step_minutes", self.step_minutes)
        if st < tf:
            raise ValueError(
                f"step_minutes ({st}) must be >= test_fold_minutes ({tf}) to avoid overlapping OOS folds"
            )
        ms = _check_pos_int("min_train_samples", self.min_train_samples)
        eb = _check_nonneg_int("embargo_bars", self.embargo_bars)
        hf = _check_finite_float("holdout_fraction", self.holdout_fraction, min_val=0.0, max_val=1.0, strict_max=True)
        nr = _check_pos_int("n_bootstrap_resamples", self.n_bootstrap_resamples)
        if not isinstance(self.block_lengths, (tuple, list)) or len(self.block_lengths) == 0:
            raise ValueError("block_lengths must be a non-empty tuple of positive integers")
        bls = tuple(_check_pos_int("block_length", b) for b in self.block_lengths)
        rs = _check_nonneg_int("random_seed", self.random_seed)
        ct = _check_finite_float("confidence_threshold", self.confidence_threshold, min_val=0.5, max_val=1.0, strict_max=True)
        dl = _check_nonneg_int("decision_latency_ms", self.decision_latency_ms)
        ic = _check_finite_float("initial_capital_usd", self.initial_capital_usd, min_val=0.0, strict_min=True)
        nt = _check_finite_float("notional_per_trade_usd", self.notional_per_trade_usd, min_val=0.0, strict_min=True)
        if not isinstance(self.quality_policy, DataQualityPolicy):
            raise ValueError("quality_policy must be a DataQualityPolicy instance")
        if self.fee_policy_id is not None:
            fp = get_fee_policy(self.fee_policy_id)
            if fp.venue != self.venue and fp.policy_id != "frictionless_reference":
                raise ValueError(
                    f"fee_policy_id={self.fee_policy_id!r} targets venue {fp.venue!r}, "
                    f"incompatible with venue={self.venue!r}"
                )
        object.__setattr__(self, "symbol", self.symbol.strip().upper())
        object.__setattr__(self, "bar_minutes", bm)
        object.__setattr__(self, "horizon", hz)
        object.__setattr__(self, "neutral_band_bps", nb)
        object.__setattr__(self, "initial_train_minutes", it)
        object.__setattr__(self, "test_fold_minutes", tf)
        object.__setattr__(self, "step_minutes", st)
        object.__setattr__(self, "min_train_samples", ms)
        object.__setattr__(self, "embargo_bars", eb)
        object.__setattr__(self, "holdout_fraction", hf)
        object.__setattr__(self, "n_bootstrap_resamples", nr)
        object.__setattr__(self, "block_lengths", bls)
        object.__setattr__(self, "random_seed", rs)
        object.__setattr__(self, "confidence_threshold", ct)
        object.__setattr__(self, "decision_latency_ms", dl)
        object.__setattr__(self, "initial_capital_usd", ic)
        object.__setattr__(self, "notional_per_trade_usd", nt)


@dataclass(frozen=True)
class ProtocolRunResult:
    """Structured result returned by :func:`run_thesis_protocol`."""

    manifest: ExperimentManifest
    manifest_path: Path
    oos_predictions_df: pd.DataFrame | None


def _logistic_model_factory(cfg: WalkForwardConfig) -> Any:
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=500, random_state=int(cfg.random_seed)),
    )


def _verify_g2_prefix_invariance(
    df_bars: pd.DataFrame,
    *,
    bar_minutes: int,
    horizon: int,
    neutral_band_bps: float,
) -> tuple[bool, float]:
    """Perturb ALL numeric raw bar columns in the final 25% of bars and verify
    earlier features are bit-identical and ``label_end`` matches the exact
    timestamp horizon contract."""
    if len(df_bars) < 10:
        return False, float("inf")
    split_pt = max(3, int(len(df_bars) * 0.75))
    feats_orig = build_features(df_bars)[FEATURE_COLUMNS]
    prefix_orig = feats_orig.iloc[:split_pt]

    perturbed = df_bars.copy()
    tail_idx = perturbed.index[split_pt:]
    for col in perturbed.columns:
        if col in ("symbol", "minute", "close_observed"):
            continue
        if pd.api.types.is_numeric_dtype(perturbed[col]) and not pd.api.types.is_bool_dtype(perturbed[col]):
            perturbed[col] = perturbed[col].astype(float)
            perturbed.loc[tail_idx, col] = perturbed.loc[tail_idx, col] * 1.15 + 3.0

    feats_pert = build_features(perturbed)[FEATURE_COLUMNS]
    prefix_pert = feats_pert.iloc[:split_pt]
    diff_arr = np.abs(prefix_orig.to_numpy(dtype=float) - prefix_pert.to_numpy(dtype=float))
    max_diff = float(np.max(diff_arr)) if diff_arr.size > 0 else float("inf")
    prefix_unchanged = math.isfinite(max_diff) and max_diff <= 1e-12

    # Verify exact timestamp label_end == minute + (horizon + 1) * bar_minutes
    tgt = build_target(
        df_bars, horizon=horizon, neutral_band_bps=neutral_band_bps, bar_minutes=bar_minutes,
    )
    valid_mask = tgt["y"].isin([0, 1]) & tgt["label_end"].notna()
    if not valid_mask.any():
        return False, max_diff
    expected_le = (
        pd.to_datetime(tgt.loc[valid_mask, "minute"], utc=True)
        + pd.Timedelta(minutes=int(bar_minutes) * (int(horizon) + 1))
    )
    actual_le = pd.to_datetime(tgt.loc[valid_mask, "label_end"], utc=True)
    exact_le_ok = bool((actual_le == expected_le).all())

    # Verify select_supervised_rows preserves prefix feature values identically
    X_sel, _y_sel, meta_sel = select_supervised_rows(
        df_bars,
        feats_orig,
        horizon=horizon,
        neutral_band_bps=neutral_band_bps,
        bar_minutes=bar_minutes,
    )
    prefix_minutes = set(pd.to_datetime(df_bars["minute"].iloc[:split_pt], utc=True))
    sel_ok = True
    if not meta_sel.empty:
        sel_mins = pd.to_datetime(meta_sel["minute"], utc=True)
        in_prefix = sel_mins.isin(prefix_minutes)
        if in_prefix.any():
            orig_by_min = feats_orig.copy()
            orig_by_min.index = pd.DatetimeIndex(pd.to_datetime(df_bars["minute"], utc=True))
            sub_sel = X_sel.loc[in_prefix].to_numpy(dtype=float)
            sub_ref = orig_by_min.loc[sel_mins.loc[in_prefix], FEATURE_COLUMNS].to_numpy(dtype=float)
            sel_ok = bool(np.allclose(sub_sel, sub_ref, atol=1e-12, rtol=0.0))

    return (prefix_unchanged and exact_le_ok and sel_ok), max_diff


def _verify_g5_paper_replay(
    oos_df: pd.DataFrame,
    *,
    symbol: str,
    venue: str,
    horizon_minutes: int,
    fee_policy_id: str | None,
    confidence_threshold: float,
) -> dict[str, Any]:
    """Run offline crash-and-restart replay equivalence & idempotency check (Gate G5)."""
    if oos_df.empty:
        return {
            "status": "BLOCKED",
            "evidence": {"reason": "no OOS rows available for paper replay"},
            "limitations": ["requires non-empty OOS stream"],
        }

    g5_limitations = [
        "offline file-store replay only; live Postgres durability requires deployed DB verification",
    ]
    resolved_fp = (
        get_fee_policy(fee_policy_id)
        if fee_policy_id is not None
        else default_fee_policy(venue)
    )
    if resolved_fp.maker_fee_bps < 0.0:
        cfg = PaperTraderConfig(
            venue=venue,
            horizon_minutes=horizon_minutes,
            fee_policy_id=None,
            maker_fee_bps_per_side=0.0,
            entry_long_threshold=confidence_threshold,
            entry_short_threshold=round(1.0 - confidence_threshold, 12),
            vol_adjusted_sizing=False,
            require_calibrated=False,
        )
        g5_limitations.append(
            f"negative maker rebate ({resolved_fp.policy_id}: {resolved_fp.maker_fee_bps} bps) "
            "evaluated in G4 simulator and floored to 0.0 bps in G5 PaperTrader replay"
        )
    else:
        cfg = PaperTraderConfig(
            venue=venue,
            horizon_minutes=horizon_minutes,
            fee_policy_id=fee_policy_id,
            entry_long_threshold=confidence_threshold,
            entry_short_threshold=round(1.0 - confidence_threshold, 12),
            vol_adjusted_sizing=False,
            require_calibrated=False,
        )
    caps = RiskCaps(max_consecutive_losses=5, max_daily_loss_usd=50.0)
    ordered = oos_df.sort_values("window_close_ts", kind="mergesort").reset_index(drop=True)

    ref = PaperTrader(symbol, config=cfg, risk_caps=caps)
    ref_trades = []
    for _, r in ordered.iterrows():
        t = ref.on_bar_close(
            ts=pd.Timestamp(r["window_close_ts"]).to_pydatetime(),
            microprice=float(r["microprice_close"]),
            prob_up=float(r["proba_up"]),
            calibrated=True,
            model_version="g5_replay_check",
        )
        if t is not None:
            ref_trades.append(t)

    with tempfile.TemporaryDirectory() as td:
        store = PaperStateStore(
            default_state_path(Path(td), symbol=symbol, venue=venue, horizon_minutes=horizon_minutes)
        )
        res_trades = []
        dup_blocked = 0
        last_tr: PaperTrader | None = None
        for _, r in ordered.iterrows():
            tr = PaperTrader(symbol, config=cfg, risk_caps=caps)
            store.load(tr)
            bar_ts = pd.Timestamp(r["window_close_ts"]).to_pydatetime()
            t = tr.on_bar_close(
                ts=bar_ts,
                microprice=float(r["microprice_close"]),
                prob_up=float(r["proba_up"]),
                calibrated=True,
                model_version="g5_replay_check",
            )
            if t is not None:
                res_trades.append(t)
            dup = tr.on_bar_close(
                ts=bar_ts,
                microprice=float(r["microprice_close"]),
                prob_up=float(r["proba_up"]),
                calibrated=True,
                model_version="g5_replay_check",
            )
            if dup is None and tr.state.last_no_op is not None and tr.state.last_no_op.value == "skip_duplicate_tick":
                dup_blocked += 1
            store.save(tr, now=bar_ts)
            last_tr = tr

    equivalent = (
        last_tr is not None
        and res_trades == ref_trades
        and last_tr.state.open_position == ref.state.open_position
        and abs(last_tr.state.daily_pnl_usd - ref.state.daily_pnl_usd) <= 1e-9
        and last_tr.state.consecutive_losses == ref.state.consecutive_losses
        and last_tr.state.total_trades == ref.state.total_trades
        and last_tr.state.halted_reason == ref.state.halted_reason
        and dup_blocked == len(ordered)
    )
    return {
        "status": "PASS" if equivalent else "FAIL",
        "evidence": {
            "n_bars_replayed": len(ordered),
            "n_trades_closed": len(res_trades),
            "duplicate_ticks_blocked": dup_blocked,
            "replay_equivalent": equivalent,
        },
        "limitations": g5_limitations,
    }


def _persist_failed_protocol(
    *,
    experiments_root: Path,
    gc: str,
    dd_sha: str | None,
    sym: str,
    cfg: ThesisProtocolConfig,
    data_start: str | None,
    data_end: str | None,
    dataset_sha256: str,
    raw_segment_ids: list[str],
    quality_admitted: bool,
    quality_rejection_reasons: list[str],
    label_spec: dict[str, Any],
    split_spec: dict[str, Any],
    hyperparams: dict[str, Any],
    sim_cfg_sha: str,
    fee_policy_id: str,
    fee_policy_version: str,
    predictive_summary: dict[str, Any],
    economic_summary: dict[str, Any],
    gate_statuses: dict[str, Any],
    now: datetime | None,
) -> ProtocolRunResult:
    manifest = build_experiment_manifest(
        git_commit=gc,
        dirty_diff_sha256=dd_sha,
        symbols=[sym],
        venue=cfg.venue,
        data_start_iso=data_start,
        data_end_iso=data_end,
        dataset_sha256=dataset_sha256,
        raw_segment_ids=raw_segment_ids,
        source_semantics=cfg.source_semantics,
        quality_policy=asdict(cfg.quality_policy),
        quality_admitted=quality_admitted,
        quality_rejection_reasons=quality_rejection_reasons,
        feature_set=cfg.feature_set,
        bar_minutes=cfg.bar_minutes,
        feature_columns=list(FEATURE_COLUMNS),
        label_spec=label_spec,
        split_spec=split_spec,
        random_seed=cfg.random_seed,
        hyperparams=hyperparams,
        model_id=None,
        weights_sha256=None,
        calibrator_sha256=None,
        model_manifest_sha256=None,
        oos_predictions_sha256=None,
        simulator_config_sha256=sim_cfg_sha,
        fee_policy_id=fee_policy_id,
        fee_policy_version=fee_policy_version,
        predictive_summary=predictive_summary,
        economic_summary=economic_summary,
        gate_statuses=gate_statuses,
        outcome="failed",
        created_at=now,
    )
    m_path = write_experiment_manifest(experiments_root, manifest)
    return ProtocolRunResult(manifest=manifest, manifest_path=m_path, oos_predictions_df=None)


def run_thesis_protocol(
    df_seconds: pd.DataFrame,
    *,
    experiments_root: Path,
    config: ThesisProtocolConfig | None = None,
    raw_segment_ids: list[str] | None = None,
    git_commit: str | None = None,
    dirty_diff_sha256: str | None = None,
    repo_dir: Path | None = None,
    now: datetime | None = None,
) -> ProtocolRunResult:
    """Execute Gates G1–G5 end-to-end offline and persist an immutable manifest."""
    cfg = config or ThesisProtocolConfig()
    sym = cfg.symbol
    if git_commit is None:
        gc, dd_sha = capture_git_provenance(repo_dir or Path(__file__).resolve().parents[2])
    else:
        gc, dd_sha = git_commit, dirty_diff_sha256

    fee_policy = (
        get_fee_policy(cfg.fee_policy_id)
        if cfg.fee_policy_id is not None
        else default_fee_policy(cfg.venue)
    )
    sim_cfg_dict = {
        "fee_policy_id": fee_policy.policy_id,
        "fee_policy_version": fee_policy.version,
        "venue": cfg.venue,
        "confidence_threshold": cfg.confidence_threshold,
        "decision_latency_ms": cfg.decision_latency_ms,
        "initial_capital_usd": cfg.initial_capital_usd,
        "notional_per_trade_usd": cfg.notional_per_trade_usd,
        "horizon_seconds": int(cfg.bar_minutes * cfg.horizon * 60),
    }
    sim_cfg_sha = compute_config_sha256(sim_cfg_dict)

    label_spec = {
        "bar_minutes": int(cfg.bar_minutes),
        "horizon": int(cfg.horizon),
        "neutral_band_bps": float(cfg.neutral_band_bps),
        "target_price_column": "microprice_close",
        "exact_timestamp_match": True,
    }
    split_spec: dict[str, Any] = {
        "initial_train_minutes": int(cfg.initial_train_minutes),
        "test_fold_minutes": int(cfg.test_fold_minutes),
        "step_minutes": int(cfg.step_minutes),
        "min_train_samples": int(cfg.min_train_samples),
        "embargo_bars": int(cfg.embargo_bars),
        "holdout_fraction": float(cfg.holdout_fraction),
        "holdout_cutoff_iso": None,
        "n_dev_bars": 0,
        "n_purged_before_holdout": 0,
        "n_holdout_bars": 0,
        "purge_by_label_end": True,
    }
    hyperparams = {
        "model_kind": "logistic_regression_scaled",
        "C": 1.0,
        "max_iter": 500,
    }
    seg_ids = list(raw_segment_ids or [])

    # ── Gate G1: Data Quality, Single-Symbol Alignment & Source Transfer ─
    q_report = audit_seconds_quality(
        df_seconds,
        policy=cfg.quality_policy,
        bar_minutes=cfg.bar_minutes,
        now=now,
    )
    transfer_chk = check_source_semantics_transfer(
        train_source=cfg.source_semantics,
        serve_source=cfg.serve_source_semantics,
        feature_set=cfg.feature_set,
    )
    sym_rep = q_report.symbols.get(sym)
    data_start = sym_rep.start_ts_iso if sym_rep is not None else None
    data_end = sym_rep.end_ts_iso if sym_rep is not None else None

    g1_reasons = list(q_report.rejection_reasons)
    if sym not in q_report.symbols:
        g1_reasons.append(f"target symbol {sym!r} absent from dataset")
    extra_syms = sorted(s for s in q_report.symbols if s != sym)
    if extra_syms:
        g1_reasons.append(
            f"unexpected extra symbols in single-symbol protocol dataset: {extra_syms!r}"
        )
    if not transfer_chk.compatible:
        g1_reasons.extend(transfer_chk.warnings)
    g1_admitted = bool(len(g1_reasons) == 0 and q_report.admitted and transfer_chk.compatible)

    gate_statuses: dict[str, Any] = {
        "G1": {
            "status": "PASS" if g1_admitted else "FAIL",
            "evidence": {
                "dataset_sha256": q_report.dataset_sha256,
                "n_total_rows": q_report.n_total_rows,
                "source_transfer_compatible": transfer_chk.compatible,
                "rejection_reasons": g1_reasons,
            },
            "limitations": [
                "offline dataset audit only; raw S3 receipt restoration verified separately",
            ],
        },
    }

    if not g1_admitted:
        for g_name in ("G2", "G3", "G4", "G5"):
            gate_statuses[g_name] = {
                "status": "BLOCKED",
                "evidence": {"blocked_by": "G1"},
                "limitations": ["upstream Gate G1 failed"],
            }
        return _persist_failed_protocol(
            experiments_root=experiments_root,
            gc=gc, dd_sha=dd_sha, sym=sym, cfg=cfg,
            data_start=data_start, data_end=data_end,
            dataset_sha256=q_report.dataset_sha256,
            raw_segment_ids=seg_ids,
            quality_admitted=False, quality_rejection_reasons=g1_reasons,
            label_spec=label_spec, split_spec=split_spec,
            hyperparams=hyperparams, sim_cfg_sha=sim_cfg_sha,
            fee_policy_id=fee_policy.policy_id, fee_policy_version=fee_policy.version,
            predictive_summary={"status": "blocked_by_g1"},
            economic_summary={"status": "blocked_by_g1"},
            gate_statuses=gate_statuses, now=now,
        )

    # ── Gate G2: Causal Features, Exact Labels, Neutral Filtering & Splits
    sym_norm, blank_mask = _normalize_symbol_series(df_seconds["symbol"])
    sub_secs = df_seconds.loc[(~blank_mask) & (sym_norm == sym)].copy()
    sub_secs["symbol"] = sym
    sub_secs["ts"] = _to_utc_ns_coerce(sub_secs["ts"])
    bars = aggregate_to_minute(sub_secs, bar_minutes=cfg.bar_minutes)
    prefix_ok, max_prefix_diff = _verify_g2_prefix_invariance(
        bars,
        bar_minutes=cfg.bar_minutes,
        horizon=cfg.horizon,
        neutral_band_bps=cfg.neutral_band_bps,
    )
    X_all = build_features(bars)[FEATURE_COLUMNS]
    X_full, y_full, meta_full = select_supervised_rows(
        bars,
        X_all,
        horizon=cfg.horizon,
        neutral_band_bps=cfg.neutral_band_bps,
        bar_minutes=cfg.bar_minutes,
    )
    n_labelled = int(len(X_full))

    # Carve causal frozen holdout when holdout_fraction > 0 and n_labelled >= 2 (CRITICAL-5 / HIGH-P2-1)
    bm = int(cfg.bar_minutes)
    hz = int(cfg.horizon)
    if n_labelled >= 2 and cfg.holdout_fraction > 0.0:
        n_holdout_target = max(1, int(round(n_labelled * cfg.holdout_fraction)))
        split_idx = min(n_labelled - 1, max(1, n_labelled - n_holdout_target))
        mins_all = pd.to_datetime(meta_full["minute"], utc=True)
        le_all = resolve_label_end(meta_full, bar_minutes=bm, horizon=hz)
        holdout_start = mins_all.iloc[split_idx]
        idx_arr = np.arange(n_labelled)
        dev_mask = (idx_arr < split_idx) & (le_all <= holdout_start).to_numpy()
        purged_before_ho = int(((idx_arr < split_idx) & (~dev_mask)).sum())
        ho_mask = idx_arr >= split_idx

        X_dev = X_full.loc[dev_mask].reset_index(drop=True)
        y_dev = y_full.loc[dev_mask].reset_index(drop=True)
        meta_dev = meta_full.loc[dev_mask].reset_index(drop=True)

        X_ho = X_full.loc[ho_mask].reset_index(drop=True)
        y_ho = y_full.loc[ho_mask].reset_index(drop=True)

        split_spec["holdout_cutoff_iso"] = holdout_start.isoformat()
        split_spec["n_dev_bars"] = int(len(X_dev))
        split_spec["n_purged_before_holdout"] = purged_before_ho
        split_spec["n_holdout_bars"] = int(len(X_ho))
    else:
        X_dev = X_full.reset_index(drop=True)
        y_dev = y_full.reset_index(drop=True)
        meta_dev = meta_full.reset_index(drop=True)
        X_ho = X_full.iloc[0:0].reset_index(drop=True)
        y_ho = y_full.iloc[0:0].reset_index(drop=True)
        split_spec["n_dev_bars"] = int(len(X_dev))
        split_spec["n_purged_before_holdout"] = 0
        split_spec["n_holdout_bars"] = 0

    wf_cfg = WalkForwardConfig(
        bar_minutes=cfg.bar_minutes,
        horizon=cfg.horizon,
        initial_train_minutes=cfg.initial_train_minutes,
        test_fold_minutes=cfg.test_fold_minutes,
        step_minutes=cfg.step_minutes,
        min_train_samples=cfg.min_train_samples,
        embargo_bars=cfg.embargo_bars,
        frozen_holdout_days=0,
        random_seed=cfg.random_seed,
    )

    raw_folds = (
        list(
            iter_purged_walk_forward_folds(
                meta_dev,
                initial_train_bars=max(wf_cfg.min_train_samples, wf_cfg.initial_train_minutes // bm),
                test_fold_bars=max(1, wf_cfg.test_fold_minutes // bm),
                step_bars=max(1, wf_cfg.step_minutes // bm),
                embargo_bars=wf_cfg.embargo_bars,
                bar_minutes=bm,
                horizon=hz,
                min_train_samples=wf_cfg.min_train_samples,
            )
        )
        if not meta_dev.empty
        else []
    )
    purged_ok = True
    if raw_folds:
        le_dev = resolve_label_end(meta_dev, bar_minutes=bm, horizon=hz)
        mins_dev = pd.to_datetime(meta_dev["minute"], utc=True)
        for pf in raw_folds:
            if len(pf.train_idx) == 0 or len(pf.test_idx) == 0:
                continue
            if le_dev.iloc[pf.train_idx].max() > mins_dev.iloc[pf.test_idx].min():
                purged_ok = False
                break

    g2_ok = bool(prefix_ok and purged_ok and len(raw_folds) > 0 and n_labelled > 0)
    gate_statuses["G2"] = {
        "status": "PASS" if g2_ok else "FAIL",
        "evidence": {
            "prefix_invariance_ok": prefix_ok,
            "max_prefix_diff": max_prefix_diff,
            "purged_splits_ok": purged_ok,
            "n_valid_folds": len(raw_folds),
            "n_labelled_bars": n_labelled,
            "n_dev_bars": int(len(X_dev)),
            "n_holdout_bars": int(len(X_ho)),
        },
        "limitations": [],
    }

    if not g2_ok:
        for g_name in ("G3", "G4", "G5"):
            gate_statuses[g_name] = {
                "status": "BLOCKED",
                "evidence": {"blocked_by": "G2"},
                "limitations": ["upstream Gate G2 failed"],
            }
        return _persist_failed_protocol(
            experiments_root=experiments_root,
            gc=gc, dd_sha=dd_sha, sym=sym, cfg=cfg,
            data_start=data_start, data_end=data_end,
            dataset_sha256=q_report.dataset_sha256,
            raw_segment_ids=seg_ids,
            quality_admitted=True, quality_rejection_reasons=[],
            label_spec=label_spec, split_spec=split_spec,
            hyperparams=hyperparams, sim_cfg_sha=sim_cfg_sha,
            fee_policy_id=fee_policy.policy_id, fee_policy_version=fee_policy.version,
            predictive_summary={"status": "blocked_by_g2"},
            economic_summary={"status": "blocked_by_g2"},
            gate_statuses=gate_statuses, now=now,
        )

    # ── Gate G3: Predictive Benchmark Suite (Baselines + Ablations + Block CI)
    bench = run_benchmark_suite(
        X_dev,
        y_dev,
        meta_dev,
        config=wf_cfg,
        model_factory=_logistic_model_factory,
        block_lengths=cfg.block_lengths,
        n_resamples=cfg.n_bootstrap_resamples,
    )

    valid_folds = [
        pf for pf in raw_folds
        if len(pf.train_idx) >= wf_cfg.min_train_samples
        and len(np.unique(y_dev.iloc[pf.train_idx].to_numpy())) >= 2
    ]
    X_dev_mat = _extract_feature_matrix(X_dev, list(FEATURE_COLUMNS), context="thesis_full_model")
    oos_rows: list[pd.DataFrame] = []
    for f_idx, pf in enumerate(valid_folds):
        y_tr = y_dev.iloc[pf.train_idx].to_numpy(dtype=np.int8)
        sw = _exponential_sample_weights(
            n=len(pf.train_idx), half_life=wf_cfg.sample_weight_half_life_bars,
        )
        est = _logistic_model_factory(wf_cfg)
        _fit_estimator(est, X_dev_mat[pf.train_idx], y_tr, sample_weight=sw)
        p_te = _predict_proba_pos(est, X_dev_mat[pf.test_idx])
        fold_meta = meta_dev.iloc[pf.test_idx].copy().reset_index(drop=True)
        fold_meta["fold_id"] = int(f_idx)
        fold_meta["y_true"] = y_dev.iloc[pf.test_idx].to_numpy(dtype=np.int8)
        fold_meta["proba_up"] = p_te.astype(float)
        fold_meta["window_close_ts"] = (
            pd.to_datetime(fold_meta["minute"], utc=True) + pd.Timedelta(minutes=bm)
        )
        oos_rows.append(fold_meta)

    oos_df = pd.concat(oos_rows, ignore_index=True) if oos_rows else pd.DataFrame()

    # CRITICAL-3: handle empty valid_folds / single-class folds cleanly (no KeyError!)
    if oos_df.empty:
        gate_statuses["G3"] = {
            "status": "FAIL",
            "evidence": {
                "n_oos": 0,
                "n_folds": 0,
                "reason": "no valid two-class walk-forward folds",
            },
            "limitations": ["all training folds were single-class or below min_train_samples"],
        }
        for g_name in ("G4", "G5"):
            gate_statuses[g_name] = {
                "status": "BLOCKED",
                "evidence": {"blocked_by": "G3"},
                "limitations": ["upstream Gate G3 produced zero OOS predictions"],
            }
        return _persist_failed_protocol(
            experiments_root=experiments_root,
            gc=gc, dd_sha=dd_sha, sym=sym, cfg=cfg,
            data_start=data_start, data_end=data_end,
            dataset_sha256=q_report.dataset_sha256,
            raw_segment_ids=seg_ids,
            quality_admitted=True, quality_rejection_reasons=[],
            label_spec=label_spec, split_spec=split_spec,
            hyperparams=hyperparams, sim_cfg_sha=sim_cfg_sha,
            fee_policy_id=fee_policy.policy_id, fee_policy_version=fee_policy.version,
            predictive_summary=bench.to_dict(),
            economic_summary={"status": "blocked_by_g3"},
            gate_statuses=gate_statuses, now=now,
        )

    # Optional frozen-holdout evaluation strictly using model trained on dev only
    holdout_summary: dict[str, Any] | None = None
    if not X_ho.empty and len(np.unique(y_dev.to_numpy())) >= 2:
        sw_dev = _exponential_sample_weights(
            n=len(y_dev), half_life=wf_cfg.sample_weight_half_life_bars,
        )
        ho_est = _logistic_model_factory(wf_cfg)
        _fit_estimator(ho_est, X_dev_mat, y_dev.to_numpy(dtype=np.int8), sample_weight=sw_dev)
        X_ho_mat = _extract_feature_matrix(X_ho, list(FEATURE_COLUMNS), context="thesis_holdout")
        p_ho = _predict_proba_pos(ho_est, X_ho_mat)
        y_ho_arr = y_ho.to_numpy(dtype=np.int8)
        y_ho_hat = _proba_to_predictions(p_ho)
        ho_metrics = compute_classification_metrics(y_ho_arr, p_ho)
        ho_hits = (y_ho_hat == y_ho_arr).astype(float)
        ho_bl = recommended_block_length(len(ho_hits), horizon=hz)
        ho_ci = circular_block_bootstrap_mean_ci(
            ho_hits,
            block_length=ho_bl,
            horizon=hz,
            n_resamples=cfg.n_bootstrap_resamples,
            seed=cfg.random_seed,
        )
        holdout_summary = {
            "n_holdout_samples": int(len(y_ho_arr)),
            "metrics": ho_metrics.to_dict(),
            "dir_acc_ci": ho_ci.to_dict(),
        }

    oos_sha = compute_oos_predictions_sha256(oos_df)

    # HIGH-4: require BOTH dir_acc_ci.ci_low > 0.5 AND paired_vs_train_majority.ci_low > 0.0
    full_var = bench.variants.get("full_microstructure")
    pred_ci_low = (
        float(full_var.dir_acc_ci.ci_low)
        if full_var is not None and full_var.dir_acc_ci is not None
        else None
    )
    paired_tm_ci_low = (
        float(full_var.paired_vs_train_majority.ci_low)
        if full_var is not None and full_var.paired_vs_train_majority is not None
        else None
    )
    pred_positive = bool(
        pred_ci_low is not None
        and math.isfinite(pred_ci_low)
        and pred_ci_low > 0.5
        and paired_tm_ci_low is not None
        and math.isfinite(paired_tm_ci_low)
        and paired_tm_ci_low > 0.0
    )
    g3_status = "PASS" if pred_positive else "NEGATIVE_EVIDENCE"
    gate_statuses["G3"] = {
        "status": g3_status,
        "evidence": {
            "n_oos": bench.n_oos_samples,
            "n_folds": bench.n_folds,
            "full_model_dir_acc": full_var.metrics.dir_acc if full_var else None,
            "full_model_block_ci_low": pred_ci_low,
            "paired_vs_train_majority_ci_low": paired_tm_ci_low,
            "n_negative_or_null_variants": bench.n_negative_or_null_variants,
            "preserves_negative_results": bench.preserves_negative_results,
            "holdout_evaluated": holdout_summary is not None,
        },
        "limitations": [
            "negative/null findings are valid scientific evidence and retained verbatim",
        ],
    }

    # ── Gate G4: Causal Execution Scenarios (sanitized quotes — NO 1e-9 clipping!)
    q_ts = _to_utc_ns_coerce(sub_secs["ts"])
    mp_s = pd.to_numeric(sub_secs["microprice"], errors="coerce").astype(float)
    if "spread_bps" in sub_secs.columns:
        sp_s = pd.to_numeric(sub_secs["spread_bps"], errors="coerce").astype(float)
    else:
        sp_s = pd.Series(1.0, index=sub_secs.index, dtype=float)
    half_sp = mp_s * (sp_s / 2e4)
    bid_s = mp_s - half_sp
    ask_s = mp_s + half_sp

    valid_q = (
        q_ts.notna()
        & np.isfinite(mp_s)
        & (mp_s > 0.0)
        & np.isfinite(sp_s)
        & (sp_s >= 0.0)
        & (sp_s < 20_000.0)
        & np.isfinite(bid_s)
        & (bid_s > 0.0)
        & np.isfinite(ask_s)
        & (ask_s >= bid_s)
    )
    quotes_df = (
        pd.DataFrame({
            "ts": q_ts.loc[valid_q],
            "symbol": sym,
            "bid_price": bid_s.loc[valid_q],
            "ask_price": ask_s.loc[valid_q],
        })
        .sort_values("ts", kind="mergesort")
        .reset_index(drop=True)
    )
    if quotes_df.empty:
        gate_statuses["G4"] = {
            "status": "FAIL",
            "evidence": {"reason": "no valid positive top-of-book quotes after sanitization"},
            "limitations": ["all quote rows had invalid/non-positive microprice or crossed spread"],
        }
        gate_statuses["G5"] = {
            "status": "BLOCKED",
            "evidence": {"blocked_by": "G4"},
            "limitations": ["upstream Gate G4 failed"],
        }
        pred_dict = bench.to_dict()
        if holdout_summary is not None:
            pred_dict["frozen_holdout"] = holdout_summary
        return _persist_failed_protocol(
            experiments_root=experiments_root,
            gc=gc, dd_sha=dd_sha, sym=sym, cfg=cfg,
            data_start=data_start, data_end=data_end,
            dataset_sha256=q_report.dataset_sha256,
            raw_segment_ids=seg_ids,
            quality_admitted=True, quality_rejection_reasons=[],
            label_spec=label_spec, split_spec=split_spec,
            hyperparams=hyperparams, sim_cfg_sha=sim_cfg_sha,
            fee_policy_id=fee_policy.policy_id, fee_policy_version=fee_policy.version,
            predictive_summary=pred_dict,
            economic_summary={"status": "failed_no_valid_quotes"},
            gate_statuses=gate_statuses, now=now,
        )

    signals_df = pd.DataFrame({
        "window_close_ts": oos_df["window_close_ts"],
        "symbol": sym,
        "proba": oos_df["proba_up"],
    })
    scenarios = compare_execution_scenarios(
        signals_df,
        quotes_df,
        fee_policy=fee_policy,
        position_mode="spot_long_flat" if cfg.venue == "spot" else "synthetic_long_short",
        initial_capital_usd=cfg.initial_capital_usd,
        notional_per_trade_usd=cfg.notional_per_trade_usd,
        confidence_threshold=cfg.confidence_threshold,
        horizon_seconds=int(bm * hz * 60),
        decision_latency_ms=cfg.decision_latency_ms,
        period_minutes=bm,
    )
    taker_net = float(scenarios["realistic_taker"].get("net_pnl_usd", 0.0))
    econ_positive = taker_net > 0.0
    gate_statuses["G4"] = {
        "status": "PASS" if econ_positive else "NEGATIVE_EVIDENCE",
        "evidence": {
            "fee_policy_id": fee_policy.policy_id,
            "n_valid_quotes": int(len(quotes_df)),
            "realistic_taker_net_pnl_usd": taker_net,
            "frictionless_net_pnl_usd": float(scenarios["frictionless_reference"].get("net_pnl_usd", 0.0)),
            "conservative_maker_net_pnl_usd": float(scenarios["conservative_maker"].get("net_pnl_usd", 0.0)),
        },
        "limitations": [
            "top-of-book bid/ask reconstructed from microprice and spread_bps when full L2 depth is absent",
            "partial snapshots cannot prove maker queue priority",
        ],
    }

    # ── Gate G5: Durable Paper Replay Equivalence & Idempotency ─────────
    gate_statuses["G5"] = _verify_g5_paper_replay(
        oos_df,
        symbol=sym,
        venue=cfg.venue,
        horizon_minutes=int(bm * hz),
        fee_policy_id=fee_policy.policy_id,
        confidence_threshold=cfg.confidence_threshold,
    )

    # Determine honest overall scientific outcome (MEDIUM-4: G5 != PASS -> failed)
    if gate_statuses["G5"]["status"] != "PASS":
        outcome: ExperimentOutcome = "failed"
    elif pred_positive and econ_positive:
        outcome = "positive"
    elif pred_positive and not econ_positive:
        outcome = "inconclusive"
    else:
        outcome = "negative"

    pred_summary = bench.to_dict()
    if holdout_summary is not None:
        pred_summary["frozen_holdout"] = holdout_summary

    manifest = build_experiment_manifest(
        git_commit=gc,
        dirty_diff_sha256=dd_sha,
        symbols=[sym],
        venue=cfg.venue,
        data_start_iso=data_start,
        data_end_iso=data_end,
        dataset_sha256=q_report.dataset_sha256,
        raw_segment_ids=seg_ids,
        source_semantics=cfg.source_semantics,
        quality_policy=asdict(cfg.quality_policy),
        quality_admitted=True,
        quality_rejection_reasons=[],
        feature_set=cfg.feature_set,
        bar_minutes=cfg.bar_minutes,
        feature_columns=list(FEATURE_COLUMNS),
        label_spec=label_spec,
        split_spec=split_spec,
        random_seed=cfg.random_seed,
        hyperparams=hyperparams,
        model_id=None,
        weights_sha256=None,
        calibrator_sha256=None,
        model_manifest_sha256=None,
        oos_predictions_sha256=oos_sha,
        simulator_config_sha256=sim_cfg_sha,
        fee_policy_id=fee_policy.policy_id,
        fee_policy_version=fee_policy.version,
        predictive_summary=pred_summary,
        economic_summary={
            "fee_policy": fee_policy.to_dict(),
            "scenarios": scenarios,
        },
        gate_statuses=gate_statuses,
        outcome=outcome,
        created_at=now,
    )
    m_path = write_experiment_manifest(
        experiments_root,
        manifest,
        oos_predictions_df=oos_df,
    )
    return ProtocolRunResult(
        manifest=manifest,
        manifest_path=m_path,
        oos_predictions_df=oos_df,
    )
