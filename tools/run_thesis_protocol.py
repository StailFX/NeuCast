"""Offline CLI for the NeuCast G1–G5 Thesis Research Protocol & Report Bundle (NC-013).

Strictly offline: reads only local Parquet/CSV datasets and local experiment
directories; makes zero database, network, or S3 connections.

Usage
-----
Run full G1–G5 protocol + manifest verification + thesis report bundle::

    python3 -m tools.run_thesis_protocol \\
        --input data/btcusdt_1s.parquet \\
        --output-dir artifacts/experiments \\
        --symbol BTCUSDT --json

Verify an existing NC-012 experiment directory fail-closed::

    python3 -m tools.run_thesis_protocol --verify-only artifacts/experiments/exp_... --json

Render Markdown / LaTeX / JSON thesis tables from an existing verified bundle::

    python3 -m tools.run_thesis_protocol --render-only artifacts/experiments/exp_... --json
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from app.highfreq.data_quality import LIVE_ORDERBOOK_SOURCE_SEMANTICS
from app.highfreq.experiment_manifest import (
    ExperimentManifestError,
    _validate_no_symlinks,
    validate_experiment_manifest,
)
from app.highfreq.thesis_protocol_runner import (
    ThesisProtocolConfig,
    run_thesis_protocol,
)
from app.highfreq.thesis_report import ThesisReportError, render_thesis_bundle

logger = logging.getLogger(__name__)


def _load_local_table(path: Path) -> pd.DataFrame:
    _validate_no_symlinks(path)
    if not path.exists() or not path.is_file():
        raise ValueError(f"input dataset does not exist or is not a file: {path}")
    suffix = path.suffix.lower()
    if suffix in (".parquet", ".pq"):
        return pd.read_parquet(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    raise ValueError(
        f"unsupported input file format {suffix!r}; expected .parquet, .pq, or .csv"
    )


def _emit(payload: dict[str, Any], *, as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False))  # noqa: T201
    else:
        for k, v in payload.items():
            print(f"{k}: {v}")  # noqa: T201


_VALID_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})


def _parse_block_lengths(raw: str) -> tuple[int, ...]:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("block-lengths must contain at least one positive integer")
    raw_parts = raw.split(",")
    parts: list[int] = []
    for tok in raw_parts:
        s = tok.strip()
        if not s:
            raise ValueError(f"empty token in --block-lengths: {raw!r}")
        parts.append(int(s))
    return tuple(parts)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--input",
        type=Path,
        help="Path to local 1-second Parquet/CSV dataset to run G1–G5 protocol on",
    )
    mode.add_argument(
        "--verify-only",
        type=Path,
        help="Cryptographically verify an existing NC-012 experiment directory",
    )
    mode.add_argument(
        "--render-only",
        type=Path,
        help="Verify and render thesis_report.md + thesis_tables.tex + thesis_summary.json",
    )

    p.add_argument("--output-dir", type=Path, default=Path("artifacts/experiments"))
    p.add_argument("--report-dir", type=Path, default=None)
    p.add_argument("--symbol", default="BTCUSDT")
    p.add_argument("--venue", choices=("spot", "futures"), default="spot")
    p.add_argument("--source-semantics", default=LIVE_ORDERBOOK_SOURCE_SEMANTICS)
    p.add_argument("--serve-source-semantics", default=LIVE_ORDERBOOK_SOURCE_SEMANTICS)
    p.add_argument("--bar-minutes", type=int, default=1)
    p.add_argument("--horizon", type=int, default=1)
    p.add_argument("--neutral-band-bps", type=float, default=2.0)
    p.add_argument("--initial-train-minutes", type=int, default=120)
    p.add_argument("--test-fold-minutes", type=int, default=30)
    p.add_argument("--step-minutes", type=int, default=30)
    p.add_argument("--min-train-samples", type=int, default=60)
    p.add_argument("--embargo-bars", type=int, default=1)
    p.add_argument("--holdout-fraction", type=float, default=0.2)
    p.add_argument("--n-bootstrap-resamples", type=int, default=200)
    p.add_argument("--block-lengths", default="1,5,15")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--fee-policy-id", default=None)
    p.add_argument("--confidence-threshold", type=float, default=0.55)
    p.add_argument("--decision-latency-ms", type=int, default=250)
    p.add_argument("--no-render-report", action="store_true")
    p.add_argument("--json", action="store_true", dest="as_json")
    p.add_argument("--log-level", default="WARNING")
    args = p.parse_args(argv)

    log_level = str(args.log_level).strip().upper()
    if log_level not in _VALID_LOG_LEVELS:
        _emit(
            {
                "ok": False,
                "error": f"invalid --log-level {args.log_level!r}; expected one of {sorted(_VALID_LOG_LEVELS)}",
            },
            as_json=args.as_json,
        )
        return 2

    logging.basicConfig(
        level=log_level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stderr,
    )

    if args.verify_only is not None:
        try:
            manifest = validate_experiment_manifest(args.verify_only)
        except (ExperimentManifestError, ValueError, OSError) as exc:
            _emit(
                {
                    "valid": False,
                    "experiment_dir": str(args.verify_only),
                    "error": str(exc),
                },
                as_json=args.as_json,
            )
            return 2
        _emit(
            {
                "valid": True,
                "experiment_id": manifest.experiment_id,
                "outcome": manifest.outcome,
                "manifest_sha256": manifest.manifest_sha256,
                "experiment_dir": str(args.verify_only),
            },
            as_json=args.as_json,
        )
        return 0

    if args.render_only is not None:
        try:
            rendered = render_thesis_bundle(
                args.render_only, output_dir=args.report_dir,
            )
        except (ExperimentManifestError, ThesisReportError, ValueError, OSError) as exc:
            _emit(
                {
                    "ok": False,
                    "experiment_dir": str(args.render_only),
                    "error": str(exc),
                },
                as_json=args.as_json,
            )
            return 2
        _emit(
            {
                "ok": True,
                "experiment_id": rendered.manifest.experiment_id,
                "outcome": rendered.manifest.outcome,
                "report_dir": str(rendered.output_dir),
                "summary_json_path": str(rendered.summary_json_path),
                "markdown_path": str(rendered.markdown_path),
                "latex_path": str(rendered.latex_path),
                "bundle_sha256": rendered.bundle_sha256,
            },
            as_json=args.as_json,
        )
        return 0

    # Full offline run mode
    try:
        df_secs = _load_local_table(args.input)
        cfg = ThesisProtocolConfig(
            symbol=args.symbol,
            venue=args.venue,
            source_semantics=args.source_semantics,
            serve_source_semantics=args.serve_source_semantics,
            bar_minutes=args.bar_minutes,
            horizon=args.horizon,
            neutral_band_bps=args.neutral_band_bps,
            initial_train_minutes=args.initial_train_minutes,
            test_fold_minutes=args.test_fold_minutes,
            step_minutes=args.step_minutes,
            min_train_samples=args.min_train_samples,
            embargo_bars=args.embargo_bars,
            holdout_fraction=args.holdout_fraction,
            n_bootstrap_resamples=args.n_bootstrap_resamples,
            block_lengths=_parse_block_lengths(args.block_lengths),
            random_seed=args.seed,
            fee_policy_id=args.fee_policy_id,
            confidence_threshold=args.confidence_threshold,
            decision_latency_ms=args.decision_latency_ms,
        )
        res = run_thesis_protocol(
            df_secs,
            experiments_root=args.output_dir,
            config=cfg,
        )
        exp_dir = res.manifest_path.parent
        # Re-verify written bundle fail-closed before reporting success.
        validate_experiment_manifest(exp_dir)
        payload: dict[str, Any] = {
            "ok": True,
            "experiment_id": res.manifest.experiment_id,
            "outcome": res.manifest.outcome,
            "experiment_dir": str(exp_dir),
            "manifest_path": str(res.manifest_path),
            "manifest_sha256": res.manifest.manifest_sha256,
            "gates": {
                k: v.get("status")
                for k, v in res.manifest.gate_statuses.items()
                if isinstance(v, dict)
            },
        }
        if not args.no_render_report:
            rendered = render_thesis_bundle(exp_dir, output_dir=args.report_dir)
            payload.update({
                "report_dir": str(rendered.output_dir),
                "summary_json_path": str(rendered.summary_json_path),
                "markdown_path": str(rendered.markdown_path),
                "latex_path": str(rendered.latex_path),
                "report_bundle_sha256": rendered.bundle_sha256,
            })
        _emit(payload, as_json=args.as_json)
        return 0
    except (ExperimentManifestError, ThesisReportError, ValueError, OSError) as exc:
        _emit(
            {
                "ok": False,
                "error": str(exc),
            },
            as_json=args.as_json,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
