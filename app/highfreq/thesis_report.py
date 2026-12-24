"""Verified Reproducible Thesis Evidence Bundle Renderer (NC-013).

Reads a cryptographically verified NC-012 experiment bundle
(``experiment_manifest.json`` + ``oos_predictions.parquet``) and renders
deterministic, publication-ready artifacts for the NeuCast graduation thesis
(ВКР):

* ``thesis_summary.json`` — strict RFC-7159 machine-readable summary for
  figures and downstream table scripts.
* ``thesis_report.md`` — human-readable evidence report covering Gates G1–G5,
  causal baselines & ablations with circular block-bootstrap CIs, causal
  execution scenarios, durable paper replay equivalence, explicit limitations,
  negative-result disclosure, and cryptographic provenance.
* ``thesis_tables.tex`` — properly escaped LaTeX ``booktabs`` tables ready to
  ``\\input{}`` directly into the thesis manuscript.

Security & Integrity Guarantees
-------------------------------
* **Fail-closed:** ALWAYS validates the source bundle via
  :func:`validate_experiment_manifest` BEFORE reading or rendering. Tampered
  manifests, tampered ``oos_predictions.parquet``, missing artifacts, or
  symlinked paths raise immediately.
* **Non-invasive:** Default output directory is ``<exp_dir>/report`` so the
  immutable manifest root remains untouched and continues passing
  :func:`validate_experiment_manifest`.
* **Anti-cherry-picking:** Positive, negative, inconclusive, and failed
  experiments all render honestly without claiming unverified profitability.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.highfreq.experiment_manifest import (
    ExperimentManifest,
    ExperimentManifestError,
    _has_control_chars,
    _scrub_json,
    _validate_no_symlinks,
    validate_experiment_manifest,
)

THESIS_REPORT_SCHEMA_VERSION: str = "2026-12-24.v1"

_BOOL_TYPES = (bool, np.bool_)
_GATE_ORDER: tuple[str, ...] = ("G1", "G2", "G3", "G4", "G5")
_SCENARIO_ORDER: tuple[str, ...] = (
    "frictionless_reference",
    "realistic_taker",
    "conservative_maker",
)
_VARIANT_PRIORITY: dict[str, int] = {
    "random_uniform": 0,
    "train_majority": 1,
    "last_return_persistence": 2,
    "price_only": 3,
    "price_only_logistic": 4,
    "price_only_gbdt": 5,
    "ofi_only": 6,
    "microstructure_no_ofi": 7,
    "microstructure_without_ofi": 7,
    "full_microstructure": 8,
}
_LATEX_ESCAPE_MAP: dict[str, str] = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "{": r"\{",
    "}": r"\}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}
_LATEX_LABEL_UNSAFE_RE = re.compile(r"[^A-Za-z0-9:_-]+")
_STANDARD_LIMITATIONS: tuple[str, ...] = (
    "Simulation-only research protocol; no live exchange orders or real-money capital were executed.",
    "Partial top-of-book snapshots do not reconstruct full exchange queue priority for maker limit fills.",
    "Negative, inconclusive, and failed experimental outcomes are retained verbatim without cherry-picking.",
)


class ThesisReportError(ValueError):
    """Raised when rendering or writing a thesis report bundle fails validation."""


@dataclass(frozen=True)
class RenderedThesisBundle:
    """Verified paths and cryptographic digest of a rendered thesis bundle."""

    manifest: ExperimentManifest
    summary: dict[str, Any]
    output_dir: Path
    summary_json_path: Path
    markdown_path: Path
    latex_path: Path
    bundle_sha256: str


def _strip_control_chars(value: Any) -> str:
    """Replace newlines, tabs, and ASCII control chars with single spaces."""
    raw = "" if value is None else str(value)
    return "".join(
        " " if (ord(ch) < 32 or ord(ch) == 127) else ch
        for ch in raw
    )


def escape_latex(value: Any) -> str:
    """Single-pass LaTeX metacharacter escaping with control-char/newline sanitization."""
    cleaned = _strip_control_chars(value)
    return "".join(_LATEX_ESCAPE_MAP.get(ch, ch) for ch in cleaned)


def _sanitize_latex_comment(value: Any) -> str:
    return _LATEX_LABEL_UNSAFE_RE.sub("_", _strip_control_chars(value)).strip("_") or "none"


def _sanitize_latex_label(value: Any) -> str:
    cleaned = _LATEX_LABEL_UNSAFE_RE.sub("_", _strip_control_chars(value)).strip("_")
    return cleaned or "unknown"


def _escape_md_cell(value: Any) -> str:
    cleaned = _strip_control_chars(value)
    return cleaned.replace("|", r"\|").replace("`", "'")


def _safe_float(val: Any) -> float | None:
    if isinstance(val, _BOOL_TYPES) or val is None:
        return None
    try:
        v = float(val)
    except (TypeError, ValueError, OverflowError):
        return None
    return v if math.isfinite(v) else None


def _safe_int(val: Any) -> int | None:
    if isinstance(val, _BOOL_TYPES) or val is None:
        return None
    if isinstance(val, (float, np.floating)):
        fv = float(val)
        if not math.isfinite(fv):
            return None
        try:
            return int(fv)
        except (ValueError, OverflowError):
            return None
    try:
        return int(val)
    except (TypeError, ValueError, OverflowError):
        return None


def _fmt_num(val: Any, *, digits: int = 4, pct: bool = False, dash: str = "—") -> str:
    v = _safe_float(val)
    if v is None:
        return dash
    if pct:
        return f"{v * 100.0:.{digits}f}%"
    return f"{v:.{digits}f}"


def _fmt_int(val: Any, *, dash: str = "—") -> str:
    v = _safe_int(val)
    return dash if v is None else f"{v}"


def _honest_verdict_text(outcome: str) -> str:
    if outcome == "positive":
        return (
            "Offline protocol gates passed under the stated fee, spread, and "
            "latency assumptions (simulation-only evidence; does not guarantee "
            "live trading profitability)."
        )
    if outcome == "inconclusive":
        return (
            "Inconclusive economic evidence: directional predictive lift did "
            "not survive realistic taker execution costs; this report does not "
            "claim economic profitability."
        )
    if outcome == "negative":
        return (
            "Negative predictive evidence: out-of-sample directional skill did "
            "not clear causal baseline and block-bootstrap gates; this report "
            "does not claim predictive edge or economic profitability."
        )
    return (
        "Protocol failed an upstream integrity or reliability gate; all "
        "artifacts and failure evidence are retained verbatim for auditability "
        "and this report does not claim predictive or economic validity."
    )


def _validate_target_file(path: Path) -> None:
    if _has_control_chars(str(path)):
        raise ThesisReportError(f"target path contains control characters: {path!r}")
    try:
        _validate_no_symlinks(path)
    except ExperimentManifestError as exc:
        raise ThesisReportError(str(exc)) from exc
    try:
        if path.exists() and path.is_dir():
            raise ThesisReportError(f"target file path is a directory: {path}")
    except OSError as exc:
        raise ThesisReportError(f"failed to inspect target path {path}: {exc}") from exc


def _atomic_write_text(path: Path, text: str) -> None:
    _validate_target_file(path)
    data = text.encode("utf-8")
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(path.parent),
            prefix=f".{path.name}.tmp-",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
        tmp_path = None
    except OSError as exc:
        raise ThesisReportError(f"failed to write {path}: {exc}") from exc
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def build_thesis_summary(manifest: ExperimentManifest) -> dict[str, Any]:
    """Build a deterministic, strict-JSON summary from a verified manifest."""
    if not isinstance(manifest, ExperimentManifest):
        raise ThesisReportError("manifest must be a verified ExperimentManifest instance")

    # Gates in canonical G1..G5 order (+ any extras sorted)
    gates: dict[str, dict[str, Any]] = {}
    raw_gates = manifest.gate_statuses if isinstance(manifest.gate_statuses, dict) else {}
    gate_keys = list(_GATE_ORDER) + sorted(
        str(k) for k in raw_gates.keys() if k not in _GATE_ORDER
    )
    all_limitations: list[str] = []
    seen_lims: set[str] = set()

    def _add_lim(item: Any) -> None:
        if isinstance(item, str):
            clean = _strip_control_chars(item).strip()
            if clean and clean not in seen_lims:
                seen_lims.add(clean)
                all_limitations.append(clean)

    for gk in gate_keys:
        raw_gate = raw_gates.get(gk)
        if not isinstance(raw_gate, dict):
            continue
        raw_lims = raw_gate.get("limitations")
        lims: list[str] = []
        if isinstance(raw_lims, (list, tuple)):
            for x in raw_lims:
                if isinstance(x, str):
                    cx = _strip_control_chars(x).strip()
                    if cx:
                        lims.append(cx)
                        _add_lim(cx)
        raw_ev = raw_gate.get("evidence")
        ev_dict = _scrub_json(raw_ev) if isinstance(raw_ev, dict) else {}
        gates[gk] = {
            "status": _strip_control_chars(raw_gate.get("status", "UNKNOWN")).strip() or "UNKNOWN",
            "evidence": ev_dict,
            "limitations": lims,
        }

    for reason in (manifest.quality_rejection_reasons or ()):
        if isinstance(reason, str):
            _add_lim(f"G1 data quality rejection: {reason}")
    for std_lim in _STANDARD_LIMITATIONS:
        _add_lim(std_lim)

    # Predictive table from benchmark variants
    pred_summary = manifest.predictive_summary if isinstance(manifest.predictive_summary, dict) else {}
    raw_variants = pred_summary.get("variants")
    predictive_table: list[dict[str, Any]] = []
    if isinstance(raw_variants, dict):
        ordered_names = sorted(
            raw_variants.keys(),
            key=lambda name: (_VARIANT_PRIORITY.get(str(name), 99), str(name)),
        )
        for v_name in ordered_names:
            v_data = raw_variants.get(v_name)
            if not isinstance(v_data, dict):
                continue
            metrics = v_data.get("metrics") if isinstance(v_data.get("metrics"), dict) else {}
            ci = v_data.get("dir_acc_ci") if isinstance(v_data.get("dir_acc_ci"), dict) else {}
            paired = (
                v_data.get("paired_vs_train_majority")
                if isinstance(v_data.get("paired_vs_train_majority"), dict)
                else {}
            )
            predictive_table.append({
                "variant": str(v_name),
                "kind": str(v_data.get("kind") or "model"),
                "n_samples": _safe_int(
                    metrics.get("n_covered")
                    if metrics.get("n_covered") is not None
                    else (
                        metrics.get("n_total")
                        if metrics.get("n_total") is not None
                        else metrics.get("n_samples")
                    )
                ),
                "coverage": _safe_float(
                    metrics.get("coverage_rate")
                    if metrics.get("coverage_rate") is not None
                    else metrics.get("coverage")
                ),
                "dir_acc": _safe_float(metrics.get("dir_acc")),
                "balanced_acc": _safe_float(
                    metrics.get("balanced_accuracy")
                    if metrics.get("balanced_accuracy") is not None
                    else metrics.get("balanced_acc")
                ),
                "f1": _safe_float(
                    metrics.get("f1_macro")
                    if metrics.get("f1_macro") is not None
                    else metrics.get("f1")
                ),
                "log_loss": _safe_float(metrics.get("log_loss")),
                "brier_score": _safe_float(metrics.get("brier_score")),
                "ece": _safe_float(metrics.get("ece")),
                "ci_low": _safe_float(ci.get("ci_low")),
                "ci_high": _safe_float(ci.get("ci_high")),
                "ess": _safe_float(
                    ci.get("effective_n")
                    if ci.get("effective_n") is not None
                    else ci.get("effective_sample_size")
                ),
                "paired_lift_mean": _safe_float(
                    paired.get("point_diff")
                    if paired.get("point_diff") is not None
                    else paired.get("mean_diff")
                ),
                "paired_lift_ci_low": _safe_float(paired.get("ci_low")),
                "paired_lift_ci_high": _safe_float(paired.get("ci_high")),
                "paired_lift_p_value": _safe_float(paired.get("p_value_one_sided")),
                "is_negative_or_null": bool(v_data.get("is_negative_or_null", False)),
            })

    frozen_holdout = (
        _scrub_json(pred_summary["frozen_holdout"])
        if isinstance(pred_summary.get("frozen_holdout"), dict)
        else None
    )

    # Economic table from execution scenarios
    econ_summary = manifest.economic_summary if isinstance(manifest.economic_summary, dict) else {}
    raw_scenarios = econ_summary.get("scenarios")
    economic_table: list[dict[str, Any]] = []
    if isinstance(raw_scenarios, dict):
        scen_keys = [k for k in _SCENARIO_ORDER if k in raw_scenarios] + sorted(
            k for k in raw_scenarios.keys() if k not in _SCENARIO_ORDER
        )
        for s_name in scen_keys:
            s_data = raw_scenarios.get(s_name)
            if not isinstance(s_data, dict):
                continue
            n_trades_val = _safe_int(s_data.get("n_trades"))
            n_unfilled_val = _safe_int(s_data.get("n_unfilled_maker"))
            fill_rate_val = _safe_float(s_data.get("fill_rate"))
            if fill_rate_val is None and n_trades_val is not None:
                denom = n_trades_val + (n_unfilled_val or 0)
                if denom > 0:
                    fill_rate_val = float(n_trades_val) / float(denom)

            max_dd_pct = _safe_float(s_data.get("max_drawdown_pct"))
            if max_dd_pct is None:
                dd_frac = _safe_float(s_data.get("max_drawdown_capital_pct"))
                if dd_frac is not None:
                    max_dd_pct = dd_frac * 100.0

            turnover_usd = _safe_float(s_data.get("turnover_usd"))
            if turnover_usd is None:
                t_mult = _safe_float(s_data.get("turnover_multiple"))
                init_cap = _safe_float(s_data.get("initial_capital_usd"))
                if t_mult is not None and init_cap is not None:
                    turnover_usd = t_mult * init_cap

            economic_table.append({
                "scenario": str(s_name),
                "n_trades": n_trades_val,
                "fill_rate": fill_rate_val,
                "gross_pnl_usd": _safe_float(s_data.get("gross_pnl_usd")),
                "total_fees_usd": _safe_float(
                    s_data.get("fees_usd")
                    if s_data.get("fees_usd") is not None
                    else s_data.get("total_fees_usd")
                ),
                "net_pnl_usd": _safe_float(s_data.get("net_pnl_usd")),
                "periodic_sharpe_ann": _safe_float(
                    s_data.get("sharpe_periodic_annualised")
                    if s_data.get("sharpe_periodic_annualised") is not None
                    else s_data.get("periodic_sharpe_ann")
                ),
                "max_drawdown_pct": max_dd_pct,
                "turnover_usd": turnover_usd,
            })

    return _scrub_json({
        "schema_version": THESIS_REPORT_SCHEMA_VERSION,
        "provenance": {
            "experiment_id": manifest.experiment_id,
            "manifest_sha256": manifest.manifest_sha256,
            "git_commit": manifest.git_commit,
            "dirty_diff_sha256": manifest.dirty_diff_sha256,
            "created_at": manifest.created_at,
            "symbols": list(manifest.symbols),
            "venue": manifest.venue,
            "data_start_iso": manifest.data_start_iso,
            "data_end_iso": manifest.data_end_iso,
            "dataset_sha256": manifest.dataset_sha256,
            "raw_segment_ids": list(manifest.raw_segment_ids),
            "source_semantics": manifest.source_semantics,
            "feature_set": manifest.feature_set,
            "bar_minutes": manifest.bar_minutes,
            "feature_schema_sha256": manifest.feature_schema_sha256,
            "config_sha256": manifest.config_sha256,
            "oos_predictions_sha256": manifest.oos_predictions_sha256,
            "simulator_config_sha256": manifest.simulator_config_sha256,
            "fee_policy_id": manifest.fee_policy_id,
            "fee_policy_version": manifest.fee_policy_version,
            "random_seed": manifest.random_seed,
            "library_versions": dict(manifest.library_versions),
        },
        "outcome": {
            "outcome": manifest.outcome,
            "quality_admitted": bool(manifest.quality_admitted),
            "negative_results_retained": bool(manifest.negative_results_retained),
            "is_positive_economic": bool(manifest.outcome == "positive"),
            "honest_verdict": _honest_verdict_text(manifest.outcome),
        },
        "gates": gates,
        "predictive_table": predictive_table,
        "frozen_holdout": frozen_holdout,
        "economic_table": economic_table,
        "limitations": all_limitations,
    })


def render_thesis_markdown(summary: dict[str, Any]) -> str:
    """Render a deterministic Markdown thesis evidence report."""
    prov = summary.get("provenance") if isinstance(summary.get("provenance"), dict) else {}
    out = summary.get("outcome") if isinstance(summary.get("outcome"), dict) else {}
    gates = summary.get("gates") if isinstance(summary.get("gates"), dict) else {}
    pred_rows = summary.get("predictive_table") if isinstance(summary.get("predictive_table"), list) else []
    holdout = summary.get("frozen_holdout")
    econ_rows = summary.get("economic_table") if isinstance(summary.get("economic_table"), list) else []
    lims = summary.get("limitations") if isinstance(summary.get("limitations"), list) else []

    exp_id = _escape_md_cell(prov.get("experiment_id") or "unknown")
    outcome_str = _escape_md_cell(str(out.get("outcome") or "unknown").upper())
    symbols_raw = prov.get("symbols") if isinstance(prov.get("symbols"), (list, tuple)) else []
    symbols_str = _escape_md_cell(", ".join(str(s) for s in symbols_raw) or "N/A")
    venue_str = _escape_md_cell(prov.get("venue") or "N/A")
    fs_str = _escape_md_cell(prov.get("feature_set") or "N/A")
    bm_str = _escape_md_cell(prov.get("bar_minutes") if prov.get("bar_minutes") is not None else "N/A")
    verdict_str = _strip_control_chars(out.get("honest_verdict") or "")

    lines: list[str] = [
        f"# NeuCast HFT Research Protocol Report — `{exp_id}`",
        "",
        f"**Outcome:** `{outcome_str}`  ",
        f"**Symbols / Venue:** `{symbols_str}` (`{venue_str}`)  ",
        f"**Feature Set / Bar Size:** `{fs_str}` / `{bm_str}m`  ",
        f"**Data Window (UTC):** `{_escape_md_cell(prov.get('data_start_iso') or 'N/A')}` → `{_escape_md_cell(prov.get('data_end_iso') or 'N/A')}`  ",
        f"**Negative Results Retained:** `{bool(out.get('negative_results_retained', True))}`",
        "",
        f"> **Verdict:** {verdict_str}",
        "",
        "## 1. Methodology Gates (G1–G5)",
        "",
        "| Gate | Status | Key Evidence |",
        "|------|--------|--------------|",
    ]

    for g_name in _GATE_ORDER:
        g_obj = gates.get(g_name)
        if not isinstance(g_obj, dict):
            continue
        ev = g_obj.get("evidence")
        if isinstance(ev, dict) and ev:
            ev_str = ", ".join(
                f"`{_escape_md_cell(k)}={_escape_md_cell(ev[k])}`"
                for k in sorted(ev.keys())[:5]
            )
        else:
            ev_str = "—"
        status_cell = _escape_md_cell(g_obj.get("status", "UNKNOWN"))
        lines.append(f"| {g_name} | `{status_cell}` | {ev_str} |")

    lines.extend([
        "",
        "## 2. Gate G3 — Out-of-Sample Predictive Evidence (Baselines & Ablations)",
        "",
    ])
    if pred_rows:
        lines.extend([
            "| Variant | N | Dir Acc | 95% Block CI | ESS | Paired Lift vs Majority (95% CI) | Balanced Acc | Log Loss | Brier |",
            "|---------|---:|--------:|-------------|----:|---------------------------------|-------------:|---------:|------:|",
        ])
        for row in pred_rows:
            if not isinstance(row, dict):
                continue
            ci_lo = _safe_float(row.get("ci_low"))
            ci_hi = _safe_float(row.get("ci_high"))
            ci_str = (
                f"[{_fmt_num(ci_lo, digits=4)}, {_fmt_num(ci_hi, digits=4)}]"
                if ci_lo is not None and ci_hi is not None
                else "—"
            )
            pl_mean = _safe_float(row.get("paired_lift_mean"))
            lift_str = (
                f"{_fmt_num(pl_mean, digits=4)} "
                f"[{_fmt_num(row.get('paired_lift_ci_low'), digits=4)}, "
                f"{_fmt_num(row.get('paired_lift_ci_high'), digits=4)}]"
                if pl_mean is not None
                else "—"
            )
            lines.append(
                f"| `{_escape_md_cell(row.get('variant', 'unknown'))}` | {_fmt_int(row.get('n_samples'))} | "
                f"{_fmt_num(row.get('dir_acc'), digits=4)} | {ci_str} | "
                f"{_fmt_num(row.get('ess'), digits=1)} | {lift_str} | "
                f"{_fmt_num(row.get('balanced_acc'), digits=4)} | "
                f"{_fmt_num(row.get('log_loss'), digits=4)} | "
                f"{_fmt_num(row.get('brier_score'), digits=4)} |"
            )
    else:
        lines.append("_No out-of-sample predictive benchmark rows (upstream gate blocked or failed)._")

    if isinstance(holdout, dict):
        hm = holdout.get("metrics") if isinstance(holdout.get("metrics"), dict) else {}
        hci = holdout.get("dir_acc_ci") if isinstance(holdout.get("dir_acc_ci"), dict) else {}
        ho_bal = (
            hm.get("balanced_accuracy")
            if hm.get("balanced_accuracy") is not None
            else hm.get("balanced_acc")
        )
        ho_ess = (
            hci.get("effective_n")
            if hci.get("effective_n") is not None
            else hci.get("effective_sample_size")
        )
        lines.extend([
            "",
            "### Untouched Frozen Holdout Evaluation",
            "",
            f"- **Samples:** `{_fmt_int(holdout.get('n_holdout_samples'))}`",
            f"- **Directional Accuracy:** `{_fmt_num(hm.get('dir_acc'), digits=4)}` "
            f"(95% Block CI: `[{_fmt_num(hci.get('ci_low'), digits=4)}, {_fmt_num(hci.get('ci_high'), digits=4)}]`, "
            f"ESS: `{_fmt_num(ho_ess, digits=1)}`)",
            f"- **Balanced Accuracy / Log Loss / Brier:** "
            f"`{_fmt_num(ho_bal, digits=4)}` / "
            f"`{_fmt_num(hm.get('log_loss'), digits=4)}` / "
            f"`{_fmt_num(hm.get('brier_score'), digits=4)}`",
        ])

    lines.extend([
        "",
        "## 3. Gate G4 — Causal Execution Scenarios",
        "",
        f"Fee Policy: `{_escape_md_cell(prov.get('fee_policy_id') or 'N/A')}` (`{_escape_md_cell(prov.get('fee_policy_version') or 'N/A')}`)",
        "",
    ])
    if econ_rows:
        lines.extend([
            "| Scenario | Trades | Fill Rate | Gross PnL (USD) | Fees (USD) | Net PnL (USD) | Periodic Sharpe (Ann) | Max DD (%) | Turnover (USD) |",
            "|----------|-------:|----------:|----------------:|-----------:|--------------:|----------------------:|-----------:|---------------:|",
        ])
        for row in econ_rows:
            if not isinstance(row, dict):
                continue
            lines.append(
                f"| `{_escape_md_cell(row.get('scenario', 'unknown'))}` | {_fmt_int(row.get('n_trades'))} | "
                f"{_fmt_num(row.get('fill_rate'), digits=2, pct=True)} | "
                f"{_fmt_num(row.get('gross_pnl_usd'), digits=2)} | "
                f"{_fmt_num(row.get('total_fees_usd'), digits=2)} | "
                f"{_fmt_num(row.get('net_pnl_usd'), digits=2)} | "
                f"{_fmt_num(row.get('periodic_sharpe_ann'), digits=3)} | "
                f"{_fmt_num(row.get('max_drawdown_pct'), digits=2)} | "
                f"{_fmt_num(row.get('turnover_usd'), digits=2)} |"
            )
    else:
        lines.append("_No economic execution scenarios evaluated (upstream gate blocked or failed)._")

    lines.extend([
        "",
        "## 4. Explicit Limitations & Negative-Result Disclosure",
        "",
    ])
    for lim in lims:
        lines.append(f"- {_strip_control_chars(lim)}")

    lines.extend([
        "",
        "## 5. Cryptographic Provenance & Reproducibility",
        "",
        "| Field | Value |",
        "|-------|-------|",
        f"| `experiment_id` | `{exp_id}` |",
        f"| `manifest_sha256` | `{_escape_md_cell(prov.get('manifest_sha256') or 'none')}` |",
        f"| `git_commit` | `{_escape_md_cell(prov.get('git_commit') or 'none')}` |",
        f"| `dirty_diff_sha256` | `{_escape_md_cell(prov.get('dirty_diff_sha256') or 'clean')}` |",
        f"| `dataset_sha256` | `{_escape_md_cell(prov.get('dataset_sha256') or 'none')}` |",
        f"| `source_semantics` | `{_escape_md_cell(prov.get('source_semantics') or 'none')}` |",
        f"| `feature_schema_sha256` | `{_escape_md_cell(prov.get('feature_schema_sha256') or 'none')}` |",
        f"| `config_sha256` | `{_escape_md_cell(prov.get('config_sha256') or 'none')}` |",
        f"| `oos_predictions_sha256` | `{_escape_md_cell(prov.get('oos_predictions_sha256') or 'none')}` |",
        f"| `simulator_config_sha256` | `{_escape_md_cell(prov.get('simulator_config_sha256') or 'none')}` |",
        f"| `random_seed` | `{_escape_md_cell(prov.get('random_seed') if prov.get('random_seed') is not None else 'none')}` |",
        f"| `created_at` | `{_escape_md_cell(prov.get('created_at') or 'none')}` |",
        "",
    ])
    return "\n".join(lines)


def render_thesis_latex(summary: dict[str, Any]) -> str:
    """Render properly escaped LaTeX ``booktabs`` tables for direct inclusion in ВКР."""
    prov = summary.get("provenance") if isinstance(summary.get("provenance"), dict) else {}
    out = summary.get("outcome") if isinstance(summary.get("outcome"), dict) else {}
    gates = summary.get("gates") if isinstance(summary.get("gates"), dict) else {}
    pred_rows = summary.get("predictive_table") if isinstance(summary.get("predictive_table"), list) else []
    econ_rows = summary.get("economic_table") if isinstance(summary.get("economic_table"), list) else []

    raw_exp_id = str(prov.get("experiment_id") or "unknown")
    exp_id_tex = escape_latex(raw_exp_id)
    exp_id_label = _sanitize_latex_label(raw_exp_id)
    raw_manifest_sha = str(prov.get("manifest_sha256") or "none")
    raw_dataset_sha = str(prov.get("dataset_sha256") or "none")
    raw_oos_sha = str(prov.get("oos_predictions_sha256") or "none")

    lines: list[str] = [
        "% Auto-generated by NeuCast app/highfreq/thesis_report.py (NC-013)",
        f"% experiment_id: {_sanitize_latex_comment(raw_exp_id)}",
        f"% manifest_sha256: {_sanitize_latex_comment(raw_manifest_sha)}",
        "% Requires \\usepackage{booktabs}",
        "",
        r"\begin{table}[htbp]",
        r"\centering",
        f"\\caption{{Methodology Gate Verification Summary (\\texttt{{{exp_id_tex}}}, outcome: \\texttt{{{escape_latex(out.get('outcome') or 'unknown')}}})}}",
        f"\\label{{tab:gates_{exp_id_label}}}",
        r"\begin{tabular}{ll}",
        r"\toprule",
        r"Gate & Status \\",
        r"\midrule",
    ]
    for g_name in _GATE_ORDER:
        g_obj = gates.get(g_name)
        if not isinstance(g_obj, dict):
            continue
        lines.append(
            f"{escape_latex(g_name)} & \\texttt{{{escape_latex(g_obj.get('status', 'UNKNOWN'))}}} \\\\"
        )
    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ])

    if pred_rows:
        lines.extend([
            r"\begin{table}[htbp]",
            r"\centering",
            f"\\caption{{Out-of-Sample Predictive Benchmark and Feature Ablations (\\texttt{{{exp_id_tex}}})}}",
            f"\\label{{tab:predictive_{exp_id_label}}}",
            r"\begin{tabular}{lrrrrrr}",
            r"\toprule",
            r"Variant & $N$ & Dir.\ Acc. & 95\% Block CI & ESS & Paired Lift & Log Loss \\",
            r"\midrule",
        ])
        for row in pred_rows:
            if not isinstance(row, dict):
                continue
            ci_lo = _safe_float(row.get("ci_low"))
            ci_hi = _safe_float(row.get("ci_high"))
            ci_str = (
                f"[{_fmt_num(ci_lo, digits=4, dash='--')}, "
                f"{_fmt_num(ci_hi, digits=4, dash='--')}]"
                if ci_lo is not None and ci_hi is not None
                else "--"
            )
            lines.append(
                f"\\texttt{{{escape_latex(row.get('variant', 'unknown'))}}} & "
                f"{_fmt_int(row.get('n_samples'), dash='--')} & "
                f"{_fmt_num(row.get('dir_acc'), digits=4, dash='--')} & "
                f"{ci_str} & "
                f"{_fmt_num(row.get('ess'), digits=1, dash='--')} & "
                f"{_fmt_num(row.get('paired_lift_mean'), digits=4, dash='--')} & "
                f"{_fmt_num(row.get('log_loss'), digits=4, dash='--')} \\\\"
            )
        lines.extend([
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ])

    if econ_rows:
        lines.extend([
            r"\begin{table}[htbp]",
            r"\centering",
            f"\\caption{{Causal Execution Scenarios (\\texttt{{{exp_id_tex}}}, fee policy \\texttt{{{escape_latex(prov.get('fee_policy_id') or 'N/A')}}})}}",
            f"\\label{{tab:economic_{exp_id_label}}}",
            r"\begin{tabular}{lrrrrrr}",
            r"\toprule",
            r"Scenario & Trades & Fill Rate & Gross PnL & Fees & Net PnL & Sharpe \\",
            r"\midrule",
        ])
        for row in econ_rows:
            if not isinstance(row, dict):
                continue
            fill_val = _safe_float(row.get("fill_rate"))
            fill_pct = (
                escape_latex(_fmt_num(fill_val, digits=2, pct=True, dash="--"))
                if fill_val is not None
                else "--"
            )
            lines.append(
                f"\\texttt{{{escape_latex(row.get('scenario', 'unknown'))}}} & "
                f"{_fmt_int(row.get('n_trades'), dash='--')} & "
                f"{fill_pct} & "
                f"{_fmt_num(row.get('gross_pnl_usd'), digits=2, dash='--')} & "
                f"{_fmt_num(row.get('total_fees_usd'), digits=2, dash='--')} & "
                f"{_fmt_num(row.get('net_pnl_usd'), digits=2, dash='--')} & "
                f"{_fmt_num(row.get('periodic_sharpe_ann'), digits=3, dash='--')} \\\\"
            )
        lines.extend([
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
        ])

    lines.extend([
        r"\begin{table}[htbp]",
        r"\centering",
        f"\\caption{{Cryptographic Provenance Metadata (\\texttt{{{exp_id_tex}}})}}",
        f"\\label{{tab:provenance_{exp_id_label}}}",
        r"\begin{tabular}{ll}",
        r"\toprule",
        r"Field & Value \\",
        r"\midrule",
        f"Experiment ID & \\texttt{{{exp_id_tex}}} \\\\",
        f"Git Commit & \\texttt{{{escape_latex(prov.get('git_commit') or 'none')}}} \\\\",
        f"Dataset SHA-256 & \\texttt{{{escape_latex(raw_dataset_sha[:16])}...}} \\\\",
        f"Manifest SHA-256 & \\texttt{{{escape_latex(raw_manifest_sha[:16])}...}} \\\\",
        f"OOS Predictions SHA-256 & \\texttt{{{escape_latex(raw_oos_sha[:16])}}} \\\\",
        f"Source Semantics & \\texttt{{{escape_latex(prov.get('source_semantics') or 'none')}}} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ])
    return "\n".join(lines)


def render_thesis_bundle(
    exp_dir: Path,
    *,
    output_dir: Path | None = None,
) -> RenderedThesisBundle:
    """Verify an NC-012 experiment bundle fail-closed and render all thesis artifacts."""
    src_path = Path(exp_dir)
    # Fail-closed cryptographic verification of manifest + OOS parquet FIRST.
    manifest = validate_experiment_manifest(src_path)

    # Normalize manifest file path vs directory path so immutable-root checks
    # can NEVER be bypassed by passing <exp_dir>/experiment_manifest.json.
    try:
        actual_exp_dir = src_path if src_path.is_dir() else src_path.parent
        actual_exp_resolved = actual_exp_dir.resolve()
    except OSError as exc:
        raise ThesisReportError(f"failed to resolve experiment directory {src_path}: {exc}") from exc

    out_dir = Path(output_dir) if output_dir is not None else (actual_exp_dir / "report")
    if _has_control_chars(str(out_dir)):
        raise ThesisReportError(f"output_dir contains control characters: {out_dir!r}")
    try:
        _validate_no_symlinks(out_dir)
    except ExperimentManifestError as exc:
        raise ThesisReportError(str(exc)) from exc

    try:
        if out_dir.exists() and not out_dir.is_dir():
            raise ThesisReportError(f"output_dir exists and is not a directory: {out_dir}")
        if out_dir.resolve() == actual_exp_resolved:
            raise ThesisReportError(
                "output_dir must be separate from immutable experiment root (e.g. exp_dir / 'report')"
            )
    except ThesisReportError:
        raise
    except OSError as exc:
        raise ThesisReportError(f"failed to inspect output_dir {out_dir}: {exc}") from exc

    summary_path = out_dir / "thesis_summary.json"
    markdown_path = out_dir / "thesis_report.md"
    latex_path = out_dir / "thesis_tables.tex"

    # Pre-validate ALL target file paths BEFORE creating or modifying anything
    # so a symlink or colliding directory at file #3 never leaves partial files.
    for target in (summary_path, markdown_path, latex_path):
        _validate_target_file(target)

    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise ThesisReportError(f"failed to create output_dir {out_dir}: {exc}") from exc

    summary = build_thesis_summary(manifest)
    summary_json_text = json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
    markdown_text = render_thesis_markdown(summary)
    latex_text = render_thesis_latex(summary)

    _atomic_write_text(summary_path, summary_json_text)
    _atomic_write_text(markdown_path, markdown_text)
    _atomic_write_text(latex_path, latex_text)

    h = hashlib.sha256()
    for name, body in (
        ("thesis_summary.json", summary_json_text),
        ("thesis_report.md", markdown_text),
        ("thesis_tables.tex", latex_text),
    ):
        nb = name.encode("utf-8")
        bb = body.encode("utf-8")
        h.update(len(nb).to_bytes(4, "big") + nb + len(bb).to_bytes(8, "big") + bb)

    return RenderedThesisBundle(
        manifest=manifest,
        summary=summary,
        output_dir=out_dir,
        summary_json_path=summary_path,
        markdown_path=markdown_path,
        latex_path=latex_path,
        bundle_sha256=h.hexdigest(),
    )
