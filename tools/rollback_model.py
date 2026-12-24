"""Rollback a production model to an immutable NC-007 bundle or legacy archive snapshot.

Usage
-----

List available models (auto-detects NC-007 ``.active.json`` bundles, else legacy archive)::

    python3 -m tools.rollback_model --symbol BTCUSDT --list

Rollback an NC-007 immutable bundle atomically::

    python3 -m tools.rollback_model --symbol BTCUSDT \\
        --model-id mdl_0123456789abcdef --yes

Rollback a legacy flat-file snapshot (only when no ``.active.json`` pointer exists)::

    python3 -m tools.rollback_model --symbol BTCUSDT \\
        --ts 20260503T040000Z --yes

Production safety
-----------------
* When ``<stem>.active.json`` is present, ``LivePredictor`` operates strictly in
  NC-007 bundle mode and ignores legacy flat ``.cbm`` files. Therefore, legacy
  ``--ts`` / ``--mode legacy`` rollback fails closed (exit code 2) whenever an
  active bundle pointer exists so operators cannot silently leave a broken
  bundle active.
* Bundle rollback validates SHA-256 checksums, schema hashes, and manifest
  integrity before atomically swapping ``<stem>.active.json``.
"""
from __future__ import annotations

import argparse
import logging
import math
import os
import re
import sys
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_SAFE_SYMBOL_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._-]{0,31}\Z")


def _validate_symbol(symbol: str) -> str:
    if (
        not isinstance(symbol, str)
        or any(ord(ch) < 32 or ord(ch) == 127 for ch in symbol)
        or symbol != symbol.strip()
        or ".." in symbol
        or "/" in symbol
        or "\\" in symbol
        or not _SAFE_SYMBOL_RE.match(symbol)
    ):
        raise ValueError(f"invalid symbol identifier: {symbol!r}")
    return symbol.upper()


def _weights_path_for(symbol: str, *, root: Path, bar_minutes: int) -> Path:
    """Mirror predictor.weights_path_for_symbol convention with path containment check."""
    clean_sym = _validate_symbol(symbol)
    if isinstance(bar_minutes, bool) or not isinstance(bar_minutes, int) or bar_minutes < 1:
        raise ValueError(f"bar_minutes must be a positive integer, got {bar_minutes!r}")
    weights_dir = root / "weights" / "highfreq"
    candidate = weights_dir / f"{clean_sym.lower()}_{bar_minutes}m.cbm"
    if not candidate.resolve().is_relative_to(weights_dir.resolve()):
        raise ValueError(f"weights path escapes weights directory: {candidate}")
    return candidate


def _extract_bundle_ci_low(bundle_entry: dict[str, Any]) -> str:
    """Read finite ``dir_acc_ci_low`` from a validated bundle's metrics."""
    if not bundle_entry.get("valid"):
        return "N/A"
    raw_ci = bundle_entry.get("dir_acc_ci_low")
    if raw_ci is None:
        bundle_dir_str = bundle_entry.get("bundle_dir")
        if isinstance(bundle_dir_str, str) and bundle_dir_str:
            from app.highfreq.model_manifest import BundleValidationError, validate_bundle
            try:
                vb = validate_bundle(Path(bundle_dir_str))
                raw_ci = vb.metrics.get("dir_acc_ci_low")
            except (BundleValidationError, OSError, ValueError):
                raw_ci = None
    if isinstance(raw_ci, bool) or raw_ci is None:
        return "N/A"
    try:
        v = float(raw_ci)
    except (TypeError, ValueError, OverflowError):
        return "N/A"
    return f"{v:.4f}" if math.isfinite(v) else "N/A"


def _run_bundle_mode(
    args: argparse.Namespace,
    weights_path: Path,
) -> int:
    from app.highfreq.model_archive import rollback_to_bundle
    from app.highfreq.model_manifest import (
        BundleValidationError,
        list_bundles,
        resolve_active_bundle,
    )

    try:
        bundles = list_bundles(weights_path)
    except (BundleValidationError, OSError, ValueError) as exc:
        logger.error("failed to list bundles for %s: %s", weights_path, exc)
        return 2

    if not bundles:
        logger.error("no immutable bundles found for %s", weights_path)
        return 1

    active_id: str | None = None
    try:
        active = resolve_active_bundle(weights_path)
        if active is not None:
            active_id = active.manifest.model_id
    except (BundleValidationError, OSError) as exc:
        logger.warning("active pointer currently invalid: %s", exc)

    print(f"Available NC-007 immutable bundles for {args.symbol} ({weights_path.name}):")  # noqa: T201
    for i, b in enumerate(bundles, start=1):
        mid = str(b.get("model_id", ""))
        marker = "*" if active_id is not None and mid == active_id else " "
        valid_str = "VALID" if b.get("valid") else "INVALID"
        fs = b.get("feature_set") or "?"
        ci_str = _extract_bundle_ci_low(b)
        created = b.get("created_at") or "?"
        print(  # noqa: T201
            f"  [{i}]{marker} {mid}  status={valid_str}  feature_set={fs}  "
            f"ci_low={ci_str}  created={created}"
        )

    if args.list:
        return 0

    if args.model_id is not None:
        target_id = args.model_id.strip()
    else:
        try:
            choice = input("\nRollback to bundle # (enter to abort): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\naborted")  # noqa: T201
            return 1
        if not choice:
            print("aborted")  # noqa: T201
            return 1
        try:
            idx = int(choice) - 1
            if idx < 0:
                raise IndexError("negative index")
            target_id = str(bundles[idx]["model_id"])
        except (ValueError, IndexError):
            logger.error("invalid choice %r", choice)
            return 2

    if not args.yes:
        try:
            confirm = input(
                f"Atomically switch {args.symbol} active bundle to {target_id}? [y/N]: "
            ).strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\naborted")  # noqa: T201
            return 1
        if confirm not in ("y", "yes"):
            print("aborted")  # noqa: T201
            return 1

    try:
        result = rollback_to_bundle(weights_path, target_id)
    except (BundleValidationError, FileNotFoundError, ValueError, OSError) as exc:
        logger.error("bundle rollback failed (fail-closed): %s", exc)
        return 2

    print("\n✓ Atomic bundle rollback complete:")  # noqa: T201
    for k, v in result.items():
        print(f"   {k}: {v}")  # noqa: T201
    print("\nLivePredictor / paper-trader will pick up the updated .active.json automatically.")  # noqa: T201
    return 0


def _run_legacy_mode(
    args: argparse.Namespace,
    weights_path: Path,
) -> int:
    from app.highfreq.model_archive import list_snapshots, rollback_to
    from app.highfreq.model_manifest import active_pointer_path_for

    ptr_path = active_pointer_path_for(weights_path)
    if ptr_path.exists() or ptr_path.is_symlink():
        logger.error(
            "refusing legacy flat-file rollback while NC-007 active pointer exists at %s; "
            "LivePredictor ignores flat .cbm files in bundle mode. Use --model-id / --mode bundle instead.",
            ptr_path,
        )
        return 2

    try:
        snapshots = list_snapshots(weights_path)
    except OSError as exc:
        logger.error("failed to list snapshots for %s: %s", weights_path, exc)
        return 2

    if not snapshots:
        logger.error("no snapshots in archive for %s", weights_path)
        return 1

    print(f"Available legacy snapshots for {args.symbol} ({weights_path.name}):")  # noqa: T201
    for i, snap in enumerate(snapshots, start=1):
        size_kb = snap["size_bytes"] / 1024
        has_metrics = "✓" if snap["metrics_path"] else " "
        has_cal = "✓" if snap["calibrator_path"] else " "
        print(  # noqa: T201
            f"  [{i}] {snap['ts_iso']}  cbm={size_kb:.1f}KB  "
            f"metrics={has_metrics}  calibrator={has_cal}"
        )

    if args.list:
        return 0

    if args.ts is not None:
        target_ts = args.ts
    else:
        try:
            choice = input("\nRollback to snapshot # (enter to abort): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\naborted")  # noqa: T201
            return 1
        if not choice:
            print("aborted")  # noqa: T201
            return 1
        try:
            idx = int(choice) - 1
            if idx < 0:
                raise IndexError("negative index")
            target_ts = snapshots[idx]["ts_iso"]
        except (ValueError, IndexError):
            logger.error("invalid choice %r", choice)
            return 2

    if not args.yes:
        try:
            confirm = input(
                f"Rollback {args.symbol} to {target_ts}? "
                f"(current weights will be archived first) [y/N]: "
            ).strip().lower()
        except (EOFError, KeyboardInterrupt):
            print("\naborted")  # noqa: T201
            return 1
        if confirm not in ("y", "yes"):
            print("aborted")  # noqa: T201
            return 1

    try:
        result = rollback_to(weights_path, target_ts)
    except (FileNotFoundError, ValueError, OSError) as exc:
        logger.error("rollback failed: %s", exc)
        return 2

    print("\n✓ Rollback complete:")  # noqa: T201
    for k, v in result.items():
        print(f"   {k}: {v}")  # noqa: T201
    print("\nPaper-trader will pick up the change within 60 seconds.")  # noqa: T201
    print("Verify with:")  # noqa: T201
    print(f"  curl https://neucast.ru/api/highfreq/forecast?symbol={args.symbol}")  # noqa: T201
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--symbol", required=True, help="trading pair (e.g. BTCUSDT)")
    p.add_argument("--bar-minutes", type=int, default=1)
    p.add_argument(
        "--root",
        default=os.getenv("NEUCAST_ROOT", "/opt/neucast"),
        help="repo root containing weights/highfreq/",
    )
    p.add_argument(
        "--mode",
        choices=("auto", "bundle", "legacy"),
        default="auto",
        help="rollback storage mode (default auto: uses NC-007 bundle mode if present)",
    )
    p.add_argument("--list", action="store_true", help="just print available versions and exit")
    p.add_argument(
        "--model-id",
        default=None,
        help="NC-007 immutable bundle model_id to promote atomically",
    )
    p.add_argument(
        "--ts",
        default=None,
        help="legacy snapshot timestamp to roll back to (YYYYMMDDTHHMMSSZ)",
    )
    p.add_argument("--yes", "-y", action="store_true", help="skip interactive confirmation")
    p.add_argument("--log-level", default=os.getenv("LOG_LEVEL", "INFO"))
    args = p.parse_args(argv)

    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stdout,
    )

    if args.model_id is not None and args.ts is not None:
        logger.error("--model-id and --ts are mutually exclusive")
        return 2
    if args.mode == "legacy" and args.model_id is not None:
        logger.error("--mode legacy is incompatible with --model-id")
        return 2
    if args.mode == "bundle" and args.ts is not None:
        logger.error("--mode bundle is incompatible with --ts")
        return 2

    try:
        weights_path = _weights_path_for(
            args.symbol, root=Path(args.root), bar_minutes=args.bar_minutes,
        )
    except (ValueError, OSError) as exc:
        logger.error("invalid arguments: %s", exc)
        return 2

    from app.highfreq.model_manifest import (
        BundleValidationError,
        active_pointer_path_for,
        list_bundles,
    )

    ptr_path = active_pointer_path_for(weights_path)
    ptr_exists = ptr_path.exists() or ptr_path.is_symlink()

    if args.mode == "bundle" or args.model_id is not None:
        return _run_bundle_mode(args, weights_path)
    if args.mode == "legacy" or args.ts is not None:
        return _run_legacy_mode(args, weights_path)

    # auto mode: prefer NC-007 immutable bundles whenever active pointer or bundles exist
    try:
        has_bundles = bool(list_bundles(weights_path))
    except (BundleValidationError, OSError, ValueError):
        has_bundles = False
    if ptr_exists or has_bundles:
        return _run_bundle_mode(args, weights_path)
    return _run_legacy_mode(args, weights_path)


if __name__ == "__main__":
    raise SystemExit(main())
