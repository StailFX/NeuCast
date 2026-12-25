"""Compare 5 trading strategies on the model's OOS predictions.

Same predictions, five decision rules:

1. **buy_hold** — baseline; always long, no trades.
2. **sign** — long if pred_ret > 0, short if < 0, no sizing.
3. **threshold** — long if pred_ret > θ, short if < -θ, else flat.
4. **kelly** — position size = quarter-Kelly on pred_ret rolling stats
   (clipped to ±50%), reuses ``app.prediction._kelly_fraction``.
5. **conformal_gated** — long only when ``pred + q05 > 0`` (i.e. the
   conformal lower bound is positive); flat otherwise. Pessimistic
   regime — only trades when the model is confident the price will go
   up. q05 / q95 are recomputed locally on the first half of the test
   fold (honest split, same methodology as calibration_check).

Metrics
-------

Per strategy and per ticker:
  total_return (%), annualized_return (%), sharpe, sortino, max_drawdown (%),
  calmar, win_rate (%), n_trades, turnover (avg position size).

Aggregated by class with bootstrap CI on Sharpe (n=2000).

Costs
=====

Commission 0.05% + slippage 0.02% per side. Costs only on direction
changes (no daily churn). All strategies pay the same costs so
comparison is honest.

Run
===

::

    python -m tools.strategy_comparison \\
        --since-days 1500 --days-ahead 30 \\
        --out docs/diploma/experiments/strategy_comparison.json
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from tools.run_extended_experiments import TICKERS

logger = logging.getLogger("strategy_comparison")


COMMISSION_PCT = 0.0005     # 5 bps
SLIPPAGE_PCT = 0.0002        # 2 bps
ONE_WAY_COST = COMMISSION_PCT + SLIPPAGE_PCT


# ─── Strategy decision rules ──────────────────────────────────────


def _strat_buy_hold(pred_returns: np.ndarray, *args) -> np.ndarray:
    """Position +1 always."""
    return np.ones(len(pred_returns), dtype=np.float64)


def _strat_sign(pred_returns: np.ndarray, *args) -> np.ndarray:
    return np.sign(pred_returns).astype(np.float64)


def _strat_threshold(pred_returns: np.ndarray, threshold: float = 0.005,
                     *args) -> np.ndarray:
    pos = np.where(pred_returns > threshold, 1.0,
                   np.where(pred_returns < -threshold, -1.0, 0.0))
    return pos


def _strat_kelly(pred_returns: np.ndarray, *args) -> np.ndarray:
    """Quarter-Kelly sizing, clipped to ±50% (mirrors prediction.py)."""
    from app.prediction import _kelly_fraction
    sizes = _kelly_fraction(pred_returns)
    return np.sign(pred_returns) * sizes


def _strat_conformal_gated(pred_returns: np.ndarray, q05: float, q95: float,
                           *args) -> np.ndarray:
    """Long only when conformal lower bound is positive; short only when
    upper bound is negative; flat otherwise."""
    pos = np.where(pred_returns + q05 > 0, 1.0,
                   np.where(pred_returns + q95 < 0, -1.0, 0.0))
    return pos


STRATEGIES = {
    "buy_hold":         _strat_buy_hold,
    "sign":             _strat_sign,
    "threshold":        _strat_threshold,
    "kelly":            _strat_kelly,
    "conformal_gated":  _strat_conformal_gated,
}


# ─── Simple backtest engine ───────────────────────────────────────


def _backtest(positions: np.ndarray, actual_returns: np.ndarray,
              initial_capital: float = 10000.0) -> dict:
    """Apply positions[t] over actual_returns[t], pay one-way cost
    only on position change."""
    n = len(positions)
    if n < 2:
        return {"n": 0}

    equity = np.zeros(n + 1)
    equity[0] = initial_capital
    pos_prev = 0.0
    n_trades = 0
    wins = 0
    losses = 0
    total_costs = 0.0

    for t in range(n):
        # Direction change → pay one-way cost on |Δposition|.
        delta_pos = abs(positions[t] - pos_prev)
        if delta_pos > 1e-9:
            cost = ONE_WAY_COST * delta_pos * equity[t]
            equity[t] -= cost
            total_costs += cost
            n_trades += 1
        # Apply return.
        pnl = positions[t] * actual_returns[t] * equity[t]
        equity[t + 1] = equity[t] + pnl
        if positions[t] != 0:
            if pnl > 0:
                wins += 1
            else:
                losses += 1
        pos_prev = positions[t]

    eq = equity[1:]
    daily_returns = np.diff(equity) / equity[:-1]

    total_return = float((eq[-1] / initial_capital - 1.0) * 100.0)
    ann_factor = 252.0 / max(n - 1, 1)
    ann_return = total_return * ann_factor
    sharpe = (float(daily_returns.mean() / daily_returns.std()) * np.sqrt(252.0)
              if daily_returns.std() > 1e-12 else 0.0)
    downside = daily_returns[daily_returns < 0]
    sortino = (float(daily_returns.mean() / downside.std()) * np.sqrt(252.0)
               if len(downside) > 1 and downside.std() > 1e-12 else 0.0)
    peak = np.maximum.accumulate(eq)
    drawdowns = (eq - peak) / peak
    max_dd = float(drawdowns.min() * 100.0)
    calmar = abs(ann_return / max_dd) if max_dd != 0 else 0.0

    return {
        "n": int(n),
        "total_return": round(total_return, 2),
        "ann_return": round(ann_return, 2),
        "sharpe": round(sharpe, 3),
        "sortino": round(sortino, 3),
        "max_drawdown": round(max_dd, 2),
        "calmar": round(calmar, 2),
        "n_trades": int(n_trades),
        "wins": int(wins),
        "losses": int(losses),
        "win_rate": (round(wins / (wins + losses) * 100, 1)
                     if (wins + losses) > 0 else 0.0),
        "turnover_mean": round(float(np.mean(np.abs(positions))), 3),
        "total_costs_pct": round(total_costs / initial_capital * 100, 2),
        "final_equity": round(float(eq[-1]), 2),
    }


# ─── Per-ticker ──────────────────────────────────────────────────


def _run_ticker(ticker, asset, asset_class, start_date, end_date, days_ahead):
    from app.prediction import fetch_and_preprocess, run_prediction

    t0 = time.monotonic()
    out = {"ticker": ticker, "asset": asset, "asset_class": asset_class}
    try:
        df = fetch_and_preprocess(ticker, start_date, end_date)
        if df is None or len(df) < 200:
            return {**out, "ok": False, "reason": "no_data"}
        res = run_prediction(
            df, days_ahead=int(days_ahead),
            sentiment_score=0.0, use_foundation=False,
        )
    except Exception as exc:
        return {**out, "ok": False, "reason": str(exc)}

    y_act = np.asarray(res["y_act"], dtype=np.float64)
    y_pred = np.asarray(res["y_pred"], dtype=np.float64)
    train_size = int(res["train_size"])

    # Test fold prices + actual returns.
    y_act_test = y_act[train_size:]
    y_pred_test = y_pred[train_size:]
    L = min(len(y_act_test), len(y_pred_test))
    y_act_test = y_act_test[:L]
    y_pred_test = y_pred_test[:L]
    if L < 30:
        return {**out, "ok": False, "reason": f"test_fold_too_small ({L})"}

    # Get predicted log-returns on test fold if available; else derive from prices.
    pmrt = res.get("per_model_returns_test") or {}
    if pmrt:
        # Use ensemble's predicted returns directly (sum of weighted models = ensemble price)
        # Reconstruct ensemble returns from y_pred / prev_actual.
        pass
    # Recompute pred log-returns from pred_prices (the canonical signal the
    # backtest engine in prediction.py also uses).
    pred_log_returns = np.log(y_pred_test / np.concatenate(
        [[y_act_test[0]], y_pred_test[:-1]]
    ))
    actual_log_returns = np.log(y_act_test / np.concatenate(
        [[y_act_test[0]], y_act_test[:-1]]
    ))
    actual_simple_returns = np.exp(actual_log_returns) - 1.0

    # Conformal calibration on early half of test fold.
    split = L // 2
    resid_early = (
        np.log(y_act_test[:split]) - np.log(y_pred_test[:split])
    )
    q05 = float(np.quantile(resid_early, 0.05))
    q95 = float(np.quantile(resid_early, 0.95))

    # Run each strategy on the LATE half (honest evaluation).
    late_pred = pred_log_returns[split:]
    late_actual = actual_simple_returns[split:]
    strats: dict = {}
    for name, fn in STRATEGIES.items():
        positions = fn(late_pred, q05, q95)
        strats[name] = _backtest(positions, late_actual)

    out.update({
        "ok": True,
        "n_test": int(L),
        "n_evaluated": int(L - split),
        "q05": round(q05, 4),
        "q95": round(q95, 4),
        "strategies": strats,
        "elapsed_seconds": round(time.monotonic() - t0, 1),
    })
    return out


# ─── Class aggregation with bootstrap CI on Sharpe ────────────────


def _class_aggregate(rows):
    by_class: dict = {}
    for r in rows:
        if not r.get("ok"):
            continue
        by_class.setdefault(r["asset_class"], []).append(r)

    out: dict = {}
    rng = np.random.default_rng(seed=77)
    for cls, rs in sorted(by_class.items()):
        out[cls] = {"n_tickers": len(rs), "strategies": {}}
        for name in STRATEGIES:
            sharpes = np.array([
                r["strategies"][name]["sharpe"] for r in rs
                if name in r.get("strategies", {})
            ])
            returns = np.array([
                r["strategies"][name]["total_return"] for r in rs
                if name in r.get("strategies", {})
            ])
            mdds = np.array([
                r["strategies"][name]["max_drawdown"] for r in rs
                if name in r.get("strategies", {})
            ])
            if len(sharpes) < 2:
                out[cls]["strategies"][name] = {"n": len(sharpes)}
                continue
            idx = rng.integers(0, len(sharpes), size=(2000, len(sharpes)))
            sh_boot = sharpes[idx].mean(axis=1)
            out[cls]["strategies"][name] = {
                "n": len(sharpes),
                "mean_sharpe": round(float(sharpes.mean()), 3),
                "sharpe_ci_low": round(float(np.quantile(sh_boot, 0.025)), 3),
                "sharpe_ci_high": round(float(np.quantile(sh_boot, 0.975)), 3),
                "mean_total_return": round(float(returns.mean()), 2),
                "mean_max_dd": round(float(mdds.mean()), 2),
            }
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--since-days", type=int, default=1500)
    p.add_argument("--days-ahead", type=int, default=30)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--out",
                   default="docs/diploma/experiments/strategy_comparison.json")
    p.add_argument("--log-level", default="INFO")
    args = p.parse_args(argv)

    logging.basicConfig(
        level=args.log_level.upper(),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        stream=sys.stdout,
    )

    end_date = datetime.utcnow().date()
    start_date = end_date - timedelta(days=int(args.since_days))
    tickers = TICKERS[:args.limit] if args.limit else TICKERS

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    logger.info("strategy comparison: %d tickers × %d strategies",
                len(tickers), len(STRATEGIES))

    rows = []
    for i, (t, asset, cls) in enumerate(tickers, 1):
        logger.info("[%d/%d] %s", i, len(tickers), t)
        row = _run_ticker(t, asset, cls, str(start_date),
                          str(end_date), int(args.days_ahead))
        rows.append(row)
        if row.get("ok"):
            best = max(row["strategies"].items(),
                       key=lambda kv: kv[1].get("sharpe", -99))
            logger.info("  best=%s (sharpe=%.2f, ret=%.1f%%, dd=%.1f%%)",
                        best[0], best[1]["sharpe"],
                        best[1]["total_return"], best[1]["max_drawdown"])
        else:
            logger.warning("  failed: %s", row.get("reason"))

    by_class = _class_aggregate(rows)

    Path(args.out).write_text(json.dumps({
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "window_start": str(start_date),
        "window_end": str(end_date),
        "since_days": int(args.since_days),
        "strategies": list(STRATEGIES.keys()),
        "rows": rows,
        "by_class": by_class,
    }, indent=2, ensure_ascii=False))
    logger.info("wrote %s", args.out)

    # ─── Markdown summary ──
    print()
    print("Сравнение стратегий — средний Sharpe по классам (95% bootstrap CI)")
    print()
    header = "| Класс | n | " + " | ".join(STRATEGIES.keys()) + " |"
    sep = "|-------|---|" + "|".join(["----"] * len(STRATEGIES)) + "|"
    print(header)
    print(sep)
    for cls, agg in by_class.items():
        cells = []
        for name in STRATEGIES:
            s = agg["strategies"].get(name, {})
            if s.get("n", 0) < 2:
                cells.append("—")
                continue
            cells.append(
                f"{s['mean_sharpe']:+.2f} [{s['sharpe_ci_low']:+.2f},{s['sharpe_ci_high']:+.2f}]"
            )
        print(f"| {cls} | {agg['n_tickers']} | " + " | ".join(cells) + " |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
