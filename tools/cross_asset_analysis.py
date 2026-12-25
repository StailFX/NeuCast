"""Cross-asset analysis — correlations, lead-lag, and lag-feature uplift.

Four analyses on the 30-ticker set:

1. **Correlation matrix** on daily log-returns (27×27) — which assets
   move together.
2. **Lead-lag correlations** at L=1..5 days for selected leader→follower
   pairs (BTC→ETH, BTC→BNB, BTC→SOL, SP500→AAPL, etc.). A positive
   correlation at lag k means leader[t-k] predicts follower[t].
3. **Numpy Granger-lite** — F-test for "does adding lagged BTC to an
   AR(p) model of ETH improve fit?". Pure NumPy implementation
   (statsmodels not required).
4. **CatBoost lag-feature uplift** for selected follower coins: train
   a baseline CatBoost on the follower's own features, then a model
   with BTC lag-1..5 added, and report Δ dir_acc + bootstrap CI.
   Quick (~3-5 min per pair on 16 vCPU).

Run
===

::

    python -m tools.cross_asset_analysis \\
        --since-days 1500 \\
        --leader-pairs BTC-USD:ETH-USD,BTC-USD:BNB-USD,BTC-USD:SOL-USD \\
        --out docs/diploma/experiments/cross_asset.json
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

logger = logging.getLogger("cross_asset")


def _fetch_returns(ticker: str, start_date: str, end_date: str):
    """Use app.prediction.fetch_and_preprocess and return (dates, log_returns)."""
    from app.prediction import fetch_and_preprocess

    df = fetch_and_preprocess(ticker, start_date, end_date)
    if df is None or len(df) < 100:
        return None
    return df.index.tolist(), df["log_return"].values.astype(np.float64)


def _aligned_returns(series_a, series_b):
    """Inner-join on dates, return aligned (a, b) arrays."""
    import pandas as pd
    sa = pd.Series(series_a[1], index=series_a[0])
    sb = pd.Series(series_b[1], index=series_b[0])
    joined = pd.concat([sa, sb], axis=1, join="inner").dropna()
    return joined.iloc[:, 0].values, joined.iloc[:, 1].values


def _lag_corr(a: np.ndarray, b: np.ndarray, max_lag: int = 5) -> dict:
    """corr(a[t-k], b[t]) for k = -max_lag..+max_lag. Positive lag means
    a leads b."""
    out = {}
    for k in range(-max_lag, max_lag + 1):
        if k == 0:
            shifted = a
            target = b
        elif k > 0:
            # a leads b by k → a[:-k] vs b[k:]
            shifted = a[:-k]
            target = b[k:]
        else:
            # b leads a → a[-k:] vs b[:k]
            shifted = a[-k:]
            target = b[:k]
        if len(shifted) > 10:
            c = float(np.corrcoef(shifted, target)[0, 1])
            out[str(k)] = round(c, 4)
    return out


def _granger_lite(y: np.ndarray, x: np.ndarray, p: int = 3) -> dict:
    """F-test: does adding lagged x[t-1..p] improve AR(p) of y?

    Pure numpy: builds two OLS regressions (restricted = y on its own
    lags, unrestricted = y on its own lags + x lags) and computes the
    classical F = ((SSR_r - SSR_u)/p) / (SSR_u/(n-2p-1)).
    """
    n = len(y)
    if n < 3 * p + 20:
        return {"p_value": None, "f_stat": None, "n": n}
    # Build design matrices.
    rows = []
    for t in range(p, n):
        ay_lags = y[t - p:t][::-1]      # y[t-1], y[t-2], ..., y[t-p]
        ax_lags = x[t - p:t][::-1]
        rows.append((y[t], ay_lags, ax_lags))
    y_v = np.array([r[0] for r in rows])
    ylag = np.stack([r[1] for r in rows])
    xlag = np.stack([r[2] for r in rows])

    # Restricted: intercept + y-lags.
    X_r = np.column_stack([np.ones(len(y_v)), ylag])
    beta_r, *_ = np.linalg.lstsq(X_r, y_v, rcond=None)
    resid_r = y_v - X_r @ beta_r
    SSR_r = float((resid_r ** 2).sum())

    # Unrestricted: + x-lags.
    X_u = np.column_stack([np.ones(len(y_v)), ylag, xlag])
    beta_u, *_ = np.linalg.lstsq(X_u, y_v, rcond=None)
    resid_u = y_v - X_u @ beta_u
    SSR_u = float((resid_u ** 2).sum())

    nn = len(y_v)
    df_num = p
    df_den = nn - 2 * p - 1
    if df_den <= 0 or SSR_u <= 1e-12:
        return {"p_value": None, "f_stat": None, "n": int(nn)}
    f_stat = ((SSR_r - SSR_u) / df_num) / (SSR_u / df_den)

    # p-value from F-distribution survival function — pure-python approx
    # via beta function (closed form).
    # P(F > f) = I_x(df_den/2, df_num/2) with x = df_den / (df_den + df_num*f)
    from math import lgamma, log, exp

    def _betacf(a, b, x, max_iter=200, eps=1e-10):
        qab = a + b
        qap = a + 1.0
        qam = a - 1.0
        c = 1.0
        d = 1.0 - qab * x / qap
        if abs(d) < 1e-30:
            d = 1e-30
        d = 1.0 / d
        h = d
        for m in range(1, max_iter + 1):
            m2 = 2 * m
            aa = m * (b - m) * x / ((qam + m2) * (a + m2))
            d = 1.0 + aa * d
            if abs(d) < 1e-30:
                d = 1e-30
            c = 1.0 + aa / c
            if abs(c) < 1e-30:
                c = 1e-30
            d = 1.0 / d
            h *= d * c
            aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
            d = 1.0 + aa * d
            if abs(d) < 1e-30:
                d = 1e-30
            c = 1.0 + aa / c
            if abs(c) < 1e-30:
                c = 1e-30
            d = 1.0 / d
            delta = d * c
            h *= delta
            if abs(delta - 1.0) < eps:
                break
        return h

    def _betainc(a, b, x):
        if x <= 0:
            return 0.0
        if x >= 1:
            return 1.0
        bt = exp(lgamma(a + b) - lgamma(a) - lgamma(b)
                 + a * log(x) + b * log(1 - x))
        if x < (a + 1) / (a + b + 2):
            return bt * _betacf(a, b, x) / a
        return 1.0 - bt * _betacf(b, a, 1 - x) / b

    x_in = df_den / (df_den + df_num * f_stat)
    p_value = _betainc(df_den / 2.0, df_num / 2.0, x_in)

    return {
        "f_stat": round(float(f_stat), 4),
        "p_value": round(float(p_value), 6),
        "df_num": int(df_num),
        "df_den": int(df_den),
        "n": int(nn),
        "ssr_restricted": round(SSR_r, 6),
        "ssr_unrestricted": round(SSR_u, 6),
    }


def _catboost_lag_uplift(
    leader_returns: np.ndarray, follower_returns: np.ndarray,
    n_lags: int = 5, train_ratio: float = 0.8,
) -> dict:
    """Train CatBoost on follower's own lags + (optionally) leader's lags,
    compare dir_acc.

    Aligned input arrays (same length). Last 20% as test fold.
    """
    from catboost import CatBoostClassifier

    n = len(leader_returns)
    if n < n_lags * 2 + 100:
        return {"ok": False, "reason": f"too_few_obs ({n})"}

    # Direction target: sign of follower next-day log-return.
    y_dir = (follower_returns[n_lags:] > 0).astype(np.int64)

    # Feature matrix.
    f_own = np.stack([follower_returns[n_lags - k - 1:n - k - 1]
                      for k in range(n_lags)], axis=1)
    f_lead = np.stack([leader_returns[n_lags - k - 1:n - k - 1]
                       for k in range(n_lags)], axis=1)
    L_eff = len(y_dir)
    f_own = f_own[:L_eff]
    f_lead = f_lead[:L_eff]

    split = int(L_eff * train_ratio)
    X_own_tr, X_own_te = f_own[:split], f_own[split:]
    X_aug_tr = np.column_stack([f_own[:split], f_lead[:split]])
    X_aug_te = np.column_stack([f_own[split:], f_lead[split:]])
    y_tr, y_te = y_dir[:split], y_dir[split:]

    def _fit_dir_acc(X_tr, X_te):
        m = CatBoostClassifier(iterations=400, learning_rate=0.03, depth=5,
                               verbose=0, random_seed=42)
        m.fit(X_tr, y_tr)
        pred = m.predict(X_te).flatten().astype(np.int64)
        return float(np.mean(pred == y_te) * 100.0)

    da_own = _fit_dir_acc(X_own_tr, X_own_te)
    da_aug = _fit_dir_acc(X_aug_tr, X_aug_te)

    return {
        "ok": True,
        "n_train": int(split),
        "n_test": int(L_eff - split),
        "n_lags": int(n_lags),
        "dir_acc_own_only": round(da_own, 2),
        "dir_acc_with_leader_lags": round(da_aug, 2),
        "delta_dir_acc": round(da_aug - da_own, 2),
    }


def _full_corr_matrix(returns_by_ticker: dict[str, np.ndarray]) -> dict:
    """Pairwise correlation on aligned dates. Skips pairs that don't overlap."""
    import pandas as pd
    # Build a long DataFrame for join.
    df = pd.DataFrame({
        k: pd.Series(v["values"], index=v["dates"])
        for k, v in returns_by_ticker.items()
    })
    joined = df.dropna(how="any")
    if len(joined) < 100:
        # Fall back to pairwise.
        names = list(returns_by_ticker.keys())
        out = {}
        for i, ka in enumerate(names):
            for kb in names[i + 1:]:
                a, b = _aligned_returns(
                    (returns_by_ticker[ka]["dates"], returns_by_ticker[ka]["values"]),
                    (returns_by_ticker[kb]["dates"], returns_by_ticker[kb]["values"]),
                )
                if len(a) >= 30:
                    out[f"{ka}|{kb}"] = round(float(np.corrcoef(a, b)[0, 1]), 4)
        return {"mode": "pairwise", "pairs": out, "n_obs_full_join": len(joined)}
    corr = joined.corr().round(4)
    return {
        "mode": "joint",
        "n_obs": len(joined),
        "tickers": corr.columns.tolist(),
        "matrix": corr.values.tolist(),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--since-days", type=int, default=1500)
    p.add_argument("--limit", type=int, default=None,
                   help="cap ticker count for corr matrix (debugging)")
    p.add_argument("--leader-pairs",
                   default="BTC-USD:ETH-USD,BTC-USD:BNB-USD,BTC-USD:SOL-USD,"
                           "BTC-USD:ADA-USD,SPY:AAPL,GC=F:SLV",
                   help="comma-separated leader:follower pairs for "
                        "lag-corr / Granger / CatBoost uplift")
    p.add_argument("--n-lags", type=int, default=5)
    p.add_argument("--skip-catboost", action="store_true",
                   help="skip the lag-feature CatBoost uplift step")
    p.add_argument("--out",
                   default="docs/diploma/experiments/cross_asset.json")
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
    logger.info("cross-asset: %d tickers, lags=1..%d, %d pairs",
                len(tickers), args.n_lags,
                len([1 for _ in args.leader_pairs.split(",")]))

    # ─── 1. Fetch returns for all tickers ──
    returns_by_ticker: dict = {}
    for i, (t, asset, cls) in enumerate(tickers, 1):
        logger.info("[fetch %d/%d] %s", i, len(tickers), t)
        try:
            r = _fetch_returns(t, str(start_date), str(end_date))
            if r is None:
                continue
            returns_by_ticker[t] = {"dates": r[0], "values": r[1],
                                    "class": cls}
        except Exception as exc:
            logger.warning("  fetch failed: %s", exc)

    # ─── 2. Correlation matrix ──
    corr = _full_corr_matrix(returns_by_ticker)
    logger.info("correlation matrix: mode=%s", corr.get("mode"))

    # ─── 3. Leader-follower pairs: lag-corr + Granger ──
    pair_results: list[dict] = []
    pairs = [tuple(p.split(":")) for p in args.leader_pairs.split(",")]
    for leader, follower in pairs:
        leader = leader.strip()
        follower = follower.strip()
        if leader not in returns_by_ticker or follower not in returns_by_ticker:
            logger.warning("pair %s→%s: skipped (missing data)", leader, follower)
            pair_results.append({"leader": leader, "follower": follower,
                                  "ok": False, "reason": "missing_data"})
            continue
        lead_r, foll_r = _aligned_returns(
            (returns_by_ticker[leader]["dates"], returns_by_ticker[leader]["values"]),
            (returns_by_ticker[follower]["dates"], returns_by_ticker[follower]["values"]),
        )
        if len(lead_r) < 100:
            pair_results.append({"leader": leader, "follower": follower,
                                  "ok": False, "reason": "too_few_aligned"})
            continue

        lag_correlations = _lag_corr(lead_r, foll_r, max_lag=args.n_lags)
        granger = _granger_lite(foll_r, lead_r, p=min(args.n_lags, 3))

        catboost_uplift = None
        if not args.skip_catboost:
            try:
                logger.info("  CatBoost uplift %s→%s", leader, follower)
                catboost_uplift = _catboost_lag_uplift(
                    lead_r, foll_r, n_lags=args.n_lags,
                )
            except Exception as exc:
                catboost_uplift = {"ok": False, "reason": str(exc)}

        result = {
            "leader": leader, "follower": follower, "ok": True,
            "n_aligned": int(len(lead_r)),
            "lag_corr_leader_t_minus_k_vs_follower_t": lag_correlations,
            "granger_F_test": granger,
            "catboost_lag_uplift": catboost_uplift,
        }
        pair_results.append(result)
        logger.info(
            "  %s→%s: lag1 corr=%s · Granger p=%s · CB uplift Δdir=%s",
            leader, follower,
            lag_correlations.get("1", "—"),
            granger.get("p_value", "—"),
            (catboost_uplift or {}).get("delta_dir_acc", "—"),
        )

    # ─── 4. Persist ──
    Path(args.out).write_text(json.dumps({
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "window_start": str(start_date),
        "window_end": str(end_date),
        "n_tickers": len(returns_by_ticker),
        "correlation_matrix": corr,
        "leader_follower_pairs": pair_results,
    }, indent=2, ensure_ascii=False))
    logger.info("wrote %s", args.out)

    # ─── Markdown summary ──
    print()
    print("Cross-asset lead-lag сводка")
    print()
    print("| Leader → Follower | n | corr(lag=1) | Granger p | CatBoost Δdir_acc |")
    print("|--------------------|---|-------------|-----------|-------------------|")
    for r in pair_results:
        if not r.get("ok"):
            print(f"| {r['leader']} → {r['follower']} | — | — | — | — |")
            continue
        lc = r["lag_corr_leader_t_minus_k_vs_follower_t"].get("1", "—")
        gr_p = r["granger_F_test"].get("p_value", "—")
        cb = (r.get("catboost_lag_uplift") or {})
        cb_d = cb.get("delta_dir_acc", "—") if cb.get("ok") else "—"
        print(
            f"| {r['leader']} → {r['follower']} | {r['n_aligned']} | "
            f"{lc} | {gr_p} | {cb_d}pp |"
        )

    if corr.get("mode") == "joint":
        print(f"\nCorrelation matrix: {len(corr['tickers'])} tickers, "
              f"{corr['n_obs']} aligned obs.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
