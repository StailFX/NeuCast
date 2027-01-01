"""Prometheus textfile exposition for Streaming Forward V3 (strictly _seconds base units)."""

import math
import os
from pathlib import Path

from app.highfreq.latency_trace import aggregate

_PREFIX = "neucast_stream_"
_HELP = {
    "updated_seconds": "Last streaming simulation update, Unix time in seconds.",
    "last_decision_seconds": "Last accepted streaming signal across horizons, Unix time in seconds.",
    "n_signals": "Distinct streaming model signals persisted.",
    "n_events": "Streaming simulation fill and position events persisted.",
    "n_shadow_mismatches": "Cumulative Rust replay shadow event mismatches.",
    "decision_seconds": "Latest accepted streaming decision by horizon, Unix time in seconds.",
    "quote_seconds": "Latest USDM 1s proxy quote processed by symbol, Unix time in seconds.",
    "decision_lag_seconds": "Latest bar-close to persisted-decision lag in seconds.",
    "decision_lag_p50_seconds": "Rolling p50 bar-close to persisted-decision lag in seconds.",
    "decision_lag_p95_seconds": "Rolling p95 bar-close to persisted-decision lag in seconds.",
    "feature_seconds": "Latest Rust hybrid vector build time for all three symbols.",
    "model_seconds": "Latest Rust native CatBoost/ensemble scoring time for all three symbols.",
    "evaluation_seconds": "Latest local HFT evaluation including model inference, excluding REST and IPC.",
    "infer_latency_seconds": "Latest model inference latency by horizon in seconds.",
    "candle_to_fill_lag_seconds": "Latest bar-close to simulated fill or entry lag in seconds.",
    "last_lag_seconds": "Elapsed seconds from decision timestamp to last HFT fill.",
    "native_equity_usd": "Native SIM equity by horizon and fee sensitivity tier in USD.",
    "native_turnover_usd": "Native SIM turnover by horizon in USD.",
    "equity_usd": "Marked streaming simulation equity by bot and fee tier in USD.",
    "n_fills": "HFT simulated position changes.",
    "n_blocked": "HFT exposure increases rejected by estimated costs.",
    "n_expired": "HFT instructions expired before execution.",
    "turnover_usd": "Cumulative HFT turnover in USD.",
    "gross_pnl_usd": "Cumulative HFT price PnL before costs in USD.",
    "spread_usd": "Cumulative simulated spread cost in USD.",
    "slippage_usd": "Cumulative estimated slippage cost in USD.",
    "funding_usd": "Cumulative signed funding cash flow in USD.",
    "open": "Currently open simulated Sniper V2 positions.",
    "n_trades": "Closed simulated Sniper V2 positions.",
    "n_liquidations": "Simulated isolated Sniper V2 liquidations.",
    "max_dd_pct": "Worst marked Sniper V2 drawdown in percent.",
    "rejected": "Rejected Sniper V2 signals by reason.",
    "rust_shadow_mismatch": "Latest Rust replay shadow event mismatch count by status.",
    "rust_shadow_latency_seconds": "Latest Rust replay shadow subprocess latency in seconds.",
}
_SCALARS = (("updated_seconds", "updated_sec"), ("last_decision_seconds", "last_decision_sec"), ("n_signals", "n_signals"), ("n_events", "n_events"), ("n_shadow_mismatches", "n_shadow_mismatches"))
_HFT_FIELDS = ("n_fills", "n_blocked", "n_expired", "turnover_usd", "gross_pnl_usd", "spread_usd", "slippage_usd", "funding_usd")


def format_stream_metrics(state: dict) -> str:
    families: dict[str, list[str]] = {}

    def add(key: str, labels: str, val: int | float, fmt: str | None = None) -> None:
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(val):
            raise ValueError(f"Non-finite metric value for {key}: {val!r}")
        rendered = format(val, fmt) if fmt else str(val)
        families.setdefault(key, []).append(f"{_PREFIX}{key}{f'{{{labels}}}' if labels else ''} {rendered}")

    for metric, field in _SCALARS:
        add(metric, "", int(state.get(field, 0)))
    for hz, sec in sorted(state.get("decisions", {}).items()):
        add("decision_seconds", f'horizon="{hz}"', int(sec))
    for sym, quote in sorted(state.get("hft", {}).get("quotes", {}).items()):
        if "ts_sec" in quote:
            add("quote_seconds", f'symbol="{sym}"', int(quote["ts_sec"]))
    for hz, samples in sorted(state.get("decision_lag_ms", {}).items()):
        if samples:
            stats = aggregate([s / 1000.0 for s in samples])
            add("decision_lag_seconds", f'horizon="{hz}"', round(samples[-1] / 1000.0, 9))
            add("decision_lag_p50_seconds", f'horizon="{hz}"', round(stats["p50"], 9))
            add("decision_lag_p95_seconds", f'horizon="{hz}"', round(stats["p95"], 9))
    for hz, ns in sorted(state.get("feature_ns", {}).items()):
        add("feature_seconds", f'horizon="{hz}"', ns / 1e9)
    for hz, ns in sorted(state.get("model_ns", {}).items()):
        add("model_seconds", f'horizon="{hz}"', ns / 1e9)
    for hz, paths in sorted(state.get("evaluation_ns", {}).items()):
        for path, ns in sorted(paths.items()):
            add("evaluation_seconds", f'horizon="{hz}",path="{path}"', ns / 1e9)
    for hz, samples in sorted(state.get("infer_latency_ms", {}).items()):
        if samples:
            add("infer_latency_seconds", f'horizon="{hz}"', round(samples[-1] / 1000.0, 9))
    for bot, lag in sorted(state.get("candle_to_fill_lag_sec", {}).items()):
        add("candle_to_fill_lag_seconds", f'bot="{bot}"', int(lag))
    if native := state.get("native_pnl"):
        for hz, book in native["by_horizon"].items():
            labels = f'horizon="{hz}"'
            add("native_turnover_usd", labels, book["turnover_usd"])
            for tier, equity in book["equity_usd"].items():
                add("native_equity_usd", f'{labels},tier="{tier}"', equity, ".6f")
    for variant in ("books", "gated"):
        for hz, b in state.get("hft", {}).get(variant, {}).items():
            lbl = f'bot="{variant}_{hz}"'
            for tier, eq in b["equity_usd"].items():
                add("equity_usd", f'{lbl},tier="{tier}"', eq, ".6f")
            if b["last_lag_sec"] is not None:
                add("last_lag_seconds", lbl, int(b["last_lag_sec"]))
            for fld in _HFT_FIELDS:
                add(fld, lbl, b[fld])
    for bot, b in state.get("sniper", {}).get("bots", {}).items():
        lbl = f'bot="{bot}"'
        add("equity_usd", f'{lbl},tier="taker"', b["mtm_usd"], ".6f")
        add("open", lbl, len(b["open_positions"]))
        for fld in ("n_trades", "n_liquidations", "max_dd_pct"):
            add(fld, lbl, b[fld])
        for reason, count in sorted(b["rejects"].items()):
            add("rejected", f'{lbl},reason="{reason}"', int(count))
    if shadow := state.get("rust_shadow"):
        add("rust_shadow_mismatch", f'status="{shadow.get("status", "unknown")}"', int(shadow.get("mismatch_count", 0)))
        add("rust_shadow_latency_seconds", "", round(float(shadow.get("latency_ms", 0.0)) / 1000.0, 9))
    out = [ln for key, lines in families.items() for ln in (f"# HELP {_PREFIX}{key} {_HELP[key]}", f"# TYPE {_PREFIX}{key} gauge", *lines)]
    return "\n".join(out) + "\n"


def write_prom_atomic(path: Path, content: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_name(f"{target.name}.tmp")
    with temp.open("w", encoding="utf-8") as stream:
        stream.write(content if content.endswith("\n") else content + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temp.chmod(0o644)
    temp.replace(target)
