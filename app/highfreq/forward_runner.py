"""One SIM-only minute. Persist decisions before observing subsequent USDM quotes."""
import argparse
import asyncio
import fcntl
import json
import logging
import math
import os
import sqlite3
import time
import time as _clock
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path

import asyncpg

from app.highfreq import multi_horizon_arena as arena
from app.highfreq.forward_hft import HORIZONS, SLIP_BPS, SYMBOLS, _advance, _update_equity, step_hft
from app.highfreq.sniper_v2 import step_sniper
from app.highfreq.latency_trace import LatencyTrace
from app.highfreq.rust_shadow import MAX_ROWS, run_shadow

LOG = logging.getLogger(__name__)
SCHEMA = 'neucast.forward.v2'
ROOT = Path('/var/lib/neucast-forward')


def valid_quote(t, cutoff):
    return (t['symbol'] in SYMBOLS and 0 < t['ts_sec'] <= cutoff
            and all(isinstance(t[k], (float, int)) and math.isfinite(t[k]) and t[k] > 0
                    for k in ('microprice', 'spread_bps', 'mark_price'))
            and t['spread_bps'] < 10000
            and (t['funding_rate'] is None or math.isfinite(t['funding_rate'])))


async def quotes(dsn, since, cutoff):
    conn = await asyncpg.connect(arena._normalise_dsn(dsn), command_timeout=5,
                                 server_settings={'default_transaction_read_only': 'on'})
    try:
        rows = await conn.fetch("""
            SELECT symbol, extract(epoch FROM ts)::bigint ts_sec, microprice::float8,
                   spread_bps::float8, mark_price::float8, funding_rate::float8, next_funding_ms
            FROM highfreq_futures_ofi_1s
            WHERE ts >= to_timestamp($1) AND ts <= to_timestamp($2)
              AND n_updates > 0 AND symbol = ANY($3::text[])
            ORDER BY ts, symbol
        """, float(since), float(cutoff), sorted(SYMBOLS))
        return [dict(t) for t in rows if valid_quote(t, cutoff)]
    finally:
        await conn.close()


def flag_stale_marks(state, ticks):
    """The feed has no mark source timestamp. Flag frozen values over two REST cycles."""
    observed = state.setdefault('marks', {})
    for row in ticks:
        sym, ts = row['symbol'], row['ts_sec']
        prev = observed.get(sym)
        if prev and ts <= prev['ts']:
            continue
        value = [row['mark_price'], row['funding_rate'], row['next_funding_ms']]
        since = prev['since'] if prev and prev['value'] == value else ts
        observed[sym] = dict(ts=ts, since=since, value=value)
        row['stale_mark'] = ts - since > 65


def decisions(rows, radar, now):
    """Freeze time after inference, without reading any post-decision fills."""
    oi = {r['symbol']: r['squeeze_status'] for r in radar
          if 0 <= now - r['ts_sec'] <= 1800
          and r['squeeze_status'] in ('NORMAL', 'SHORT_SQUEEZE_RISK', 'LONG_SQUEEZE_RISK',
                                      'BULL_FLOW', 'BEAR_FLOW', 'OI_SURGE')}
    tox = {(r['symbol'], r['close_sec']): r['tox'] for r in rows if r['horizon'] == '15m'}
    output = []
    for r in rows:
        sym, close, hz = r['symbol'], r['close_sec'], r['horizon']
        if sym not in SYMBOLS or not 0 <= now - close <= (45 if hz == '1m' else 60):
            continue
        if not (0 <= r['prob_up'] <= 1 and math.isfinite(r['pred_bps']) and abs(r['weight']) <= .3):
            continue
        if hz in ('1h', '15m') and not (0 < r['atr_pct'] < 1):
            continue
        output.append(dict(r, decision_sec=now, squeeze=oi.get(sym, 'UNKNOWN'),
                           tox=tox.get((sym, close), False) if hz == '1h' else r['tox']))
    return output


def forecasts(hft, df, radar, now, hourly, horizons=(1, 5, 15)):
    radar = [r for r in radar if 0 <= now - r['ts_sec'] <= 1800]
    books = {hz: {'positions': b['positions'], 'gated_positions': hft['gated'][hz]['positions']}
             for hz, b in hft.get('books', {}).items()}

    def public_data(url):
        return arena._default_http_get_json(url, timeout=3.0)

    books['1h'] = {'last_bar_key': None}
    out = []
    # In forward mode the Arena functions only emit predictions. No control
    # state, historical simulated prices or forecast files are read or written.
    try:
        arena.step_hft_horizons({'books': books}, ROOT, df, oi_radar=radar,
                                now_sec=now, forward_signals=out, horizons=horizons,
                                http_get_json=public_data)
    except Exception as exc:
        LOG.warning('HFT forecast unavailable (%s)', type(exc).__name__)
    if hourly:
        try:
            arena.step_1h_crypto_swing({'books': books}, ROOT, oi_radar=radar,
                                       forward_signals=out, http_get_json=public_data)
        except Exception as exc:
            LOG.warning('Hourly forecast unavailable (%s)', type(exc).__name__)
    return out


def _check(state):
    if state.get('schema') != SCHEMA or state.get('is_paper_only') is not True:
        raise ValueError('Refusing incompatible forward state')


def load(db):
    db.execute('CREATE TABLE IF NOT EXISTS snapshot (id INTEGER PRIMARY KEY, payload TEXT NOT NULL)')
    db.execute('CREATE TABLE IF NOT EXISTS signals (symbol TEXT, hz TEXT, close_sec INTEGER, '
               'payload TEXT NOT NULL, PRIMARY KEY(symbol,hz,close_sec))')
    db.execute('CREATE TABLE IF NOT EXISTS events (id INTEGER PRIMARY KEY, payload TEXT NOT NULL)')
    row = db.execute('SELECT payload FROM snapshot WHERE id=1').fetchone()
    if row:
        state = json.loads(row[0])
        _check(state)
        return state
    if db.execute('SELECT 1 FROM signals UNION ALL SELECT 1 FROM events LIMIT 1').fetchone():
        raise ValueError('Missing snapshot with existing ledger')
    return dict(schema=SCHEMA, is_paper_only=True, hft={}, sniper={},
                n_signals=0, n_events=0, n_shadow_mismatches=0)


def encode(row):
    return json.dumps(row, allow_nan=False, separators=(',', ':'))


def _mono_ns():
    return _clock.monotonic_ns()


def _wall_utc():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _save_trace(state, trace):
    state["latency_trace"] = trace.to_dict()
    samples = state.setdefault("latency_samples_ms", {})
    for key, value in trace.durations().items():
        if value is not None:
            samples.setdefault(key, []).append(round(value / 1_000_000, 6))
            samples[key] = samples[key][-300:]


def advance(db, state, ticks, signals, now):
    """Single transaction for pending decisions, fills and both accounts."""
    _check(state)
    new = []
    for r in signals:
        if db.execute('INSERT OR IGNORE INTO signals VALUES(?,?,?,?)',
                      (r['symbol'], r['horizon'], r['close_sec'], encode(r))).rowcount:
            new.append(r)
    events = step_hft(state['hft'], new, ticks) + step_sniper(state['sniper'], new, ticks)
    db.executemany('INSERT INTO events(payload) VALUES (?)', [(encode(e),) for e in events])
    state['n_events'] += len(events)
    state['n_signals'] += len(new)
    state['updated_sec'] = now
    if new:
        state['last_decision_sec'] = now
        for row in new:
            state.setdefault('decisions', {})[row['horizon']] = row['decision_sec']
    db.execute('INSERT OR REPLACE INTO snapshot VALUES(1, ?)', (encode(state),))
    return events


_BALANCES = ("gross_pnl_usd", "funding_usd", "spread_usd", "slippage_usd", "fees_usd", "n_blocked")
_VARIANTS = ("books", "gated")


def _seed_quotes(state):
    hft = state.get("hft", {})
    pairs = {(s["horizon"], sym) for sym, queue in hft.get("pending", {}).items() for s in queue}
    for variant in _VARIANTS:
        for hz, book in hft.get(variant, {}).items():
            pairs.update((hz, sym) for sym in book.get("positions", {}))
    seeds = []
    for hz, sym in sorted(pairs):
        last = hft.get("quotes", {}).get(sym, {})
        for variant in _VARIANTS:  # books first, including flat positions, for legacy engines
            book = hft.get(variant, {}).get(hz, {})
            seeds.append(dict(
                symbol=sym, horizon=hz, variant=variant, ts_sec=0, seed=True,
                microprice=last.get("mid", 1.0), spread_bps=0.0,
                due_ms=last.get("due_ms"), rate=last.get("rate"),
                weight=book.get("positions", {}).get(sym, 0.0), units=book.get("units", {}).get(sym),
                **{k: deepcopy(book[k]) for k in _BALANCES if k in book},
            ))
    return seeds


def _replay_ticks(before, ticks, rows, expected):
    """Sample raw targets including rejected entries. Only mutate the shadow copy."""
    fills = {(e["symbol"], e["horizon"], e["ts_sec"], e["variant"]): e for e in expected}
    for tick in ticks:
        if len(rows) > MAX_ROWS or not any(before["pending"].values()):
            break
        sym, ts = tick["symbol"], tick["ts_sec"]
        if ts <= before["quotes"].get(sym, {}).get("ts_sec", -1):
            continue
        targets = {s["horizon"]: s for s in before["pending"].get(sym, ())
                   if 0 < ts - s["decision_sec"] <= 15 and ts < s["close_sec"] + HORIZONS[s["horizon"]]}
        # A hold still marks inventory and can settle funding before a later fill.
        for hz in HORIZONS:
            signal = targets.get(hz)
            if not signal and not any(sym in before[v][hz]["positions"] for v in _VARIANTS):
                continue
            for variant in _VARIANTS:
                weight = before[variant][hz]["positions"].get(sym, 0.0)
                if signal:
                    weight = signal.get("gated_weight", signal["weight"]) if variant == "gated" else signal["weight"]
                rows.append(dict(tick, variant=variant, horizon=hz, weight=weight,
                                 pred_bps=signal["pred_bps"] if signal else None))
        # Python's ledger events contain execution details only. Capture the
        # corresponding accounting snapshot before later ticks change the book.
        _advance(before, tick, [])
        for hz in targets:
            for variant in _VARIANTS:
                event = fills.get((sym, hz, ts, variant))
                if event:
                    book = before[variant][hz]
                    _update_equity(book)
                    event.update(units=book["units"].get(sym, 0.0), equity_usd=book["equity_usd"].copy(),
                                 **{k: deepcopy(book[k]) for k in _BALANCES})


def _record_shadow(state, seed_quotes, python_events, *, before=None, ticks=()):
    expected = [e.copy() for e in python_events if e.get("event") == "HFT_FILL"]
    rows = list(seed_quotes)
    try:
        if before:
            _replay_ticks(before, ticks, rows, expected)
        else:
            # Stream callers only supply fills. Undo the signed execution cost
            # to recover the midpoint without applying spread and slippage twice.
            expected = [e for e in expected if e["variant"] == "books"]
            for e in expected:
                cost = (e["spread_bps"] / 2 + SLIP_BPS) / 1e4
                mid = e["fill_price"] / (1 + math.copysign(cost, e["delta_units"]))
                rows.append(dict(symbol=e["symbol"], horizon=e["horizon"], ts_sec=e["fill_sec"],
                                 variant="books", microprice=mid, spread_bps=e["spread_bps"], weight=e["new_weight"]))
        report = run_shadow(rows, expected)
    except Exception as exc:
        LOG.warning("Rust shadow preparation failed: %s", type(exc).__name__)
        report = dict(status="error", enabled=True, mismatch_count=0, sample_count=0, latency_ms=0.0)
    state["rust_shadow"] = report
    state["n_shadow_mismatches"] = state.get("n_shadow_mismatches", 0) + int(report.get("mismatch_count", 0))


def metrics(state):
    lines = [f'neucast_forward_{key} {state.get(key, 0)}'
             for key in ('updated_sec', 'last_decision_sec', 'n_signals', 'n_events', 'n_shadow_mismatches')]
    for hz, sec in state.get('decisions', {}).items():
        lines.append(f'neucast_forward_decision_sec{{horizon="{hz}"}} {sec}')
    for sym, quote in state['hft']['quotes'].items():
        lines.append(f'neucast_forward_quote_sec{{symbol="{sym}"}} {quote["ts_sec"]}')
    for stage, samples in state.get("latency_samples_ms", {}).items():
        if samples:
            lines.append(f'neucast_forward_latency_seconds{{stage="{stage}"}} {samples[-1] / 1000.0}')
    shadow = state.get("rust_shadow", {})
    if shadow:
        lines.append(f'neucast_forward_rust_shadow_mismatch{{status="{shadow.get("status", "unknown")}"}} {shadow.get("mismatch_count", 0)}')
        lines.append(f'neucast_forward_rust_shadow_latency_seconds {shadow.get("latency_ms", 0.0) / 1000.0}')
    for variant in ('books', 'gated'):
        for hz, b in state['hft'][variant].items():
            labels = f'bot="{variant}_{hz}"'
            for tier, eq in b['equity_usd'].items():
                lines.append(f'neucast_forward_equity_usd{{{labels},tier="{tier}"}} {eq:.6f}')
            if b['last_lag_sec'] is not None:
                lines.append(f'neucast_forward_last_lag_sec{{{labels}}} {b["last_lag_sec"]}')
            for field in ('n_fills', 'n_blocked', 'n_expired', 'turnover_usd', 'gross_pnl_usd',
                          'spread_usd', 'slippage_usd', 'funding_usd'):
                lines.append(f'neucast_forward_{field}{{{labels}}} {b[field]}')
    for bot, b in state['sniper']['bots'].items():
        lines.append(f'neucast_forward_equity_usd{{bot="{bot}",tier="taker"}} {b["mtm_usd"]:.6f}')
        lines.append(f'neucast_forward_open{{bot="{bot}"}} {len(b["open_positions"])}')
        for field in ('n_trades', 'n_liquidations', 'max_dd_pct'):
            lines.append(f'neucast_forward_{field}{{bot="{bot}"}} {b[field]}')
        for reason, count in b['rejects'].items():
            lines.append(f'neucast_forward_rejected{{bot="{bot}",reason="{reason}"}} {count}')
    families = {}
    for line in lines:
        key = line.split('{')[0].split()[0].removeprefix('neucast_forward_')
        families.setdefault(key, []).append(line)
    output = []
    for key, samples in families.items():
        name = "neucast_forward_" + key
        metric = name.removesuffix("_sec") + "_seconds" if name.endswith("_sec") else name
        output.append(f"# HELP {metric} {_HELP[key]}")
        output.append(f"# TYPE {metric} gauge")
        output.extend(metric + sample[len(name):] for sample in samples)
    return '\n'.join(output) + '\n'


_HELP = {
    'updated_sec': 'Last simulation update, Unix time.',
    'last_decision_sec': 'Last accepted signal across all models, Unix time.',
    'decision_sec': 'Latest decision by horizon, Unix time.',
    'quote_sec': 'Latest USDM proxy quote processed, Unix time.',
    'last_lag_sec': 'Elapsed seconds from decision to last HFT fill.',
    'n_signals': 'Distinct model outputs persisted.',
    'n_events': 'Simulation events persisted.',
    'equity_usd': 'Marked simulation equity by fee scenario in USD.',
    'n_fills': 'HFT simulated position changes.',
    'n_blocked': 'HFT exposure increases rejected by estimated costs.',
    'n_expired': 'HFT instructions expired before execution.',
    'turnover_usd': 'Cumulative HFT turnover in USD.',
    'gross_pnl_usd': 'Cumulative HFT price PnL before costs in USD.',
    'spread_usd': 'Cumulative simulated spread cost in USD.',
    'slippage_usd': 'Cumulative estimated slippage in USD.',
    'funding_usd': 'Cumulative signed funding cash flow in USD.',
    'open': 'Currently open simulated Sniper positions.',
    'n_trades': 'Closed simulated Sniper positions.',
    'n_liquidations': 'Simulated isolated liquidations.',
    'max_dd_pct': 'Worst marked drawdown in percent.',
    'rejected': 'Rejected Sniper signals by reason.',
    'n_shadow_mismatches': 'Cumulative Rust replay shadow event mismatches.',
    'latency_seconds': 'Latest stage-to-stage latency in seconds.',
    'rust_shadow_mismatch': 'Rust replay shadow event mismatches.',
    'rust_shadow_latency_seconds': 'Rust replay shadow subprocess latency in seconds.',
}



def run(db, dsn):
    state = load(db)
    seed_quotes = _seed_quotes(state)
    before = deepcopy(state["hft"]) if os.environ.get("NEUCAST_RUST_SHADOW") == "1" else None
    trace = LatencyTrace()
    now = int(time.time())
    cutoff = now - 5
    since = max(state.get('cursor', now - 90) - 5, now - 3600)
    trace.mark('pg_fetch', _mono_ns(), _wall_utc())
    ticks = asyncio.run(quotes(dsn, since, cutoff))
    trace.mark('quote_fetch', _mono_ns(), _wall_utc())
    flag_stale_marks(state, ticks)
    python_events = []
    with db:
        if ticks:
            state['cursor'] = ticks[-1]['ts_sec']
        python_events.extend(advance(db, state, ticks, [], now))
    if any(now - state['hft']['quotes'].get(s, {}).get('ts_sec', 0) > 15 for s in SYMBOLS):
        LOG.warning('Skipping entries due to stale USDM input')
        _record_shadow(state, seed_quotes, python_events, before=before, ticks=ticks)
        _save_trace(state, trace)
        with db:
            advance(db, state, [], [], now)
        return state
    slow = now % 900 < 45
    lookback = 25 if slow else (9 if now % 300 < 45 else 3)
    df, _, radar, stamp = asyncio.run(arena._fetch_intraday_pg_inputs(dsn, lookback_hours=lookback))
    trace.mark('feature_build', _mono_ns(), _wall_utc())
    decision_sec = int(time.time())
    for horizons in ([(1, 5), (15,)] if slow else [(1, 5)]):
        hourly = horizons == (15,) and now % 3600 < 45
        rows = forecasts(state['hft'], df, radar, stamp, hourly, horizons)
        if 'model_infer' not in trace.stages:
            trace.mark('model_infer', _mono_ns(), _wall_utc())
        signals = decisions(rows, radar, decision_sec)
        if not signals:
            LOG.warning('No timely decisions for %s', horizons)
        with db:
            python_events.extend(advance(db, state, [], signals, decision_sec))
    trace.mark('decision_persist', _mono_ns(), _wall_utc())
    trace.mark('python_replay', _mono_ns(), _wall_utc())
    _record_shadow(state, seed_quotes, python_events, before=before, ticks=ticks)
    trace.mark('rust_replay', _mono_ns(), _wall_utc())
    _save_trace(state, trace)
    with db:
        advance(db, state, [], [], decision_sec)
    return state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--prom-out', type=Path)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root / 'forward.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        db = sqlite3.connect(args.root / 'forward.sqlite3', timeout=5)
        try:
            state = run(db, os.environ['DATABASE_URL'])
        finally:
            db.close()
        if args.prom_out:
            temp = args.prom_out.with_suffix('.tmp')
            with temp.open('w') as stream:
                stream.write(metrics(state))
                stream.flush()
                os.fsync(stream.fileno())
            temp.chmod(0o644)
            temp.replace(args.prom_out)
        print('SIM-ONLY', state['updated_sec'], 'signals', state['n_signals'], 'events', state['n_events'])


if __name__ == '__main__':
    main()
