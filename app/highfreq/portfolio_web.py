"""Lightweight read-only FastAPI NeuCast Quant Terminal (4 Tabs) & JSON API.

Serves (strictly READ-ONLY, <65 MB RAM, zero external CDN dependencies):
  - ``GET /``                   — 4-Tab responsive dark-mode Quant Terminal:
                                    1) Portfolio V4 Live (47 pairs, equity SVG, risk, ledger)
                                    2) Orderbook ML, Live P(Y|X) Scoreboard & KS-Drift
                                    3) 47-Pair OI Z-Score & Squeeze Radar (47,000+ rows)
                                    4) Daily Multi-Asset Forecast (27 Assets · 30d Conformal Fan SVG)
  - ``GET /api/state``          — Current V4 paper-trading state JSON (SIM-ONLY).
  - ``GET /api/ledger``         — Recent 4h ledger history JSON (up to 1000 bars).
  - ``GET /api/ml``             — Live HFT ML signals, P(Y|X) scoreboard & OI squeeze radar.
  - ``GET /api/squeezes``       — Active OI/Crowding squeeze alerts across 47 pairs.
  - ``GET /api/scoreboard``     — Realized live forward P(Y|X) accuracy & Brier scoreboard.
  - ``GET /api/daily/tickers``  — List of 27 MacBook-trained daily bundles & OOS metrics.
  - ``GET /api/daily/forecast`` — On-demand 30-day Split-Conformal forecast + Meta-Labeling.
  - ``GET /health``             — Health check for nginx/systemd.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse

from app.highfreq.portable_daily_bundle import DAILY_27_ASSETS, forecast_daily_live

DEFAULT_STATE_DIR = Path(os.environ.get("NEUCAST_PORTFOLIO_STATE_DIR", "/var/lib/neucast-portfolio-paper"))
DEFAULT_DAILY_WEIGHTS_DIR = Path(os.environ.get("NEUCAST_DAILY_WEIGHTS_DIR", "/opt/neucast/weights/daily_live"))


def _read_state(state_dir: Path) -> dict[str, Any]:
    fp = state_dir / "portfolio_paper_state.json"
    if not fp.exists():
        return {
            "status": "initializing",
            "is_paper_only": True,
            "initial_capital_usd": 10_000.0,
            "equity_retail_usd": 10_000.0,
            "equity_maker_usd": 10_000.0,
            "max_dd_retail_pct": 0.0,
            "max_dd_maker_pct": 0.0,
            "gross_perp_leverage": 0.0,
            "gross_spot_exposure": 0.0,
            "net_market_beta": 0.0,
            "n_bars_processed": 0,
            "w_perp": {},
            "w_carry": {},
            "symbols": [],
        }
    return json.loads(fp.read_text(encoding="utf-8"))


def _read_ledger(state_dir: Path, limit: int = 200) -> list[dict[str, Any]]:
    fp = state_dir / "portfolio_paper_ledger.jsonl"
    if not fp.exists():
        return []
    lines = [ln for ln in fp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    tail = lines[-max(1, min(limit, 1000)):]
    return [json.loads(ln) for ln in tail]


def _read_ml_state(state_dir: Path) -> dict[str, Any]:
    fp = state_dir / "ml_live_state.json"
    if not fp.exists():
        return {
            "status": "initializing",
            "is_paper_only": True,
            "n_active_bundles": 0,
            "signals": [],
            "live_scoreboard": {"total_settled": 0, "total_pending": 0, "per_slot": {}},
            "oi_crowding_count": 0,
            "oi_squeeze_alerts": [],
            "oi_crowding_top": [],
        }
    return json.loads(fp.read_text(encoding="utf-8"))


def _read_arena_state(state_dir: Path) -> dict[str, Any]:
    fp = state_dir / "arena/arena_state.json"
    if not fp.exists():
        return {"status": "initializing", "is_paper_only": True, "horizons_summary": [], "books": {}}
    return json.loads(fp.read_text(encoding="utf-8"))


def _list_daily_tickers(daily_weights_dir: Path) -> list[dict[str, Any]]:
    idx_fp = daily_weights_dir / "daily_index.json"
    if idx_fp.exists():
        try:
            raw = json.loads(idx_fp.read_text(encoding="utf-8"))
            return list(raw.get("bundles") or [])
        except Exception:
            pass
    return [
        {"ticker": tk, "asset": asset, "asset_class": cls, "metrics": {}}
        for tk, asset, cls in DAILY_27_ASSETS
    ]


_DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>NeuCast Portfolio V4 — Live Quant Terminal</title>
<style>
  :root {
    --bg:#0b1020; --card:#121a30; --border:#233055; --text:#e8eefc;
    --muted:#8fa2cb; --green:#2ecc71; --blue:#4ea8de; --red:#ff6b6b; --amber:#f4c430;
  }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;
         background:var(--bg); color:var(--text); padding:20px; }
  .wrap { max-width:1260px; margin:0 auto; }
  header { display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center;
           gap:12px; margin-bottom:16px; border-bottom:1px solid var(--border); padding-bottom:14px; }
  h1 { margin:0; font-size:22px; letter-spacing:0.2px; }
  .badge { display:inline-block; padding:4px 10px; border-radius:999px; font-size:12px;
           font-weight:600; background:#19284d; color:var(--blue); border:1px solid #2e4880; }
  .tabs { display:flex; gap:8px; margin-bottom:18px; flex-wrap:wrap; }
  .tab-btn { background:#121a30; color:var(--muted); border:1px solid var(--border);
             padding:8px 15px; border-radius:8px; font-size:13px; font-weight:600; cursor:pointer; }
  .tab-btn.active { background:#1b2c57; color:var(--text); border-color:#4ea8de; }
  .tab-pane { display:none; }
  .tab-pane.active { display:block; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(195px,1fr)); gap:14px; margin-bottom:18px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; }
  .label { font-size:12px; color:var(--muted); text-transform:uppercase; letter-spacing:0.5px; }
  .val { font-size:23px; font-weight:700; margin-top:6px; }
  .sub { font-size:12px; color:var(--muted); margin-top:4px; }
  .pos { color:var(--green); } .neg { color:var(--red); } .amb { color:var(--amber); }
  .panel { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; margin-bottom:18px; overflow-x:auto; }
  .panel h2 { margin:0 0 12px 0; font-size:16px; color:var(--text); }
  table { width:100%; border-collapse:collapse; font-size:13px; }
  th, td { text-align:left; padding:8px 10px; border-bottom:1px solid #1d2744; white-space:nowrap; }
  th { color:var(--muted); font-weight:600; font-size:12px; text-transform:uppercase; }
  .num { text-align:right; font-variant-numeric:tabular-nums; }
  .two { display:grid; grid-template-columns:1.2fr 1fr; gap:16px; }
  @media (max-width:860px) { .two { grid-template-columns:1fr; } }
  svg { width:100%; height:230px; display:block; }
  .pill-l { color:var(--green); font-weight:600; }
  .pill-s { color:var(--red); font-weight:600; }
  .pill-c { color:var(--amber); font-weight:600; }
  .controls { display:flex; gap:10px; align-items:center; flex-wrap:wrap; margin-bottom:14px; }
  select, button.act { background:#182446; color:var(--text); border:1px solid #2e4880;
                       padding:8px 12px; border-radius:8px; font-size:13px; font-weight:600; cursor:pointer; }
  footer { color:var(--muted); font-size:12px; text-align:center; margin-top:16px; }
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>NeuCast Commercial Portfolio V4</h1>
      <div class="sub" id="subtitle">Loading live state...</div>
    </div>
    <div>
      <span class="badge">SIM-ONLY · 47 PAIRS V4 · 27 GLOBAL DAILY · LIVE L2 ML</span>
      <a href="/" style="color:#4ea8de;font-size:13px;margin-left:12px;text-decoration:none;">Grafana &rarr;</a>
    </div>
  </header>

  <div class="tabs">
    <button class="tab-btn active" onclick="showTab('port', this)">1. Portfolio V5 Live (47 Pairs)</button>
    <button class="tab-btn" onclick="showTab('ml', this)">2. Orderbook ML &amp; Live P(Y|X) Audit</button>
    <button class="tab-btn" onclick="showTab('oi', this)">3. OI Z-Score &amp; Squeeze Radar</button>
    <button class="tab-btn" onclick="showTab('daily', this)">4. Daily Forecast (27 Global Assets)</button>
    <button class="tab-btn" onclick="showTab('arena', this)">5. Multi-Horizon Arena (1m&middot;5m&middot;15m&middot;1h&middot;4h&middot;1d)</button>
  </div>

  <div id="tab-arena" class="tab-pane">
    <div class="panel">
      <h2>Multi-Horizon Simulated Paper-Trading Books ($10,000 Virtual Capital per Horizon &middot; SIM-ONLY)</h2>
      <div class="sub" id="arena_sub" style="margin-bottom:12px;">Loading multi-horizon simulation books...</div>
      <table>
        <thead>
          <tr>
            <th>Horizon</th><th>Strategy &amp; Universe</th>
            <th class="num">MM Rebate (-0.5bp)</th><th class="num">VIP9 (0bp)</th>
            <th class="num">Maker Equity</th><th class="num">Maker Return</th>
            <th class="num">Retail Equity</th><th class="num">MaxDD</th>
            <th class="num">Bars</th><th class="num">Active Pos</th><th class="num">Live Hit / Cov90</th>
          </tr>
        </thead>
        <tbody id="arena_books_body"></tbody>
      </table>
    </div>
    <div class="panel">
      <h2>Latest Multi-Horizon Forecasts &amp; 90% Adaptive Conformal (NexCP + ACI) Intervals</h2>
      <table>
        <thead>
          <tr>
            <th>Horizon</th><th>Symbol</th><th class="num">Entry Px</th>
            <th class="num">Point Forecast</th><th class="num">90% ACI Interval</th>
            <th class="num">Target P50 / 30d</th><th class="num">Sim Weight</th>
          </tr>
        </thead>
        <tbody id="arena_fc_body"></tbody>
      </table>
    </div>
    <div class="panel">
      <h2>High-Leverage Perpetual Futures League (SIM-ONLY)</h2>
      <div class="sub" style="margin-bottom:12px;">Independent $10,000 paper accounts with isolated-margin loss caps. No exchange orders are enabled.</div>
      <table>
        <thead><tr><th>Bot</th><th>Strategy</th><th class="num">Equity</th><th class="num">Return</th><th class="num">MaxDD</th><th class="num">Trades</th><th class="num">Open</th><th class="num">Liquidations</th></tr></thead>
        <tbody id="arena_hl_body"></tbody>
      </table>
    </div>
  </div>

  <div id="tab-port" class="tab-pane active">
    <div class="grid">
      <div class="card"><div class="label">Equity (Retail 5bp)</div><div class="val" id="eq_ret">—</div><div class="sub" id="eq_ret_sub">—</div></div>
      <div class="card"><div class="label">Equity (VIP Maker 2bp)</div><div class="val" id="eq_mak">—</div><div class="sub" id="eq_mak_sub">—</div></div>
      <div class="card"><div class="label">Gross Perp Leverage</div><div class="val" id="lev">—</div><div class="sub" id="carry_sub">—</div></div>
      <div class="card"><div class="label">Net BTC-Beta Exposure</div><div class="val" id="beta">—</div><div class="sub" id="bars_sub">—</div></div>
      <div class="card"><div class="label">Cum. Funding Yield</div><div class="val" id="fund">—</div><div class="sub" id="turn_sub">—</div></div>
    </div>

    <div class="panel">
      <h2>Forward Equity Curve (USD — Green: VIP Maker 2bp, Blue: Retail Taker 5bp)</h2>
      <svg id="chart" viewBox="0 0 800 220" preserveAspectRatio="none"></svg>
    </div>

    <div class="two">
      <div class="panel">
        <h2>Active Positions (Top Weights by |Exposure|)</h2>
        <table>
          <thead><tr><th>Symbol</th><th class="num">Perp Weight</th><th class="num">Spot Carry</th><th class="num">Net Perp</th></tr></thead>
          <tbody id="pos_body"></tbody>
        </table>
      </div>
      <div class="panel">
        <h2>Recent 4h Closed Bars</h2>
        <table>
          <thead><tr><th>Bar (UTC)</th><th class="num">Gross bp</th><th class="num">Fund bp</th><th class="num">Net 5bp</th><th class="num">Eq 5bp</th></tr></thead>
          <tbody id="led_body"></tbody>
        </table>
      </div>
    </div>
  </div>

  <div id="tab-ml" class="tab-pane">
    <div class="panel">
      <h2>Live Microstructure ML, P(X) KS-Drift &amp; Realized P(Y|X) Scoreboard (MacBook 23d · 5.87M 1s Rows)</h2>
      <div class="sub" id="ml_sub" style="margin-bottom:12px;">Loading ML signals...</div>
      <table>
        <thead>
          <tr>
            <th>Slot</th><th>Gate</th><th class="num">Spot Px</th><th class="num">Basis bp</th>
            <th class="num">P(Up)</th><th class="num">90% Conformal</th>
            <th>Signal</th><th class="num">Med KS</th><th>P(X) Drift</th>
            <th class="num">Live Settled / Acc</th><th>P(Y|X) Audit</th><th class="num">Holdout AUC/ECE</th>
          </tr>
        </thead>
        <tbody id="ml_body"></tbody>
      </table>
    </div>
  </div>

  <div id="tab-oi" class="tab-pane">
    <div class="panel">
      <h2>Derivatives Squeeze &amp; Unusual Flow Alerts (7d OI Z-Score + Crowd L/S)</h2>
      <div class="sub" id="sq_sub" style="margin-bottom:12px;">Scanning 47 pairs...</div>
      <table>
        <thead>
          <tr>
            <th>Symbol</th><th>Alert Type</th><th class="num">Score</th>
            <th class="num">OI (USD)</th><th class="num">24h OI &Delta;%</th><th class="num">7d OI Z</th>
            <th class="num">Top Trader L/S</th><th class="num">Global L/S</th><th class="num">Taker Buy/Sell</th>
          </tr>
        </thead>
        <tbody id="sq_body"></tbody>
      </table>
    </div>
    <div class="panel">
      <h2>Top 20 Open Interest Leaderboard (Longitudinal 15m DB · 47,000+ Rows)</h2>
      <table>
        <thead>
          <tr>
            <th>Symbol</th><th class="num">Open Interest (USD)</th><th class="num">24h OI &Delta;%</th>
            <th class="num">7d OI Z</th><th class="num">Top L/S</th><th class="num">Global L/S</th>
            <th class="num">Taker B/S</th><th>Status</th>
          </tr>
        </thead>
        <tbody id="oi_body"></tbody>
      </table>
    </div>
  </div>

  <div id="tab-daily" class="tab-pane">
    <div class="panel">
      <div class="controls">
        <label style="font-size:13px;color:var(--muted);">Asset (27 MacBook-trained bundles):</label>
        <select id="daily_ticker" onchange="loadDailyForecast()"></select>
        <select id="daily_days" onchange="loadDailyForecast()">
          <option value="14">14 Days Horizon</option>
          <option value="30" selected>30 Days Horizon</option>
          <option value="45">45 Days Horizon</option>
        </select>
        <button class="act" onclick="loadDailyForecast()">Run Live Forecast</button>
      </div>
      <div class="grid" id="daily_cards">
        <div class="card"><div class="label">Last Close</div><div class="val" id="d_px">—</div><div class="sub" id="d_asof">—</div></div>
        <div class="card"><div class="label">Median Target (P50)</div><div class="val" id="d_p50">—</div><div class="sub" id="d_ret">—</div></div>
        <div class="card"><div class="label">90% Conformal Range</div><div class="val" id="d_band" style="font-size:18px;">—</div><div class="sub" id="d_cov">—</div></div>
        <div class="card"><div class="label">Meta-Label Signal</div><div class="val" id="d_sig">—</div><div class="sub" id="d_conf">—</div></div>
        <div class="card"><div class="label">OOS Holdout Audit</div><div class="val" id="d_mape">—</div><div class="sub" id="d_r2">—</div></div>
      </div>
      <h2 id="daily_chart_title">60-Day History &amp; Split-Conformal Forecast Fan (50% &amp; 90% Bands)</h2>
      <svg id="daily_svg" viewBox="0 0 860 260" preserveAspectRatio="none" style="height:260px;"></svg>
    </div>
  </div>

  <footer>
    Audited V4 Reference (47 Pairs, 2.82y OOS, Prefix-Diff 0.0): VIP Maker 2bp Total +108.1%, CAGR +29.6%, Sharpe +2.35 (p=0.0005), MaxDD -6.8% · Retail 5bp Total +94.3%, CAGR +26.5%, Sharpe +2.13, MaxDD -7.0%.
  </footer>
</div>
<script>
const BASE = window.location.pathname.endsWith('/') ? window.location.pathname : window.location.pathname + '/';
let dailyInitialized = false;
function fmtUsd(x){ return '$' + Number(x || 0).toLocaleString('en-US', {minimumFractionDigits:2, maximumFractionDigits:2}); }
function fmtPct(x){ return (x >= 0 ? '+' : '') + Number(x || 0).toFixed(2) + '%'; }
function showTab(id, btn){
  document.querySelectorAll('.tab-pane').forEach(el => el.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(el => el.classList.remove('active'));
  document.getElementById('tab-' + id).classList.add('active');
  btn.classList.add('active');
  if (id === 'daily' && !dailyInitialized) { initDailyTab(); }
}

function drawChart(rows, initCap) {
  const svg = document.getElementById('chart');
  const pts = [{ts:'Start', ret:initCap, mak:initCap}].concat(rows.map(r => ({ts:r.bar_ts, ret:r.equity_retail_usd, mak:r.equity_maker_usd})));
  const vals = pts.flatMap(p => [p.ret, p.mak]);
  const lo = Math.min(...vals) * 0.999, hi = Math.max(...vals) * 1.001;
  const span = Math.max(hi - lo, 1.0);
  const W = 800, H = 220, pad = 18;
  const xAt = i => pad + (pts.length > 1 ? (i / (pts.length - 1)) * (W - 2*pad) : (W - 2*pad)/2);
  const yAt = v => H - pad - ((v - lo) / span) * (H - 2*pad);
  const pathOf = key => pts.map((p,i) => (i===0?'M':'L') + xAt(i).toFixed(1) + ',' + yAt(p[key]).toFixed(1)).join(' ');
  const yBase = yAt(initCap).toFixed(1);
  svg.innerHTML =
    `<line x1="${pad}" y1="${yBase}" x2="${W-pad}" y2="${yBase}" stroke="#2b3a63" stroke-dasharray="4 4" stroke-width="1"/>` +
    `<path d="${pathOf('mak')}" fill="none" stroke="#2ecc71" stroke-width="2.4"/>` +
    `<path d="${pathOf('ret')}" fill="none" stroke="#4ea8de" stroke-width="2.2"/>` +
    `<text x="${pad+4}" y="${pad+10}" fill="#8fa2cb" font-size="11">${fmtUsd(hi)}</text>` +
    `<text x="${pad+4}" y="${H-6}" fill="#8fa2cb" font-size="11">${fmtUsd(lo)}</text>`;
}

function drawDailyFan(data) {
  const svg = document.getElementById('daily_svg');
  const hist = data.history_60d || [];
  const fan = data.forecast_fan || [];
  if (!hist.length || !fan.length) return;
  const nH = hist.length, nF = fan.length, nTot = nH + nF;
  const allVals = hist.map(h => h.close).concat(fan.flatMap(f => [f.p05, f.p95]));
  const lo = Math.min(...allVals) * 0.985, hi = Math.max(...allVals) * 1.015;
  const span = Math.max(hi - lo, 1e-6);
  const W = 860, H = 260, pad = 22;
  const xAt = idx => pad + (idx / Math.max(1, nTot - 1)) * (W - 2*pad);
  const yAt = v => H - pad - ((v - lo) / span) * (H - 2*pad);

  const histPath = hist.map((h, i) => (i===0?'M':'L') + xAt(i).toFixed(1) + ',' + yAt(h.close).toFixed(1)).join(' ');
  const anchor = {p05:data.last_close, p25:data.last_close, p50:data.last_close, p75:data.last_close, p95:data.last_close};
  const fPts = [anchor].concat(fan);
  const fX = j => xAt(nH - 1 + j).toFixed(1);

  const poly = (loKey, hiKey) => {
    const up = fPts.map((p, j) => fX(j) + ',' + yAt(p[hiKey]).toFixed(1));
    const dn = fPts.slice().reverse().map((p, rj) => fX(fPts.length - 1 - rj) + ',' + yAt(p[loKey]).toFixed(1));
    return up.concat(dn).join(' ');
  };
  const medPath = fPts.map((p, j) => (j===0?'M':'L') + fX(j) + ',' + yAt(p.p50).toFixed(1)).join(' ');
  const xSplit = xAt(nH - 1).toFixed(1);

  svg.innerHTML =
    `<polygon points="${poly('p05','p95')}" fill="#4ea8de" fill-opacity="0.16"/>` +
    `<polygon points="${poly('p25','p75')}" fill="#4ea8de" fill-opacity="0.30"/>` +
    `<line x1="${xSplit}" y1="${pad}" x2="${xSplit}" y2="${H-pad}" stroke="#f4c430" stroke-dasharray="4 4" stroke-width="1.2"/>` +
    `<path d="${histPath}" fill="none" stroke="#e8eefc" stroke-width="2.1"/>` +
    `<path d="${medPath}" fill="none" stroke="#2ecc71" stroke-width="2.3"/>` +
    `<text x="${pad+4}" y="${pad+10}" fill="#8fa2cb" font-size="11">${hi.toFixed(2)}</text>` +
    `<text x="${pad+4}" y="${H-6}" fill="#8fa2cb" font-size="11">${lo.toFixed(2)}</text>` +
    `<text x="${Number(xSplit)+6}" y="${pad+12}" fill="#f4c430" font-size="11">Forecast Start (${data.as_of_date})</text>`;
}

async function initDailyTab() {
  dailyInitialized = true;
  const sel = document.getElementById('daily_ticker');
  const res = await fetch(BASE + 'api/daily/tickers');
  const items = await res.json();
  sel.innerHTML = items.map(it =>
    `<option value="${it.ticker}" ${it.ticker==='AAPL'?'selected':''}>${it.ticker} — ${it.asset} [${it.asset_class}]</option>`
  ).join('');
  await loadDailyForecast();
}

async function loadDailyForecast() {
  const tk = document.getElementById('daily_ticker').value || 'AAPL';
  const days = document.getElementById('daily_days').value || '30';
  document.getElementById('daily_chart_title').textContent = `Loading live Yahoo OHLCV & Conformal Fan for ${tk}...`;
  try {
    const res = await fetch(BASE + `api/daily/forecast?ticker=${encodeURIComponent(tk)}&days=${days}`);
    const d = await res.json();
    document.getElementById('d_px').textContent = '$' + Number(d.last_close).toLocaleString();
    document.getElementById('d_asof').textContent = `As of ${d.as_of_date} · Ann Vol ${d.ann_realized_vol_pct}%`;
    document.getElementById('d_p50').textContent = '$' + Number(d.pred_end_p50).toLocaleString();
    const rCls = d.pred_end_return_pct >= 0 ? 'pos' : 'neg';
    document.getElementById('d_ret').innerHTML = `<span class="${rCls}">${fmtPct(d.pred_end_return_pct)}</span> (${d.pred_horizon_days}d) · 1d: ${fmtPct(d.pred_1d_return_pct)}`;
    document.getElementById('d_band').textContent = `$${Number(d.pred_end_90_interval[0]).toFixed(2)} .. $${Number(d.pred_end_90_interval[1]).toFixed(2)}`;
    const m = d.oos_metrics || {};
    document.getElementById('d_cov').textContent = `OOS 90% Coverage: ${m.conformal_90_coverage_pct || '—'}%`;
    const sCls = d.meta_signal === 'LONG' ? 'pos' : (d.meta_signal === 'SHORT' ? 'neg' : 'amb');
    document.getElementById('d_sig').innerHTML = `<span class="${sCls}">${d.meta_signal}</span>`;
    document.getElementById('d_conf').textContent = `Meta-Conf: ${d.meta_confidence_pct}% · Size: ${d.recommended_size_pct}%`;
    document.getElementById('d_mape').textContent = `MAPE ${m.mape_pct || '—'}%`;
    document.getElementById('d_r2').textContent = `R² ${m.r2 || '—'} · MetaTop35 DA ${m.meta_top35_dir_acc_pct || '—'}%`;
    document.getElementById('daily_chart_title').textContent = `${d.ticker} (${d.asset}) — 60d History & ${d.pred_horizon_days}d Split-Conformal Fan (50% / 90% Bands)`;
    drawDailyFan(d);
  } catch (e) {
    document.getElementById('daily_chart_title').textContent = 'Forecast error: ' + e;
  }
}

async function refresh() {
  try {
    const [sRes, lRes, mRes, aRes] = await Promise.all([
      fetch(BASE + 'api/state'),
      fetch(BASE + 'api/ledger?limit=120'),
      fetch(BASE + 'api/ml'),
      fetch(BASE + 'api/arena')
    ]);
    const st = await sRes.json();
    const led = await lRes.json();
    const ml = await mRes.json();
    const ar = await aRes.json();
    const cap = st.initial_capital_usd || 10000;

    document.getElementById('arena_sub').textContent =
      `Updated: ${ar.updated_at_utc || 'initializing'} · Independent $10,000 paper books across 6 horizons + 4h 3.5x Turbo Futures & HFT MM Rebate`;
    const arenaRows = (ar.horizons_summary || []).slice();
    if (ar.turbo_4h_35x) { arenaRows.push(ar.turbo_4h_35x); }
    document.getElementById('arena_books_body').innerHTML = arenaRows.map(h => {
      const rCls = h.return_maker_pct >= 0 ? 'pos' : 'neg';
      const mmEq = h.equity_mm_rebate_usd != null ? h.equity_mm_rebate_usd : h.equity_gross_usd;
      const mmCls = mmEq >= 10000 ? 'pos' : '';
      const accStr = (h.live_dir_acc_pct != null ? `${h.live_dir_acc_pct}%` : '—') +
                     ' / ' + (h.live_cov90_pct != null ? `${h.live_cov90_pct}%` : '—');
      return `<tr><td><b>${h.horizon}</b></td><td>${h.label}</td>` +
             `<td class="num ${mmCls}"><b>${fmtUsd(mmEq)}</b></td>` +
             `<td class="num">${fmtUsd(h.equity_gross_usd)}</td>` +
             `<td class="num"><b>${fmtUsd(h.equity_maker_usd)}</b></td>` +
             `<td class="num ${rCls}"><b>${fmtPct(h.return_maker_pct)}</b></td>` +
             `<td class="num">${fmtUsd(h.equity_retail_usd)}</td>` +
             `<td class="num">${Number(h.max_dd_maker_pct||0).toFixed(2)}%</td>` +
             `<td class="num">${h.n_bars_processed}</td>` +
             `<td class="num">${h.n_active_positions}</td>` +
             `<td class="num">${accStr}</td></tr>`;
    }).join('');

    const bks = ar.books || {};
    const fcRows = [];
    ['1m','5m','15m','1h','1d'].forEach(hz => {
      const list = ((bks[hz] || {}).latest_forecasts || []).slice(0, hz === '1d' ? 8 : 5);
      list.forEach(f => fcRows.push(Object.assign({hz}, f)));
    });
    document.getElementById('arena_fc_body').innerHTML = fcRows.map(f => {
      const pCls = f.pred_ret_pct >= 0 ? 'pos' : 'neg';
      const wCls = f.position_weight > 0 ? 'pill-l' : (f.position_weight < 0 ? 'pill-s' : '');
      const tgt = f.pred_30d_ret_pct != null ? `30d: ${fmtPct(f.pred_30d_ret_pct)}` : `$${Number(f.target_price_p50||0).toLocaleString()}`;
      return `<tr><td><b>${f.hz}</b></td><td><b>${f.symbol}</b></td>` +
             `<td class="num">$${Number(f.entry_price||0).toLocaleString()}</td>` +
             `<td class="num ${pCls}">${fmtPct(f.pred_ret_pct)}</td>` +
             `<td class="num">[${fmtPct(f.lo90_ret_pct)}, ${fmtPct(f.hi90_ret_pct)}]</td>` +
             `<td class="num">${tgt}</td>` +
             `<td class="num ${wCls}">${(Number(f.position_weight||0)*100).toFixed(1)}%</td></tr>`;
    }).join('');
    const hlRows = ar.high_leverage_league || [];
    document.getElementById('arena_hl_body').innerHTML = hlRows.map(b => {
      const rCls = Number(b.return_pct || 0) >= 0 ? 'pos' : 'neg';
      return `<tr><td><b>${b.bot_id}</b></td><td>${b.label || ''}</td>` +
             `<td class="num">${fmtUsd(b.equity_usd)}</td>` +
             `<td class="num ${rCls}">${fmtPct(b.return_pct)}</td>` +
             `<td class="num">${Number(b.max_dd_pct || 0).toFixed(2)}%</td>` +
             `<td class="num">${b.n_trades_closed || 0}</td>` +
             `<td class="num">${b.n_active_positions || 0}</td>` +
             `<td class="num">${b.n_liquidations || 0}</td></tr>`;
    }).join('');
    const retP = ((st.equity_retail_usd / cap) - 1) * 100;
    const makP = ((st.equity_maker_usd / cap) - 1) * 100;
    const sb = ml.live_scoreboard || {};

    document.getElementById('subtitle').textContent =
      `Engine: ${st.engine_version || 'v4'} · Last 4h bar: ${st.last_bar_ts || 'pending'} · ML bundles: ${ml.n_active_bundles || 0} (settled: ${sb.total_settled || 0}) · OI DB: ${ml.oi_crowding_count || 0} pairs`;
    document.getElementById('eq_ret').textContent = fmtUsd(st.equity_retail_usd);
    document.getElementById('eq_ret_sub').innerHTML = `<span class="${retP>=0?'pos':'neg'}">${fmtPct(retP)}</span> · MaxDD ${Number(st.max_dd_retail_pct||0).toFixed(2)}%`;
    document.getElementById('eq_mak').textContent = fmtUsd(st.equity_maker_usd);
    document.getElementById('eq_mak_sub').innerHTML = `<span class="${makP>=0?'pos':'neg'}">${fmtPct(makP)}</span> · MaxDD ${Number(st.max_dd_maker_pct||0).toFixed(2)}%`;
    document.getElementById('lev').textContent = Number(st.gross_perp_leverage||0).toFixed(2) + 'x';
    document.getElementById('carry_sub').textContent = `Spot Carry: ${Number(st.gross_spot_exposure||0).toFixed(2)}x`;
    document.getElementById('beta').textContent = (st.net_market_beta>=0?'+':'') + Number(st.net_market_beta||0).toFixed(3) + 'x';
    document.getElementById('bars_sub').textContent = `Bars processed: ${st.n_bars_processed || 0}`;
    document.getElementById('fund').textContent = fmtPct(st.cum_funding_pnl_pct || 0);
    document.getElementById('turn_sub').textContent = `Cum. Turnover: ${Number(st.cum_turnover||0).toFixed(2)}x`;

    drawChart(led, cap);

    const wp = st.w_perp || {}, wc = st.w_carry || {};
    const syms = Array.from(new Set([...Object.keys(wp), ...Object.keys(wc)]));
    syms.sort((a,b) => (Math.abs(wp[b]||0)+Math.abs(wc[b]||0)) - (Math.abs(wp[a]||0)+Math.abs(wc[a]||0)));
    document.getElementById('pos_body').innerHTML = syms.slice(0, 16).map(s => {
      const p = Number(wp[s]||0)*100, c = Number(wc[s]||0)*100, net = p - c;
      const cls = p > 0.05 ? 'pill-l' : (p < -0.05 ? 'pill-s' : '');
      return `<tr><td><b>${s}</b></td><td class="num ${cls}">${p>=0?'+':''}${p.toFixed(2)}%</td>` +
             `<td class="num ${c>0?'pill-c':''}">${c>0?'+'+c.toFixed(2)+'%':'—'}</td>` +
             `<td class="num">${net>=0?'+':''}${net.toFixed(2)}%</td></tr>`;
    }).join('');

    document.getElementById('led_body').innerHTML = led.slice(-16).reverse().map(r => {
      const cls = r.net_retail_bps >= 0 ? 'pos' : 'neg';
      return `<tr><td>${String(r.bar_ts).slice(5,16)}</td>` +
             `<td class="num">${r.gross_ret_bps>=0?'+':''}${Number(r.gross_ret_bps).toFixed(2)}</td>` +
             `<td class="num">${r.funding_ret_bps>=0?'+':''}${Number(r.funding_ret_bps).toFixed(2)}</td>` +
             `<td class="num ${cls}">${r.net_retail_bps>=0?'+':''}${Number(r.net_retail_bps).toFixed(2)}</td>` +
             `<td class="num">${fmtUsd(r.equity_retail_usd)}</td></tr>`;
    }).join('');

    const aggAcc = sb.aggregate_live_acc_pct != null ? `${sb.aggregate_live_acc_pct}%` : 'warming up';
    document.getElementById('ml_sub').textContent =
      `Updated: ${ml.updated_at_utc || 'pending'} · 36h 1s rows: ${Number(ml.n_1s_rows_window||0).toLocaleString()} · Live P(Y|X) settled: ${sb.total_settled||0} (pending: ${sb.total_pending||0}, agg hit-rate: ${aggAcc})`;
    document.getElementById('ml_body').innerHTML = (ml.signals || []).map(s => {
      const sigCls = s.hysteresis_signal === 'LONG' ? 'pill-l' : (s.hysteresis_signal === 'SHORT' ? 'pill-s' : '');
      const dr = s.drift || {};
      const drCls = dr.status === 'OK' ? 'pos' : (dr.status === 'WARN' ? 'amb' : 'neg');
      const gCls = s.gate_passed !== false ? 'pos' : 'amb';
      const basis = s.spot_perp_basis_bps != null ? (s.spot_perp_basis_bps>=0?'+':'') + Number(s.spot_perp_basis_bps).toFixed(2) : '—';
      const cf = s.conformal_90_bps || [0,0];
      const lsb = s.live_scoreboard || {};
      const lAcc = lsb.live_dir_acc_pct != null ? `${lsb.n_directional} / ${lsb.live_dir_acc_pct}%` : `${lsb.n_settled||0} / warm`;
      const cdSt = lsb.concept_drift_status || 'WARMING_UP';
      const cdCls = cdSt === 'HEALTHY' ? 'pos' : (cdSt === 'WARMING_UP' ? 'amb' : 'neg');
      return `<tr><td><b>${s.slot}</b></td><td class="${gCls}">${s.gate_passed !== false ? 'PASS' : 'LOW-N'}</td>` +
             `<td class="num">$${Number(s.spot_microprice).toLocaleString()}</td>` +
             `<td class="num">${basis}</td>` +
             `<td class="num"><b>${(Number(s.prob_up)*100).toFixed(1)}%</b></td>` +
             `<td class="num">[${cf[0]}, +${cf[1]}] bp</td>` +
             `<td class="${sigCls}">${s.hysteresis_signal}</td>` +
             `<td class="num">${Number(dr.median_ks||0).toFixed(3)}</td>` +
             `<td class="${drCls}"><b>${dr.status||'—'}</b></td>` +
             `<td class="num">${lAcc}</td>` +
             `<td class="${cdCls}">${cdSt}</td>` +
             `<td class="num">${Number(s.holdout_auc).toFixed(3)} / ${Number(s.holdout_ece).toFixed(3)}</td></tr>`;
    }).join('');

    const sqList = ml.oi_squeeze_alerts || [];
    document.getElementById('sq_sub').textContent =
      `Active derivatives crowding / OI expansion anomalies: ${sqList.length} of ${ml.oi_crowding_count || 0} pairs`;
    document.getElementById('sq_body').innerHTML = (sqList.length ? sqList : [{symbol:'—', squeeze_status:'NO_EXTREME_SQUEEZE', squeeze_score:0, open_interest_usd:0, oi_chg_24h_pct:0, oi_zscore_7d:0, top_ls_ratio:1, global_ls_ratio:1, taker_buy_sell_ratio:1}]).map(r => {
      const aCls = String(r.squeeze_status).includes('SHORT') || r.squeeze_status==='BULL_FLOW' ? 'pos' : (String(r.squeeze_status).includes('LONG') || r.squeeze_status==='BEAR_FLOW' ? 'neg' : 'amb');
      return `<tr><td><b>${r.symbol}</b></td><td class="${aCls}"><b>${r.squeeze_status}</b></td>` +
             `<td class="num">${Number(r.squeeze_score||0).toFixed(2)}</td>` +
             `<td class="num">$${(Number(r.open_interest_usd||0)/1e6).toFixed(1)}M</td>` +
             `<td class="num">${fmtPct(r.oi_chg_24h_pct||0)}</td>` +
             `<td class="num">${Number(r.oi_zscore_7d||0).toFixed(2)}&sigma;</td>` +
             `<td class="num">${Number(r.top_ls_ratio||1).toFixed(2)}</td>` +
             `<td class="num">${Number(r.global_ls_ratio||1).toFixed(2)}</td>` +
             `<td class="num">${Number(r.taker_buy_sell_ratio||1).toFixed(3)}</td></tr>`;
    }).join('');

    document.getElementById('oi_body').innerHTML = (ml.oi_crowding_top || []).map(r => {
      const stCls = r.squeeze_status === 'NORMAL' ? '' : 'amb';
      return `<tr><td><b>${r.symbol}</b></td>` +
             `<td class="num">$${(Number(r.open_interest_usd||0)/1e6).toFixed(1)}M</td>` +
             `<td class="num">${fmtPct(r.oi_chg_24h_pct||0)}</td>` +
             `<td class="num">${Number(r.oi_zscore_7d||0).toFixed(2)}&sigma;</td>` +
             `<td class="num">${Number(r.top_ls_ratio||1).toFixed(2)}</td>` +
             `<td class="num">${Number(r.global_ls_ratio||1).toFixed(2)}</td>` +
             `<td class="num">${Number(r.taker_buy_sell_ratio||1).toFixed(3)}</td>` +
             `<td class="${stCls}">${r.squeeze_status||'NORMAL'}</td></tr>`;
    }).join('');
  } catch (e) {
    document.getElementById('subtitle').textContent = 'Error loading live state: ' + e;
  }
}
refresh();
setInterval(refresh, 30000);
</script>
</body>
</html>
"""


def create_portfolio_web_app(
    state_dir: Path | None = None,
    daily_weights_dir: Path | None = None,
) -> FastAPI:
    sdir = state_dir or DEFAULT_STATE_DIR
    ddir = daily_weights_dir or DEFAULT_DAILY_WEIGHTS_DIR
    app = FastAPI(title="NeuCast Quant Terminal V4", docs_url=None, redoc_url=None)

    @app.get("/health")
    def health() -> dict[str, Any]:
        st = _read_state(sdir)
        ml = _read_ml_state(sdir)
        sb = ml.get("live_scoreboard") or {}
        return {
            "status": "ok",
            "is_paper_only": True,
            "n_bars_processed": st.get("n_bars_processed", 0),
            "last_bar_ts": st.get("last_bar_ts"),
            "n_active_ml_bundles": ml.get("n_active_bundles", 0),
            "ml_settled_predictions": sb.get("total_settled", 0),
            "oi_symbols_tracked": ml.get("oi_crowding_count", 0),
            "daily_bundles_available": len(_list_daily_tickers(ddir)),
        }

    @app.get("/api/state")
    def api_state() -> dict[str, Any]:
        return _read_state(sdir)

    @app.get("/api/ledger")
    def api_ledger(limit: int = Query(default=200, ge=1, le=1000)) -> list[dict[str, Any]]:
        return _read_ledger(sdir, limit=limit)

    @app.get("/api/ml")
    def api_ml() -> dict[str, Any]:
        return _read_ml_state(sdir)

    @app.get("/api/arena")
    def api_arena() -> dict[str, Any]:
        return _read_arena_state(sdir)

    @app.get("/api/squeezes")
    def api_squeezes() -> list[dict[str, Any]]:
        return list(_read_ml_state(sdir).get("oi_squeeze_alerts") or [])

    @app.get("/api/scoreboard")
    def api_scoreboard() -> dict[str, Any]:
        return dict(_read_ml_state(sdir).get("live_scoreboard") or {})

    @app.get("/api/daily/tickers")
    def api_daily_tickers() -> list[dict[str, Any]]:
        return _list_daily_tickers(ddir)

    @app.get("/api/daily/forecast")
    def api_daily_forecast(
        ticker: str = Query(default="AAPL", max_length=20),
        days: int = Query(default=30, ge=5, le=60),
    ) -> dict[str, Any]:
        try:
            return forecast_daily_live(ticker, weights_root=ddir, days_ahead=days)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Forecast failed: {exc}") from exc

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> HTMLResponse:
        return HTMLResponse(_DASHBOARD_HTML)

    return app


app = create_portfolio_web_app()
