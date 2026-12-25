"""Lightweight read-only FastAPI NeuCast Quant Terminal & JSON API.

Serves (strictly READ-ONLY, <60 MB RAM, zero external CDN dependencies):
  - ``GET /``             — Multi-tab responsive dark-mode Quant Terminal:
                              1) Portfolio V4 Live (47 pairs, equity SVG, risk, ledger)
                              2) Live Orderbook ML & KS-Drift (MacBook-trained 23d L2 bundles)
                              3) 47-Pair Open Interest & Derivatives Crowding
  - ``GET /api/state``    — Current V4 paper-trading state JSON (SIM-ONLY).
  - ``GET /api/ledger``   — Recent 4h ledger history JSON (up to 1000 bars).
  - ``GET /api/ml``       — Live MacBook-trained HFT ML signals, KS-drift & OI summary.
  - ``GET /health``       — Health check for nginx/systemd.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse

DEFAULT_STATE_DIR = Path(os.environ.get("NEUCAST_PORTFOLIO_STATE_DIR", "/var/lib/neucast-portfolio-paper"))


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
            "oi_crowding_count": 0,
            "oi_crowding_top": [],
        }
    return json.loads(fp.read_text(encoding="utf-8"))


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
  .wrap { max-width:1240px; margin:0 auto; }
  header { display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center;
           gap:12px; margin-bottom:16px; border-bottom:1px solid var(--border); padding-bottom:14px; }
  h1 { margin:0; font-size:22px; letter-spacing:0.2px; }
  .badge { display:inline-block; padding:4px 10px; border-radius:999px; font-size:12px;
           font-weight:600; background:#19284d; color:var(--blue); border:1px solid #2e4880; }
  .tabs { display:flex; gap:8px; margin-bottom:18px; flex-wrap:wrap; }
  .tab-btn { background:#121a30; color:var(--muted); border:1px solid var(--border);
             padding:8px 16px; border-radius:8px; font-size:13px; font-weight:600; cursor:pointer; }
  .tab-btn.active { background:#1b2c57; color:var(--text); border-color:#4ea8de; }
  .tab-pane { display:none; }
  .tab-pane.active { display:block; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:14px; margin-bottom:18px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; }
  .label { font-size:12px; color:var(--muted); text-transform:uppercase; letter-spacing:0.5px; }
  .val { font-size:24px; font-weight:700; margin-top:6px; }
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
  svg { width:100%; height:220px; display:block; }
  .pill-l { color:var(--green); font-weight:600; }
  .pill-s { color:var(--red); font-weight:600; }
  .pill-c { color:var(--amber); font-weight:600; }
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
      <span class="badge">SIM-ONLY · 47 PAIRS · VOL-CAPPED BETA-NEUTRAL · LIVE L2 ML</span>
      <a href="/" style="color:#4ea8de;font-size:13px;margin-left:12px;text-decoration:none;">Grafana &rarr;</a>
    </div>
  </header>

  <div class="tabs">
    <button class="tab-btn active" onclick="showTab('port', this)">Portfolio V4 Live (47 Pairs)</button>
    <button class="tab-btn" onclick="showTab('ml', this)">Orderbook ML &amp; KS-Drift (23d Bundles)</button>
    <button class="tab-btn" onclick="showTab('oi', this)">Open Interest &amp; Crowding (47 Pairs)</button>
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
      <h2>Live Microstructure ML Signals &amp; Covariate-Shift Monitor (Trained on MacBook · 5.87M 1s L2 Rows)</h2>
      <div class="sub" id="ml_sub" style="margin-bottom:12px;">Loading ML signals...</div>
      <table>
        <thead>
          <tr>
            <th>Slot</th><th>Gate</th><th class="num">Spot Px</th><th class="num">Basis bp</th>
            <th class="num">P(Up)</th><th class="num">E[Move] bp</th><th class="num">90% Conformal</th>
            <th>Hysteresis</th><th class="num">Median KS</th><th>Drift</th><th class="num">OOS AUC / ECE</th>
          </tr>
        </thead>
        <tbody id="ml_body"></tbody>
      </table>
    </div>
  </div>

  <div id="tab-oi" class="tab-pane">
    <div class="panel">
      <h2>Top Open Interest &amp; Crowd Positioning (15m Longitudinal DB · 47 Pairs)</h2>
      <div class="sub" id="oi_sub" style="margin-bottom:12px;">Loading OI &amp; crowding snapshot...</div>
      <table>
        <thead>
          <tr>
            <th>Symbol</th><th class="num">Open Interest (USD)</th>
            <th class="num">Top Trader L/S</th><th class="num">Global Acct L/S</th>
            <th class="num">Taker Buy/Sell</th>
          </tr>
        </thead>
        <tbody id="oi_body"></tbody>
      </table>
    </div>
  </div>

  <footer>
    Audited V4 Reference (47 Pairs, 2.82y OOS, Prefix-Diff 0.0): VIP Maker 2bp Total +108.1%, CAGR +29.6%, Sharpe +2.35 (p=0.0005), MaxDD -6.8% · Retail 5bp Total +94.3%, CAGR +26.5%, Sharpe +2.13, MaxDD -7.0% · Auto-refreshes every 30s.
  </footer>
</div>
<script>
const BASE = window.location.pathname.endsWith('/') ? window.location.pathname : window.location.pathname + '/';
function fmtUsd(x){ return '$' + Number(x || 0).toLocaleString('en-US', {minimumFractionDigits:2, maximumFractionDigits:2}); }
function fmtPct(x){ return (x >= 0 ? '+' : '') + Number(x || 0).toFixed(2) + '%'; }
function showTab(id, btn){
  document.querySelectorAll('.tab-pane').forEach(el => el.classList.remove('active'));
  document.querySelectorAll('.tab-btn').forEach(el => el.classList.remove('active'));
  document.getElementById('tab-' + id).classList.add('active');
  btn.classList.add('active');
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

async function refresh() {
  try {
    const [sRes, lRes, mRes] = await Promise.all([
      fetch(BASE + 'api/state'),
      fetch(BASE + 'api/ledger?limit=120'),
      fetch(BASE + 'api/ml')
    ]);
    const st = await sRes.json();
    const led = await lRes.json();
    const ml = await mRes.json();
    const cap = st.initial_capital_usd || 10000;
    const retP = ((st.equity_retail_usd / cap) - 1) * 100;
    const makP = ((st.equity_maker_usd / cap) - 1) * 100;

    document.getElementById('subtitle').textContent =
      `Engine: ${st.engine_version || 'v4'} · Last 4h bar: ${st.last_bar_ts || 'pending'} · Universe: ${(st.symbols||[]).length} pairs · Active ML bundles: ${ml.n_active_bundles || 0}`;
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

    document.getElementById('ml_sub').textContent =
      `Updated: ${ml.updated_at_utc || 'pending'} · 36h 1s L2 window: ${Number(ml.n_1s_rows_window||0).toLocaleString()} rows`;
    document.getElementById('ml_body').innerHTML = (ml.signals || []).map(s => {
      const sigCls = s.hysteresis_signal === 'LONG' ? 'pill-l' : (s.hysteresis_signal === 'SHORT' ? 'pill-s' : '');
      const dr = s.drift || {};
      const drCls = dr.status === 'OK' ? 'pos' : (dr.status === 'WARN' ? 'amb' : 'neg');
      const gCls = s.gate_passed !== false ? 'pos' : 'amb';
      const basis = s.spot_perp_basis_bps != null ? (s.spot_perp_basis_bps>=0?'+':'') + Number(s.spot_perp_basis_bps).toFixed(2) : '—';
      const cf = s.conformal_90_bps || [0,0];
      return `<tr><td><b>${s.slot}</b></td><td class="${gCls}">${s.gate_passed !== false ? 'PASS' : 'LOW-N'}</td>` +
             `<td class="num">$${Number(s.spot_microprice).toLocaleString()}</td>` +
             `<td class="num">${basis}</td>` +
             `<td class="num"><b>${(Number(s.prob_up)*100).toFixed(1)}%</b></td>` +
             `<td class="num">${s.expected_move_bps>=0?'+':''}${Number(s.expected_move_bps).toFixed(2)}</td>` +
             `<td class="num">[${cf[0]}, +${cf[1]}] bp</td>` +
             `<td class="${sigCls}">${s.hysteresis_signal}</td>` +
             `<td class="num">${Number(dr.median_ks||0).toFixed(3)}</td>` +
             `<td class="${drCls}"><b>${dr.status||'—'}</b></td>` +
             `<td class="num">${Number(s.holdout_auc).toFixed(3)} / ${Number(s.holdout_ece).toFixed(3)}</td></tr>`;
    }).join('');

    document.getElementById('oi_sub').textContent =
      `Tracked perpetual contracts in longitudinal DB: ${ml.oi_crowding_count || 0} pairs`;
    document.getElementById('oi_body').innerHTML = (ml.oi_crowding_top || []).map(r => {
      const tkCls = r.taker_buy_sell_ratio >= 1.02 ? 'pos' : (r.taker_buy_sell_ratio <= 0.98 ? 'neg' : '');
      return `<tr><td><b>${r.symbol}</b></td>` +
             `<td class="num">$${(Number(r.open_interest_usd||0)/1e6).toFixed(1)}M</td>` +
             `<td class="num">${Number(r.top_ls_ratio||1).toFixed(2)}</td>` +
             `<td class="num">${Number(r.global_ls_ratio||1).toFixed(2)}</td>` +
             `<td class="num ${tkCls}">${Number(r.taker_buy_sell_ratio||1).toFixed(3)}</td></tr>`;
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


def create_portfolio_web_app(state_dir: Path | None = None) -> FastAPI:
    sdir = state_dir or DEFAULT_STATE_DIR
    app = FastAPI(title="NeuCast Quant Terminal V4", docs_url=None, redoc_url=None)

    @app.get("/health")
    def health() -> dict[str, Any]:
        st = _read_state(sdir)
        ml = _read_ml_state(sdir)
        return {
            "status": "ok",
            "is_paper_only": True,
            "n_bars_processed": st.get("n_bars_processed", 0),
            "last_bar_ts": st.get("last_bar_ts"),
            "n_active_ml_bundles": ml.get("n_active_bundles", 0),
            "oi_symbols_tracked": ml.get("oi_crowding_count", 0),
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

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> HTMLResponse:
        return HTMLResponse(_DASHBOARD_HTML)

    return app


app = create_portfolio_web_app()
