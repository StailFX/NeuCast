"""Lightweight read-only FastAPI Live Dashboard & JSON API for NeuCast Portfolio V2.

Serves:
  - ``GET /``             — Self-contained responsive dark-mode live web dashboard
                            (zero external CDN dependencies, inline SVG equity chart,
                            live 30-pair Long/Short/Carry positions & risk cards).
  - ``GET /api/state``    — Current paper-trading state JSON (SIM-ONLY).
  - ``GET /api/ledger``   — Recent 4h ledger history JSON (up to 500 bars).
  - ``GET /health``       — Lightweight health check for nginx/systemd.

Strictly READ-ONLY: reads ``portfolio_paper_state.json`` and
``portfolio_paper_ledger.jsonl`` from ``NEUCAST_PORTFOLIO_STATE_DIR``.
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


_DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>NeuCast Portfolio V4 — Live Forward Paper Dashboard</title>
<style>
  :root {
    --bg:#0b1020; --card:#121a30; --border:#233055; --text:#e8eefc;
    --muted:#8fa2cb; --green:#2ecc71; --blue:#4ea8de; --red:#ff6b6b; --amber:#f4c430;
  }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;
         background:var(--bg); color:var(--text); padding:20px; }
  .wrap { max-width:1200px; margin:0 auto; }
  header { display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center;
           gap:12px; margin-bottom:20px; border-bottom:1px solid var(--border); padding-bottom:14px; }
  h1 { margin:0; font-size:22px; letter-spacing:0.2px; }
  .badge { display:inline-block; padding:4px 10px; border-radius:999px; font-size:12px;
           font-weight:600; background:#19284d; color:var(--blue); border:1px solid #2e4880; }
  .grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:14px; margin-bottom:18px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; }
  .label { font-size:12px; color:var(--muted); text-transform:uppercase; letter-spacing:0.5px; }
  .val { font-size:24px; font-weight:700; margin-top:6px; }
  .sub { font-size:12px; color:var(--muted); margin-top:4px; }
  .pos { color:var(--green); } .neg { color:var(--red); } .amb { color:var(--amber); }
  .panel { background:var(--card); border:1px solid var(--border); border-radius:12px; padding:16px; margin-bottom:18px; }
  .panel h2 { margin:0 0 12px 0; font-size:16px; color:var(--text); }
  table { width:100%; border-collapse:collapse; font-size:13px; }
  th, td { text-align:left; padding:8px 10px; border-bottom:1px solid #1d2744; }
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
      <span class="badge">SIM-ONLY · 47 PAIRS · VOL-CAPPED BETA-NEUTRAL · 4H</span>
      <a href="/" style="color:#4ea8de;font-size:13px;margin-left:12px;text-decoration:none;">Grafana &rarr;</a>
    </div>
  </header>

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

  <footer>
    Backtest Reference (2.82y OOS, Zero Lookahead, Prefix-Diff 0.0): VIP Maker 2bp CAGR +23.6%, Sharpe +1.82 (p=0.001), MaxDD -7.2% · Retail 5bp CAGR +21.1%, Sharpe +1.65, MaxDD -7.5% · Auto-refreshes every 60s.
  </footer>
</div>
<script>
const BASE = window.location.pathname.endsWith('/') ? window.location.pathname : window.location.pathname + '/';
function fmtUsd(x){ return '$' + Number(x || 0).toLocaleString('en-US', {minimumFractionDigits:2, maximumFractionDigits:2}); }
function fmtPct(x){ return (x >= 0 ? '+' : '') + Number(x || 0).toFixed(2) + '%'; }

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
    const [sRes, lRes] = await Promise.all([fetch(BASE + 'api/state'), fetch(BASE + 'api/ledger?limit=120')]);
    const st = await sRes.json();
    const led = await lRes.json();
    const cap = st.initial_capital_usd || 10000;
    const retP = ((st.equity_retail_usd / cap) - 1) * 100;
    const makP = ((st.equity_maker_usd / cap) - 1) * 100;

    document.getElementById('subtitle').textContent =
      `Engine: ${st.engine_version || 'v2'} · Last closed bar: ${st.last_bar_ts || 'pending'} · Universe: ${(st.symbols||[]).length} pairs`;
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
    document.getElementById('pos_body').innerHTML = syms.slice(0, 14).map(s => {
      const p = Number(wp[s]||0)*100, c = Number(wc[s]||0)*100, net = p - c;
      const cls = p > 0.05 ? 'pill-l' : (p < -0.05 ? 'pill-s' : '');
      return `<tr><td><b>${s}</b></td><td class="num ${cls}">${p>=0?'+':''}${p.toFixed(2)}%</td>` +
             `<td class="num ${c>0?'pill-c':''}">${c>0?'+'+c.toFixed(2)+'%':'—'}</td>` +
             `<td class="num">${net>=0?'+':''}${net.toFixed(2)}%</td></tr>`;
    }).join('');

    document.getElementById('led_body').innerHTML = led.slice(-14).reverse().map(r => {
      const cls = r.net_retail_bps >= 0 ? 'pos' : 'neg';
      return `<tr><td>${String(r.bar_ts).slice(5,16)}</td>` +
             `<td class="num">${r.gross_ret_bps>=0?'+':''}${Number(r.gross_ret_bps).toFixed(2)}</td>` +
             `<td class="num">${r.funding_ret_bps>=0?'+':''}${Number(r.funding_ret_bps).toFixed(2)}</td>` +
             `<td class="num ${cls}">${r.net_retail_bps>=0?'+':''}${Number(r.net_retail_bps).toFixed(2)}</td>` +
             `<td class="num">${fmtUsd(r.equity_retail_usd)}</td></tr>`;
    }).join('');
  } catch (e) {
    document.getElementById('subtitle').textContent = 'Error loading live state: ' + e;
  }
}
refresh();
setInterval(refresh, 60000);
</script>
</body>
</html>
"""


def create_portfolio_web_app(state_dir: Path | None = None) -> FastAPI:
    sdir = state_dir or DEFAULT_STATE_DIR
    app = FastAPI(title="NeuCast Portfolio V2 Live Dashboard", docs_url=None, redoc_url=None)

    @app.get("/health")
    def health() -> dict[str, Any]:
        st = _read_state(sdir)
        return {
            "status": "ok",
            "is_paper_only": True,
            "n_bars_processed": st.get("n_bars_processed", 0),
            "last_bar_ts": st.get("last_bar_ts"),
        }

    @app.get("/api/state")
    def api_state() -> dict[str, Any]:
        return _read_state(sdir)

    @app.get("/api/ledger")
    def api_ledger(limit: int = Query(default=200, ge=1, le=1000)) -> list[dict[str, Any]]:
        return _read_ledger(sdir, limit=limit)

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> HTMLResponse:
        return HTMLResponse(_DASHBOARD_HTML)

    return app


app = create_portfolio_web_app()
