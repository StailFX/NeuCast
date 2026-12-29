import json
from pathlib import Path


def test_dashboard_uses_forward_metrics():
    d = json.loads(Path("deploy/grafana/neucast-forward.json").read_text())
    assert d['uid'] == 'neucast-forward' and 'SIM-ONLY' in d['title']
    assert len(d['panels']) == len(set(p['id'] for p in d['panels']))
    expr = ' '.join(t['expr'] for p in d['panels'] for t in p['targets'])
    for k in ('decision_sec','equity_usd','open','rejected','slippage_usd','n_fills','quote_sec'):
        assert 'neucast_forward_' + k in expr
    assert 'neucast_arena_equity' not in expr
