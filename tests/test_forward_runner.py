import json
import sqlite3

import pytest

from app.highfreq import forward_runner as runner


def tick(t):
    return dict(symbol='BTCUSDT', ts_sec=t, microprice=50000., mark_price=50000.,
                spread_bps=.2, next_funding_ms=28800000, funding_rate=.0001)


def signal(h='15m'):
    return dict(symbol='BTCUSDT', horizon=h, close_sec=3600, weight=.3,
                pred_bps=20., prob_up=.6, atr_pct=.004, tox=False)


oi = [dict(symbol='BTCUSDT', ts_sec=3500, squeeze_status='NORMAL')]


def test_freshness_guards_and_hourly_tox():
    assert not runner.decisions([signal()], oi, 3599)
    assert not runner.decisions([signal()], oi, 3661)
    assert not runner.decisions([signal('1m')], oi, 3646)
    assert not runner.decisions([dict(signal(), prob_up=float('nan'))], oi, 3610)
    assert runner.decisions([signal('1h')], [], 3610)[0]['tox']
    assert runner.decisions([signal('1h'), signal()], oi, 3610)[0]['tox'] is False
    assert runner.decisions([signal()], [], 3610)[0]['squeeze'] == 'UNKNOWN'
    assert runner.decisions([signal()], [dict(oi[0],ts_sec=0)], 3610)[0]['squeeze'] == 'UNKNOWN'


def test_persistent_forward_only_and_idempotent(tmp_path):
    p = tmp_path / 'paper.db'
    s = runner.decisions([signal()], oi, 3610)
    with sqlite3.connect(p) as db:
        state = runner.load(db)
        runner.advance(db, state, [tick(3600), tick(3610)], s, 3610)
        assert not state['hft']['books']['15m']['n_fills']
    for _ in range(2):
        with sqlite3.connect(p) as db:
            state = runner.load(db)
            runner.advance(db, state, [tick(3610), tick(3611)], s, 3670)
            assert state['hft']['books']['15m']['n_fills'] == 1
            assert len(state['sniper']['bots']['sniper_v2_20x']['open_positions']) == 1
            events = [json.loads(e) for e, in db.execute("select payload from events")]
            assert len([e for e in events if e['event']=='OPEN']) == 2
            assert all(e.get('fill_sec', e.get('entry_sec')) == 3611 for e in events)
            assert db.execute('select count(*) from signals').fetchone()[0] == 1
            assert 'neucast_forward_equity_usd' in runner.metrics(state)
            assert 'sniper_v2_20x' in runner.metrics(state)


def test_refuse_foreign_state_and_rollback(tmp_path):
    with sqlite3.connect(tmp_path/'db') as db:
        state = runner.load(db)
        runner.advance(db, state, [], [], 3601)
        db.commit()
        state['is_paper_only'] = False
        with pytest.raises(ValueError):
            runner.advance(db, state, [], [], 3602)
        assert runner.load(db)['updated_sec'] == 3601


@pytest.mark.parametrize('bad',[dict(microprice=float('nan')),dict(spread_bps=-1),
                                dict(mark_price=None),dict(symbol='BAD'),dict(ts_sec=3602)])
def test_bad_quote(bad):
    assert not runner.valid_quote(dict(tick(3600),**bad), 3600)


@pytest.mark.parametrize('error',[TimeoutError(),ValueError('400'),RuntimeError('500')])
def test_model_failure_leaves_existing_stops_active(monkeypatch, error):
    def fail(*a, **k):
        raise error
    monkeypatch.setattr(runner.arena,'step_hft_horizons',fail)
    assert runner.forecasts({}, None, [], 3610, hourly=False) == []


def test_minute_run_snapshots_before_next_tick(tmp_path, monkeypatch):
    stamps = iter([3610, 3612, 3670, 3672])
    monkeypatch.setattr(runner, 'time', type("Clock", (), {"time": lambda: next(stamps)}))

    async def data(dsn, lookback_hours):
        return None, {}, oi, 3610

    async def quotes(dsn, since, cutoff):
        return [dict(tick(t), symbol=sym) for t in range(3605, 3666)
                for sym in sorted(runner.SYMBOLS) if since <= t <= cutoff]

    monkeypatch.setattr(runner.arena, '_fetch_intraday_pg_inputs', data)
    monkeypatch.setattr(runner, 'quotes', quotes)
    monkeypatch.setattr(runner, 'forecasts', lambda *args: [signal()])
    with sqlite3.connect(tmp_path/'db') as db:
        state = runner.run(db, 'test')
        assert state['n_events'] == 0
        assert 'neucast_forward_decision_seconds{horizon="15m"} 3612' in runner.metrics(state)
        state = runner.run(db, 'test')
        assert state['n_events'] == 4
        assert state['n_signals'] == 1
        assert state['sniper']['bots']['sniper_v2_20x']['open_positions']['BTCUSDT']['entry_sec'] == 3613


def test_both_postgres_connections_force_read_only(monkeypatch):
    import asyncio
    from unittest.mock import AsyncMock

    conn = AsyncMock()
    conn.fetch.return_value = []
    connect = AsyncMock(return_value=conn)
    monkeypatch.setattr(runner.asyncpg, 'connect', connect)
    asyncio.run(runner.quotes('postgresql://test', 0, 60))
    asyncio.run(runner.arena._fetch_intraday_pg_inputs('postgresql://test'))
    assert connect.await_count == 2
    for call in connect.await_args_list:
        assert call.kwargs['server_settings']['default_transaction_read_only'] == 'on'


def test_stale_oi_never_changes_hft_weight(monkeypatch):
    observed = []
    def capture(*args, **kwargs):
        observed.extend(kwargs['oi_radar'])
    monkeypatch.setattr(runner.arena, 'step_hft_horizons', capture)
    runner.forecasts({}, None, oi + [dict(oi[0], ts_sec=0)], 3610, False)
    assert observed == oi


def test_metrics_document_all_exposed_units(tmp_path):
    with sqlite3.connect(tmp_path/'db') as db:
        state = runner.load(db)
        runner.advance(db, state, [tick(3600)], runner.decisions([signal()], oi, 3610), 3610)
        lines = runner.metrics(state).splitlines()
        for line in lines:
            if not line.startswith('#'):
                name = line.split()[0].split('{')[0]
                assert not name.endswith('_sec')
                assert any(x.startswith('# HELP ' + name + ' ') for x in lines)
