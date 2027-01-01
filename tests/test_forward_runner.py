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
    assert runner.decisions([signal('1h')], [], 3610)[0]['tox'] is False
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
    stamps = iter([3610, 3611, 3670, 3671])
    monkeypatch.setattr(runner, 'time', type("Clock", (), {"time": lambda: next(stamps)}))

    async def data(dsn, lookback_hours):
        return None, {}, oi, 3610

    async def quotes(dsn, since, cutoff):
        return [dict(tick(t), symbol=sym) for t in range(3605, 3666)
                for sym in sorted(runner.SYMBOLS) if since <= t <= cutoff]

    monkeypatch.setattr(runner.arena, '_fetch_intraday_pg_inputs', data)
    monkeypatch.setattr(runner, 'quotes', quotes)
    monkeypatch.setattr(runner, 'forecasts', lambda *args: [signal()] if args[-1] == (15,) else [])
    with sqlite3.connect(tmp_path/'db') as db:
        state = runner.run(db, 'test')
        assert state['n_events'] == 0
        assert 'neucast_forward_decision_seconds{horizon="15m"} 3611' in runner.metrics(state)
        state = runner.run(db, 'test')
        assert state['n_events'] == 4
        assert state['n_signals'] == 1
        assert state['sniper']['bots']['sniper_v2_20x']['open_positions']['BTCUSDT']['entry_sec'] == 3612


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
                assert not name.endswith(('_sec', '_ms'))
                assert any(x.startswith('# HELP ' + name + ' ') for x in lines)


@pytest.mark.parametrize('status', ['OI_SURGE','BULL_FLOW','BEAR_FLOW'])
def test_all_valid_oi_labels_survive(status):
    assert runner.decisions([signal()], [dict(oi[0], squeeze_status=status)], 3610)[0]['squeeze'] == status


def test_repeated_mark_guard_is_persistent_and_recovers():
    state = {}
    runner.flag_stale_marks(state, [tick(3600)])
    later = [tick(3670), dict(tick(3671), mark_price=50001)]
    runner.flag_stale_marks(state, later)
    assert later[0]['stale_mark']
    assert not later[1]['stale_mark']


def test_fast_decisions_durable_on_slow_failure(monkeypatch, tmp_path):
    stamps = iter([3610, 3612])
    monkeypatch.setattr(runner, 'time', type("Clock", (), {"time": lambda: next(stamps)}))

    async def data(dsn, lookback_hours):
        return None, {}, oi, 3610

    async def quotes(dsn, since, cutoff):
        return [dict(tick(3604), symbol=sym) for sym in sorted(runner.SYMBOLS)]

    monkeypatch.setattr(runner.arena, '_fetch_intraday_pg_inputs', data)
    monkeypatch.setattr(runner, 'quotes', quotes)
    def predict(hft, df, radar, now, hourly, horizons):
        if horizons == (1, 5):
            return [signal('1m')]
        raise TimeoutError

    monkeypatch.setattr(runner, 'forecasts', predict)
    with sqlite3.connect(tmp_path/'db') as db:
        with pytest.raises(TimeoutError):
            runner.run(db, 'test')
    with sqlite3.connect(tmp_path/'db') as db:
        assert runner.load(db)['decisions']['1m'] == 3612


def test_oi_freshness_allows_30m_collector_latency_and_1h_missing_l2_is_not_auto_toxic():
    row = signal('1h')
    row['decision_sec'] = 3610
    assert runner.decisions([row], [dict(oi[0], ts_sec=1811, squeeze_status='BULL_FLOW')], 3610)[0]['squeeze'] == 'BULL_FLOW'
    assert runner.decisions([row], [], 3610)[0]['tox'] is False


def test_forward_run_records_latency_and_disabled_shadow(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, 'quotes', lambda *args: __import__('asyncio').sleep(0, result=[]))
    with sqlite3.connect(tmp_path/'db') as db:
        state = runner.run(db, 'test')
    assert state['rust_shadow']['status'] == 'disabled'
    assert state['latency_trace']['stages'][0]['name'] == 'pg_fetch'
    assert state['latency_samples_ms']


def test_forward_run_rust_shadow_matches_across_minutes_and_horizons(tmp_path, monkeypatch):
    from tests.test_rust_replay_contract import _binary

    binary = _binary()
    monkeypatch.setenv('NEUCAST_RUST_SHADOW', '1')
    monkeypatch.setenv('NEUCAST_RUST_SHADOW_BIN', str(binary))

    stamps = iter([3610, 3611, 3670, 3671, 3910, 3911, 3970, 3971])
    monkeypatch.setattr(runner, 'time', type("Clock", (), {"time": lambda: next(stamps)}))

    current = {'now': 3610}

    async def data(dsn, lookback_hours):
        return None, {}, [dict(oi[0], ts_sec=current['now'] - 10)], current['now']

    async def quotes(dsn, since, cutoff):
        return [dict(tick(t), symbol=sym) for t in range(since, cutoff + 1)
                for sym in sorted(runner.SYMBOLS) if t > 0]

    def fake_forecasts(hft, df, radar, stamp, hourly, horizons):
        if stamp == 3610:
            if horizons == (1, 5):
                return [dict(signal('5m'), symbol='BNBUSDT', close_sec=3600, weight=0.3),
                        dict(signal('5m'), symbol='BTCUSDT', close_sec=3600, weight=0.3)]
            if horizons == (15,):
                return [dict(signal('15m'), symbol='BTCUSDT', close_sec=3600, weight=0.3)]
        if stamp == 3910 and horizons == (1, 5):
            return [dict(signal('5m'), symbol='BNBUSDT', close_sec=3900, weight=0.0),
                    dict(signal('5m'), symbol='BTCUSDT', close_sec=3900, weight=-0.2)]
        return []

    monkeypatch.setattr(runner.arena, '_fetch_intraday_pg_inputs', data)
    monkeypatch.setattr(runner, 'quotes', quotes)
    monkeypatch.setattr(runner, 'forecasts', fake_forecasts)

    with sqlite3.connect(tmp_path / 'db') as db:
        runner.run(db, 'test')
        state = runner.run(db, 'test')
        assert state['rust_shadow']['status'] == 'ok'
        assert state['rust_shadow']['mismatch_count'] == 0
        assert state['hft']['books']['5m']['positions']['BNBUSDT'] == 0.3
        assert state['hft']['books']['15m']['positions']['BTCUSDT'] == 0.3

        current['now'] = 3910
        runner.run(db, 'test')
        state = runner.run(db, 'test')
        assert 'BNBUSDT' not in state['hft']['books']['5m']['positions']
        assert state['hft']['books']['5m']['positions']['BTCUSDT'] == -0.2
        assert state['rust_shadow']['status'] == 'ok'
        assert state['rust_shadow']['mismatch_count'] == 0
        assert state['n_shadow_mismatches'] == 0
        assert 'neucast_forward_n_shadow_mismatches 0' in runner.metrics(state)


def test_shadow_mismatch_counter_persists_across_idle_minutes(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, 'quotes', lambda *args: __import__('asyncio').sleep(0, result=[]))
    counts = iter([2, 0])
    monkeypatch.setattr(runner, 'run_shadow', lambda *a, **k: {
        'status': 'mismatch', 'enabled': True, 'mismatch_count': next(counts),
        'sample_count': 1, 'latency_ms': 1.0,
    })
    with sqlite3.connect(tmp_path / 'db') as db:
        runner.run(db, 'test')
        state = runner.run(db, 'test')
        persisted = runner.load(db)
    assert state['rust_shadow']['mismatch_count'] == 0
    assert persisted['n_shadow_mismatches'] == 2
    assert 'neucast_forward_n_shadow_mismatches 2' in runner.metrics(persisted)
