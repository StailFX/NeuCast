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
