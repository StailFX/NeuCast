import json

import numpy as np
import pandas as pd

from app.highfreq import multi_horizon_arena as arena


def test_toxicity_prefix_and_current_not_in_quantile():
    x = np.arange(20, dtype=float)
    x[-1] = 15
    a = arena._tox_flags(x)
    assert a[-1]
    assert np.array_equal(a, arena._tox_flags(np.r_[x, np.full(100, 100.)])[:20])
    assert not arena._tox_flags(np.array([1.0, 2.0])).any()


def test_forward_emits_latest_only_without_replay_or_writes(tmp_path, monkeypatch):
    class Stub:
        spec = {"hysteresis_enter": .55, "hysteresis_exit": .52}

        @staticmethod
        def predict_proba_up(x):
            return np.full(len(x), .61)

        @staticmethod
        def predict_expected_return_bps(p):
            return p, p-1, p+1

    monkeypatch.setattr(arena.PortableHFTBundle, 'load', lambda path: Stub())
    monkeypatch.setattr(arena, 'build_hybrid_microstructure_features', lambda d, **kw: d)
    data = []
    for s in ('BTCUSDT', 'ETHUSDT', 'BNBUSDT'):
        root = tmp_path / (s + '_1m')
        root.mkdir()
        (root/'.active.json').write_text(json.dumps({'bundle_relpath': 'dummy'}))
        data.append(pd.DataFrame(dict(symbol=s, ts_sec=np.arange(7260), microprice=500.,
                                      n_updates=1, trade_imb=0., spread_bps=.1, ofi=1., depth_imb=.2)))
    state = arena.load_arena_state(tmp_path)
    before = json.dumps(state)
    for now, expected in [(7208, 3), (7199, 0), (7230, 3)]:
        out = []
        arena.step_hft_horizons(state, tmp_path, pd.concat(data), hft_weights_root=tmp_path,
                                now_sec=now, forward_signals=out)
        assert len(out) == expected
        assert all(r["close_sec"] == 7200 and r["weight"] == .3 for r in out)
        assert json.dumps(state) == before
        assert not list(tmp_path.glob('arena_*'))
    out = []
    arena.step_hft_horizons(state, tmp_path, pd.concat([x.iloc[:7193] for x in data]),
                            hft_weights_root=tmp_path, now_sec=7208, forward_signals=out)
    assert not out
    arena.step_hft_horizons(state, tmp_path, pd.concat([x.drop(range(4200, 4260)) for x in data]),
                            hft_weights_root=tmp_path, now_sec=7208, forward_signals=out)
    assert not out

    # A rejected entry on the gated account cannot turn into a hold in the dead zone.
    monkeypatch.setattr(Stub, 'predict_proba_up', staticmethod(lambda x: np.full(len(x), .53)))
    state['books']['1m'].update(positions={'BTCUSDT': .3}, gated_positions={})
    arena.step_hft_horizons(state, tmp_path, pd.concat(data), hft_weights_root=tmp_path,
                            now_sec=7208, forward_signals=out, horizons=(1,))
    btc = next(r for r in out if r['symbol'] == 'BTCUSDT')
    assert btc['weight'] == .3
    assert btc['gated_weight'] == 0.


def test_stale_spot_tail_and_malformed_perp_are_blocked():
    df = pd.DataFrame(dict(open_sec=np.arange(0, 900*40, 900), open=2., high=3., low=1., close=2.))
    assert arena._valid_forward_frame(df, 900, 39 * 900)
    assert not arena._valid_forward_frame(df.drop(index=30), 900, 39 * 900)
    assert not arena._valid_forward_frame(df.assign(low=4.), 900, 39 * 900)
    assert not arena._valid_forward_frame(df.assign(high=np.inf), 900, 39 * 900)
    assert not arena._valid_forward_frame(df, 900, 40 * 900)


def test_atr_warmup_never_uses_future():
    from app.highfreq.high_leverage_futures import _compute_trailing_atr_pct
    frame = pd.DataFrame(dict(high=[101., 102., 120.], low=99., close=100.))
    assert np.array_equal(_compute_trailing_atr_pct(frame.iloc[:2]), _compute_trailing_atr_pct(frame)[:2])


def test_control_writer_holds_lock_until_saved(monkeypatch, tmp_path):
    import fcntl
    import sys
    import pytest
    monkeypatch.setattr(sys, 'argv', ['arena', '--mode', 'daily', '--paper-root', str(tmp_path)])

    def step(state, directory, **kw):
        with (directory / 'arena.lock').open('a') as other:
            with pytest.raises(BlockingIOError):
                fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return []

    monkeypatch.setattr(arena, 'step_1d_multi_asset_27', step)
    arena.main()
    directory = tmp_path / 'arena'
    with (directory / 'arena.lock').open('a') as other:
        fcntl.flock(other, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert json.loads((directory / 'arena_state.json').read_text())['execution_mode'] == 'bar_close_replay'
