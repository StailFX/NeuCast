import json

import pytest

from app.highfreq.stream.execution import ExecutionJournal


CLOSE = 1_800_000_000
NOW = CLOSE * 1000 + 100
SIGNAL = dict(symbol="ETHUSDT", horizon="1m", close_sec=CLOSE, weight=0.1, gated_weight=0.0)
COMMON = dict(symbol="ETHUSDT", horizon="1m", close_sec=CLOSE, decision_ms=NOW, weight=0.1, old_units=0.0)
QUOTE = dict(recv_ms=NOW + 53, event_ms=NOW + 50, update_id=101)
FILL = dict(COMMON, **QUOTE, type="sim_execution", status="filled", new_units=1.0,
            fill_price=1001.0, delta_units=1.0, turnover_usd=1001.0)
NEXT = dict(SIGNAL, close_sec=CLOSE + 60)


@pytest.fixture
def journal(tmp_path):
    log = ExecutionJournal(tmp_path)
    yield log
    log.close()


def test_changed_books_only_idempotent_per_symbol_and_horizon(journal):
    ignored = [dict(SIGNAL, weight=0), dict(SIGNAL, horizon="1h"), dict(SIGNAL, symbol="XX"),
               dict(SIGNAL, weight=True), dict(SIGNAL, weight=float("nan")), dict(SIGNAL, weight=0.34)]
    assert not journal.targets(ignored, NOW)
    assert journal.targets([SIGNAL, SIGNAL], NOW) == [dict(COMMON, op="sim_target")]
    assert not journal.targets([SIGNAL], NOW)
    journal.record(FILL, NOW + 56)
    assert not journal.targets([NEXT], NOW + 60000)
    assert journal.targets([dict(SIGNAL, horizon="5m")], NOW)[0]["old_units"] == 0
    assert journal.targets([dict(SIGNAL, symbol="BTCUSDT")], NOW)[0]["old_units"] == 0
    metrics = journal.metrics()
    assert 'neucast_stream_sim_filled_total 1\n' in metrics
    for metric, lag in (("close_to_quote", 0.153), ("decision_to_quote", 0.053), ("close_to_observed", 0.156)):
        assert f'neucast_stream_sim_{metric}_seconds{{symbol="ETHUSDT",horizon="1m"}} {lag}\n' in metrics


@pytest.mark.parametrize("bad", [
    dict(weight=-0.1), dict(old_units=1.0), dict(new_units=float("inf")), dict(fill_price=-1.0),
    dict(turnover_usd=2002.0), dict(delta_units=2.0), dict(update_id=True), dict(type="other"),
    dict(symbol="BTCUSDT"), dict(status="wrong"), dict(event_ms=NOW), dict(recv_ms=NOW + 49),
    dict(recv_ms=NOW + 55), dict(decision_ms=NOW + 1), dict(new_units=True),
])
def test_reject_mismatches_without_consuming_target_or_writing(journal, tmp_path, bad):
    journal.targets([SIGNAL], NOW)
    with pytest.raises(ValueError):
        journal.record(dict(FILL, **bad), NOW + 54)
    assert not (tmp_path / "sim_execution.jsonl").read_bytes()
    journal.record(FILL, NOW + 54)
    with pytest.raises(ValueError):
        journal.record(FILL, NOW + 56)


@pytest.mark.parametrize("status", ["expired", "insufficient_depth"])
def test_nonfills_leave_position_flat_and_allow_next_close(journal, status):
    journal.targets([SIGNAL], NOW)
    journal.record(dict(COMMON, type="sim_execution", status=status,
                        **({} if status == "expired" else QUOTE)), NOW + 1600)
    assert f"neucast_stream_sim_{status}_total 1\n" in journal.metrics()
    assert journal.targets([NEXT], NOW + 60000)[0]["old_units"] == 0


def test_ttl_and_noop_cannot_manufacture_a_position(journal):
    journal.targets([SIGNAL], NOW)
    with pytest.raises(ValueError):
        journal.record(dict(FILL, event_ms=NOW+1499, recv_ms=NOW+1500), NOW+1500)
    with pytest.raises(ValueError):
        journal.record(dict(COMMON, type="sim_execution", status="expired"), NOW+1499)
    with pytest.raises(ValueError):
        journal.record(dict(FILL, status="noop"), NOW+54)
    with pytest.raises(ValueError):
        journal.record(dict(COMMON, **QUOTE, type="sim_execution", status="noop"), NOW+54)
    journal.record(FILL, NOW+54)
    journal.targets([dict(NEXT, weight=0.2)], NOW+60000)
    journal.record(dict(COMMON, type="sim_execution", status="noop", close_sec=CLOSE+60, weight=0.2,
                        decision_ms=NOW+60000, recv_ms=NOW+60040, event_ms=NOW+60030, update_id=102,
                        old_units=1.0), NOW+60050)
    assert not journal.targets([dict(NEXT, close_sec=CLOSE+120, weight=0.2)], NOW+120000)
    assert journal.targets([dict(NEXT, close_sec=CLOSE+180, weight=0.0)], NOW+180000)[0]["old_units"] == 1.0


def test_restore_committed_only_and_discard_truncated_tail(journal, tmp_path):
    with pytest.raises(BlockingIOError):
        ExecutionJournal(tmp_path)
    journal.targets([SIGNAL], NOW)
    journal.record(FILL, NOW + 54)
    journal.close()
    path = tmp_path / "sim_execution.jsonl"
    with path.open("ab") as out:
        out.write(b'{"type":')
    restored = ExecutionJournal(tmp_path)
    assert not restored.targets([dict(SIGNAL, weight=-0.1)], NOW)
    target, = restored.targets([dict(NEXT, weight=0.0)], NOW + 60000)
    assert target["old_units"] == 1.0
    restored.record(dict(FILL, close_sec=CLOSE+60, decision_ms=NOW+60000, recv_ms=NOW+60050,
                         event_ms=NOW+60040, update_id=102, weight=0.0, old_units=1.0,
                         new_units=0.0, delta_units=-1.0), NOW+60054)
    restored.close()
    assert [json.loads(row)["new_units"] for row in path.read_text().splitlines()] == [1, 0]
    with path.open("ab") as out:
        out.write(b'{}\n')
    with pytest.raises(ValueError):
        ExecutionJournal(tmp_path)
