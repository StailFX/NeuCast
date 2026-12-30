import pytest

from app.highfreq.stream.maker_queue_sim import simulate_maker_order


def book(ms, bid=100, ask=101):
    return dict(event_ms=ms, best_bid=bid, best_bid_qty=4, best_ask=ask, best_ask_qty=4)


def trade(ms, price=100, qty=4, passive_buyer=True):
    return dict(trade_ms=ms, price=price, qty=qty, is_buyer_maker=passive_buyer)


def simulate(units=2, books=None, trades=(), **kwargs):
    return simulate_maker_order(delta_units=units, decision_ms=100, placement_latency_ms=10,
                                ttl_ms=50, books=[book(110)] if books is None else books,
                                trades=trades, **kwargs)


@pytest.mark.parametrize("side,limit", [(1, 100), (-1, 101)])
def test_touch_wrong_aggressor_or_exact_depletion_never_fills(side, limit):
    trades = [trade(120, limit, 10, side < 0), trade(125, limit, 4, side > 0),
              trade(161, limit, 10, side > 0)]
    result = simulate(side, [book(110), book(130)], trades)
    assert result["status"] == "expired_unfilled"
    assert result["filled_qty"] == 0
    assert result["queue_ahead"] == 0
    assert result["fill_ms"] is None
    assert result["adverse_selection_bps"] is None


def test_latency_delayed_placement_and_inclusive_expiry():
    result = simulate(books=[book(109, bid=99), book(120)],
                      trades=[trade(110, 97), trade(119, 97), trade(120, 97),
                              trade(160, qty=5), trade(161, qty=1)])
    assert result["limit_price"] == 100
    assert result["status"] == "partial_fill"
    assert result["filled_qty"] == 1
    assert result["remaining_qty"] == 1
    assert result["fill_ms"] == 160
    assert simulate(books=[book(161)])["status"] == "expired_unfilled"


@pytest.mark.parametrize("side,limit", [(1, 100), (-1, 101)])
def test_multi_print_fifo_fee_rebate_and_toxic_markout(side, limit):
    trades = [trade(t, limit, q, side > 0) for t, q in [(111, 1), (125, 1.5), (140, 2)]]
    result = simulate(2 * side, trades=trades, queue_fraction=.5, maker_fee_bps=-.5,
                      markout_mid=limit - side)
    assert result["status"] == "filled"
    assert result["filled_qty"] == 2
    assert result["fill_ms"] == 140
    assert result["maker_fee_usd"] == pytest.approx(-limit / 10000)
    assert result["adverse_selection_bps"] == pytest.approx(-10000 / limit)


@pytest.mark.parametrize("side,through,shift", [(1, 99, book(121, 99, 100)),
                                                (-1, 102, book(121, 101, 102))])
def test_trade_through_book_cross_and_post_only_rejection(side, through, shift):
    trades = [trade(120, through, .25, side > 0)]
    assert simulate(side, trades=trades)["filled_qty"] == 1
    partial = simulate(side, trades=trades, trade_through_full_fill=False)
    assert partial["filled_qty"] == .25
    assert partial["queue_ahead"] == 0
    assert simulate(side, [book(110), shift])["fill_ms"] == 121
    assert simulate(side, [book(110, 101, 101)], trades)["status"] == "post_only_rejected"


def test_taker_fallback_sweeps_only_remainder_on_first_post_ttl_book():
    books = [book(110), book(159), dict(event_ms=161, bids=[(101, 5)], asks=[(102, .5), (104, 5)])]
    result = simulate(books=books, trades=[trade(120, qty=5)], taker_fallback=True, maker_fee_bps=2)
    assert result["status"] == "partial_fill"
    assert result["maker_fee_usd"] == pytest.approx(.02)
    assert result["taker_filled_qty"] == 1
    assert result["taker_fill_price"] == 103
    assert result["remaining_qty"] == 0


@pytest.mark.parametrize("params", [dict(queue_fraction=0), dict(queue_fraction=1.1),
                                    dict(units=0), dict(units=float("nan"))])
def test_invalid_order_parameters(params):
    with pytest.raises(ValueError):
        simulate(**params)


def test_markout_uses_first_book_after_last_partial_fill_plus_horizon():
    books = [book(110), book(130), book(149), book(150, 98, 101), book(161, 98, 104)]
    result = simulate(books=books, trades=[trade(120, qty=4.5), trade(140, qty=.5)], horizon_ms=10)
    assert result["status"] == "partial_fill"
    assert result["adverse_selection_bps"] == pytest.approx(-50)


def test_decimal_queue_consumption_does_not_create_dust_fill():
    result = simulate(books=[book(110) | {"best_bid_qty": .3}],
                      trades=[trade(120, qty=.1), trade(125, qty=.2)])
    assert result["status"] == "expired_unfilled"
