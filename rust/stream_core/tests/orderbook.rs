use stream_core::orderbook::{DiffOutcome::*, LocalBook};
use stream_core::types::Venue::{Spot, Usdm};

#[path = "../src/feeds.rs"]
pub mod feeds;

#[test]
fn fast_topics_are_opt_in() {
    for venue in ["spot", "usdm"] {
        let fast = feeds::url_with_mode(venue, true);
        let slow = feeds::url_with_mode(venue, false);
        assert!(slow.contains("@depth20@100ms") && !slow.contains("@bookTicker"));
        assert!(!fast.contains("depth20"));
        for symbol in ["btcusdt", "ethusdt", "bnbusdt"] {
            let suffix = if venue == "spot" { "100ms" } else { "0ms" };
            for topic in ["bookTicker", "trade", &format!("depth@{suffix}")] {
                assert!(fast.contains(&format!("{symbol}@{topic}")));
            }
            assert_eq!(
                fast.contains(&format!("{symbol}@markPrice@1s")),
                venue == "usdm"
            );
        }
    }
}

#[test]
fn spot_replays_only_new_diffs_and_orders_bounded_levels() {
    let mut book = LocalBook::default();
    assert_eq!(
        book.apply_diff(Spot, 8, 10, None, vec![(500., 1.)], vec![]),
        Unsynced
    );
    assert_eq!(
        book.apply_diff(
            Spot,
            11,
            12,
            None,
            vec![(300., 0.), (299., 7.)],
            vec![(301., 2.)]
        ),
        Unsynced
    );
    assert!(book.top_snapshot(10, 20).is_none());
    let bids = (0..250).map(|i| (300. - i as f64, 1.)).collect();
    let asks = (0..250).map(|i| (302. + i as f64, 1.)).collect();
    assert!(book.seed_snapshot(10, bids, asks));
    let snap = book.top_snapshot(11, 20).unwrap();
    assert_eq!(snap.bids.len(), 20);
    assert_eq!(snap.asks.len(), 20);
    assert_eq!(snap.bids[0], (299., 7.));
    assert_eq!(snap.bids[19], (280., 1.));
    assert_eq!(snap.asks[0], (301., 2.));
    assert_eq!(snap.asks[19], (320., 1.));
    let all = book.top_snapshot(11, usize::MAX).unwrap();
    assert!(all.asks.len() <= 200 && all.bids.len() <= 200);
    assert_eq!(book.apply_diff(Spot, 11, 12, None, vec![], vec![]), Stale);
    assert_eq!(
        book.apply_diff(Spot, 14, 14, None, vec![], vec![]),
        GapReset
    );
    assert!(book.top_snapshot(12, 20).is_none());
    assert_eq!(book.gap_resets, 1);
}

#[test]
fn usdm_requires_bridge_then_previous_update_and_reseed_after_gap() {
    let mut book = LocalBook::default();
    let seed = |book: &mut LocalBook| book.seed_snapshot(10, vec![(99., 1.)], vec![(101., 1.)]);
    assert_eq!(
        book.apply_diff(Usdm, 11, 12, Some(9), vec![], vec![]),
        Unsynced
    );
    assert!(!seed(&mut book));
    assert_eq!(
        book.apply_diff(Usdm, 9, 12, Some(8), vec![(100., 2.)], vec![]),
        Unsynced
    );
    assert_eq!(
        book.apply_diff(Usdm, 13, 14, Some(12), vec![], vec![(101., 5.)]),
        Unsynced
    );
    assert!(seed(&mut book));
    let snap = book.top_snapshot(10, 20).unwrap();
    assert_eq!(snap.bids[0], (100., 2.));
    assert_eq!(snap.asks[0], (101., 5.));
    assert_eq!(
        book.apply_diff(Usdm, 15, 16, Some(13), vec![], vec![]),
        GapReset
    );
    assert!(book.top_snapshot(11, 20).is_none());
    assert!(!book.apply_ticker(17, (99., 1.), (101., 1.)));
    assert!(book.seed_snapshot(18, vec![(99., 1.)], vec![(101., 1.)]));
    assert_eq!(
        book.apply_diff(Usdm, 18, 19, Some(17), vec![], vec![]),
        Applied
    );
    // Real Binance USDM non-depth engine events routinely make U > prev.u + 1 while pu == prev.u.
    assert_eq!(
        book.apply_diff(Usdm, 61, 88, Some(19), vec![(99.5, 3.)], vec![]),
        Applied
    );
    assert_eq!(book.top_snapshot(12, 20).unwrap().bids[0], (99.5, 3.));
    assert_eq!(
        book.apply_diff(Usdm, 95, 110, Some(87), vec![], vec![]),
        GapReset
    );
}

#[test]
fn invalid_or_crossed_books_fail_closed() {
    let mut book = LocalBook::default();
    for bids in [
        vec![],
        vec![(1., 0.)],
        vec![(1., f64::NAN)],
        vec![(1., 1.), (2., 2.)],
        vec![(3., 1.)],
    ] {
        assert!(!book.seed_snapshot(1, bids, vec![(3., 1.)]));
    }
    for delta in [(2., 0.), (3., 1.), (f64::INFINITY, 2.), (1., -1.)] {
        assert!(book.seed_snapshot(1, vec![(2., 1.)], vec![(3., 1.)]));
        assert_eq!(
            book.apply_diff(Spot, 2, 2, None, vec![delta], vec![]),
            GapReset
        );
        assert!(book.top_snapshot(1, 20).is_none());
    }
}

#[test]
fn ticker_does_not_move_diff_cursor_or_regress_when_diffs_lag() {
    let mut book = LocalBook::default();
    assert!(book.seed_snapshot(10, vec![(99., 1.), (98., 2.)], vec![(101., 1.), (102., 2.)]));
    assert!(!book.apply_ticker(9, (90., 1.), (110., 1.)));
    assert!(!book.apply_ticker(14, (90., 0.), (110., 1.)));
    assert!(book.apply_ticker(14, (98., 5.), (102., 6.)));
    assert!(!book.apply_ticker(14, (99., 1.), (101., 1.)));
    book.apply_diff(Usdm, 10, 12, Some(9), vec![(99., 9.)], vec![(101., 1.)]);
    let snap = book.top_snapshot(20, 20).unwrap();
    assert_eq!(snap.bids, [(98., 5.)]);
    assert_eq!(snap.asks, [(102., 6.)]);
    assert_eq!(
        book.apply_diff(Usdm, 13, 15, Some(12), vec![(99., 2.)], vec![]),
        Applied
    );
    assert_eq!(book.top_snapshot(21, 20).unwrap().bids[0], (99., 2.));
}

#[path = "../src/runtime.rs"]
pub mod runtime;

#[test]
fn auto_clock_respects_interval_and_closes_without_manual_grace() {
    use runtime::{Input, Runtime};
    use serde_json::json;
    use std::sync::mpsc::sync_channel;
    for tick in [Input::Clock, Input::Frame("spot", 2000, json!({}))] {
        let (tx, _) = sync_channel(1);
        let mut rt = Runtime::default();
        let mut send = |input, now| {
            let mut out = vec![];
            rt.process(input, now, &tx, &mut out).unwrap();
            String::from_utf8(out).unwrap()
        };
        send(Input::Command(json!({"op":"go_live"}).to_string()), 1980);
        send(
            Input::Command(json!({"op":"auto_watermark","interval_ms":20}).to_string()),
            1980,
        );
        let frame =
            json!({"stream":"btcusdt@depth20@100ms","data":{"E":1999,"b":[[99,1]],"a":[[101,1]]}});
        assert!(send(Input::Frame("usdm", 1999, frame), 1999).is_empty());
        assert!(send(Input::Clock, 1999).is_empty());
        assert!(send(tick, 2000).contains("usdm_quote"));
        assert!(send(Input::Clock, 2020).is_empty());
    }
}

#[test]
fn preseed_window_evicts_oldest_and_cannot_bridge_missing_history() {
    let mut book = LocalBook::default();
    for id in 1..=65 {
        assert_eq!(
            book.apply_diff(Spot, id, id, None, vec![], vec![]),
            Unsynced
        );
    }
    assert!(!book.seed_snapshot(0, vec![(99., 1.)], vec![(101., 1.)]));
    assert_eq!(book.gap_resets, 1);
}

#[test]
fn newer_ticker_cannot_mask_a_crossed_diff() {
    let mut book = LocalBook::default();
    assert!(book.seed_snapshot(10, vec![(99., 1.)], vec![(101., 1.)]));
    assert!(book.apply_ticker(14, (99., 2.), (101., 1.)));
    assert_eq!(
        book.apply_diff(Spot, 11, 12, None, vec![(101., 2.)], vec![]),
        GapReset
    );
    assert!(book.top_snapshot(11, 1).is_none());
}

#[test]
fn validate_lagging_diff_against_its_own_spread() {
    let mut book = LocalBook::default();
    assert!(book.seed_snapshot(10, vec![(99., 1.)], vec![(101., 1.)]));
    assert!(book.apply_ticker(14, (103., 5.), (105., 6.)));
    // A valid 100/102 at update 12 would appear crossed against the future 103 bid.
    assert_eq!(
        book.apply_diff(
            Spot,
            11,
            12,
            None,
            vec![(100., 1.)],
            vec![(101., 0.), (102., 1.)]
        ),
        Applied
    );
    let snap = book.top_snapshot(11, 20).unwrap();
    assert_eq!(snap.bids[0], (103., 5.));
    assert_eq!(snap.asks, [(105., 6.)]);
}

#[test]
fn usdm_preseed_covers_throttle_plus_rest_but_remains_bounded() {
    let mut book = LocalBook::default();
    for id in 10..=249 {
        assert_eq!(
            book.apply_diff(Usdm, id, id, Some(id - 1), vec![(99., id as f64)], vec![]),
            Unsynced
        );
    }
    assert!(book.seed_snapshot(10, vec![(99., 1.)], vec![(101., 1.)]));
    assert_eq!(book.top_snapshot(10, 1).unwrap().bids[0], (99., 249.));

    let mut overflow = LocalBook::default();
    for id in 10..=266 {
        overflow.apply_diff(Usdm, id, id, Some(id - 1), vec![], vec![]);
    }
    assert!(!overflow.seed_snapshot(10, vec![(99., 1.)], vec![(101., 1.)]));
    assert!(overflow.top_snapshot(10, 1).is_none());
}

#[test]
fn usdm_snapshot_endpoint_proves_bridge_without_reapplying_stale_levels() {
    for buffered in [true, false] {
        let mut book = LocalBook::default();
        let endpoint =
            |book: &mut LocalBook| book.apply_diff(Usdm, 8, 10, Some(7), vec![(99., 7.)], vec![]);
        if buffered {
            assert_eq!(endpoint(&mut book), Unsynced);
        }
        assert!(book.seed_snapshot(10, vec![(99., 1.)], vec![(101., 1.)]));
        if !buffered {
            assert_eq!(endpoint(&mut book), Stale);
        }
        assert_eq!(
            book.apply_diff(Usdm, 45, 50, Some(10), vec![], vec![]),
            Applied
        );
        assert_eq!(book.top_snapshot(10, 1).unwrap().bids[0], (99., 1.));
        assert_eq!(
            book.apply_diff(Usdm, 51, 52, Some(49), vec![], vec![]),
            GapReset
        );
    }
}

#[test]
fn usdm_failed_seed_keeps_history_for_a_newer_snapshot() {
    let mut book = LocalBook::default();
    book.apply_diff(Usdm, 11, 14, Some(9), vec![(100., 2.)], vec![]);
    book.apply_diff(Usdm, 20, 22, Some(14), vec![], vec![(101., 5.)]);
    assert!(!book.seed_snapshot(10, vec![(99., 1.)], vec![(101., 1.)]));
    assert!(book.top_snapshot(10, 1).is_none());
    assert!(book.seed_snapshot(13, vec![(99., 1.)], vec![(101., 1.)]));
    let snap = book.top_snapshot(10, 1).unwrap();
    assert_eq!(snap.bids[0], (100., 2.));
    assert_eq!(snap.asks[0], (101., 5.));
}

#[test]
fn usdm_ahead_snapshot_still_requires_a_real_bridge() {
    let mut book = LocalBook::default();
    book.apply_diff(Usdm, 7, 9, Some(6), vec![], vec![]);
    assert!(book.seed_snapshot(10, vec![(99., 1.)], vec![(101., 1.)]));
    assert_eq!(
        book.apply_diff(Usdm, 11, 15, Some(10), vec![], vec![]),
        GapReset
    );
}

#[test]
fn usdm_live_gap_can_bridge_a_new_snapshot_without_duplicate_resets() {
    let mut book = LocalBook::default();
    let seed = |book: &mut LocalBook, id| book.seed_snapshot(id, vec![(99., 1.)], vec![(101., 1.)]);
    assert!(seed(&mut book, 10));
    assert_eq!(
        book.apply_diff(Usdm, 20, 25, Some(18), vec![(100., 2.)], vec![]),
        GapReset
    );
    assert!(!seed(&mut book, 19));
    assert!(book.top_snapshot(10, 1).is_none());
    assert_eq!(book.gap_resets, 1);
    assert!(seed(&mut book, 21));
    assert_eq!(book.top_snapshot(10, 1).unwrap().bids[0], (100., 2.));
    assert_eq!(
        book.apply_diff(Usdm, 26, 27, None, vec![], vec![]),
        GapReset
    );
}
