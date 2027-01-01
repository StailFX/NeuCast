use serde_json::json;
use stream_core::engine::StreamEngine;
use stream_core::ofi::L2Snapshot;
use stream_core::second_bucket::VenueBucketer;
use stream_core::types::{MarkInfo, OutputEvent, Symbol};
use stream_core::vpin::{signed_notional, RollingVPIN, DEFAULT_INITIAL_TARGET, MIN_TARGET};

fn approx_eq(a: f64, b: f64, tol: f64) {
    assert!(
        (a - b).abs() <= tol,
        "expected {a} to be within {tol} of {b} (diff = {})",
        (a - b).abs()
    );
}

fn make_snap(ts_ms: i64, bid: f64, ask: f64) -> L2Snapshot {
    L2Snapshot {
        event_time_ms: ts_ms,
        bids: vec![(bid, 1.0)],
        asks: vec![(ask, 1.0)],
    }
}

#[test]
fn balanced_sweep_and_full_recovery() {
    for buy in [true, false] {
        let mut vpin = RollingVPIN::with_config(Some(10.0), 50, 5).unwrap();
        let balanced = |v: &mut RollingVPIN| {
            for _ in 0..5 {
                v.add_trade(1.0, true, 1.0, 0);
                v.add_trade(1.0, false, 1.0, 0);
            }
        };
        for _ in 0..50 {
            balanced(&mut vpin);
        }
        assert!(vpin.value() < 0.15);
        assert_eq!(vpin.value(), 0.0);

        for i in 1..=50 {
            vpin.add_trade(10.0, buy, 1.0, 0);
            approx_eq(vpin.value(), i as f64 / 50.0, 1e-12);
        }
        assert_eq!(vpin.value(), 1.0);

        for i in 1..=50 {
            balanced(&mut vpin);
            approx_eq(vpin.value(), 1.0 - i as f64 / 50.0, 1e-12);
        }
        assert_eq!(vpin.value(), 0.0);
    }
}

#[test]
fn cold_start_quote_weighting_and_boundary_splits() {
    let mut vpin = RollingVPIN::with_config(Some(100.0), 5, 3).unwrap();
    assert_eq!(vpin.value(), 0.0);
    vpin.add_trade(2.0, true, 30.0, 0);
    assert_eq!(vpin.value(), 0.0);
    vpin.add_trade(2.0, false, 20.0, 0);
    approx_eq(vpin.value(), 0.2 / 3.0, 1e-12);
    vpin.add_trade(75.0, false, 1.0, 0);
    vpin.add_trade(250.0, true, 1.0, 0); // 25 closes mixed bucket, 200 pure, 25 left
    approx_eq(vpin.value(), (0.2 + 0.5 + 2.0) / 4.0, 1e-12);
    vpin.add_trade(75.0, false, 1.0, 0);
    approx_eq(vpin.value(), (0.2 + 0.5 + 2.0 + 0.5) / 5.0, 1e-12);
}

#[test]
fn huge_sweep_o1_fast_path_retains_exact_remainder() {
    let mut vpin = RollingVPIN::with_config(Some(10.0), 5, 5).unwrap();
    vpin.add_trade(5.0, false, 1.0, 0);
    vpin.add_trade(1e18, true, 1.0, 0);
    assert_eq!(vpin.value(), 1.0);
    vpin.add_trade(5.0, false, 1.0, 0);
    approx_eq(vpin.value(), 0.8, 1e-12);
    for _ in 0..4 {
        vpin.add_trade(5.0, true, 1.0, 0);
        vpin.add_trade(5.0, false, 1.0, 0);
    }
    assert_eq!(vpin.value(), 0.0);
}

#[test]
fn decimal_boundaries_complete_without_extra_trade() {
    for (size, qty, count, buckets) in [
        (1.0, 0.1, 10, 1.0),
        (0.1, 1.0, 1, 10.0),
        (250_000.0, 250_000.0 / 3.0, 3, 1.0),
    ] {
        let mut vpin = RollingVPIN::with_config(Some(size), 50, 10).unwrap();
        for _ in 0..count {
            vpin.add_trade(qty, true, 1.0, 0);
        }
        approx_eq(vpin.value(), buckets / 10.0, 1e-12);
    }
}

#[test]
fn invalid_trades_and_invalid_config_rejected() {
    assert!(RollingVPIN::with_config(Some(f64::NAN), 50, 5).is_err());
    assert!(RollingVPIN::with_config(Some(f64::INFINITY), 50, 5).is_err());
    assert!(RollingVPIN::with_config(Some(0.0), 50, 5).is_err());
    assert!(RollingVPIN::with_config(Some(-1.0), 50, 5).is_err());
    assert!(RollingVPIN::with_config(None, 0, 5).is_err());
    assert!(RollingVPIN::with_config(None, 50, 0).is_err());

    let mut vpin = RollingVPIN::with_config(None, 50, 1).unwrap();
    vpin.add_trade(125_000.0, true, 1.0, 0);
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -1.0] {
        assert_eq!(signed_notional(bad, 1e6, true), 0.0);
        assert_eq!(signed_notional(1e6, bad, true), 0.0);
        vpin.add_trade(bad, true, 1e6, 1000);
        vpin.add_trade(1e6, true, bad, 1000);
    }
    assert_eq!(signed_notional(1e300, 1e300, false), 0.0);
    vpin.add_trade(1e300, false, 1e300, 1000);
    vpin.add_trade(125_000.0, false, 1.0, 0);
    assert_eq!(vpin.value(), 0.0);
    vpin.add_trade(250_000.0, true, 1.0, 0);
    approx_eq(vpin.value(), 0.5, 1e-12);
}

#[test]
fn adaptation_freezes_open_bucket_and_recovers_from_1e18_spike() {
    let mut frozen = RollingVPIN::with_config(None, 50, 1).unwrap();
    frozen.add_trade(125_000.0, true, 1.0, 1000);
    frozen.add_trade(125_000.0, false, 1.0, 1_000_000);
    assert_eq!(frozen.value(), 0.0);
    frozen.add_trade(10_000.0, true, 1.0, 1_000_000);
    approx_eq(frozen.value(), 0.5, 1e-12);

    // 1e18 corrupt trade recovery on balanced $2,000/s flow
    let mut vpin = RollingVPIN::new();
    let balanced = |v: &mut RollingVPIN, sec: i64| {
        v.add_trade(1000.0, true, 1.0, sec * 1000);
        v.add_trade(1000.0, false, 1.0, sec * 1000);
    };
    for sec in 0..600 {
        balanced(&mut vpin, sec);
    }
    vpin.add_trade(1e18, true, 1.0, 600_000);
    assert_eq!(vpin.value(), 1.0);
    let mut scores = Vec::with_capacity(900);
    for sec in 601..1501 {
        balanced(&mut vpin, sec);
        scores.push(vpin.value());
    }
    assert!(scores[299] < scores[179]);
    assert!(scores[179] < 0.95);
    assert!(*scores.last().unwrap() < 0.05);
    assert!(scores.iter().all(|&s| (0.0..=1.0).contains(&s)));
}

#[test]
fn extreme_volume_1e18_and_two_1e308_trades_decay_to_floor() {
    for (volume, count, gap_ms) in [
        (1e18_f64, 1usize, 600_000_i64),
        (1e308_f64, 2usize, 72_000_000_i64), // 20h decay to floor
    ] {
        let mut vpin = RollingVPIN::new();
        for _ in 0..count {
            vpin.add_trade(volume, true, 1.0, 1000);
        }
        assert!(vpin.second_volume().is_finite());
        vpin.add_trade(100.0, false, 1.0, 1000 + gap_ms);
        assert_eq!(vpin.target(), MIN_TARGET);
        assert!((0.0..=1.0).contains(&vpin.value()));
    }
}

#[test]
fn out_of_order_and_subsecond_timestamps_do_not_rewind_or_inflate() {
    let mut ooo = RollingVPIN::new();
    ooo.add_trade(1000.0, true, 1.0, 11_000);
    ooo.add_trade(1000.0, true, 1.0, 1000);
    assert_eq!(ooo.second_ms(), Some(11_000));
    ooo.add_trade(1000.0, true, 1.0, 11_000);
    assert_eq!(ooo.target(), DEFAULT_INITIAL_TARGET);

    let mut sub = RollingVPIN::new();
    for ms in 1001..1500 {
        sub.add_trade(100.0, true, 1.0, ms);
    }
    assert_eq!(sub.target(), DEFAULT_INITIAL_TARGET);
    sub.add_trade(100.0, false, 1.0, 2000);
    approx_eq(
        sub.target(),
        DEFAULT_INITIAL_TARGET * (59.0 / 60.0) + 49_900.0 / 4.0,
        1e-12,
    );

    // Multi-second gap (elapsed = 100) uses libm powf for bit-exact CPython parity
    let mut gap = RollingVPIN::new();
    gap.add_trade(10_000.0, true, 1.0, 1_000);
    gap.add_trade(100.0, false, 1.0, 101_000);
    let decay = 59.0_f64 / 60.0_f64;
    let expected = ((DEFAULT_INITIAL_TARGET * decay + 10_000.0 / 4.0) * decay.powf(99.0))
        .max(MIN_TARGET);
    assert_eq!(gap.target().to_bits(), expected.to_bits());
}

#[test]
fn bucketer_causality_barrier_and_symbol_isolation() {
    let mut bucketer = VenueBucketer::new();
    assert!(bucketer
        .on_snapshot(Symbol::Btc, make_snap(1000, 99.5, 100.5))
        .is_empty());
    assert!(bucketer
        .on_snapshot(Symbol::Eth, make_snap(1000, 99.5, 100.5))
        .is_empty());

    // Future sweep in second 2000 arrives BEFORE second 1000 closes and BEFORE
    // the second trade of second 1000. Must NOT leak backwards into second 1000!
    bucketer.on_trade(Symbol::Btc, 1100, 2.5, Some(50_000.0), false); // +125k
    bucketer.on_trade(Symbol::Btc, 2001, 25.0, Some(50_000.0), false); // future +1.25M
    bucketer.on_trade(Symbol::Btc, 1900, 2.5, Some(50_000.0), true); // -125k => sec 1 balanced!

    // ETH balanced flow in second 1000
    for _ in 0..5 {
        bucketer.on_trade(Symbol::Eth, 1500, 62.5, Some(2_000.0), true);
        bucketer.on_trade(Symbol::Eth, 1500, 62.5, Some(2_000.0), false);
    }

    let btc_s1 = bucketer.on_snapshot(Symbol::Btc, make_snap(2100, 99.5, 100.5));
    let eth_s1 = bucketer.on_snapshot(Symbol::Eth, make_snap(2100, 99.5, 100.5));
    assert_eq!(btc_s1.len(), 1);
    assert_eq!(eth_s1.len(), 1);
    assert_eq!(btc_s1[0].ts_sec, 1);
    assert_eq!(btc_s1[0].vpin, 0.0);
    assert_eq!(eth_s1[0].ts_sec, 1);
    assert_eq!(eth_s1[0].vpin, 0.0);

    // Late trade for closed second 1000 must be ignored
    bucketer.on_trade(Symbol::Btc, 1900, 1000.0, Some(50_000.0), true);

    // Flush second 2000 via watermark
    bucketer.set_mark(
        Symbol::Btc,
        MarkInfo {
            mark_price: 100.25,
            funding_rate: 0.0001,
            next_funding_ms: 8000,
        },
    );
    let s2_rows = bucketer.flush_watermark(3250);
    let btc_s2 = s2_rows
        .iter()
        .find(|r| r.symbol == Symbol::Btc)
        .expect("btc sec 2");
    let eth_s2 = s2_rows
        .iter()
        .find(|r| r.symbol == Symbol::Eth)
        .expect("eth sec 2");
    // One balanced $250k bucket + four full buy buckets + partial => 4 / 5
    approx_eq(btc_s2.vpin, 0.8, 1e-12);
    assert_eq!(eth_s2.vpin, 0.0);
    assert_eq!(btc_s2.trade_imb, 25.0);
}

#[test]
fn trade_only_second_still_contributes_to_vpin() {
    let mut bucketer = VenueBucketer::new();
    bucketer.on_trade(Symbol::Btc, 1000, 20.0, Some(50_000.0), true);
    assert!(bucketer
        .on_snapshot(Symbol::Btc, make_snap(2000, 99.5, 100.5))
        .is_empty());
    bucketer.on_trade(Symbol::Btc, 2030, 10.0, Some(50_000.0), true);
    let rows = bucketer.on_snapshot(Symbol::Btc, make_snap(3000, 99.5, 100.5));
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].ts_sec, 2);
    assert_eq!(rows[0].vpin, 1.0);
    assert_eq!(rows[0].trade_imb, -10.0);
}

#[test]
fn emit_1s_rows_opt_in_off_vs_on_and_spot_usdm_isolation() {
    let mut eng = StreamEngine::new();
    assert_eq!(
        eng.handle_line(r#"{"op":"go_live"}"#),
        vec![OutputEvent::Ready {
            bars_1m: 0,
            bars_5m: 0,
            bars_15m: 0,
        }]
    );

    // Invalid non-bool "enabled" is ignored and leaves emit_1s_rows OFF
    assert!(eng
        .handle_line(r#"{"op":"emit_1s_rows","enabled":"true"}"#)
        .is_empty());
    assert!(eng.handle_line(r#"{"op":"emit_1s_rows"}"#).is_empty());

    // Default OFF: spot & usdm snapshots emit NO SecondBar (only UsdmQuote for usdm)
    assert!(eng
        .handle_line(
            r#"{"op":"ws","venue":"spot","recv_ms":1050,"msg":{"stream":"btcusdt@depth20@100ms","data":{"E":1000,"bids":[["50000.0","2.0"]],"asks":[["50001.0","2.0"]]}}}"#
        )
        .is_empty());
    assert!(eng
        .handle_line(
            r#"{"op":"ws","venue":"usdm","recv_ms":1050,"msg":{"stream":"btcusdt@depth20@100ms","data":{"E":1000,"b":[["50010.0","2.0"]],"a":[["50011.0","2.0"]]}}}"#
        )
        .is_empty());
    // Close second 1 via second 2 snapshots
    assert!(eng
        .handle_line(
            r#"{"op":"ws","venue":"spot","recv_ms":2050,"msg":{"stream":"btcusdt@depth20@100ms","data":{"E":2000,"bids":[["50000.0","2.0"]],"asks":[["50001.0","2.0"]]}}}"#
        )
        .is_empty());
    let usdm_off = eng.handle_line(
        r#"{"op":"ws","venue":"usdm","recv_ms":2050,"msg":{"stream":"btcusdt@depth20@100ms","data":{"E":2000,"b":[["50010.0","2.0"]],"a":[["50011.0","2.0"]]}}}"#,
    );
    assert_eq!(usdm_off.len(), 1);
    assert!(matches!(usdm_off[0], OutputEvent::UsdmQuote { .. }));

    // Enable emit_1s_rows
    let ack = eng.handle_line(r#"{"op":"emit_1s_rows","enabled":true}"#);
    assert_eq!(ack, vec![OutputEvent::Emit1sReady { enabled: true }]);
    assert_eq!(
        serde_json::to_value(&ack[0]).unwrap(),
        json!({"type": "emit_1s_ready", "enabled": true})
    );

    // Feed a massive one-sided sweep on Spot BTCUSDT ONLY (not USDM BTCUSDT!)
    assert!(eng
        .handle_line(
            r#"{"op":"ws","venue":"spot","recv_ms":2100,"msg":{"stream":"btcusdt@trade","data":{"e":"trade","E":2100,"s":"BTCUSDT","p":"50000.0","q":"30.0","m":false}}}"#
        )
        .is_empty());
    // Feed USDM mark price
    assert!(eng
        .handle_line(
            r#"{"op":"ws","venue":"usdm","recv_ms":2150,"msg":{"stream":"btcusdt@markPrice@1s","data":{"e":"markPriceUpdate","E":2150,"s":"BTCUSDT","p":"50010.5","r":"0.0001","T":28800000}}}"#
        )
        .is_empty());

    // Close second 2 via snapshot on Spot -> emits Spot SecondBar with vpin == 1.0 and NO mark fields
    let spot_evs = eng.handle_line(
        r#"{"op":"ws","venue":"spot","recv_ms":3050,"msg":{"stream":"btcusdt@depth20@100ms","data":{"E":3000,"bids":[["50000.0","2.0"]],"asks":[["50001.0","2.0"]]}}}"#,
    );
    assert_eq!(spot_evs.len(), 1);
    let spot_json = serde_json::to_value(&spot_evs[0]).unwrap();
    assert_eq!(spot_json["type"], "second_bar");
    assert_eq!(spot_json["venue"], "spot");
    assert_eq!(spot_json["symbol"], "BTCUSDT");
    assert_eq!(spot_json["ts_sec"], 2);
    assert_eq!(spot_json["vpin"], 1.0);
    assert!(spot_json.get("mark_price").is_none());
    assert!(spot_json.get("funding_rate").is_none());
    assert!(spot_json.get("next_funding_ms").is_none());

    // Close second 2 via watermark -> emits Spot (sec 3) + USDM UsdmQuote (sec 2) + USDM SecondBar (sec 2)
    // Verify USDM BTCUSDT VPIN is STILL 0.0 (completely isolated from Spot BTCUSDT!)
    let wm_evs = eng.handle_line(r#"{"op":"watermark","now_ms":4250}"#);
    let usdm_bar = wm_evs
        .iter()
        .find(|e| matches!(e, OutputEvent::SecondBar { venue: "usdm", ts_sec: 2, .. }))
        .expect("expected USDM SecondBar from watermark");
    let usdm_json = serde_json::to_value(usdm_bar).unwrap();
    assert_eq!(usdm_json["type"], "second_bar");
    assert_eq!(usdm_json["venue"], "usdm");
    assert_eq!(usdm_json["symbol"], "BTCUSDT");
    assert_eq!(usdm_json["vpin"], 0.0);
    assert_eq!(usdm_json["mark_price"], 50010.5);
    assert_eq!(usdm_json["funding_rate"], 0.0001);
    assert_eq!(usdm_json["next_funding_ms"], 28_800_000);

    let spot_wm_bar = wm_evs
        .iter()
        .find(|e| matches!(e, OutputEvent::SecondBar { venue: "spot", ts_sec: 3, .. }))
        .expect("expected Spot SecondBar from watermark");
    assert!(matches!(
        spot_wm_bar,
        OutputEvent::SecondBar {
            venue: "spot",
            symbol: "BTCUSDT",
            ts_sec: 3,
            ..
        }
    ));

    // Toggle back OFF -> emits Emit1sReady { enabled: false } and stops SecondBar emission
    assert_eq!(
        eng.handle_line(r#"{"op":"emit_1s_rows","enabled":false}"#),
        vec![OutputEvent::Emit1sReady { enabled: false }]
    );
    assert!(eng
        .handle_line(
            r#"{"op":"ws","venue":"spot","recv_ms":5050,"msg":{"stream":"btcusdt@depth20@100ms","data":{"E":5000,"bids":[["50000.0","2.0"]],"asks":[["50001.0","2.0"]]}}}"#
        )
        .is_empty());
    assert!(eng
        .handle_line(r#"{"op":"watermark","now_ms":6250}"#)
        .is_empty());
}
