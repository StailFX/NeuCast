use stream_core::engine::StreamEngine;
use stream_core::ofi::{
    compute_depth_imbalance, compute_microprice, compute_ofi, compute_spread_bps, L2Snapshot,
};
use stream_core::second_bucket::VenueBucketer;
use stream_core::types::{MarkInfo, OutputEvent, Symbol};

fn make_snap(ts_ms: i64, bids: &[(f64, f64)], asks: &[(f64, f64)]) -> L2Snapshot {
    L2Snapshot {
        event_time_ms: ts_ms,
        bids: bids.to_vec(),
        asks: asks.to_vec(),
    }
}

#[test]
fn ofi_microprice_depth_imbalance_and_spread_match_formulas() {
    let s0 = make_snap(1000, &[(100.0, 4.0), (99.5, 6.0)], &[(100.5, 1.0), (101.0, 9.0)]);
    assert_eq!(compute_ofi(None, &s0), 0.0);
    // microprice = (100.0 * 1.0 + 100.5 * 4.0) / 5.0 = 502.0 / 5.0 = 100.4
    assert!((compute_microprice(&s0) - 100.4).abs() < 1e-12);
    // spread_bps = (0.5 / 100.25) * 10000
    let (sp0, mid0) = compute_spread_bps(&s0);
    assert!((mid0 - 100.25).abs() < 1e-12);
    assert!((sp0 - (0.5 / 100.25 * 10_000.0)).abs() < 1e-12);

    // Zero top-of-book quantity falls back to arithmetic mid
    let s_zero = make_snap(1050, &[(100.0, 0.0)], &[(102.0, 0.0)]);
    assert!((compute_microprice(&s_zero) - 101.0).abs() < 1e-12);

    // Top-10 depth imbalance ignores levels 11..15
    let mut bids15 = vec![(100.0, 2.0); 10];
    bids15.extend(vec![(90.0, 999.0); 5]);
    let mut asks15 = vec![(101.0, 1.0); 10];
    asks15.extend(vec![(110.0, 1.0); 5]);
    let s15 = make_snap(1100, &bids15, &asks15);
    // sum_b = 20, sum_a = 10 => (20 - 10) / 30 = 1/3
    assert!((compute_depth_imbalance(&s15, 10) - (1.0 / 3.0)).abs() < 1e-12);

    // Cont-Kukanov-Stoikov OFI: bid up (100 -> 100.1, q=3) => +3; ask unchanged (100.5 -> 100.5, q 1 -> 2.5) => +1 - 2.5 = -1.5; total = +1.5
    let s1 = make_snap(1200, &[(100.1, 3.0)], &[(100.5, 2.5)]);
    assert!((compute_ofi(Some(&s0), &s1) - 1.5).abs() < 1e-12);
}

#[test]
fn second_bucketer_drops_trade_only_resets_gaps_and_stamps_mark() {
    let mut bucketer = VenueBucketer::new();
    // Trade-only bucket at t=1000ms (no depth updates)
    bucketer.on_trade(Symbol::Btc, 1100, 2.5, None, false);
    // Depth at t=2100ms flushes t=1000ms (dropped because n_updates == 0)
    let rows = bucketer.on_snapshot(
        Symbol::Btc,
        make_snap(2100, &[(50_000.0, 2.0)], &[(50_001.0, 2.0)]),
    );
    assert!(rows.is_empty());

    // Late trade & snapshot in closed second t=1000ms are ignored without corrupting prev_snap
    bucketer.on_trade(Symbol::Btc, 1900, 10.0, None, false);
    assert!(bucketer
        .on_snapshot(
            Symbol::Btc,
            make_snap(1950, &[(40_000.0, 9.0)], &[(40_001.0, 9.0)])
        )
        .is_empty());

    // Second depth frame + two signed trades in t=2000ms
    assert!(bucketer
        .on_snapshot(
            Symbol::Btc,
            make_snap(2500, &[(50_000.0, 5.0)], &[(50_001.0, 2.0)])
        )
        .is_empty());
    bucketer.on_trade(Symbol::Btc, 2200, 1.5, None, false); // +1.5
    bucketer.on_trade(Symbol::Btc, 2600, 0.5, None, true); // -0.5 => net +1.0

    // Snapshot at t=7501ms has gap = 5001ms (> 5000ms) -> resets prev_snap (so its own OFI = 0.0) and flushes t=2000ms
    let flushed = bucketer.on_snapshot(
        Symbol::Btc,
        make_snap(7501, &[(50_010.0, 1.0)], &[(50_011.0, 1.0)]),
    );
    assert_eq!(flushed.len(), 1);
    let r2 = flushed[0];
    assert_eq!(r2.ts_sec, 2);
    assert_eq!(r2.n_updates, 2);
    assert!((r2.ofi - 3.0).abs() < 1e-12); // bid qty grew from 2 to 5 at same price => +3.0
    assert!((r2.trade_imb - 1.0).abs() < 1e-12);
    assert!(r2.mark.is_none());

    // Set mark and flush t=7000ms via watermark at now_ms = 8250
    bucketer.set_mark(
        Symbol::Btc,
        MarkInfo {
            mark_price: 50_012.5,
            funding_rate: -0.0002,
            next_funding_ms: 1_700_028_800_000,
        },
    );
    let wm_rows = bucketer.flush_watermark(8250);
    assert_eq!(wm_rows.len(), 1);
    assert_eq!(wm_rows[0].ts_sec, 7);
    assert_eq!(wm_rows[0].ofi, 0.0); // discontinuity reset worked!
    assert_eq!(
        wm_rows[0].mark,
        Some(MarkInfo {
            mark_price: 50_012.5,
            funding_rate: -0.0002,
            next_funding_ms: 1_700_028_800_000,
        })
    );
}

#[test]
fn watermark_grace_window_250ms_boundary_and_usdm_quote() {
    let mut eng = StreamEngine::new();
    let evs = eng.handle_line(r#"{"op":"go_live"}"#);
    assert_eq!(
        evs,
        vec![OutputEvent::Ready {
            bars_1m: 0,
            bars_5m: 0,
            bars_15m: 0,
        }]
    );

    assert!(eng
        .handle_line(
            r#"{"op":"ws","venue":"usdm","recv_ms":1700000059500,"msg":{"stream":"btcusdt@depth20@100ms","data":{"E":1700000059400,"b":[["50000.0","2.0"]],"a":[["50001.0","2.0"]]}}}"#
        )
        .is_empty());

    // 249ms past end of second 1700000059 -> NOT closed yet
    assert!(eng
        .handle_line(r#"{"op":"watermark","now_ms":1700000060249}"#)
        .is_empty());

    // 250ms past end of second 1700000059 -> CLOSED!
    let out = eng.handle_line(r#"{"op":"watermark","now_ms":1700000060250}"#);
    assert_eq!(
        out,
        vec![OutputEvent::UsdmQuote {
            symbol: "BTCUSDT",
            ts_sec: 1_700_000_059,
            microprice: 50_000.5,
            spread_bps: (1.0 / 50_000.5) * 10_000.0,
            mark_price: None,
            funding_rate: None,
            next_funding_ms: None,
            n_updates: 1,
        }]
    );
}

#[test]
fn seed_handoff_partial_bar_continuation_ready_and_bar_closed_gates() {
    let mut eng = StreamEngine::new();
    let t0: i64 = 1_700_001_000; // divisible by 900 (1_700_001_000 / 900 = 1_888_890)

    // Seed 64m30s (0..=3870 => 64 full 1m bars + 31s of bar 65)
    for off in 0..=3870 {
        let ts = t0 + off;
        for (sym, px) in [("BTCUSDT", 50_000.0), ("ETHUSDT", 3_000.0), ("BNBUSDT", 500.0)] {
            let line = format!(
                r#"{{"op":"seed_spot_1s","symbol":"{sym}","ts_sec":{ts},"ofi":0.5,"microprice":{px},"depth_imb":0.1,"spread_bps":0.2,"trade_imb":-0.25,"n_updates":10}}"#
            );
            assert!(eng.handle_line(&line).is_empty());
        }
    }

    let ready = eng.handle_line(r#"{"op":"go_live"}"#);
    assert_eq!(
        ready,
        vec![OutputEvent::Ready {
            bars_1m: 64,
            bars_5m: 12,
            bars_15m: 4,
        }]
    );

    // Post-go_live seed_spot_1s must be rejected
    assert!(eng
        .handle_line(&format!(
            r#"{{"op":"seed_spot_1s","symbol":"BTCUSDT","ts_sec":{},"ofi":1.0,"microprice":50000.0,"depth_imb":0.0,"spread_bps":0.1,"trade_imb":0.0,"n_updates":5}}"#,
            t0 + 3871
        ))
        .is_empty());

    // Complete remaining 29 seconds (3871..=3899) via live Spot WS frames
    for off in 3871..3900 {
        let recv_ms = (t0 + off) * 1000 + 100;
        for (stream, bid, ask) in [
            ("btcusdt@depth20@100ms", "49999.5", "50000.5"),
            ("ethusdt@depth20@100ms", "2999.5", "3000.5"),
            ("bnbusdt@depth20@100ms", "499.5", "500.5"),
        ] {
            let ws = format!(
                r#"{{"op":"ws","venue":"spot","recv_ms":{recv_ms},"msg":{{"stream":"{stream}","data":{{"bids":[["{bid}","1.0"]],"asks":[["{ask}","1.0"]]}}}}}}"#
            );
            assert!(eng.handle_line(&ws).is_empty());
        }
    }

    // Watermark at minute 65 + 250ms flushes 3899 and emits 1m bar_closed
    let close_sec = t0 + 3900;
    let closed_evs = eng.handle_line(&format!(
        r#"{{"op":"watermark","now_ms":{}}}"#,
        close_sec * 1000 + 250
    ));
    assert_eq!(closed_evs.len(), 1);
    match &closed_evs[0] {
        OutputEvent::BarClosed {
            horizon,
            bar_minutes,
            bucket_sec,
            close_sec: cs,
            bars: Some(bars),
            ..
        } => {
            assert_eq!(*horizon, "1m");
            assert_eq!(*bar_minutes, 1);
            assert_eq!(*bucket_sec, t0 + 3840);
            assert_eq!(*cs, close_sec);
            assert_eq!(bars.btcusdt.len(), 65);
            assert_eq!(bars.ethusdt.len(), 65);
            assert_eq!(bars.bnbusdt.len(), 65);
            let last_btc = bars.btcusdt.last().unwrap();
            assert_eq!(last_btc.n_sec, 60); // 31 seeded + 29 live!
        }
        other => panic!("expected BarClosed, got {other:?}"),
    }

    // Duplicate watermark does not re-emit
    assert!(eng
        .handle_line(&format!(
            r#"{{"op":"watermark","now_ms":{}}}"#,
            close_sec * 1000 + 500
        ))
        .is_empty());
}

#[test]
fn compact_bars_is_acknowledged_before_and_after_go_live() {
    let mut engine = StreamEngine::new();
    for _ in 0..2 {
        let reply = engine.handle_line(r#"{"op":"compact_bars"}"#);
        assert_eq!(
            serde_json::to_value(reply).unwrap(),
            serde_json::json!([{"type":"compact_ready"}])
        );
        engine.handle_line(r#"{"op":"go_live"}"#);
    }
}

fn flat_close(minutes: i64, first_eth_ofi: f64) -> OutputEvent {
    use stream_core::bar_ring::SpotBarRings;
    use stream_core::types::SecondRow;

    let mut rings = SpotBarRings::new();
    let close = 86_400 + 60;
    for symbol in Symbol::ALL {
        let start = close - minutes * 60;
        for ts_sec in start..close {
            let row = SecondRow {
                symbol,
                ts_sec,
                microprice: 1.0,
                ofi: if symbol == Symbol::Eth && ts_sec == start { first_eth_ofi } else { 0.0 },
                depth_imb: 0.0,
                spread_bps: 0.0,
                trade_imb: 0.0,
                vpin: 0.0,
                n_updates: 1,
                mark: None,
            };
            rings.ingest_second(symbol, row);
        }
        rings.advance_closed_sec(symbol, close - 1);
    }
    let mut events = rings.collect_ready_events(&[Some(close * 1000); 3]);
    assert_eq!(events.len(), 1);
    events.pop().unwrap()
}

#[test]
fn toxicity_requires_a_valid_tail_and_finite_full_history() {
    use stream_core::toxicity::live_toxicity;

    let OutputEvent::BarClosed { bars: Some(bars), bucket_sec, .. } = flat_close(62, 0.0) else {
        panic!("expected full close");
    };
    let mut rows = bars.btcusdt;
    assert_eq!(live_toxicity(&rows[2..], bucket_sec, 60), None);
    rows[0].n_sec = 10; // Coverage applies only to the last 61 bars.
    rows[1].n_sec = 48;
    assert_eq!(live_toxicity(&rows, bucket_sec, 60), Some(false));
    rows[1].n_sec = 47;
    assert_eq!(live_toxicity(&rows, bucket_sec, 60), None);
    rows[1].n_sec = 48;
    rows[1].bucket_sec += 1;
    assert_eq!(live_toxicity(&rows, bucket_sec, 60), None);

    let wire = serde_json::to_value(flat_close(62, f64::NAN)).unwrap();
    assert!(wire["bars"].is_object());
    for key in ["features", "feature_schema", "feature_ns", "toxicity"] {
        assert!(wire.get(key).is_none());
    }
}

#[test]
fn bar_closed_serializes_versioned_flat_vectors_and_retains_bars() {
    let wire = serde_json::to_value(flat_close(61, 0.0)).unwrap();
    assert_eq!(wire["type"], "bar_closed");
    assert_eq!(wire["feature_schema"], 1);
    assert!(wire["feature_ns"].is_u64());
    assert_eq!(wire["features"].as_object().unwrap().len(), 3);
    let mut flat = vec![0.0; 40];
    flat[13] = 1.0; // n_upd_z
    flat[29] = 1.0; // hr_cos at midnight UTC
    for symbol in Symbol::ALL {
        let key = symbol.as_str();
        assert_eq!(wire["bars"][key].as_array().unwrap().len(), 61);
        assert_eq!(wire["features"][key], serde_json::json!(flat));
        assert_eq!(wire["toxicity"][key], false);
    }
}

#[test]
fn bar_closed_requires_tail_5s_and_80pct_coverage_and_caps_ring_at_120() {
    let mut eng = StreamEngine::new();
    let t0: i64 = 1_700_001_000;

    // Seed 125 full minutes (7500 seconds => 125 1m bars, ring capped at 120)
    for m in 0..125 {
        for s_off in 0..50 {
            // seconds 0..49 -> NO tail_5s unless we also add s_off=58!
            let ts = t0 + m * 60 + s_off;
            for sym in ["BTCUSDT", "ETHUSDT", "BNBUSDT"] {
                let line = format!(
                    r#"{{"op":"seed_spot_1s","symbol":"{sym}","ts_sec":{ts},"ofi":0.1,"microprice":1000.0,"depth_imb":0.0,"spread_bps":0.5,"trade_imb":0.0,"n_updates":4}}"#
                );
                eng.handle_line(&line);
            }
        }
        let ts_tail = t0 + m * 60 + 58;
        for sym in ["BTCUSDT", "ETHUSDT", "BNBUSDT"] {
            let line = format!(
                r#"{{"op":"seed_spot_1s","symbol":"{sym}","ts_sec":{ts_tail},"ofi":0.1,"microprice":1000.0,"depth_imb":0.0,"spread_bps":0.5,"trade_imb":0.0,"n_updates":4}}"#
            );
            eng.handle_line(&line);
        }
    }

    let ready = eng.handle_line(r#"{"op":"go_live"}"#);
    assert_eq!(
        ready,
        vec![OutputEvent::Ready {
            bars_1m: 120,
            // The fixture ends inside the final 5m bucket, so only 24
            // complete 5m buckets are available at the live handoff.
            bars_5m: 24,
            bars_15m: 8,
        }]
    );

    // Minute 125 (m=125): 50 seconds for all 3 symbols, but ETH has NO row in [55..59] -> tail_5s false -> NO bar_closed!
    for s_off in 0..50 {
        let recv_ms = (t0 + 125 * 60 + s_off) * 1000 + 100;
        for stream in [
            "btcusdt@depth20@100ms",
            "ethusdt@depth20@100ms",
            "bnbusdt@depth20@100ms",
        ] {
            let ws = format!(
                r#"{{"op":"ws","venue":"spot","recv_ms":{recv_ms},"msg":{{"stream":"{stream}","data":{{"bids":[["999.5","1.0"]],"asks":[["1000.5","1.0"]]}}}}}}"#
            );
            eng.handle_line(&ws);
        }
    }
    for stream in ["btcusdt@depth20@100ms", "bnbusdt@depth20@100ms"] {
        let recv_ms = (t0 + 125 * 60 + 57) * 1000 + 100;
        let ws = format!(
            r#"{{"op":"ws","venue":"spot","recv_ms":{recv_ms},"msg":{{"stream":"{stream}","data":{{"bids":[["999.5","1.0"]],"asks":[["1000.5","1.0"]]}}}}}}"#
        );
        eng.handle_line(&ws);
    }
    assert!(eng
        .handle_line(&format!(
            r#"{{"op":"watermark","now_ms":{}}}"#,
            (t0 + 126 * 60) * 1000 + 250
        ))
        .is_empty());

    // Minute 126 (m=126): all 3 symbols have >= 48 secs AND tail_5s -> emits bar_closed with 120 retained bars!
    for s_off in 10..60 {
        let recv_ms = (t0 + 126 * 60 + s_off) * 1000 + 100;
        for stream in [
            "btcusdt@depth20@100ms",
            "ethusdt@depth20@100ms",
            "bnbusdt@depth20@100ms",
        ] {
            let ws = format!(
                r#"{{"op":"ws","venue":"spot","recv_ms":{recv_ms},"msg":{{"stream":"{stream}","data":{{"bids":[["999.5","1.0"]],"asks":[["1000.5","1.0"]]}}}}}}"#
            );
            eng.handle_line(&ws);
        }
    }
    let out = eng.handle_line(&format!(
        r#"{{"op":"watermark","now_ms":{}}}"#,
        (t0 + 127 * 60) * 1000 + 250
    ));
    assert_eq!(out.len(), 1);
    if let OutputEvent::BarClosed { bars: Some(bars), close_sec, .. } = &out[0] {
        assert_eq!(*close_sec, t0 + 127 * 60);
        assert_eq!(bars.btcusdt.len(), 120);
    } else {
        panic!("expected BarClosed");
    }
}

#[test]
fn malformed_inputs_unknown_symbols_booleans_and_bad_spreads_ignored() {
    let mut eng = StreamEngine::new();
    assert!(eng.handle_line("not-json").is_empty());
    assert!(eng.handle_line("").is_empty());
    assert!(eng.handle_line(r#"{"op":"unknown"}"#).is_empty());
    assert!(eng
        .handle_line(r#"{"op":"seed_spot_1s","symbol":"DOGEUSDT","ts_sec":100,"ofi":0.0,"microprice":1.0,"depth_imb":0.0,"spread_bps":0.1,"trade_imb":0.0,"n_updates":1}"#)
        .is_empty());
    assert_eq!(
        eng.handle_line(r#"{"op":"go_live"}"#),
        vec![OutputEvent::Ready {
            bars_1m: 0,
            bars_5m: 0,
            bars_15m: 0,
        }]
    );
    // Boolean in price array, negative qty, NaN string, crossed book
    for bad in [
        r#"{"op":"ws","venue":"usdm","recv_ms":1000,"msg":{"stream":"btcusdt@depth20@100ms","data":{"E":1000,"b":[[true,"1.0"]],"a":[["101.0","1.0"]]}}}"#,
        r#"{"op":"ws","venue":"usdm","recv_ms":1000,"msg":{"stream":"btcusdt@depth20@100ms","data":{"E":1000,"b":[["100.0","-1.0"]],"a":[["101.0","1.0"]]}}}"#,
        r#"{"op":"ws","venue":"usdm","recv_ms":1000,"msg":{"stream":"btcusdt@depth20@100ms","data":{"E":1000,"b":[["NaN","1.0"]],"a":[["101.0","1.0"]]}}}"#,
        r#"{"op":"ws","venue":"usdm","recv_ms":1000,"msg":{"stream":"btcusdt@depth20@100ms","data":{"E":1000,"b":[["105.0","1.0"]],"a":[["100.0","1.0"]]}}}"#,
    ] {
        assert!(eng.handle_line(bad).is_empty());
    }
    assert!(eng
        .handle_line(r#"{"op":"watermark","now_ms":5000}"#)
        .is_empty());
}
