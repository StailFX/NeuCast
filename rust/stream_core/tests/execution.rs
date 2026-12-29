use serde_json::{json, Value};
use stream_core::execution::Execution;

const CLOSE: i64 = 1_800_000_000;
const DECISION: i64 = CLOSE * 1000 + 100;
const RECV: i64 = DECISION + 53;

fn target() -> Value {
    json!({"op":"sim_target","symbol":"ETHUSDT","horizon":"1m","close_sec":CLOSE,
           "decision_ms":DECISION,"weight":0.1,"old_units":0.0})
}

fn depth() -> Value {
    json!({"stream":"ethusdt@depth20@100ms","data":{"e":"depthUpdate","E":RECV-3,
           "s":"ETHUSDT","u":101,"b":[["999","5"]],"a":[["1001","5"]]}})
}

fn pending() -> Execution {
    let mut sim = Execution::default();
    assert!(sim.submit(&target(), DECISION).is_empty());
    sim
}

#[test]
fn fractional_depth_handles_exact_capacity_and_true_shortage() {
    for sign in [1.0, -1.0] {
        for (first, second, expected) in [
            ("0.3", "0.1", "filled"),
            ("0.1", "0.3", "filled"),
            ("0.3", "0.09999999999", "insufficient_depth"),
        ] {
            let mut sim = Execution::default();
            let mut order = target();
            order["weight"] = json!(0.3 * sign);
            sim.submit(&order, DECISION);
            let mut book = depth();
            book["data"]["b"] = json!([["7499", first], ["7498", second]]);
            book["data"]["a"] = json!([["7501", first], ["7502", second]]);
            let events = sim.depth(&book, RECV, RECV);
            assert_eq!(events[0]["status"], expected);
            if expected == "filled" {
                let expected_price = 7500.0 + sign * (if first == "0.3" { 1.25 } else { 1.75 });
                assert!((events[0]["fill_price"].as_f64().unwrap() - expected_price).abs() < 1e-10);
            }
        }
    }
}

#[test]
fn sub_ulp_decimal_residual_is_not_a_shortage() {
    for sign in [1.0, -1.0] {
        let mut sim = Execution::default();
        let mut order = target();
        order["weight"] = json!(0.3 * sign);
        sim.submit(&order, DECISION);
        let mut book = depth();
        book["data"]["b"] = json!([["3749", "0.7"], ["3748", "0.1"]]);
        book["data"]["a"] = json!([["3751", "0.7"], ["3752", "0.1"]]);
        let events = sim.depth(&book, RECV, RECV);
        assert_eq!(events[0]["status"], "filled");
        assert!(
            (events[0]["fill_price"].as_f64().unwrap() - (3750.0 + sign * 1.125)).abs() < 1e-10
        );
    }
}

#[test]
fn last_level_with_excess_liquidity_finishes_the_sweep() {
    let mut sim = Execution::default();
    let mut order = target();
    order["weight"] = json!(0.3);
    sim.submit(&order, DECISION);
    let mut book = depth();
    book["data"]["b"] = json!([["7400", "1"]]);
    book["data"]["a"] = json!([["7402", "0.001"], ["7403", "0.086"], ["7404", "1"]]);
    let events = sim.depth(&book, RECV, RECV);
    assert_eq!(events[0]["status"], "filled");
    let expected = 0.001 * 7402.0 + 0.086 * 7403.0 + (3000.0 / 7401.0 - 0.087) * 7404.0;
    assert!((events[0]["turnover_usd"].as_f64().unwrap() - expected).abs() < 1e-10);
}

#[test]
fn first_eligible_frame_fills_exactly_once() {
    let mut sim = pending();
    let msg = depth();
    let result = sim.depth(&msg, RECV, RECV);
    assert_eq!(
        result,
        vec![json!({
            "type":"sim_execution","status":"filled","symbol":"ETHUSDT","horizon":"1m",
            "close_sec":CLOSE,"decision_ms":DECISION,"weight":0.1,"old_units":0.0,
            "event_ms":RECV-3,"recv_ms":RECV,"update_id":101,"new_units":1.0,
            "fill_price":1001.0,"turnover_usd":1001.0,"delta_units":1.0
        })]
    );
    assert!(sim.submit(&target(), RECV).is_empty());
    assert!(sim.depth(&msg, RECV, RECV).is_empty());
    assert!(sim.expire(DECISION + 2000).is_empty());
}

#[test]
fn rejects_stale_future_or_out_of_order_depth_even_across_reconnect() {
    let mut sim = Execution::default();
    let mut msg = depth();
    msg["data"]["E"] = json!(DECISION);
    assert!(sim.depth(&msg, DECISION, DECISION).is_empty());
    sim.submit(&target(), DECISION);
    let mut try_frame = |event, seq, recv, now| {
        msg["data"]["E"] = json!(event);
        msg["data"]["u"] = json!(seq);
        sim.depth(&msg, recv, now)
    };
    assert!(try_frame(DECISION, 102, RECV, RECV).is_empty());
    assert!(try_frame(RECV, 101, RECV, RECV).is_empty());
    assert!(try_frame(RECV, 102, RECV, RECV).is_empty());
    assert!(try_frame(RECV, 103, DECISION, RECV).is_empty());
    assert!(try_frame(RECV, 104, RECV + 1, RECV).is_empty());
    assert!(try_frame(RECV + 1, 105, RECV, RECV).is_empty());
    assert!(try_frame(RECV, 106, RECV, RECV + 501).is_empty());
    assert_eq!(
        try_frame(RECV + 501, 107, RECV + 501, RECV + 501)[0]["status"],
        "filled"
    );
}

#[test]
fn strict_book_validation_and_symbol_isolation() {
    let mut sim = pending();
    for (field, invalid) in [
        ("e", json!("trade")),
        ("s", json!("BTCUSDT")),
        ("u", json!(0)),
        ("E", json!(null)),
        ("a", json!([])),
        ("b", json!([[1001, 1]])),
        ("a", json!([[990, 1]])),
        ("a", json!([[1001, 1], [1000, 1]])),
        ("b", json!([[999, 1], [999, 1]])),
        ("a", json!([[1001, "NaN"]])),
        ("a", json!([[1001, 1], [1002, 0]])),
        ("b", json!([[999, -1]])),
        ("b", json!([[999, 1, 1]])),
        (
            "a",
            json!((0..21).map(|i| [1001 + i, 1]).collect::<Vec<_>>()),
        ),
    ] {
        let mut msg = depth();
        msg["data"][field] = invalid;
        assert!(sim.depth(&msg, RECV, RECV).is_empty(), "{msg}");
    }
    for stream in ["ethusdt@trade", "btcusdt@depth20@100ms", "ethusdt@depth"] {
        let mut msg = depth();
        msg["stream"] = json!(stream);
        assert!(sim.depth(&msg, RECV, RECV).is_empty());
    }
    let mut btc = depth();
    btc["stream"] = json!("btcusdt@depth20@100ms");
    btc["data"]["s"] = json!("BTCUSDT");
    assert!(sim.depth(&btc, RECV, RECV).is_empty());
    assert_eq!(sim.depth(&depth(), RECV, RECV).len(), 1);
}

#[test]
fn rejects_bad_targets_and_accepts_boundary_weight() {
    let mut sim = Execution::default();
    for (key, value) in [
        ("op", json!("order")),
        ("symbol", json!("DOGEUSDT")),
        ("horizon", json!("1h")),
        ("close_sec", json!(-1)),
        ("close_sec", json!(i64::MAX)),
        ("close_sec", json!(CLOSE + 1)),
        ("decision_ms", json!(CLOSE * 1000 + 60_000)),
        ("weight", json!(0.33341)),
        ("weight", json!(true)),
        ("old_units", json!("NaN")),
        ("unexpected", json!(1)),
    ] {
        let mut intent = target();
        intent[key] = value;
        assert!(sim.submit(&intent, DECISION).is_empty());
    }
    let mut intent = target();
    intent["weight"] = json!(-0.3334);
    sim.submit(&intent, DECISION);
    assert_eq!(sim.depth(&depth(), RECV, RECV)[0]["weight"], -0.3334);
}

#[test]
fn expiry_is_terminal_with_or_without_frames() {
    let end = DECISION + 1500;
    let mut sim = pending();
    assert!(sim.expire(end - 1).is_empty());
    let result = sim.expire(end);
    assert_eq!(
        result,
        vec![
            json!({"type":"sim_execution","status":"expired","symbol":"ETHUSDT",
        "horizon":"1m","close_sec":CLOSE,"decision_ms":DECISION,"weight":0.1,"old_units":0.0})
        ]
    );
    assert!(sim.expire(end).is_empty());
    assert_eq!(pending().depth(&depth(), RECV, end), result);
    assert_eq!(Execution::default().submit(&target(), end), result);
    assert_eq!(Execution::default().submit(&target(), DECISION - 1), result);
}

#[test]
fn independent_horizons_sweep_opposite_sides_and_reject_partial() {
    let mut sim = pending();
    let mut t = target();
    t["horizon"] = json!("5m");
    t["old_units"] = json!(2.0);
    sim.submit(&t, DECISION);
    t["horizon"] = json!("15m");
    t["old_units"] = json!(-2.0);
    sim.submit(&t, DECISION);
    let mut msg = depth();
    msg["data"]["b"] = json!([[999, 0.5], [998, 1]]);
    msg["data"]["a"] = json!([[1001, 0.25], [1002, 1]]);
    let fills = sim.depth(&msg, RECV, RECV);
    assert_eq!(fills.len(), 3);
    assert_eq!(fills[0]["fill_price"], 1001.75);
    assert_eq!(fills[1]["fill_price"], 998.5);
    assert_eq!(fills[1]["delta_units"], -1.0);
    assert_eq!(fills[2]["status"], "insufficient_depth");
    assert!(fills[2].get("new_units").is_none());
    assert!(sim.expire(RECV + 2000).is_empty());
}

#[test]
fn no_delta_and_regressive_close_cannot_create_a_fill() {
    let mut sim = Execution::default();
    let mut intent = target();
    intent["old_units"] = json!(1.0);
    sim.submit(&intent, DECISION);
    sim.submit(&target(), DECISION);
    assert_eq!(sim.depth(&depth(), RECV, RECV)[0]["status"], "noop");
    intent["close_sec"] = json!(CLOSE - 60);
    intent["decision_ms"] = json!(DECISION - 60000);
    assert!(sim.submit(&intent, DECISION).is_empty());
}

#[test]
fn latency_in_delivery_of_target_never_reuses_previous_data() {
    let mut sim = Execution::default();
    let mut msg = depth();
    assert!(sim.depth(&msg, RECV, RECV).is_empty());
    assert!(sim.submit(&target(), RECV + 1).is_empty());
    msg["data"]["u"] = json!(102);
    msg["data"]["E"] = json!(RECV - 4);
    assert!(sim.depth(&msg, RECV + 2, RECV + 2).is_empty());
    msg["data"]["E"] = json!(RECV + 3);
    assert_eq!(sim.depth(&msg, RECV + 3, RECV + 3)[0]["status"], "filled");
}

#[test]
fn next_close_can_flatten_an_existing_short() {
    let mut sim = pending();
    let mut intent = target();
    intent["close_sec"] = json!(CLOSE + 60);
    intent["decision_ms"] = json!(DECISION + 60_000);
    intent["old_units"] = json!(-0.25);
    intent["weight"] = json!(0.0);
    assert_eq!(
        sim.submit(&intent, DECISION + 60_000)[0]["status"],
        "expired"
    );
    let mut msg = depth();
    msg["data"]["E"] = json!(RECV + 60_000);
    let result = sim.depth(&msg, RECV + 60_000, RECV + 60_000);
    assert_eq!(result[0]["new_units"], 0.0);
    assert_eq!(result[0]["delta_units"], 0.25);
    assert_eq!(result[0]["fill_price"], 1001.0);
}
