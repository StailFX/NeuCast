use replay_engine::step::ReplayEngine;
use replay_engine::types::Quote;

fn quote(ts_sec: i64, weight: f64) -> Quote {
    Quote {
        symbol: "BTCUSDT".to_owned(),
        horizon: None,
        ts_sec,
        microprice: 100.0,
        spread_bps: 1.0,
        weight,
        seed: false,
        ..Quote::default()
    }
}

#[test]
fn emits_only_target_changes_with_fixed_capital_turnover() {
    let mut engine = ReplayEngine::new();
    assert_eq!(engine.step(quote(1, 0.25)).unwrap().turnover_usd, 2_500.0);
    assert!(engine.step(quote(2, 0.25)).is_none());
    assert_eq!(engine.step(quote(3, -0.10)).unwrap().turnover_usd, 3_500.0);
}

#[test]
fn rejects_invalid_and_out_of_order_quotes_without_state_change() {
    let mut engine = ReplayEngine::new();
    assert!(engine.step(quote(2, 0.1)).is_some());
    assert!(engine.step(quote(1, 0.2)).is_none());
    let mut bad = quote(3, 0.3);
    bad.microprice = 0.0;
    assert!(engine.step(bad).is_none());
    assert_eq!(engine.step(quote(4, 0.2)).unwrap().old_weight, 0.1);
}

#[test]
fn rejects_weight_that_would_make_turnover_non_finite() {
    let mut engine = ReplayEngine::new();
    assert!(engine.step(quote(1, f64::MAX)).is_none());
    assert!(engine.step(quote(1, 0.1)).is_some());
}

#[test]
fn hydrates_seeded_positions_and_isolates_horizons() {
    let mut engine = ReplayEngine::new();
    let mut seed_5m = quote(0, 0.3);
    seed_5m.horizon = Some("5m".to_owned());
    seed_5m.seed = true;
    assert!(engine.step(seed_5m).is_none());

    let mut close_5m = quote(10, 0.0);
    close_5m.horizon = Some("5m".to_owned());
    let mut open_15m = quote(10, 0.3);
    open_15m.horizon = Some("15m".to_owned());

    let ev_5m = engine.step(close_5m).unwrap();
    assert_eq!(
        (ev_5m.old_weight, ev_5m.new_weight, ev_5m.turnover_usd),
        (0.3, 0.0, 3_000.0)
    );
    let ev_15m = engine.step(open_15m).unwrap();
    assert_eq!(
        (ev_15m.old_weight, ev_15m.new_weight, ev_15m.turnover_usd),
        (0.0, 0.3, 3_000.0)
    );

    let mut mid_stream_seed = quote(20, 0.2);
    mid_stream_seed.horizon = Some("5m".to_owned());
    mid_stream_seed.seed = true;
    assert!(engine.step(mid_stream_seed).is_none());
    let mut reopen_5m = quote(25, 0.2);
    reopen_5m.horizon = Some("5m".to_owned());
    assert_eq!(engine.step(reopen_5m).unwrap().old_weight, 0.0);
}

#[test]
fn gated_seed_derives_units_and_rejects_missing_prediction_without_advancing() {
    let mut engine = ReplayEngine::new();
    let mut row = serde_json::json!({
        "symbol":"BTCUSDT", "ts_sec":0, "microprice":100., "spread_bps":1.,
        "weight":0.1, "variant":"gated", "seed":true
    });
    let parse = |v: &serde_json::Value| serde_json::from_value::<Quote>(v.clone()).unwrap();
    assert!(engine.step(parse(&row)).is_none());
    row["seed"] = false.into();
    row["ts_sec"] = 1.into();
    row["weight"] = (-0.2).into();
    assert!(engine.step(parse(&row)).is_none());
    row["pred_bps"] = (-7.).into();
    let fill = serde_json::to_value(engine.step(parse(&row)).unwrap()).unwrap();
    assert_eq!(fill["new_weight"], 0.);
    assert_eq!(fill["delta_units"], -10.);
    assert_eq!(fill["n_blocked"], 1);
}
