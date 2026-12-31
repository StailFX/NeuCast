use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};
use stream_core::risk_guard::{
    EvaluateRequest, Horizon, PreTradeRiskGuard, RiskLimits, REJECTION_REASONS,
};
use stream_core::types::Symbol;

const CLOSE: i64 = 1_798_626_840;
const NOW: i64 = CLOSE * 1000;
const MIDNIGHT: i64 = (NOW / 86_400_000 + 1) * 86_400_000;

fn base_req<'a>() -> EvaluateRequest<'a> {
    EvaluateRequest {
        symbol: "BTCUSDT",
        horizon: "1m",
        close_sec: CLOSE,
        target_units: 1.0,
        mid_price: 1000.0,
        quote_age_ms: 0,
        spread_bps: 1.0,
        now_ms: NOW,
        equity_usd: 10_000.0,
        attempt: 0,
    }
}

fn eval(
    g: &mut PreTradeRiskGuard,
    offset: i64,
    units: f64,
    f: impl FnOnce(&mut EvaluateRequest<'_>),
) -> stream_core::risk_guard::RiskDecision {
    let mut r = base_req();
    r.close_sec = CLOSE + offset;
    r.target_units = units;
    f(&mut r);
    g.evaluate(r)
}

#[test]
fn dry_run_enforced_and_limits_validated() {
    let g = PreTradeRiskGuard::dry_run(RiskLimits::default()).unwrap();
    assert!(g.is_dry_run_only());

    let err = PreTradeRiskGuard::new(RiskLimits::default(), false)
        .err()
        .expect("live routing must be rejected");
    assert_eq!(err, "Live order routing is prohibited outside Gate G6");

    let bad_float_limits = [
        RiskLimits {
            max_symbol_notional_usd: 0.0,
            ..RiskLimits::default()
        },
        RiskLimits {
            max_symbol_notional_usd: f64::NAN,
            ..RiskLimits::default()
        },
        RiskLimits {
            max_total_symbol_notional_usd: -1.0,
            ..RiskLimits::default()
        },
        RiskLimits {
            max_gross_notional_usd: f64::INFINITY,
            ..RiskLimits::default()
        },
        RiskLimits {
            max_daily_drawdown_usd: -10.0,
            ..RiskLimits::default()
        },
        RiskLimits {
            max_orders_per_10s: 0,
            ..RiskLimits::default()
        },
        RiskLimits {
            max_orders_per_60s: 0,
            ..RiskLimits::default()
        },
        RiskLimits {
            max_quote_age_ms: 0,
            ..RiskLimits::default()
        },
        RiskLimits {
            max_quote_age_ms: -5,
            ..RiskLimits::default()
        },
        RiskLimits {
            max_spread_bps: f64::NEG_INFINITY,
            ..RiskLimits::default()
        },
        RiskLimits {
            max_daily_turnover_usd: Some(0.0),
            ..RiskLimits::default()
        },
        RiskLimits {
            max_daily_turnover_usd: Some(f64::NAN),
            ..RiskLimits::default()
        },
    ];
    for lim in bad_float_limits {
        assert!(lim.validate().is_err());
        assert!(PreTradeRiskGuard::dry_run(lim).is_err());
    }

    // Strict JSON limit parsing: reject bools, floats for int fields, strings, unknown keys.
    for bad in [
        json!(123),
        json!({"max_orders_per_10s": true}),
        json!({"max_orders_per_10s": 1.5}),
        json!({"max_orders_per_10s": 1.0}),
        json!({"max_orders_per_60s": 0}),
        json!({"max_quote_age_ms": "500"}),
        json!({"max_symbol_notional_usd": -100}),
        json!({"max_daily_turnover_usd": false}),
        json!({"unknown_field": 100}),
    ] {
        assert!(RiskLimits::from_json(&bad).is_err(), "should reject {bad}");
    }
    let ok = RiskLimits::from_json(&json!({
        "max_quote_age_ms": 2500,
        "max_daily_turnover_usd": null
    }))
    .unwrap();
    assert_eq!(ok.max_quote_age_ms, 2500);
    assert_eq!(ok.max_daily_turnover_usd, None);
}

#[test]
fn deterministic_client_order_id_and_duplicate_replay() {
    let mut g = PreTradeRiskGuard::dry_run(RiskLimits::default()).unwrap();
    let d1 = eval(&mut g, 0, 1.0, |_| {});
    assert!(d1.allowed);
    assert_eq!(d1.approved_units, Some(1.0));
    assert_eq!(
        d1.client_order_id.as_deref(),
        Some("ncv3_btc_1m_1798626840_0")
    );

    let d2 = eval(&mut g, 0, 2.0, |r| r.attempt = 1);
    assert!(!d2.allowed);
    assert_eq!(d2.reason, "duplicate_intent");

    let d3 = eval(&mut g, 1, 2.0, |r| r.attempt = 2);
    assert!(d3.allowed);
    assert!(d3.client_order_id.as_deref().unwrap().ends_with("_2"));

    // Duplicate remains blocked even after reconciliation
    g.reconcile_positions(&[("BTCUSDT", "1m", 2.0)], 10_000.0, NOW, 1e-9, false, &[])
        .unwrap();
    assert_eq!(eval(&mut g, 0, 0.0, |_| {}).reason, "duplicate_intent");
}

#[test]
fn malformed_inputs_never_mutate_clock_state_or_counters() {
    let mut g = PreTradeRiskGuard::dry_run(RiskLimits::default()).unwrap();
    assert!(eval(&mut g, 0, 1.0, |_| {}).allowed);
    // Latch kill switch via drawdown
    assert_eq!(
        eval(&mut g, 1, 2.0, |r| r.equity_usd = 9600.0).reason,
        "kill_switch"
    );
    let metrics_before = g.format_risk_metrics();

    // Every malformed next-day request must be rejected without rolling over UTC day or touching counters.
    let bad_cases: &[fn(&mut EvaluateRequest<'_>)] = &[
        |r| r.symbol = "BAD",
        |r| r.horizon = "1h",
        |r| r.horizon = "!",
        |r| r.target_units = f64::NAN,
        |r| r.target_units = f64::INFINITY,
        |r| r.close_sec = -1,
        |r| r.attempt = -1,
        |r| r.attempt = 1_000_000_000_000_000, // > 36 chars
        |r| r.mid_price = 0.0,
        |r| r.mid_price = f64::INFINITY,
        |r| r.spread_bps = -0.1,
        |r| r.spread_bps = f64::NAN,
        |r| r.quote_age_ms = -1,
        |r| r.now_ms = NOW - 1,
        |r| r.equity_usd = f64::NAN,
        |r| r.equity_usd = f64::INFINITY,
    ];

    for &mutator in bad_cases {
        let res = eval(&mut g, 1, 2.0, |r| {
            r.now_ms = MIDNIGHT;
            r.equity_usd = 20_000.0;
            mutator(r);
        });
        assert!(!res.allowed);
        assert!(
            res.reason == "invalid_input" || res.reason == "invalid_quote",
            "unexpected reason {}",
            res.reason
        );
    }

    assert_eq!(g.format_risk_metrics(), metrics_before);
    assert!(g.kill_switch_active());
    // Clock stayed at NOW (did NOT advance to MIDNIGHT), so NOW + 1 is accepted.
    assert!(eval(&mut g, 1, 0.0, |r| r.now_ms = NOW + 1).allowed);
}

#[test]
fn per_book_per_symbol_and_gross_notional_caps() {
    let mut g = PreTradeRiskGuard::dry_run(RiskLimits::default()).unwrap();
    assert_eq!(eval(&mut g, 0, 3.501, |_| {}).reason, "symbol_notional_cap");
    assert!(eval(&mut g, 0, 3.5, |_| {}).allowed);
    assert_eq!(
        eval(&mut g, 0, -2.501, |r| r.horizon = "5m").reason,
        "symbol_notional_cap"
    );
    assert!(eval(&mut g, 0, -2.5, |r| r.horizon = "5m").allowed);
    assert_eq!(
        eval(&mut g, 1, -3.0, |r| r.mid_price = 2000.0).reason,
        "symbol_notional_cap"
    );
    assert!(eval(&mut g, 1, 3.0, |r| r.mid_price = 2000.0).allowed);
    assert!(eval(&mut g, 2, 0.0, |r| r.mid_price = 2000.0).allowed);

    // Gross notional without netting across symbols/horizons
    let mut g2 = PreTradeRiskGuard::dry_run(RiskLimits::default()).unwrap();
    assert!(eval(&mut g2, 0, 3.0, |_| {}).allowed);
    assert!(eval(&mut g2, 0, -2.0, |r| r.horizon = "5m").allowed);
    assert!(eval(&mut g2, 0, 3.0, |r| r.symbol = "ETHUSDT").allowed);
    assert!(eval(&mut g2, 0, -2.0, |r| r.symbol = "BNBUSDT").allowed);
    assert_eq!(
        eval(&mut g2, 1, 3.1, |r| r.mid_price = 1100.0).reason,
        "gross_notional_cap"
    );
    assert!(eval(&mut g2, 1, 2.9, |r| r.mid_price = 1100.0).allowed);
    assert_eq!(
        eval(&mut g2, 1, -3.0, |r| r.symbol = "ETHUSDT").reason,
        "gross_notional_cap"
    );
}

#[test]
fn rejection_priority_order_matches_python_exactly() {
    // 1) kill_switch precedes daily_turnover_cap, spread, caps, rate_limit
    let mut g = PreTradeRiskGuard::dry_run(RiskLimits {
        max_daily_turnover_usd: Some(1000.0),
        max_orders_per_10s: 1,
        ..RiskLimits::default()
    })
    .unwrap();
    assert!(eval(&mut g, 0, 1.0, |_| {}).allowed);
    // Triggers drawdown (kill_switch), exceeds turnover cap, exceeds spread, exceeds symbol cap, exceeds 10s rate limit!
    let d = eval(&mut g, 1, 5.0, |r| {
        r.equity_usd = 9500.0;
        r.spread_bps = 100.0;
    });
    assert_eq!(d.reason, "kill_switch");
    assert!(g
        .format_risk_metrics()
        .contains("neucast_stream_risk_rejected_total{reason=\"daily_turnover_cap\"} 0"));

    // 2) stale_quote precedes duplicate_intent, no_change, kill_switch
    assert_eq!(
        eval(&mut g, 0, 1.0, |r| r.quote_age_ms = 501).reason,
        "stale_quote"
    );

    // 3) duplicate_intent precedes no_change
    assert_eq!(eval(&mut g, 0, 1.0, |_| {}).reason, "duplicate_intent");

    // 4) no_change precedes kill_switch
    assert_eq!(eval(&mut g, 1, 1.0, |_| {}).reason, "no_change");

    // 5) daily_turnover_cap precedes spread_circuit_breaker, notional caps, and rate_limit
    g.reset_kill_switch("operator verified").unwrap();
    assert_eq!(
        eval(&mut g, 1, 2.0, |r| {
            r.equity_usd = 10_000.0;
            r.spread_bps = 100.0;
        })
        .reason,
        "daily_turnover_cap"
    );

    // 6) spread_circuit_breaker precedes portfolio stale_quote, symbol_notional_cap, gross_notional_cap, rate_limit
    let mut g2 = PreTradeRiskGuard::dry_run(RiskLimits {
        max_orders_per_10s: 1,
        ..RiskLimits::default()
    })
    .unwrap();
    g2.reconcile_positions(&[("ETHUSDT", "1m", 1.0)], 10_000.0, NOW, 1e-9, true, &[])
        .unwrap();
    assert_eq!(
        eval(&mut g2, 0, 5.0, |r| r.spread_bps = 100.0).reason,
        "spread_circuit_breaker"
    );
    // 7) portfolio stale_quote (missing ETH mark) precedes symbol_notional_cap and rate_limit
    assert_eq!(eval(&mut g2, 0, 5.0, |_| {}).reason, "stale_quote");
    // Refresh ETH mark -> now symbol_notional_cap precedes gross_notional_cap and rate_limit
    assert!(g2.update_mark("ETHUSDT", 1000.0, 0, NOW));
    assert_eq!(eval(&mut g2, 0, 5.0, |_| {}).reason, "symbol_notional_cap");
}

#[test]
fn drawdown_clamp_to_flatten_and_utc_midnight_rollover() {
    let mut g = PreTradeRiskGuard::dry_run(RiskLimits {
        max_daily_turnover_usd: Some(5_000.0),
        ..RiskLimits::default()
    })
    .unwrap();
    assert!(eval(&mut g, 0, 2.0, |r| r.equity_usd = 10_200.0).allowed);
    // Stale quote still observes drawdown and latches kill switch
    assert_eq!(
        eval(&mut g, 1, 0.0, |r| {
            r.quote_age_ms = 501;
            r.equity_usd = 9_900.0;
        })
        .reason,
        "stale_quote"
    );
    assert!(g.kill_switch_active());
    assert_eq!(eval(&mut g, 1, 3.0, |_| {}).reason, "kill_switch");
    assert!(eval(&mut g, 1, 1.0, |_| {}).allowed);

    // Flip while latched -> clamped to flatten (0.0)
    let flip = eval(&mut g, 2, -0.5, |_| {});
    assert!(flip.allowed);
    assert!(flip.clamped_to_flatten);
    assert_eq!(flip.approved_units, Some(0.0));
    assert_eq!(g.position(Symbol::Btc, Horizon::M1), 0.0);

    // Stays latched across UTC midnight, while daily turnover resets!
    assert_eq!(
        eval(&mut g, 3, -1.0, |r| {
            r.now_ms = MIDNIGHT;
            r.equity_usd = 9_500.0;
        })
        .reason,
        "kill_switch"
    );
    assert_eq!(g.daily_turnover_usd(), 0.0);
    assert!(g.kill_switch_active());

    assert!(g.reset_kill_switch("   ").is_err());
    g.reset_kill_switch("reviewed overnight loss").unwrap();
    assert!(!g.kill_switch_active());
    assert!(eval(&mut g, 3, -1.0, |r| {
        r.now_ms = MIDNIGHT;
        r.equity_usd = 9_500.0;
    })
    .allowed);
    // New daily high is 9500 -> 9200 hits drawdown
    assert_eq!(
        eval(&mut g, 4, -2.0, |r| {
            r.now_ms = MIDNIGHT;
            r.equity_usd = 9_200.0;
        })
        .reason,
        "kill_switch"
    );

    // First observation at now_ms == 0 works with Euclidean day boundary (-1 vs 0)
    let mut g0 = PreTradeRiskGuard::dry_run(RiskLimits::default()).unwrap();
    assert!(eval(&mut g0, 0, 1.0, |r| {
        r.now_ms = 0;
        r.equity_usd = 10_000.0;
    })
    .allowed);
}

#[test]
fn rate_limit_10s_and_60s_windows() {
    for (lim, window) in [
        (
            RiskLimits {
                max_orders_per_10s: 2,
                ..RiskLimits::default()
            },
            10_000_i64,
        ),
        (
            RiskLimits {
                max_orders_per_60s: 2,
                ..RiskLimits::default()
            },
            60_000_i64,
        ),
    ] {
        let mut g = PreTradeRiskGuard::dry_run(lim).unwrap();
        assert!(eval(&mut g, 0, 1.0, |_| {}).allowed);
        assert!(eval(&mut g, 1, 2.0, |r| r.now_ms = NOW + 123).allowed);
        assert_eq!(
            eval(&mut g, 2, 0.0, |r| r.now_ms = NOW + window - 1).reason,
            "rate_limit"
        );
        assert!(eval(&mut g, 2, 0.0, |r| r.now_ms = NOW + window).allowed);
        assert_eq!(
            eval(&mut g, 3, 1.0, |r| r.now_ms = NOW + window + 122).reason,
            "rate_limit"
        );
        assert!(eval(&mut g, 3, 1.0, |r| r.now_ms = NOW + window + 123).allowed);
    }
}

#[test]
fn reconcile_open_orders_update_mark_and_prometheus_metrics() {
    let mut g = PreTradeRiskGuard::dry_run(RiskLimits::default()).unwrap();
    let rep = g
        .reconcile_positions(
            &[],
            10_000.0,
            NOW,
            1e-9,
            false,
            &[("BTCUSDT", "1m", CLOSE)],
        )
        .unwrap();
    assert_eq!(rep.reason, "reconciled");
    assert!(rep.kill_switch_active);
    assert_eq!(eval(&mut g, 0, 1.0, |_| {}).reason, "duplicate_intent");
    // Reset does NOT clear pending open_orders
    g.reset_kill_switch("checked").unwrap();
    assert!(g.kill_switch_active());
    assert_eq!(eval(&mut g, 1, 1.0, |_| {}).reason, "kill_switch");
    // Empty open_orders clears pending
    g.reconcile_positions(&[], 10_000.0, NOW, 1e-9, false, &[])
        .unwrap();
    assert!(!g.kill_switch_active());
    assert!(eval(&mut g, 1, 1.0, |_| {}).allowed);

    // update_mark validations and refresh
    assert!(!g.update_mark("DOGEUSDT", 100.0, 0, NOW));
    assert!(!g.update_mark("BTCUSDT", 0.0, 0, NOW));
    assert!(!g.update_mark("BTCUSDT", 1000.0, 501, NOW));
    assert!(!g.update_mark("BTCUSDT", 1000.0, 0, NOW - 1));
    assert!(g.update_mark("ETHUSDT", 2000.0, 100, NOW));

    // Metrics overflow saturation and exact formatting
    g.reconcile_positions(
        &[("BTCUSDT", "1m", 1e308)],
        10_000.0,
        NOW,
        1e-9,
        true,
        &[],
    )
    .unwrap();
    let prom = g.format_risk_metrics();
    assert!(prom.ends_with('\n'));
    assert!(prom.contains("neucast_stream_risk_approved_total 1\n"));
    assert!(prom.contains("neucast_stream_risk_gross_notional_usd 1.7976931348623157e+308\n"));
    for reason in REJECTION_REASONS {
        assert!(prom.contains(&format!(
            "neucast_stream_risk_rejected_total{{reason=\"{reason}\"}}"
        )));
    }
}

fn spawn_binary() -> (
    std::process::Child,
    std::process::ChildStdin,
    BufReader<std::process::ChildStdout>,
) {
    let mut child = Command::new(env!("CARGO_BIN_EXE_stream-core"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .expect("failed to spawn stream-core binary");
    let stdin = child.stdin.take().unwrap();
    let stdout = BufReader::new(child.stdout.take().unwrap());
    (child, stdin, stdout)
}

fn send_recv(
    stdin: &mut std::process::ChildStdin,
    stdout: &mut BufReader<std::process::ChildStdout>,
    cmd: &Value,
) -> Value {
    serde_json::to_writer(&mut *stdin, cmd).unwrap();
    stdin.write_all(b"\n").unwrap();
    stdin.flush().unwrap();
    let mut line = String::new();
    let n = stdout.read_line(&mut line).unwrap();
    assert!(n > 0, "stream-core closed stdout unexpectedly");
    serde_json::from_str(&line).unwrap()
}

#[test]
fn runtime_protocol_and_inline_sim_target_fast_path() {
    let (mut child, mut stdin, mut stdout) = spawn_binary();

    // Commands before start_risk_guard fail closed
    let err = send_recv(&mut stdin, &mut stdout, &json!({"op": "risk_metrics"}));
    assert_eq!(err["type"], "risk_guard_error");

    // Inline sim_target with "risk" before start_risk_guard fails closed
    let now_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis() as i64;
    let close_sec = (now_ms / 1000) - 10;
    let decision_ms = now_ms - 50;

    let ready = send_recv(&mut stdin, &mut stdout, &json!({"op": "go_live"}));
    assert_eq!(ready["type"], "ready");
    let sim_ready = send_recv(&mut stdin, &mut stdout, &json!({"op": "start_execution"}));
    assert_eq!(sim_ready["type"], "sim_ready");

    let unstarted = send_recv(
        &mut stdin,
        &mut stdout,
        &json!({
            "op": "sim_target",
            "symbol": "ETHUSDT",
            "horizon": "1m",
            "close_sec": close_sec,
            "decision_ms": decision_ms,
            "weight": 0.1,
            "old_units": 0.0,
            "risk": {
                "mid_price": 1000.0,
                "quote_age_ms": 0,
                "spread_bps": 1.0,
                "equity_usd": 10_000.0,
                "attempt": 0
            }
        }),
    );
    assert_eq!(unstarted["type"], "risk_guard_error");

    // Reject live routing & invalid limits
    let bad_live = send_recv(
        &mut stdin,
        &mut stdout,
        &json!({"op": "start_risk_guard", "is_dry_run_only": false}),
    );
    assert_eq!(bad_live["type"], "risk_guard_error");

    let bad_lim = send_recv(
        &mut stdin,
        &mut stdout,
        &json!({"op": "start_risk_guard", "limits": {"max_spread_bps": -1.0}}),
    );
    assert_eq!(bad_lim["type"], "risk_guard_error");

    // Start risk guard cleanly
    let rg_ready = send_recv(
        &mut stdin,
        &mut stdout,
        &json!({
            "op": "start_risk_guard",
            "is_dry_run_only": true,
            "limits": {"max_spread_bps": 10.0, "max_quote_age_ms": 500}
        }),
    );
    assert_eq!(rg_ready["type"], "risk_guard_ready");

    // 1) Inline sim_target REJECTED by spread_circuit_breaker -> emits risk_decision(allowed=false), never fills!
    let rej = send_recv(
        &mut stdin,
        &mut stdout,
        &json!({
            "op": "sim_target",
            "symbol": "ETHUSDT",
            "horizon": "1m",
            "close_sec": close_sec,
            "decision_ms": decision_ms,
            "weight": 0.1,
            "old_units": 0.0,
            "risk": {
                "mid_price": 1000.0,
                "quote_age_ms": 0,
                "spread_bps": 25.0,
                "equity_usd": 10_000.0,
                "attempt": 0
            }
        }),
    );
    assert_eq!(rej["type"], "risk_decision");
    assert_eq!(rej["allowed"], false);
    assert_eq!(rej["reason"], "spread_circuit_breaker");

    // 2) Inline sim_target APPROVED -> emits risk_decision(allowed=true) AND submits to Execution in same turn!
    let ok = send_recv(
        &mut stdin,
        &mut stdout,
        &json!({
            "op": "sim_target",
            "symbol": "ETHUSDT",
            "horizon": "1m",
            "close_sec": close_sec,
            "decision_ms": decision_ms,
            "weight": 0.1,
            "old_units": 0.0,
            "risk": {
                "mid_price": 1000.0,
                "quote_age_ms": 0,
                "spread_bps": 2.0,
                "equity_usd": 10_000.0,
                "attempt": 0
            }
        }),
    );
    assert_eq!(ok["type"], "risk_decision");
    assert_eq!(ok["allowed"], true);
    assert_eq!(ok["approved_units"], 1.0);
    assert_eq!(ok["clamped_to_flatten"], false);

    // Send a fresh USDM depth update -> should immediately fill the inline-submitted target!
    let fill_ev = send_recv(
        &mut stdin,
        &mut stdout,
        &json!({
            "op": "ws",
            "venue": "usdm",
            "recv_ms": decision_ms + 20,
            "msg": {
                "stream": "ethusdt@depth20@100ms",
                "data": {
                    "e": "depthUpdate",
                    "E": decision_ms + 15,
                    "s": "ETHUSDT",
                    "u": 101,
                    "b": [["999", "5"]],
                    "a": [["1001", "5"]]
                }
            }
        }),
    );
    assert_eq!(fill_ev["type"], "sim_execution");
    assert_eq!(fill_ev["status"], "filled");
    assert_eq!(fill_ev["symbol"], "ETHUSDT");
    assert_eq!(fill_ev["weight"], 0.1);
    assert_eq!(fill_ev["new_units"], 1.0);

    // 3) Latch drawdown kill-switch and send an inline flip -> clamped_to_flatten=true, weight forced to 0.0!
    let clamped = send_recv(
        &mut stdin,
        &mut stdout,
        &json!({
            "op": "sim_target",
            "symbol": "ETHUSDT",
            "horizon": "1m",
            "close_sec": close_sec + 1,
            "decision_ms": decision_ms + 25,
            "weight": -0.2,
            "old_units": 1.0,
            "risk": {
                "mid_price": 1000.0,
                "quote_age_ms": 0,
                "spread_bps": 2.0,
                "equity_usd": 9_600.0,
                "attempt": 0
            }
        }),
    );
    assert_eq!(clamped["type"], "risk_decision");
    assert_eq!(clamped["allowed"], true);
    assert_eq!(clamped["approved_units"], 0.0);
    assert_eq!(clamped["clamped_to_flatten"], true);
    assert_eq!(clamped["kill_switch_active"], true);

    let flat_fill = send_recv(
        &mut stdin,
        &mut stdout,
        &json!({
            "op": "ws",
            "venue": "usdm",
            "recv_ms": decision_ms + 40,
            "msg": {
                "stream": "ethusdt@depth20@100ms",
                "data": {
                    "e": "depthUpdate",
                    "E": decision_ms + 35,
                    "s": "ETHUSDT",
                    "u": 102,
                    "b": [["999", "5"]],
                    "a": [["1001", "5"]]
                }
            }
        }),
    );
    assert_eq!(flat_fill["type"], "sim_execution");
    assert_eq!(flat_fill["status"], "filled");
    assert_eq!(flat_fill["weight"], 0.0);
    assert_eq!(flat_fill["new_units"], 0.0);

    // 4) Reset kill switch and query metrics
    let reset = send_recv(
        &mut stdin,
        &mut stdout,
        &json!({"op": "risk_reset_kill_switch", "operator_reason": "test verified"}),
    );
    assert_eq!(reset["type"], "risk_kill_switch_reset");
    assert_eq!(reset["kill_switch_active"], false);

    let metrics = send_recv(&mut stdin, &mut stdout, &json!({"op": "risk_metrics"}));
    assert_eq!(metrics["type"], "risk_metrics");
    let prom = metrics["prometheus"].as_str().unwrap();
    assert!(prom.contains("neucast_stream_risk_approved_total 2\n"));
    assert!(prom.contains("neucast_stream_risk_rejected_total{reason=\"spread_circuit_breaker\"} 1\n"));

    drop(stdin);
    let status = child.wait().unwrap();
    assert!(status.success());
}

#[test]
fn in_process_evaluate_microbenchmark_under_10us() {
    let mut g = PreTradeRiskGuard::dry_run(RiskLimits {
        max_orders_per_10s: 1_000_000,
        max_orders_per_60s: 1_000_000,
        ..RiskLimits::default()
    })
    .unwrap();
    let symbols = ["BTCUSDT", "ETHUSDT", "BNBUSDT"];
    let horizons = ["1m", "5m", "15m"];
    let n: usize = 50_000;
    let start = std::time::Instant::now();
    for i in 0..n {
        let dec = g.evaluate(EvaluateRequest {
            symbol: symbols[i % 3],
            horizon: horizons[(i / 3) % 3],
            close_sec: CLOSE + (i as i64) + 1,
            target_units: if (i / 9) % 2 == 0 { 0.5 } else { 0.0 },
            mid_price: 1000.0,
            quote_age_ms: 10,
            spread_bps: 1.5,
            now_ms: NOW + (i as i64),
            equity_usd: 10_000.0,
            attempt: 0,
        });
        assert!(dec.allowed);
    }
    let elapsed_ns = start.elapsed().as_nanos();
    let us_per_op = (elapsed_ns as f64) / (n as f64) / 1_000.0;
    assert!(
        us_per_op < 10.0,
        "in-process PreTradeRiskGuard::evaluate too slow: {us_per_op:.3} us/op"
    );
}
