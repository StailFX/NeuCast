use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};
use stream_core::risk_guard::{
    EvaluateRequest, Horizon, PreTradeRiskGuard, RawJson, RiskLimits, REJECTION_REASONS,
};
use stream_core::types::Symbol;

const CLOSE: u128 = 1_798_626_840;
const NOW: i64 = 1_798_626_840_000;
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
    offset: u128,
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

    // Strict JSON limit parsing: reject bools, floats for int fields, strings, unknown keys, overflow.
    for bad in [
        "123",
        r#"{"max_orders_per_10s": true}"#,
        r#"{"max_orders_per_10s": 1.5}"#,
        r#"{"max_orders_per_10s": 1.0}"#,
        r#"{"max_orders_per_60s": 0}"#,
        r#"{"max_quote_age_ms": "500"}"#,
        r#"{"max_symbol_notional_usd": -100}"#,
        r#"{"max_symbol_notional_usd": 1e309}"#,
        r#"{"max_daily_turnover_usd": false}"#,
        r#"{"unknown_field": 100}"#,
    ] {
        let raw = RawJson::parse(bad).unwrap();
        assert!(
            RiskLimits::from_raw_json(&raw).is_err(),
            "should reject {bad}"
        );
    }
    let ok_raw = RawJson::parse(r#"{"max_quote_age_ms": 2500, "max_daily_turnover_usd": null}"#)
        .unwrap();
    let ok = RiskLimits::from_raw_json(&ok_raw).unwrap();
    assert_eq!(ok.max_quote_age_ms, 2500);
    assert_eq!(ok.max_daily_turnover_usd, None);
}

#[test]
fn deterministic_client_order_id_u128_and_duplicate_replay() {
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

    // Finding 7: large u128 IDs up to 36 chars (2^63 and 10^21) work identically to Python
    let mut g_big = PreTradeRiskGuard::dry_run(RiskLimits::default()).unwrap();
    let pow2_63: u128 = 1_u128 << 63;
    let d_big1 = g_big.evaluate(EvaluateRequest {
        close_sec: pow2_63,
        ..base_req()
    });
    assert!(d_big1.allowed);
    assert_eq!(
        d_big1.client_order_id.as_deref(),
        Some("ncv3_btc_1m_9223372036854775808_0")
    );

    let pow10_21: u128 = 10_u128.pow(21);
    let d_big2 = g_big.evaluate(EvaluateRequest {
        close_sec: pow10_21,
        target_units: 2.0,
        ..base_req()
    });
    assert!(d_big2.allowed);
    assert_eq!(
        d_big2.client_order_id.as_deref(),
        Some("ncv3_btc_1m_1000000000000000000000_0")
    );
    assert_eq!(d_big2.client_order_id.as_deref().unwrap().len(), 36);
}

#[test]
fn malformed_inputs_never_mutate_clock_state_or_counters() {
    let mut g = PreTradeRiskGuard::dry_run(RiskLimits::default()).unwrap();
    assert!(eval(&mut g, 0, 1.0, |_| {}).allowed);
    assert_eq!(
        eval(&mut g, 1, 2.0, |r| r.equity_usd = 9600.0).reason,
        "kill_switch"
    );
    let metrics_before = g.format_risk_metrics();

    let bad_cases: &[fn(&mut EvaluateRequest<'_>)] = &[
        |r| r.symbol = "BAD",
        |r| r.horizon = "1h",
        |r| r.horizon = "!",
        |r| r.target_units = f64::NAN,
        |r| r.target_units = f64::INFINITY,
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
    assert!(eval(&mut g, 1, 0.0, |r| r.now_ms = NOW + 1).allowed);
}

#[test]
fn finding2_exact_ieee754_boundary_cap_decisions() {
    // Both RT1 empirical reproducer pairs:
    // 1) mid=30000.05 -> Python 3000/30000.05 = 0.09999983333361111 -> 2nd order APPROVED
    let mut g1 = PreTradeRiskGuard::dry_run(RiskLimits::default()).unwrap();
    let line1a = r#"{"op":"risk_evaluate","symbol":"BTCUSDT","horizon":"1m","close_sec":1,"target_units":0.09999983333361111,"mid_price":30000.05,"quote_age_ms":0,"spread_bps":1,"now_ms":0,"equity_usd":10000,"attempt":0}"#;
    let line1b = r#"{"op":"risk_evaluate","symbol":"BTCUSDT","horizon":"5m","close_sec":1,"target_units":0.09999983333361111,"mid_price":30000.05,"quote_age_ms":0,"spread_bps":1,"now_ms":0,"equity_usd":10000,"attempt":0}"#;
    assert!(g1.evaluate_raw(&RawJson::parse(line1a).unwrap()).allowed);
    let d1b = g1.evaluate_raw(&RawJson::parse(line1b).unwrap());
    assert!(d1b.allowed, "30000.05 second order must be approved, got {:?}", d1b);

    // 2) mid=18007.58 -> Python 3000/18007.58 = 0.16659651102480178 -> 2nd order symbol_notional_cap
    let mut g2 = PreTradeRiskGuard::dry_run(RiskLimits::default()).unwrap();
    let line2a = r#"{"op":"risk_evaluate","symbol":"BTCUSDT","horizon":"1m","close_sec":1,"target_units":0.16659651102480178,"mid_price":18007.58,"quote_age_ms":0,"spread_bps":1,"now_ms":0,"equity_usd":10000,"attempt":0}"#;
    let line2b = r#"{"op":"risk_evaluate","symbol":"BTCUSDT","horizon":"5m","close_sec":1,"target_units":0.16659651102480178,"mid_price":18007.58,"quote_age_ms":0,"spread_bps":1,"now_ms":0,"equity_usd":10000,"attempt":0}"#;
    assert!(g2.evaluate_raw(&RawJson::parse(line2a).unwrap()).allowed);
    let d2b = g2.evaluate_raw(&RawJson::parse(line2b).unwrap());
    assert!(!d2b.allowed && d2b.reason == "symbol_notional_cap", "18007.58 second order must hit symbol_notional_cap, got {:?}", d2b);
}

#[test]
fn finding5_reset_rejects_python_ascii_control_whitespace() {
    let mut g = PreTradeRiskGuard::dry_run(RiskLimits::default()).unwrap();
    assert!(eval(&mut g, 0, 1.0, |_| {}).allowed);
    assert_eq!(
        eval(&mut g, 1, 2.0, |r| r.equity_usd = 9600.0).reason,
        "kill_switch"
    );
    assert!(g.kill_switch_active());

    for blank in ["", "   ", "\t\n\r", "\u{001c}", "\u{001d}", "\u{001e}", "\u{001f}", "\u{001c}\u{001f} "] {
        assert!(
            g.reset_kill_switch(blank).is_err(),
            "should reject blank reason {blank:?}"
        );
        assert!(g.kill_switch_active());
    }
    g.reset_kill_switch("operator checked").unwrap();
    assert!(!g.kill_switch_active());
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
    let mut g = PreTradeRiskGuard::dry_run(RiskLimits {
        max_daily_turnover_usd: Some(1000.0),
        max_orders_per_10s: 1,
        ..RiskLimits::default()
    })
    .unwrap();
    assert!(eval(&mut g, 0, 1.0, |_| {}).allowed);
    let d = eval(&mut g, 1, 5.0, |r| {
        r.equity_usd = 9500.0;
        r.spread_bps = 100.0;
    });
    assert_eq!(d.reason, "kill_switch");
    assert!(g
        .format_risk_metrics()
        .contains("neucast_stream_risk_rejected_total{reason=\"daily_turnover_cap\"} 0"));

    assert_eq!(
        eval(&mut g, 0, 1.0, |r| r.quote_age_ms = 501).reason,
        "stale_quote"
    );
    assert_eq!(eval(&mut g, 0, 1.0, |_| {}).reason, "duplicate_intent");
    assert_eq!(eval(&mut g, 1, 1.0, |_| {}).reason, "no_change");

    g.reset_kill_switch("operator verified").unwrap();
    assert_eq!(
        eval(&mut g, 1, 2.0, |r| {
            r.equity_usd = 10_000.0;
            r.spread_bps = 100.0;
        })
        .reason,
        "daily_turnover_cap"
    );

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
    assert_eq!(eval(&mut g2, 0, 5.0, |_| {}).reason, "stale_quote");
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

    let flip = eval(&mut g, 2, -0.5, |_| {});
    assert!(flip.allowed);
    assert!(flip.clamped_to_flatten);
    assert_eq!(flip.approved_units, Some(0.0));
    assert_eq!(g.position(Symbol::Btc, Horizon::M1), 0.0);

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

    g.reset_kill_switch("reviewed overnight loss").unwrap();
    assert!(!g.kill_switch_active());
    assert!(eval(&mut g, 3, -1.0, |r| {
        r.now_ms = MIDNIGHT;
        r.equity_usd = 9_500.0;
    })
    .allowed);
    assert_eq!(
        eval(&mut g, 4, -2.0, |r| {
            r.now_ms = MIDNIGHT;
            r.equity_usd = 9_200.0;
        })
        .reason,
        "kill_switch"
    );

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
fn reconcile_open_orders_update_mark_overflow_and_metrics() {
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
    g.reset_kill_switch("checked").unwrap();
    assert!(g.kill_switch_active());
    assert_eq!(eval(&mut g, 1, 1.0, |_| {}).reason, "kill_switch");
    g.reconcile_positions(&[], 10_000.0, NOW, 1e-9, false, &[])
        .unwrap();
    assert!(!g.kill_switch_active());
    assert!(eval(&mut g, 1, 1.0, |_| {}).allowed);

    assert!(!g.update_mark("DOGEUSDT", 100.0, 0, NOW));
    assert!(!g.update_mark("BTCUSDT", 0.0, 0, NOW));
    assert!(!g.update_mark("BTCUSDT", 1000.0, 501, NOW));
    assert!(!g.update_mark("BTCUSDT", 1000.0, 0, NOW - 1));
    assert!(g.update_mark("ETHUSDT", 2000.0, 100, NOW));

    // Discrepancy overflow (-1e308 -> +1e308) serializes as finite JSON number (never null)
    g.reconcile_positions(&[("BTCUSDT", "1m", -1e308)], 10_000.0, NOW, 1e-9, true, &[])
        .unwrap();
    let ov = g
        .reconcile_positions(&[("BTCUSDT", "1m", 1e308)], 10_000.0, NOW, 1e-9, false, &[])
        .unwrap();
    assert_eq!(ov.reason, "reconciliation_mismatch");
    let ov_json = ov.to_json();
    let delta = ov_json["discrepancies"][0]["delta"]
        .as_f64()
        .expect("overflow delta must serialize as finite JSON number, not null");
    assert!(delta.is_finite() && delta > 0.0);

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

fn send_raw(stdin: &mut std::process::ChildStdin, line: &str) {
    stdin.write_all(line.as_bytes()).unwrap();
    stdin.write_all(b"\n").unwrap();
    stdin.flush().unwrap();
}

fn send_cmd(stdin: &mut std::process::ChildStdin, cmd: &Value) {
    serde_json::to_writer(&mut *stdin, cmd).unwrap();
    stdin.write_all(b"\n").unwrap();
    stdin.flush().unwrap();
}

fn recv_one(stdout: &mut BufReader<std::process::ChildStdout>) -> Value {
    let mut line = String::new();
    let n = stdout.read_line(&mut line).unwrap();
    assert!(n > 0, "stream-core closed stdout unexpectedly");
    serde_json::from_str(&line).unwrap()
}

/// Read events until `expected_type`, recording any interleaved `usdm_quote` events
/// cleanly so second-boundary flushes never cause flaky assertions (Finding 8).
fn send_recv_skip_quotes(
    stdin: &mut std::process::ChildStdin,
    stdout: &mut BufReader<std::process::ChildStdout>,
    cmd: &Value,
    expected_type: &str,
) -> (Value, Vec<Value>) {
    send_cmd(stdin, cmd);
    let mut quotes = Vec::new();
    for _ in 0..16 {
        let ev = recv_one(stdout);
        if ev["type"] == expected_type {
            return (ev, quotes);
        }
        if ev["type"] == "usdm_quote" {
            quotes.push(ev);
            continue;
        }
        panic!("expected {expected_type} (or interleaved usdm_quote), got {ev}");
    }
    panic!("did not receive {expected_type} within 16 events");
}

fn wall_now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_millis() as i64
}

#[test]
fn finding1_and_finding4_canonical_units_and_prevalidation_no_phantom_approvals() {
    let (mut child, mut stdin, mut stdout) = spawn_binary();

    let (ready, _) = send_recv_skip_quotes(&mut stdin, &mut stdout, &json!({"op": "go_live"}), "ready");
    assert_eq!(ready["type"], "ready");

    // Start ONLY risk guard (execution NOT started yet!)
    let (rg_ready, _) = send_recv_skip_quotes(
        &mut stdin,
        &mut stdout,
        &json!({
            "op": "start_risk_guard",
            "is_dry_run_only": true,
            "limits": {"max_symbol_notional_usd": 100.0, "max_spread_bps": 10.0}
        }),
        "risk_guard_ready",
    );
    assert_eq!(rg_ready["type"], "risk_guard_ready");

    // Finding 4a: sim_target with "risk" BEFORE start_execution must fail closed WITHOUT mutating risk state
    let pre_now = wall_now_ms();
    let (no_exec, _) = send_recv_skip_quotes(
        &mut stdin,
        &mut stdout,
        &json!({
            "op": "sim_target",
            "symbol": "BTCUSDT",
            "horizon": "1m",
            "close_sec": (pre_now / 1000) - 10,
            "decision_ms": pre_now - 40,
            "weight": 0.005,
            "old_units": 0.0,
            "risk": {"mid_price": 1000.0, "quote_age_ms": 0, "spread_bps": 1.0, "equity_usd": 10_000.0}
        }),
        "risk_guard_error",
    );
    assert_eq!(no_exec["error"], "execution not started");

    // Start execution now, then capture fresh timestamps strictly AFTER all readiness acks.
    let (sim_ready, _) = send_recv_skip_quotes(&mut stdin, &mut stdout, &json!({"op": "start_execution"}), "sim_ready");
    assert_eq!(sim_ready["type"], "sim_ready");

    let (metrics_before, _) = send_recv_skip_quotes(&mut stdin, &mut stdout, &json!({"op": "risk_metrics"}), "risk_metrics");

    let now_ms = wall_now_ms();
    let close_sec = (now_ms / 1000) - 10;
    let decision_ms = now_ms - 40;

    // Finding 4b: malformed sim_target envelopes must NEVER commit phantom approvals or alter metrics!
    for bad in [
        // weight > 0.3334
        json!({
            "op": "sim_target", "symbol": "BTCUSDT", "horizon": "1m",
            "close_sec": close_sec, "decision_ms": decision_ms, "weight": 0.5, "old_units": 0.0,
            "risk": {"mid_price": 1000.0, "quote_age_ms": 0, "spread_bps": 1.0, "equity_usd": 10_000.0, "now_ms": decision_ms}
        }),
        // null old_units
        json!({
            "op": "sim_target", "symbol": "BTCUSDT", "horizon": "1m",
            "close_sec": close_sec, "decision_ms": decision_ms, "weight": 0.005, "old_units": null,
            "risk": {"mid_price": 1000.0, "quote_age_ms": 0, "spread_bps": 1.0, "equity_usd": 10_000.0, "now_ms": decision_ms}
        }),
        // decision_ms < 0
        json!({
            "op": "sim_target", "symbol": "BTCUSDT", "horizon": "1m",
            "close_sec": close_sec, "decision_ms": -1, "weight": 0.005, "old_units": 0.0,
            "risk": {"mid_price": 1000.0, "quote_age_ms": 0, "spread_bps": 1.0, "equity_usd": 10_000.0, "now_ms": decision_ms}
        }),
        // extra unexpected envelope key
        json!({
            "op": "sim_target", "symbol": "BTCUSDT", "horizon": "1m",
            "close_sec": close_sec, "decision_ms": decision_ms, "weight": 0.005, "old_units": 0.0,
            "unexpected": 1,
            "risk": {"mid_price": 1000.0, "quote_age_ms": 0, "spread_bps": 1.0, "equity_usd": 10_000.0, "now_ms": decision_ms}
        }),
        // Finding 1a: conflicting explicit risk.target_units (0.01) vs weight (0.3 -> 3.0 units at mid 1000) under $100 cap!
        json!({
            "op": "sim_target", "symbol": "BTCUSDT", "horizon": "1m",
            "close_sec": close_sec, "decision_ms": decision_ms, "weight": 0.3, "old_units": 0.0,
            "risk": {"mid_price": 1000.0, "quote_age_ms": 0, "spread_bps": 1.0, "equity_usd": 10_000.0, "target_units": 0.01}
        }),
    ] {
        let (ev, _) = send_recv_skip_quotes(&mut stdin, &mut stdout, &bad, "risk_decision");
        assert_eq!(ev["allowed"], false, "expected invalid_input for {bad}");
        assert_eq!(ev["reason"], "invalid_input");
        assert_eq!(ev["symbol"], "BTCUSDT");
        assert_eq!(ev["horizon"], "1m");
        assert_eq!(ev["close_sec"], close_sec);
    }

    // Metrics must be 100% unchanged after all malformed/conflicting attempts!
    let (metrics_after_bad, _) = send_recv_skip_quotes(&mut stdin, &mut stdout, &json!({"op": "risk_metrics"}), "risk_metrics");
    assert_eq!(metrics_after_bad["prometheus"], metrics_before["prometheus"]);

    // Corrected retry with the EXACT same close_sec MUST succeed (weight 0.005 * 10000 / 1000 = 0.05 units, $50 <= $100)
    let (ok, _) = send_recv_skip_quotes(
        &mut stdin,
        &mut stdout,
        &json!({
            "op": "sim_target",
            "symbol": "BTCUSDT",
            "horizon": "1m",
            "close_sec": close_sec,
            "decision_ms": decision_ms,
            "weight": 0.005,
            "old_units": 0.0,
            "risk": {"mid_price": 1000.0, "quote_age_ms": 0, "spread_bps": 1.0, "equity_usd": 10_000.0}
        }),
        "risk_decision",
    );
    assert_eq!(ok["allowed"], true);
    assert_eq!(ok["approved_units"], 0.05);

    // Finding 1b: Next depth arrives at a DIFFERENT mid (799/801 = 800, where weight*10000/800 would be 0.0625!).
    // Risk-gated SIM MUST fill exact approved_units = 0.05, NOT 0.0625!
    let (fill, _) = send_recv_skip_quotes(
        &mut stdin,
        &mut stdout,
        &json!({
            "op": "ws",
            "venue": "usdm",
            "recv_ms": decision_ms + 20,
            "msg": {
                "stream": "btcusdt@depth20@100ms",
                "data": {
                    "e": "depthUpdate",
                    "E": decision_ms + 15,
                    "s": "BTCUSDT",
                    "u": 201,
                    "b": [["799", "5"]],
                    "a": [["801", "5"]]
                }
            }
        }),
        "sim_execution",
    );
    assert_eq!(fill["status"], "filled");
    assert_eq!(fill["new_units"], 0.05);
    assert_eq!(fill["delta_units"], 0.05);

    // Omitted-risk sim_target STILL uses weight * 10_000 / next_mid (ETH weight 0.1 at mid 800 -> 1.25 units!)
    let eth_now = wall_now_ms();
    let eth_close = (eth_now / 1000) - 10;
    let eth_decision = eth_now - 40;
    send_cmd(
        &mut stdin,
        &json!({
            "op": "sim_target",
            "symbol": "ETHUSDT",
            "horizon": "1m",
            "close_sec": eth_close,
            "decision_ms": eth_decision,
            "weight": 0.1,
            "old_units": 0.0
        }),
    );
    let (eth_fill, _) = send_recv_skip_quotes(
        &mut stdin,
        &mut stdout,
        &json!({
            "op": "ws",
            "venue": "usdm",
            "recv_ms": eth_decision + 20,
            "msg": {
                "stream": "ethusdt@depth20@100ms",
                "data": {
                    "e": "depthUpdate",
                    "E": eth_decision + 15,
                    "s": "ETHUSDT",
                    "u": 202,
                    "b": [["799", "5"]],
                    "a": [["801", "5"]]
                }
            }
        }),
        "sim_execution",
    );
    assert_eq!(eth_fill["status"], "filled");
    assert_eq!(eth_fill["new_units"], 1.25);

    // Protocol edge: 1e309 numeric overflow produces explicit risk_guard_error (not silently dropped!)
    send_raw(&mut stdin, r#"{"op":"start_risk_guard","limits":{"max_spread_bps":1e309}}"#);
    let ov_err = recv_one(&mut stdout);
    assert_eq!(ov_err["type"], "risk_guard_error");

    drop(stdin);
    assert!(child.wait().unwrap().success());
}

#[test]
fn runtime_protocol_aligned_and_second_crossing_deterministic() {
    // Exercise BOTH same-second AND explicit second-crossing depth frames deterministically (Finding 8).
    for cross_second in [false, true] {
        // Spawn child and complete ALL startup handshakes BEFORE capturing or aligning wall-clock timestamps.
        let (mut child, mut stdin, mut stdout) = spawn_binary();
        let (ready, _) = send_recv_skip_quotes(&mut stdin, &mut stdout, &json!({"op": "go_live"}), "ready");
        assert_eq!(ready["type"], "ready");
        let (sim_ready, _) = send_recv_skip_quotes(&mut stdin, &mut stdout, &json!({"op": "start_execution"}), "sim_ready");
        assert_eq!(sim_ready["type"], "sim_ready");
        let (rg_ready, _) = send_recv_skip_quotes(
            &mut stdin,
            &mut stdout,
            &json!({
                "op": "start_risk_guard",
                "is_dry_run_only": true,
                "limits": {"max_spread_bps": 10.0, "max_quote_age_ms": 500}
            }),
            "risk_guard_ready",
        );
        assert_eq!(rg_ready["type"], "risk_guard_ready");

        // Align second boundary only after the child is warm and ready to process immediately.
        let mut now_ms = wall_now_ms();
        if cross_second {
            let rem = now_ms.rem_euclid(1000);
            let wait_ms = if rem < 80 {
                80 - rem
            } else if rem > 200 {
                1080 - rem
            } else {
                0
            };
            if wait_ms > 0 {
                std::thread::sleep(std::time::Duration::from_millis(wait_ms as u64));
                now_ms = wall_now_ms();
            }
        } else {
            let rem = now_ms.rem_euclid(1000);
            if rem < 120 {
                std::thread::sleep(std::time::Duration::from_millis((120 - rem) as u64));
                now_ms = wall_now_ms();
            }
        }

        let (close_sec, decision_ms, ev1_ms, ev2_ms) = if cross_second {
            let boundary = (now_ms / 1000) * 1000;
            let d = boundary - 70; // .930 (age <= 270ms << 1500ms TTL)
            let c = (d / 1000) - 10;
            (c, d, boundary - 40, boundary + 30) // .960 -> .030 deterministically crosses second boundary!
        } else {
            let d = now_ms - 90;
            let c = (d / 1000) - 10;
            (c, d, now_ms - 60, now_ms - 25) // All strictly within same second (rem >= 120)
        };

        // 1) Rejected by spread_circuit_breaker
        let (rej, _) = send_recv_skip_quotes(
            &mut stdin,
            &mut stdout,
            &json!({
                "op": "sim_target", "symbol": "ETHUSDT", "horizon": "1m",
                "close_sec": close_sec, "decision_ms": decision_ms, "weight": 0.1, "old_units": 0.0,
                "risk": {"mid_price": 1000.0, "quote_age_ms": 0, "spread_bps": 25.0, "equity_usd": 10_000.0}
            }),
            "risk_decision",
        );
        assert_eq!(rej["allowed"], false);
        assert_eq!(rej["reason"], "spread_circuit_breaker");

        // 2) Approved -> fills on frame 1
        let (ok, _) = send_recv_skip_quotes(
            &mut stdin,
            &mut stdout,
            &json!({
                "op": "sim_target", "symbol": "ETHUSDT", "horizon": "1m",
                "close_sec": close_sec, "decision_ms": decision_ms, "weight": 0.1, "old_units": 0.0,
                "risk": {"mid_price": 1000.0, "quote_age_ms": 0, "spread_bps": 2.0, "equity_usd": 10_000.0}
            }),
            "risk_decision",
        );
        assert_eq!(ok["allowed"], true);
        assert_eq!(ok["approved_units"], 1.0);

        let (fill1, _) = send_recv_skip_quotes(
            &mut stdin,
            &mut stdout,
            &json!({
                "op": "ws", "venue": "usdm", "recv_ms": ev1_ms + 5,
                "msg": {
                    "stream": "ethusdt@depth20@100ms",
                    "data": {"e": "depthUpdate", "E": ev1_ms, "s": "ETHUSDT", "u": 101,
                             "b": [["999", "5"]], "a": [["1001", "5"]]}
                }
            }),
            "sim_execution",
        );
        assert_eq!(fill1["status"], "filled");
        assert_eq!(fill1["new_units"], 1.0);

        // 3) Clamped flip under drawdown kill-switch -> fills to 0.0 on frame 2
        let (clamped, _) = send_recv_skip_quotes(
            &mut stdin,
            &mut stdout,
            &json!({
                "op": "sim_target", "symbol": "ETHUSDT", "horizon": "1m",
                "close_sec": close_sec + 1, "decision_ms": ev1_ms + 10, "weight": -0.2, "old_units": 1.0,
                "risk": {"mid_price": 1000.0, "quote_age_ms": 0, "spread_bps": 2.0, "equity_usd": 9_600.0}
            }),
            "risk_decision",
        );
        assert_eq!(clamped["allowed"], true);
        assert_eq!(clamped["approved_units"], 0.0);
        assert_eq!(clamped["clamped_to_flatten"], true);
        assert_eq!(clamped["kill_switch_active"], true);

        let (fill2, _) = send_recv_skip_quotes(
            &mut stdin,
            &mut stdout,
            &json!({
                "op": "ws", "venue": "usdm", "recv_ms": ev2_ms + 5,
                "msg": {
                    "stream": "ethusdt@depth20@100ms",
                    "data": {"e": "depthUpdate", "E": ev2_ms, "s": "ETHUSDT", "u": 102,
                             "b": [["999", "5"]], "a": [["1001", "5"]]}
                }
            }),
            "sim_execution",
        );
        assert_eq!(fill2["status"], "filled");
        assert_eq!(fill2["weight"], 0.0);
        assert_eq!(fill2["new_units"], 0.0);

        // 4) Reset kill switch (drains any interleaved usdm_quote when cross_second == true!)
        let (reset, quotes) = send_recv_skip_quotes(
            &mut stdin,
            &mut stdout,
            &json!({"op": "risk_reset_kill_switch", "operator_reason": "test verified"}),
            "risk_kill_switch_reset",
        );
        assert_eq!(reset["kill_switch_active"], false);
        if cross_second {
            assert!(
                !quotes.is_empty(),
                "second-crossing replay must flush an interleaved usdm_quote"
            );
        } else {
            assert!(quotes.is_empty(), "same-second replay should not flush usdm_quote");
        }

        let (metrics, _) = send_recv_skip_quotes(&mut stdin, &mut stdout, &json!({"op": "risk_metrics"}), "risk_metrics");
        let prom = metrics["prometheus"].as_str().unwrap();
        assert!(prom.contains("neucast_stream_risk_approved_total 2\n"));
        assert!(prom.contains("neucast_stream_risk_rejected_total{reason=\"spread_circuit_breaker\"} 1\n"));

        drop(stdin);
        assert!(child.wait().unwrap().success());
    }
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
            close_sec: CLOSE + (i as u128) + 1,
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

#[test]
fn b3_malformed_non_ascii_unicode_escape_never_panics() {
    // Unit-level: multibyte UTF-8 characters spanning the 4-byte \uXXXX window must return Err, never panic.
    for bad in [
        r#"{"op":"risk_evaluate","symbol":"\uаб"}"#,
        r#"{"op":"\u00а"}"#,
        r#"{"op":"\u€x"}"#,
        r#"{"op":"\u00"}"#,
        r#"{"op":"risk_evaluate","symbol":"\uD800\uаб"}"#,
    ] {
        assert!(RawJson::parse(bad).is_err(), "expected parse error for {bad}");
    }

    // Subprocess-level: sending malformed multibyte \u escapes must NOT crash stream-core.
    let (mut child, mut stdin, mut stdout) = spawn_binary();
    send_raw(&mut stdin, r#"{"op":"risk_evaluate","symbol":"\uаб"}"#);
    send_raw(&mut stdin, r#"{"op":"\u00а"}"#);
    let (ready, _) = send_recv_skip_quotes(
        &mut stdin,
        &mut stdout,
        &json!({"op": "start_risk_guard", "is_dry_run_only": true}),
        "risk_guard_ready",
    );
    assert_eq!(ready["type"], "risk_guard_ready");
    let (dec, _) = send_recv_skip_quotes(
        &mut stdin,
        &mut stdout,
        &json!({
            "op": "risk_evaluate", "symbol": "BTCUSDT", "horizon": "1m",
            "close_sec": 1, "target_units": 1.0, "mid_price": 1000.0,
            "quote_age_ms": 0, "spread_bps": 1.0, "now_ms": 0, "equity_usd": 10_000.0
        }),
        "risk_decision",
    );
    assert_eq!(dec["allowed"], true);
    drop(stdin);
    assert!(child.wait().unwrap().success());
}

#[test]
fn b1_reject_only_never_commits_unexpected_approval() {
    let (mut child, mut stdin, mut stdout) = spawn_binary();
    let (ready, _) = send_recv_skip_quotes(
        &mut stdin,
        &mut stdout,
        &json!({
            "op": "start_risk_guard",
            "is_dry_run_only": true,
            "limits": {"max_orders_per_10s": 1}
        }),
        "risk_guard_ready",
    );
    assert_eq!(ready["type"], "risk_guard_ready");

    let (metrics_before, _) =
        send_recv_skip_quotes(&mut stdin, &mut stdout, &json!({"op": "risk_metrics"}), "risk_metrics");

    // Non-boolean reject_only fails closed without mutating state
    let (bad_flag, _) = send_recv_skip_quotes(
        &mut stdin,
        &mut stdout,
        &json!({
            "op": "risk_evaluate", "reject_only": "yes",
            "symbol": "ETHUSDT", "horizon": "1m", "close_sec": 1, "target_units": 1.0,
            "mid_price": 1000.0, "quote_age_ms": 0, "spread_bps": 1.0,
            "now_ms": NOW, "equity_usd": 10_000.0
        }),
        "risk_decision",
    );
    assert_eq!(bad_flag["allowed"], false);
    assert_eq!(bad_flag["reason"], "invalid_input");

    // reject_only=true when order WOULD be approved -> emits diverged=true and leaves state untouched!
    let (div, _) = send_recv_skip_quotes(
        &mut stdin,
        &mut stdout,
        &json!({
            "op": "risk_evaluate", "reject_only": true,
            "symbol": "ETHUSDT", "horizon": "1m", "close_sec": 1, "target_units": 1.0,
            "mid_price": 1000.0, "quote_age_ms": 0, "spread_bps": 1.0,
            "now_ms": NOW, "equity_usd": 10_000.0
        }),
        "risk_decision",
    );
    assert_eq!(div["allowed"], false);
    assert_eq!(div["reason"], "unexpected_approval_divergence");
    assert_eq!(div["diverged"], true);
    assert_eq!(div["symbol"], "ETHUSDT");
    assert_eq!(div["horizon"], "1m");
    assert_eq!(div["close_sec"], 1);

    let (metrics_after_div, _) =
        send_recv_skip_quotes(&mut stdin, &mut stdout, &json!({"op": "risk_metrics"}), "risk_metrics");
    assert_eq!(metrics_after_div["prometheus"], metrics_before["prometheus"]);

    // Rate slot is still free -> BTC approves cleanly!
    let (btc_ok, _) = send_recv_skip_quotes(
        &mut stdin,
        &mut stdout,
        &json!({
            "op": "risk_evaluate",
            "symbol": "BTCUSDT", "horizon": "1m", "close_sec": 1, "target_units": 1.0,
            "mid_price": 1000.0, "quote_age_ms": 0, "spread_bps": 1.0,
            "now_ms": NOW, "equity_usd": 10_000.0
        }),
        "risk_decision",
    );
    assert_eq!(btc_ok["allowed"], true);

    // Now ETH with reject_only=true IS genuinely rejected (rate_limit) -> commits rejection without diverged flag!
    let (eth_rej, _) = send_recv_skip_quotes(
        &mut stdin,
        &mut stdout,
        &json!({
            "op": "risk_evaluate", "reject_only": true,
            "symbol": "ETHUSDT", "horizon": "1m", "close_sec": 1, "target_units": 1.0,
            "mid_price": 1000.0, "quote_age_ms": 0, "spread_bps": 1.0,
            "now_ms": NOW, "equity_usd": 10_000.0
        }),
        "risk_decision",
    );
    assert_eq!(eth_rej["allowed"], false);
    assert_eq!(eth_rej["reason"], "rate_limit");
    assert!(eth_rej.get("diverged").is_none());

    let (metrics_final, _) =
        send_recv_skip_quotes(&mut stdin, &mut stdout, &json!({"op": "risk_metrics"}), "risk_metrics");
    let prom = metrics_final["prometheus"].as_str().unwrap();
    assert!(prom.contains("neucast_stream_risk_approved_total 1\n"));
    assert!(prom.contains("neucast_stream_risk_rejected_total{reason=\"rate_limit\"} 1\n"));

    drop(stdin);
    assert!(child.wait().unwrap().success());
}

#[test]
fn b2_execution_preflight_prevents_silent_discard_after_approval() {
    let (mut child, mut stdin, mut stdout) = spawn_binary();

    let (ready, _) = send_recv_skip_quotes(&mut stdin, &mut stdout, &json!({"op": "go_live"}), "ready");
    assert_eq!(ready["type"], "ready");
    let (sim_ready, _) = send_recv_skip_quotes(&mut stdin, &mut stdout, &json!({"op": "start_execution"}), "sim_ready");
    assert_eq!(sim_ready["type"], "sim_ready");
    let (rg_ready, _) = send_recv_skip_quotes(
        &mut stdin,
        &mut stdout,
        &json!({"op": "start_risk_guard", "is_dry_run_only": true}),
        "risk_guard_ready",
    );
    assert_eq!(rg_ready["type"], "risk_guard_ready");

    // Capture fresh timestamps strictly AFTER all child startup handshakes complete.
    let now_ms = wall_now_ms();
    let close1 = (now_ms / 1000) - 10;
    let d1 = now_ms - 90;

    // B2a: Omitted-risk BTC target consumes close1 in Execution and fills 1.0 unit
    send_cmd(
        &mut stdin,
        &json!({
            "op": "sim_target", "symbol": "BTCUSDT", "horizon": "1m",
            "close_sec": close1, "decision_ms": d1, "weight": 0.1, "old_units": 0.0
        }),
    );
    let (fill1, _) = send_recv_skip_quotes(
        &mut stdin,
        &mut stdout,
        &json!({
            "op": "ws", "venue": "usdm", "recv_ms": d1 + 20,
            "msg": {
                "stream": "btcusdt@depth20@100ms",
                "data": {"e": "depthUpdate", "E": d1 + 15, "s": "BTCUSDT", "u": 301,
                         "b": [["999", "10"]], "a": [["1001", "10"]]}
            }
        }),
        "sim_execution",
    );
    assert_eq!(fill1["status"], "filled");
    assert_eq!(fill1["new_units"], 1.0);

    // Authoritatively reconcile BTC=1.0 and refresh BTC mark
    let (rec, _) = send_recv_skip_quotes(
        &mut stdin,
        &mut stdout,
        &json!({
            "op": "risk_reconcile",
            "venue_positions": [{"symbol": "BTCUSDT", "horizon": "1m", "units": 1.0}],
            "equity_usd": 10_000.0,
            "now_ms": d1 + 25,
            "accept_authoritative": true
        }),
        "risk_reconcile_result",
    );
    assert_eq!(rec["reason"], "reconciled");
    let (mk, _) = send_recv_skip_quotes(
        &mut stdin,
        &mut stdout,
        &json!({
            "op": "risk_update_mark", "symbol": "BTCUSDT",
            "mid_price": 1000.0, "quote_age_ms": 0, "now_ms": d1 + 25
        }),
        "risk_mark_result",
    );
    assert_eq!(mk["updated"], true);

    let (metrics_before_b2a, _) =
        send_recv_skip_quotes(&mut stdin, &mut stdout, &json!({"op": "risk_metrics"}), "risk_metrics");

    // Guarded target on the SAME already-consumed close1 must be refused before any risk state mutation!
    let (refused_close, _) = send_recv_skip_quotes(
        &mut stdin,
        &mut stdout,
        &json!({
            "op": "sim_target", "symbol": "BTCUSDT", "horizon": "1m",
            "close_sec": close1, "decision_ms": d1 + 30, "weight": 0.2, "old_units": 1.0,
            "risk": {"mid_price": 1000.0, "quote_age_ms": 0, "spread_bps": 1.0, "equity_usd": 10_000.0}
        }),
        "risk_decision",
    );
    assert_eq!(refused_close["allowed"], false);
    assert_eq!(refused_close["reason"], "invalid_input");

    let (metrics_after_b2a, _) =
        send_recv_skip_quotes(&mut stdin, &mut stdout, &json!({"op": "risk_metrics"}), "risk_metrics");
    assert_eq!(metrics_after_b2a["prometheus"], metrics_before_b2a["prometheus"]);

    // Subsequent valid target on close1 + 1 approves and settles cleanly!
    let (ok_btc2, _) = send_recv_skip_quotes(
        &mut stdin,
        &mut stdout,
        &json!({
            "op": "sim_target", "symbol": "BTCUSDT", "horizon": "1m",
            "close_sec": close1 + 1, "decision_ms": d1 + 35, "weight": 0.2, "old_units": 1.0,
            "risk": {"mid_price": 1000.0, "quote_age_ms": 0, "spread_bps": 1.0, "equity_usd": 10_000.0}
        }),
        "risk_decision",
    );
    assert_eq!(ok_btc2["allowed"], true);
    assert_eq!(ok_btc2["approved_units"], 2.0);
    let (fill2, _) = send_recv_skip_quotes(
        &mut stdin,
        &mut stdout,
        &json!({
            "op": "ws", "venue": "usdm", "recv_ms": d1 + 50,
            "msg": {
                "stream": "btcusdt@depth20@100ms",
                "data": {"e": "depthUpdate", "E": d1 + 45, "s": "BTCUSDT", "u": 302,
                         "b": [["999", "10"]], "a": [["1001", "10"]]}
            }
        }),
        "sim_execution",
    );
    assert_eq!(fill2["status"], "filled");
    assert_eq!(fill2["new_units"], 2.0);

    // B2b: Tiny underflowing weight=1e-200 at mid=1000 (units*weight underflows to 0.0)
    // must be refused before any risk state mutation, allowing a corrected SAME-close retry to settle!
    let (metrics_before_b2b, _) =
        send_recv_skip_quotes(&mut stdin, &mut stdout, &json!({"op": "risk_metrics"}), "risk_metrics");

    let (refused_tiny, _) = send_recv_skip_quotes(
        &mut stdin,
        &mut stdout,
        &json!({
            "op": "sim_target", "symbol": "ETHUSDT", "horizon": "1m",
            "close_sec": close1, "decision_ms": d1 + 55, "weight": 1e-200, "old_units": 0.0,
            "risk": {"mid_price": 1000.0, "quote_age_ms": 0, "spread_bps": 1.0, "equity_usd": 10_000.0}
        }),
        "risk_decision",
    );
    assert_eq!(refused_tiny["allowed"], false);
    assert_eq!(refused_tiny["reason"], "invalid_input");

    let (metrics_after_b2b, _) =
        send_recv_skip_quotes(&mut stdin, &mut stdout, &json!({"op": "risk_metrics"}), "risk_metrics");
    assert_eq!(metrics_after_b2b["prometheus"], metrics_before_b2b["prometheus"]);

    // Corrected retry on the EXACT SAME close1 succeeds and settles!
    let (ok_eth, _) = send_recv_skip_quotes(
        &mut stdin,
        &mut stdout,
        &json!({
            "op": "sim_target", "symbol": "ETHUSDT", "horizon": "1m",
            "close_sec": close1, "decision_ms": d1 + 60, "weight": 0.1, "old_units": 0.0,
            "risk": {"mid_price": 1000.0, "quote_age_ms": 0, "spread_bps": 1.0, "equity_usd": 10_000.0}
        }),
        "risk_decision",
    );
    assert_eq!(ok_eth["allowed"], true);
    assert_eq!(ok_eth["approved_units"], 1.0);
    let (fill_eth, _) = send_recv_skip_quotes(
        &mut stdin,
        &mut stdout,
        &json!({
            "op": "ws", "venue": "usdm", "recv_ms": d1 + 75,
            "msg": {
                "stream": "ethusdt@depth20@100ms",
                "data": {"e": "depthUpdate", "E": d1 + 70, "s": "ETHUSDT", "u": 303,
                         "b": [["999", "10"]], "a": [["1001", "10"]]}
            }
        }),
        "sim_execution",
    );
    assert_eq!(fill_eth["status"], "filled");
    assert_eq!(fill_eth["new_units"], 1.0);

    drop(stdin);
    assert!(child.wait().unwrap().success());
}
