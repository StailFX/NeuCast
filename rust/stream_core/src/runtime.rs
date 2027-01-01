use serde::Serialize;
use serde_json::{json, Value};
use std::io::{self, Write};
use std::sync::mpsc::SyncSender;
use stream_core::{
    engine::StreamEngine,
    execution::Execution,
    orderbook::BookUpdate,
    risk_guard::{PreTradeRiskGuard, RawJson, RiskDecision, RiskLimits},
    types::{Symbol, Venue},
};

pub enum Input {
    Command(String),
    Frame(&'static str, i64, Value),
    Clock,
    End(io::Result<()>),
}

struct AutoWatermark {
    interval_ms: i64,
    next_ms: i64,
}

#[derive(Default)]
pub struct Runtime {
    engine: StreamEngine,
    live: bool,
    native: bool,
    execution: Option<Execution>,
    risk_guard: Option<PreTradeRiskGuard>,
    auto_watermark: Option<AutoWatermark>,
}

fn emit(out: &mut impl Write, events: impl IntoIterator<Item = impl Serialize>) -> io::Result<()> {
    for event in events {
        serde_json::to_writer(&mut *out, &event).map_err(io::Error::other)?;
        out.write_all(b"\n")?;
    }
    Ok(())
}

impl Runtime {
    pub fn process(
        &mut self,
        input: Input,
        now: i64,
        tx: &SyncSender<Input>,
        out: &mut impl Write,
    ) -> io::Result<()> {
        let mut flush = !matches!(input, Input::Clock);
        if let Some(sim) = &mut self.execution {
            let expired = sim.expire(now);
            flush |= !expired.is_empty();
            emit(out, expired)?;
        }
        match input {
            Input::Frame(venue, recv, msg) => {
                if let Some(venue) = Venue::from_exact(venue) {
                    self.frame(venue, recv, &msg, now, out)?;
                }
            }
            Input::Command(line) => {
                if line.contains("risk") || line.contains("\\u") {
                    if let Ok(raw) = RawJson::parse(&line) {
                        if self.try_risk_command(&raw, now, out)? {
                            // Handled directly by exact-float RawJson risk path.
                        } else if let Ok(command @ Value::Object(_)) = serde_json::from_str(&line) {
                            self.command(&command, now, tx, out)?;
                        }
                    } else if let Ok(command @ Value::Object(_)) = serde_json::from_str(&line) {
                        self.command(&command, now, tx, out)?;
                    }
                } else if let Ok(command @ Value::Object(_)) = serde_json::from_str(&line) {
                    self.command(&command, now, tx, out)?;
                }
            }
            Input::Clock | Input::End(_) => {}
        }
        if let Some(clock) = &mut self.auto_watermark {
            if now >= clock.next_ms {
                // A repeated cutoff within this second cannot drain any more
                // rows: the bucketers already reject updates at or below it.
                let until_boundary = 1000 - now.rem_euclid(1000);
                clock.next_ms = now.saturating_add(clock.interval_ms.max(until_boundary));
                flush = true;
                // The manual bucketer holds back 250ms for late arrivals.
                // Opt-in wall-clock mode closes through the last full second.
                emit(out, self.engine.watermark(now.saturating_add(250)))?;
            }
        }
        if flush {
            out.flush()?;
        }
        Ok(())
    }

    fn command(
        &mut self,
        cmd: &Value,
        now: i64,
        tx: &SyncSender<Input>,
        out: &mut impl Write,
    ) -> io::Result<()> {
        match cmd["op"].as_str() {
            Some("auto_watermark") => {
                if let Some(ms) = cmd["interval_ms"]
                    .as_i64()
                    .filter(|v| (10..=1000).contains(v))
                {
                    self.auto_watermark = Some(AutoWatermark {
                        interval_ms: ms,
                        next_ms: now.saturating_add(ms),
                    });
                    emit(
                        out,
                        [json!({"type":"auto_watermark_ready", "interval_ms":ms})],
                    )?;
                }
                Ok(())
            }
            Some("seed_book") => {
                if let Some((symbol, synced, reset)) =
                    self.engine.seed_book(cmd.as_object().unwrap())
                {
                    emit(
                        out,
                        [json!({"type":"book_seeded", "venue":cmd["venue"],
                        "symbol":symbol.as_str(), "synced":synced})],
                    )?;
                    if reset {
                        emit(
                            out,
                            [
                                json!({"type":"book_desync", "venue":cmd["venue"], "symbol":symbol.as_str()}),
                            ],
                        )?;
                    }
                }
                Ok(())
            }
            Some("book_ticker_standalone") => {
                if let Some(enabled) = cmd["enabled"].as_bool() {
                    self.engine.book_ticker_standalone = enabled;
                }
                Ok(())
            }
            Some(mode @ ("start_feeds" | "start_fast_feeds")) if self.live && !self.native => {
                let fast = mode == "start_fast_feeds";
                let spot_fast = if fast {
                    if let Some(enabled) = cmd["book_ticker_standalone"].as_bool() {
                        self.engine.book_ticker_standalone = enabled;
                    }
                    cmd["spot_fast"].as_bool().unwrap_or(true)
                } else {
                    false
                };
                let sender = tx.clone();
                crate::feeds::start_venues(spot_fast, fast, move |v, recv, msg| {
                    sender.send(Input::Frame(v, recv, msg)).is_ok()
                });
                self.native = true;
                let ready = if fast {
                    "fast_feeds_ready"
                } else {
                    "native_ready"
                };
                emit(out, [json!({"type":ready})])
            }
            Some("start_execution") if self.live && self.execution.is_none() => {
                self.execution = Some(Execution::default());
                emit(out, [json!({"type":"sim_ready"})])
            }
            Some("sim_target") => {
                if let Some(sim) = &mut self.execution {
                    emit(out, sim.submit(cmd, now))?;
                }
                Ok(())
            }
            // Stdin replay is mutually exclusive with the native producer.
            Some("ws") if self.native => Ok(()),
            Some("ws") => {
                if let (Some(venue), Some(recv)) = (
                    cmd["venue"].as_str().and_then(Venue::from_exact),
                    cmd["recv_ms"].as_i64().filter(|v| *v >= 0),
                ) {
                    self.frame(venue, recv, &cmd["msg"], now, out)?;
                }
                Ok(())
            }
            op => {
                self.live |= op == Some("go_live");
                emit(out, self.engine.command(cmd.as_object().unwrap()))
            }
        }
    }

    fn try_risk_command(
        &mut self,
        cmd: &RawJson<'_>,
        now: i64,
        out: &mut impl Write,
    ) -> io::Result<bool> {
        let Some(op) = cmd.get("op").and_then(RawJson::as_str) else {
            return Ok(false);
        };
        match op {
            "start_risk_guard" => {
                let is_dry_run_only = match cmd.get("is_dry_run_only") {
                    None => true,
                    Some(v) => match v.as_bool() {
                        Some(b) => b,
                        None => {
                            emit(
                                out,
                                [json!({
                                    "type": "risk_guard_error",
                                    "error": "Live order routing is prohibited outside Gate G6"
                                })],
                            )?;
                            return Ok(true);
                        }
                    },
                };
                let limits = match cmd.get("limits") {
                    None => Ok(RiskLimits::default()),
                    Some(val) => RiskLimits::from_raw_json(val),
                };
                match limits.and_then(|l| PreTradeRiskGuard::new(l, is_dry_run_only)) {
                    Ok(guard) => {
                        self.risk_guard = Some(guard);
                        emit(out, [json!({"type": "risk_guard_ready"})])?;
                    }
                    Err(err) => {
                        emit(out, [json!({"type": "risk_guard_error", "error": err})])?;
                    }
                }
                Ok(true)
            }
            "risk_update_mark" => {
                match &mut self.risk_guard {
                    Some(guard) => {
                        let updated = guard.update_mark_raw(cmd);
                        emit(
                            out,
                            [json!({"type": "risk_mark_result", "updated": updated})],
                        )?;
                    }
                    None => {
                        emit(
                            out,
                            [json!({"type": "risk_guard_error", "error": "risk guard not started"})],
                        )?;
                    }
                }
                Ok(true)
            }
            "risk_evaluate" => {
                match &mut self.risk_guard {
                    Some(guard) => {
                        let reject_only = match cmd.get("reject_only") {
                            None => false,
                            Some(v) => match v.as_bool() {
                                Some(b) => b,
                                None => {
                                    let dec = RiskDecision::rejected("invalid_input");
                                    emit(out, [guard.decision_event_for_cmd(cmd, &dec)])?;
                                    return Ok(true);
                                }
                            },
                        };
                        if reject_only {
                            let mut preview = guard.clone();
                            let decision = preview.evaluate_raw(cmd);
                            if decision.allowed {
                                // Never commit an unexpected approval on a reject-only replay.
                                emit(out, [guard.diverged_decision_event_for_cmd(cmd)])?;
                            } else {
                                *guard = preview;
                                emit(out, [guard.decision_event_for_cmd(cmd, &decision)])?;
                            }
                        } else {
                            let decision = guard.evaluate_raw(cmd);
                            emit(out, [guard.decision_event_for_cmd(cmd, &decision)])?;
                        }
                    }
                    None => {
                        emit(
                            out,
                            [json!({"type": "risk_guard_error", "error": "risk guard not started"})],
                        )?;
                    }
                }
                Ok(true)
            }
            "risk_reconcile" => {
                match &mut self.risk_guard {
                    Some(guard) => match guard.reconcile_raw(cmd) {
                        Ok(report) => emit(out, [report.to_json()])?,
                        Err(err) => {
                            emit(out, [json!({"type": "risk_guard_error", "error": err})])?;
                        }
                    },
                    None => {
                        emit(
                            out,
                            [json!({"type": "risk_guard_error", "error": "risk guard not started"})],
                        )?;
                    }
                }
                Ok(true)
            }
            "risk_reset_kill_switch" => {
                match &mut self.risk_guard {
                    Some(guard) => match cmd.get("operator_reason").and_then(RawJson::as_str) {
                        Some(reason) => match guard.reset_kill_switch(reason) {
                            Ok(()) => emit(
                                out,
                                [json!({
                                    "type": "risk_kill_switch_reset",
                                    "kill_switch_active": guard.kill_switch_active()
                                })],
                            )?,
                            Err(err) => {
                                emit(out, [json!({"type": "risk_guard_error", "error": err})])?;
                            }
                        },
                        None => {
                            emit(
                                out,
                                [json!({
                                    "type": "risk_guard_error",
                                    "error": "Operator reason required"
                                })],
                            )?;
                        }
                    },
                    None => {
                        emit(
                            out,
                            [json!({"type": "risk_guard_error", "error": "risk guard not started"})],
                        )?;
                    }
                }
                Ok(true)
            }
            "risk_metrics" => {
                match &self.risk_guard {
                    Some(guard) => emit(
                        out,
                        [json!({"type": "risk_metrics", "prometheus": guard.format_risk_metrics()})],
                    )?,
                    None => {
                        emit(
                            out,
                            [json!({"type": "risk_guard_error", "error": "risk guard not started"})],
                        )?;
                    }
                }
                Ok(true)
            }
            "sim_target" => {
                let Some(risk_val) = cmd.get("risk") else {
                    return Ok(false);
                };
                let Some(guard) = &mut self.risk_guard else {
                    emit(
                        out,
                        [json!({"type": "risk_guard_error", "error": "risk guard not started"})],
                    )?;
                    return Ok(true);
                };
                let Some(sim) = &mut self.execution else {
                    emit(
                        out,
                        [json!({"type": "risk_guard_error", "error": "execution not started"})],
                    )?;
                    return Ok(true);
                };
                // Atomic preview + stateful Execution preflight: never commit a risk approval
                // that Execution would silently discard (consumed close or underflowing tiny magnitude).
                let mut preview = guard.clone();
                let (decision, approved_exec) = preview.evaluate_sim_target_raw(cmd, risk_val);
                if let Some((exec_cmd, approved_units)) = approved_exec {
                    if !sim.can_accept(&exec_cmd, approved_units) {
                        let refused = RiskDecision::rejected("invalid_input");
                        emit(out, [guard.decision_event_for_cmd(cmd, &refused)])?;
                        return Ok(true);
                    }
                    *guard = preview;
                    emit(out, [guard.decision_event_for_cmd(cmd, &decision)])?;
                    emit(
                        out,
                        sim.submit_with_approved_units(&exec_cmd, approved_units, now),
                    )?;
                } else {
                    *guard = preview;
                    emit(out, [guard.decision_event_for_cmd(cmd, &decision)])?;
                }
                Ok(true)
            }
            _ => Ok(false),
        }
    }

    fn frame(
        &mut self,
        venue: Venue,
        recv: i64,
        msg: &Value,
        now: i64,
        out: &mut impl Write,
    ) -> io::Result<()> {
        if let Some(obj) = msg.as_object() {
            match self.engine.fast_frame(venue, recv, obj) {
                Some(BookUpdate::Snapshot(book)) => {
                    if let (Venue::Usdm, Some(sim)) = (venue, &mut self.execution) {
                        emit(out, sim.depth(&book, recv, now))?;
                    }
                    emit(out, self.engine.apply_book(venue, book))?;
                }
                Some(BookUpdate::Desync(sym)) => {
                    let venue = match venue {
                        Venue::Spot => "spot",
                        Venue::Usdm => "usdm",
                    };
                    emit(
                        out,
                        [json!({"type":"book_desync","venue":venue,"symbol":sym.as_str()})],
                    )?;
                }
                Some(BookUpdate::Ignored) => {}
                None => {
                    if let (Venue::Usdm, Some(sim)) = (venue, &mut self.execution) {
                        if msg["data"]["s"]
                            .as_str()
                            .and_then(Symbol::from_exact)
                            .is_some_and(|sym| self.engine.legacy_depth_allowed(venue, sym))
                        {
                            emit(out, sim.depth(msg, recv, now))?;
                        }
                    }
                    emit(out, self.engine.legacy_frame(venue, recv, obj))?;
                }
            }
        }
        Ok(())
    }
}
