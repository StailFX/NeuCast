use serde::Serialize;
use serde_json::{json, Value};
use std::io::{self, Write};
use std::sync::mpsc::SyncSender;
use stream_core::{engine::StreamEngine, execution::Execution, types::Venue};

pub enum Input {
    Command(String),
    Frame(&'static str, i64, Value),
    Clock,
    End(io::Result<()>),
}

#[derive(Default)]
pub struct Runtime {
    engine: StreamEngine,
    live: bool,
    native: bool,
    execution: Option<Execution>,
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
        if let Some(sim) = &mut self.execution {
            emit(out, sim.expire(now))?;
        }
        match input {
            Input::Frame(venue, recv, msg) => {
                if let Some(venue) = Venue::from_exact(venue) {
                    self.frame(venue, recv, &msg, now, out)?;
                }
            }
            Input::Command(line) => {
                if let Ok(command @ Value::Object(_)) = serde_json::from_str(&line) {
                    self.command(&command, now, tx, out)?;
                }
            }
            Input::Clock | Input::End(_) => {}
        }
        out.flush()
    }

    fn command(
        &mut self,
        cmd: &Value,
        now: i64,
        tx: &SyncSender<Input>,
        out: &mut impl Write,
    ) -> io::Result<()> {
        match cmd["op"].as_str() {
            Some("start_feeds") if self.live && !self.native => {
                let sender = tx.clone();
                crate::feeds::start(move |v, recv, msg| {
                    sender.send(Input::Frame(v, recv, msg)).is_ok()
                });
                self.native = true;
                emit(out, [json!({"type":"native_ready"})])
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

    fn frame(
        &mut self,
        venue: Venue,
        recv: i64,
        msg: &Value,
        now: i64,
        out: &mut impl Write,
    ) -> io::Result<()> {
        if let Some(obj) = msg.as_object() {
            if let (Venue::Usdm, Some(sim)) = (venue, &mut self.execution) {
                emit(out, sim.depth(msg, recv, now))?;
            }
            emit(out, self.engine.frame(venue, recv, obj))?;
        }
        Ok(())
    }
}
