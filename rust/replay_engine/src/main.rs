use std::io::{self, BufRead, Write};

use replay_engine::step::ReplayEngine;
use replay_engine::types::Quote;

fn run<R: BufRead, W: Write>(reader: R, mut writer: W) -> io::Result<()> {
    let mut engine = ReplayEngine::new();
    for line in reader.lines() {
        let line = line?;
        let Ok(quote) = serde_json::from_str::<Quote>(&line) else {
            continue;
        };
        if let Some(event) = engine.step(quote) {
            serde_json::to_writer(&mut writer, &event).map_err(io::Error::other)?;
            writer.write_all(b"\n")?;
        }
    }
    writer.flush()
}

fn main() -> io::Result<()> {
    run(io::stdin().lock(), io::stdout().lock())
}
