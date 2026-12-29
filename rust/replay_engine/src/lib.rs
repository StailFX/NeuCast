mod step;
mod types;

use std::io::{self, BufRead, Write};

use step::ReplayEngine;
use types::Quote;

fn run<R: BufRead, W: Write>(mut reader: R, mut writer: W) -> io::Result<()> {
    let mut engine = ReplayEngine::new();
    let mut line = Vec::new();
    loop {
        line.clear();
        if reader.read_until(b'\n', &mut line)? == 0 {
            break;
        }
        let Ok(quote) = serde_json::from_slice::<Quote>(&line) else {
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
    let stdin = io::stdin();
    let stdout = io::stdout();
    run(stdin.lock(), stdout.lock())
}
