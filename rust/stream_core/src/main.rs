use std::io::{self, BufRead, Write};

use stream_core::engine::StreamEngine;

fn main() -> io::Result<()> {
    let mut engine = StreamEngine::new();
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut writer = stdout.lock();
    for line in stdin.lock().lines() {
        let line = line?;
        for ev in engine.handle_line(&line) {
            serde_json::to_writer(&mut writer, &ev).map_err(io::Error::other)?;
            writer.write_all(b"\n")?;
        }
        writer.flush()?;
    }
    writer.flush()
}
