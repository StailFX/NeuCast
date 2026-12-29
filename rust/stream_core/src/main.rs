mod feeds;
mod runtime;

use runtime::{Input, Runtime};
use std::io::{self, BufRead};
use std::sync::mpsc::{sync_channel, RecvTimeoutError};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

fn main() -> io::Result<()> {
    // One owner for the position queues, bar rings and stdout. The bounded
    // inbox backpressures the readers instead of dropping frames silently.
    let (tx, rx) = sync_channel(256);
    let commands = tx.clone();
    std::thread::spawn(move || {
        for line in io::stdin().lock().lines() {
            match line {
                Ok(line) => {
                    if commands.send(Input::Command(line)).is_err() {
                        return;
                    }
                }
                Err(e) => {
                    let _ = commands.send(Input::End(Err(e)));
                    return;
                }
            }
        }
        let _ = commands.send(Input::End(Ok(())));
    });

    let mut runtime = Runtime::default();
    let mut output = io::stdout().lock();
    loop {
        let input = match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(Input::End(result)) => return result,
            Ok(input) => input,
            Err(RecvTimeoutError::Timeout) => Input::Clock,
            Err(RecvTimeoutError::Disconnected) => return Ok(()),
        };
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_err(io::Error::other)?;
        runtime.process(input, now.as_millis() as i64, &tx, &mut output)?;
    }
}
