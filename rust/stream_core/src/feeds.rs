use serde_json::Value;
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tungstenite::{
    client::IntoClientRequest, client_tls_with_config, protocol::WebSocketConfig,
    stream::MaybeTlsStream, Message, WebSocket,
};

type Socket = WebSocket<MaybeTlsStream<TcpStream>>;
type FeedResult<T> = Result<T, Box<dyn std::error::Error>>;

pub fn url(venue: &str) -> String {
    url_with_mode(venue, false)
}

pub fn url_with_mode(venue: &str, fast: bool) -> String {
    let (host, suffixes): (&str, &[&str]) = match venue {
        "spot" if fast => (
            "stream.binance.com:9443",
            &["bookTicker", "depth@100ms", "trade"],
        ),
        "usdm" if fast => (
            "fstream.binance.com",
            &["bookTicker", "depth@0ms", "trade", "markPrice@1s"],
        ),
        "spot" => ("stream.binance.com:9443", &["depth20@100ms", "trade"]),
        "usdm" => (
            "fstream.binance.com",
            &["depth20@100ms", "trade", "markPrice@1s"],
        ),
        _ => unreachable!("fixed public feeds"),
    };
    let topics = suffixes
        .iter()
        .flat_map(|suffix| ["btcusdt", "ethusdt", "bnbusdt"].map(|sym| format!("{sym}@{suffix}")))
        .collect::<Vec<_>>();
    format!("wss://{host}/stream?streams={}", topics.join("/"))
}

fn config() -> WebSocketConfig {
    WebSocketConfig::default()
        .max_frame_size(Some(1 << 20))
        .max_message_size(Some(1 << 20))
}

fn dial(uri: &str, timeout: Duration) -> FeedResult<Socket> {
    let req = uri.into_client_request()?;
    let host = req.uri().host().ok_or("missing host")?;
    let port = req.uri().port_u16().unwrap_or(443);
    let tcp = (host, port)
        .to_socket_addrs()?
        .find_map(|addr| TcpStream::connect_timeout(&addr, timeout).ok())
        .ok_or("no reachable address")?;
    tcp.set_nodelay(true)?;
    tcp.set_read_timeout(Some(timeout))?;
    tcp.set_write_timeout(Some(timeout))?;
    let (ws, _) = client_tls_with_config(req, tcp, Some(config()), None)?;
    Ok(ws)
}

fn epoch_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as i64
}

// A false callback means the engine has shut down. Socket errors reconnect.
fn consume(ws: &mut Socket, mut send: impl FnMut(i64, Value) -> bool) -> FeedResult<()> {
    loop {
        let frame = ws.read()?;
        let recv_ms = epoch_ms();
        match frame {
            Message::Ping(_) => ws.flush()?, // tungstenite already queued the matching pong
            Message::Close(_) => {
                ws.flush()?;
                return Err("server closed stream".into());
            }
            Message::Text(_) | Message::Binary(_) => {
                let Ok(msg) = serde_json::from_slice::<Value>(&frame.into_data()) else {
                    continue;
                };
                if msg["stream"].is_string() && msg["data"].is_object() && !send(recv_ms, msg) {
                    return Ok(());
                }
            }
            _ => {}
        }
    }
}

/// One blocking reader per public venue. Backpressure comes from the caller's bounded sink.
pub fn start_venues(
    spot_fast: bool,
    usdm_fast: bool,
    send: impl Fn(&'static str, i64, Value) -> bool + Send + Sync + 'static,
) {
    let send = Arc::new(send);
    for (venue, fast) in [("spot", spot_fast), ("usdm", usdm_fast)] {
        let send = Arc::clone(&send);
        thread::spawn(move || {
            let uri = if fast {
                url_with_mode(venue, true)
            } else {
                url(venue)
            };
            let mut delay = 1;
            loop {
                let result = dial(&uri, Duration::from_secs(10)).and_then(|mut ws| {
                    consume(&mut ws, |recv_ms, msg| {
                        delay = 1;
                        send(venue, recv_ms, msg)
                    })
                });
                let Err(error) = result else { return };
                eprintln!("{venue} feed disconnected, retry in {delay}s: {error}");
                thread::sleep(Duration::from_secs(delay));
                delay = (delay * 2).min(30);
            }
        });
    }
}
