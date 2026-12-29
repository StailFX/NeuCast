include!("../src/feeds.rs");

use std::net::TcpListener;

#[test]
fn public_combined_streams_match_spot_and_usdm() {
    let spot = url("spot");
    let usdm = url("usdm");
    assert!(spot.starts_with("wss://stream.binance.com:9443/stream?streams="));
    assert!(usdm.starts_with("wss://fstream.binance.com/stream?streams="));
    for sym in ["btcusdt", "ethusdt", "bnbusdt"] {
        for suffix in ["depth20@100ms", "trade"] {
            let topic = format!("{sym}@{suffix}");
            assert!(spot.contains(&topic) && usdm.contains(&topic));
        }
        assert!(usdm.contains(&format!("{sym}@markPrice@1s")));
    }
    assert!(!spot.contains("markPrice"));
    assert_eq!(config().max_message_size, Some(1 << 20));
    assert_eq!(config().max_frame_size, Some(1 << 20));
}

fn local_peer(serve: impl FnOnce(TcpStream) + Send + 'static) -> (String, thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let uri = format!("ws://{}/stream", listener.local_addr().unwrap());
    let peer = thread::spawn(move || {
        let (socket, _) = listener.accept().unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        serve(socket);
    });
    (uri, peer)
}

#[test]
fn handshake_ping_malformed_frame_timestamp_and_closed_sink() {
    let (uri, peer) = local_peer(|socket| {
        let mut ws = tungstenite::accept(socket).unwrap();
        ws.send(Message::Ping(vec![1].into())).unwrap();
        assert_eq!(ws.read().unwrap(), Message::Pong(vec![1].into()));
        for frame in [
            "bad",
            "[]",
            "{}",
            r#"{"stream":"ethusdt@depth20@100ms","data":{"E":123}}"#,
        ] {
            ws.send(Message::text(frame)).unwrap();
        }
    });
    let mut ws = dial(&uri, Duration::from_secs(2)).unwrap();
    let before = epoch_ms();
    let mut received = 0;
    assert!(consume(&mut ws, |recv_ms, msg| {
        received += 1;
        assert!(recv_ms >= before && recv_ms <= epoch_ms());
        assert_eq!(msg["data"]["E"], 123);
        false
    })
    .is_ok());
    assert_eq!(received, 1);
    peer.join().unwrap();
}

#[test]
fn failed_handshakes_timeout_and_close_trigger_reconnect() {
    use std::io::{Read, Write};
    for code in [400, 500] {
        let (uri, peer) = local_peer(move |mut socket| {
            assert!(socket.read(&mut [0; 4096]).unwrap() > 0);
            write!(socket, "HTTP/1.1 {code} Error\r\nContent-Length: 0\r\n\r\n").unwrap();
        });
        assert!(dial(&uri, Duration::from_secs(1)).is_err());
        peer.join().unwrap();
    }
    let (uri, peer) = local_peer(|_socket| thread::sleep(Duration::from_millis(100)));
    assert!(dial(&uri, Duration::from_millis(10)).is_err());
    peer.join().unwrap();
    let (uri, peer) =
        local_peer(|socket| tungstenite::accept(socket).unwrap().close(None).unwrap());
    let mut ws = dial(&uri, Duration::from_secs(1)).unwrap();
    assert!(consume(&mut ws, |_, _| unreachable!()).is_err());
    peer.join().unwrap();
}
