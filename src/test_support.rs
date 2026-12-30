//! Shared unit-test helpers: lightweight HTTP/1.1 mock server and `Provider` fixtures.

use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use serde_json::{json, Value};

use crate::config::Provider;
use crate::provider::{Client, Ledger};

/// Minimal HTTP/1.1 mock server running on a background thread.
///
/// Records parsed JSON request bodies, tracks hit counts, and delegates each
/// request to a user-supplied handler `(hit_number) -> (status, json_body)` or
/// `(hit_number, raw_body) -> (status, json_body)`.
pub(crate) struct MockServer {
    pub(crate) url: String,
    hits: Arc<AtomicU64>,
    pub(crate) recorded: Arc<Mutex<Vec<Value>>>,
}

impl MockServer {
    pub(crate) fn start(handler: impl Fn(u64) -> (u16, Value) + Send + Sync + 'static) -> Self {
        Self::start_with_handler(move |n, _| handler(n))
    }

    pub(crate) fn start_with_handler(
        handler: impl Fn(u64, &str) -> (u16, Value) + Send + Sync + 'static,
    ) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        let hits = Arc::new(AtomicU64::new(0));
        let recorded: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let hits_bg = hits.clone();
        let recorded_bg = recorded.clone();

        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                let Ok(clone) = stream.try_clone() else {
                    continue;
                };
                let mut reader = BufReader::new(clone);
                // HTTP clients open spare connections and drop them unused: no hit.
                if reader.fill_buf().map_or(true, <[u8]>::is_empty) {
                    continue;
                }
                let mut len = 0usize;
                loop {
                    let mut line = String::new();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 {
                        break;
                    }
                    if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        len = v.trim().parse().unwrap_or(0);
                    }
                    if line == "\r\n" || line == "\n" {
                        break;
                    }
                }
                let mut body_str = String::new();
                if len > 0 {
                    let mut body = vec![0; len];
                    if reader.read_exact(&mut body).is_ok() {
                        if let Ok(req) = serde_json::from_slice::<Value>(&body) {
                            recorded_bg.lock().unwrap().push(req);
                        }
                        body_str = String::from_utf8_lossy(&body).into_owned();
                    }
                }
                let n = hits_bg.fetch_add(1, Ordering::SeqCst) + 1;
                let (status, resp) = handler(n, &body_str);
                let reason = if status == 200 { "OK" } else { "X" };
                let text = resp.to_string();
                let _ = write!(
                    stream,
                    "HTTP/1.1 {status} {reason}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{text}",
                    text.len()
                );
            }
        });

        Self {
            url,
            hits,
            recorded,
        }
    }

    pub(crate) fn start_concurrent_with_handler(
        handler: impl Fn(u64, &str) -> (u16, Value) + Send + Sync + 'static,
    ) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/v1", listener.local_addr().unwrap());
        let hits = Arc::new(AtomicU64::new(0));
        let recorded: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let hits_bg = hits.clone();
        let recorded_bg = recorded.clone();
        let handler = Arc::new(handler);

        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                let hits_bg = hits_bg.clone();
                let recorded_bg = recorded_bg.clone();
                let handler = handler.clone();
                std::thread::spawn(move || {
                    let Ok(clone) = stream.try_clone() else {
                        return;
                    };
                    let mut reader = BufReader::new(clone);
                    // HTTP clients open spare connections and drop them unused: no hit.
                    if reader.fill_buf().map_or(true, <[u8]>::is_empty) {
                        return;
                    }
                    let mut len = 0usize;
                    loop {
                        let mut line = String::new();
                        if reader.read_line(&mut line).unwrap_or(0) == 0 {
                            break;
                        }
                        if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                            len = v.trim().parse().unwrap_or(0);
                        }
                        if line == "\r\n" || line == "\n" {
                            break;
                        }
                    }
                    let mut body_str = String::new();
                    if len > 0 {
                        let mut body = vec![0; len];
                        if reader.read_exact(&mut body).is_ok() {
                            if let Ok(req) = serde_json::from_slice::<Value>(&body) {
                                recorded_bg.lock().unwrap().push(req);
                            }
                            body_str = String::from_utf8_lossy(&body).into_owned();
                        }
                    }
                    let n = hits_bg.fetch_add(1, Ordering::SeqCst) + 1;
                    let (status, resp) = handler(n, &body_str);
                    let reason = if status == 200 { "OK" } else { "X" };
                    let text = resp.to_string();
                    let _ = write!(
                        stream,
                        "HTTP/1.1 {status} {reason}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{text}",
                        text.len()
                    );
                });
            }
        });

        Self {
            url,
            hits,
            recorded,
        }
    }

    pub(crate) fn start_ok(reply_text: impl Into<String>) -> Self {
        let reply_text = reply_text.into();
        Self::start(move |_| (200, ok_completion_body(&reply_text)))
    }

    pub(crate) fn count(&self) -> u64 {
        self.hits.load(Ordering::SeqCst)
    }
}

/// Build a minimal OpenAI-compatible chat completion JSON response.
pub(crate) fn ok_completion_body(text: &str) -> Value {
    json!({
        "model": "stub",
        "choices": [{ "message": { "role": "assistant", "content": text }, "finish_reason": "stop" }],
        "usage": { "prompt_tokens": 1, "completion_tokens": 1 }
    })
}

/// Build a canonical `Provider` fixture pointing at `url`.
pub(crate) fn stub_provider(url: &str) -> Provider {
    Provider {
        base_url: url.into(),
        model: "stub".into(),
        api_key_env: None,
        diffusion: true,
        price_in_per_mtok: None,
        price_out_per_mtok: None,
        extra: BTreeMap::new(),
        profiles: BTreeMap::new(),
        timeout_secs: None,
        request_usage_cost: false,
        headers: BTreeMap::new(),
        auth_header: None,
        auth_prefix: None,
    }
}

/// Build a `Client` wired to an existing `MockServer` URL.
pub(crate) fn mock_client_for_url(url: &str) -> Client {
    Client::new(vec![("stub".into(), stub_provider(url))], Ledger::new(None))
}

/// Start an OK `MockServer` and return a `Client` wired to it along with the recorded request bodies.
pub(crate) fn mock_client(reply_text: &str) -> (Client, Arc<Mutex<Vec<Value>>>) {
    let server = MockServer::start_ok(reply_text);
    let client = mock_client_for_url(&server.url);
    (client, server.recorded)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpStream;

    #[test]
    fn mock_server_handles_empty_payload_without_panicking() {
        let server = MockServer::start_ok("hi");
        let addr = server
            .url
            .strip_prefix("http://")
            .unwrap()
            .strip_suffix("/v1")
            .unwrap();
        let mut stream = TcpStream::connect(addr).unwrap();
        stream
            .write_all(b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .unwrap();
        let mut buf = String::new();
        stream.read_to_string(&mut buf).unwrap();
        assert!(buf.starts_with("HTTP/1.1 200 OK\r\n"));
        assert_eq!(server.count(), 1);
        assert!(server.recorded.lock().unwrap().is_empty());
    }

    #[test]
    fn mock_server_start_with_handler_receives_empty_and_json_bodies() {
        let seen: Arc<Mutex<Vec<(u64, String)>>> = Arc::new(Mutex::new(Vec::new()));
        let seen_bg = seen.clone();
        let server = MockServer::start_with_handler(move |n, body| {
            seen_bg.lock().unwrap().push((n, body.to_owned()));
            (200, ok_completion_body(&format!("hit-{n}")))
        });
        let addr = server
            .url
            .strip_prefix("http://")
            .unwrap()
            .strip_suffix("/v1")
            .unwrap();

        let mut stream = TcpStream::connect(addr).unwrap();
        stream
            .write_all(b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .unwrap();
        let mut resp1 = String::new();
        stream.read_to_string(&mut resp1).unwrap();
        assert!(resp1.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(resp1.contains("hit-1"));

        let payload = r#"{"hello":"world"}"#;
        let mut stream = TcpStream::connect(addr).unwrap();
        write!(
            stream,
            "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: {}\r\n\r\n{payload}",
            payload.len()
        )
        .unwrap();
        let mut resp2 = String::new();
        stream.read_to_string(&mut resp2).unwrap();
        assert!(resp2.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(resp2.contains("hit-2"));

        assert_eq!(server.count(), 2);
        assert_eq!(
            *seen.lock().unwrap(),
            vec![(1, String::new()), (2, payload.to_owned())]
        );
        assert_eq!(
            *server.recorded.lock().unwrap(),
            vec![json!({"hello": "world"})]
        );
    }
}
