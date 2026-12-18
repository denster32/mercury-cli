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
/// request to a user-supplied handler `(hit_number) -> (status, json_body)`.
pub(crate) struct MockServer {
    pub(crate) url: String,
    hits: Arc<AtomicU64>,
    pub(crate) recorded: Arc<Mutex<Vec<Value>>>,
}

impl MockServer {
    pub(crate) fn start(handler: impl Fn(u64) -> (u16, Value) + Send + Sync + 'static) -> Self {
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
                if len > 0 {
                    let mut body = vec![0; len];
                    if reader.read_exact(&mut body).is_ok() {
                        if let Ok(req) = serde_json::from_slice::<Value>(&body) {
                            recorded_bg.lock().unwrap().push(req);
                        }
                    }
                }
                let n = hits_bg.fetch_add(1, Ordering::SeqCst) + 1;
                let (status, resp) = handler(n);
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
    }
}

/// Start an OK `MockServer` and return a `Client` wired to it along with the recorded request bodies.
pub(crate) fn mock_client(reply_text: &str) -> (Client, Arc<Mutex<Vec<Value>>>) {
    let server = MockServer::start_ok(reply_text);
    let client = Client::new(
        vec![("stub".into(), stub_provider(&server.url))],
        Ledger::new(None),
    );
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
}
