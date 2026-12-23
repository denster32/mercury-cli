//! Built-in provider micro-benchmark (`mercury bench`).
//!
//! Probes each ready provider concurrently with a tiny self-contained code edit
//! and reports latency, throughput, token usage, cost, and quality pass status.

use std::sync::Arc;

use anyhow::Result;
use serde::Serialize;
use serde_json::Value;

use crate::config::{self, Config, Provider};
use crate::provider::{ChatOptions, Client, Ledger, Message, Usage};
use crate::tasks;

pub const BENCH_MAX_TOKENS: u32 = 256;

const BENCH_SYSTEM: &str = "You are a precise code-editing engine. Apply the requested change \
and nothing else. Output the complete updated code in a single fenced code block.";

const BENCH_PROMPT: &str =
    "Rename the function `add` to `sum_pair` and keep the body unchanged.\n\n\
```rust\n\
pub fn add(a: i32, b: i32) -> i32 {\n\
    a + b\n\
}\n\
```";

#[derive(Debug, Clone)]
pub struct BenchOptions {
    pub provider: Option<String>,
    pub model: Option<String>,
    pub profile: Option<String>,
    pub extra: serde_json::Map<String, Value>,
    pub temperature: Option<f32>,
    pub max_cost: Option<f64>,
    pub runs: u32,
    pub verbose: bool,
    pub concurrency: usize,
    pub shutdown: Option<crate::ops::ShutdownRx>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct BenchRow {
    pub name: String,
    pub model: String,
    pub diffusion: bool,
    pub profile: Option<String>,
    pub status: String,
    pub completed_runs: u32,
    pub latency_ms: Option<u64>,
    pub tokens_per_sec: Option<f64>,
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub cost_usd: Option<f64>,
    pub quality_ok: Option<bool>,
    pub truncated: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct BenchReport {
    pub ok: bool,
    pub runs: u32,
    pub spent_usd: f64,
    pub providers: Vec<BenchRow>,
}

/// Deterministic sanity check on the built-in micro-probe output.
pub fn check_quality(raw: &str, truncated: bool) -> bool {
    if truncated {
        return false;
    }
    let code = tasks::extract_code(raw);
    let trimmed = code.trim();
    !trimmed.is_empty()
        && trimmed.contains("fn sum_pair")
        && trimmed.contains("a + b")
        && !trimmed.contains("fn add(")
}

fn median_u64(values: &mut [u64]) -> Option<u64> {
    if values.is_empty() {
        return None;
    }
    values.sort_unstable();
    let mid = values.len() / 2;
    Some(if values.len() % 2 == 1 {
        values[mid]
    } else {
        (values[mid - 1] + values[mid]) / 2
    })
}

async fn probe_provider(
    cfg: &Config,
    name: String,
    mut provider: Provider,
    opts: &BenchOptions,
    ledger: Arc<Ledger>,
    explicit_target: bool,
) -> BenchRow {
    provider.apply_model_override(opts.model.as_deref());
    let applied_profile = config::normalize_profile(opts.profile.as_deref())
        .filter(|pr| provider.profiles.contains_key(*pr))
        .map(str::to_string);
    let mut row = BenchRow {
        name: name.clone(),
        model: provider.model.clone(),
        diffusion: provider.diffusion,
        profile: applied_profile.clone(),
        ..Default::default()
    };

    if let Some((st, msg)) = cfg
        .provider_readiness_for(&name, explicit_target)
        .unready_status(&provider)
    {
        row.status = st.into();
        row.detail = Some(msg);
        return row;
    }

    provider.timeout_secs = provider.timeout_secs.or(Some(30));
    let mut client = Client::for_probe(
        name,
        provider,
        ledger,
        &opts.extra,
        applied_profile.as_deref(),
    )
    .with_shutdown(opts.shutdown.clone());
    client.verbose = opts.verbose;

    let messages = [Message::system(BENCH_SYSTEM), Message::user(BENCH_PROMPT)];
    let chat_opts = ChatOptions {
        max_tokens: Some(BENCH_MAX_TOKENS),
        temperature: Some(opts.temperature.unwrap_or(0.0)),
        ..Default::default()
    };
    let (mut latencies, mut tps_samples) = (Vec::new(), Vec::new());
    let (mut usage, mut any_truncated, mut all_quality) = (Usage::default(), false, true);
    for _ in 0..opts.runs {
        if let Some(signal) = crate::ops::shutdown_signal(opts.shutdown.as_ref()) {
            row.status = "error".into();
            row.detail = Some(crate::provider::ProviderError::Cancelled { signal }.to_string());
            break;
        }
        match client.chat(&messages, &chat_opts).await {
            Ok(c) => {
                let trunc = c.truncated();
                any_truncated |= trunc;
                all_quality &= check_quality(&c.text, trunc);
                latencies.push(c.latency_ms);
                if let Some(tps) = c.tokens_per_sec() {
                    tps_samples.push(tps);
                }
                usage.add(&c.usage);
            }
            Err(e) => {
                row.status = "error".into();
                row.detail = Some(e.to_string());
                break;
            }
        }
    }

    row.completed_runs = latencies.len() as u32;
    row.latency_ms = median_u64(&mut latencies);
    row.tokens_per_sec = (!tps_samples.is_empty())
        .then(|| tps_samples.iter().sum::<f64>() / tps_samples.len() as f64);
    row.cost_usd = usage.cost_usd;
    if row.completed_runs > 0 {
        row.prompt_tokens = Some(usage.prompt_tokens);
        row.completion_tokens = Some(usage.completion_tokens);
        row.truncated = Some(any_truncated);
        row.quality_ok = Some(all_quality);
    }
    if row.detail.is_none() {
        row.status = match (any_truncated, all_quality) {
            (true, _) => "truncated",
            (false, true) => "ok",
            (false, false) => "quality_failed",
        }
        .into();
    }
    row
}

/// Run the micro-benchmark concurrently against all selected providers.
pub async fn run_bench(cfg: &Config, opts: &BenchOptions) -> Result<BenchReport> {
    let explicit_target = matches!(opts.provider.as_deref(), Some(name) if name != "auto");
    let targets = cfg.select_providers(opts.provider.as_deref())?;
    if let Some(pr) = config::normalize_profile(opts.profile.as_deref()) {
        config::validate_profile(&targets, pr)?;
    }
    let ledger = Ledger::new(opts.max_cost.or(cfg.max_cost_usd));
    let providers = crate::ops::run_unordered_in_order(targets, opts.concurrency, |(n, p)| {
        probe_provider(cfg, n, p, opts, Arc::clone(&ledger), explicit_target)
    })
    .await;
    let (probed, passed, _) = summarize(&providers);
    Ok(BenchReport {
        ok: probed > 0 && passed == probed,
        runs: opts.runs,
        spent_usd: ledger.spent(),
        providers,
    })
}

/// Returns `(probed_count, passed_count, completed_count)`.
pub fn summarize(rows: &[BenchRow]) -> (usize, usize, usize) {
    rows.iter()
        .fold((0, 0, 0), |(p, ok, comp), r| match r.status.as_str() {
            "not_configured" | "missing_key" => (p, ok, comp),
            "ok" => (p + 1, ok + 1, comp + 1),
            "quality_failed" | "truncated" => (p + 1, ok, comp + 1),
            _ => (p + 1, ok, comp),
        })
}

/// Format a benchmark report as an aligned plain-text table.
pub fn format_table(report: &BenchReport) -> String {
    const H: [&str; 8] = [
        "PROVIDER", "MODEL", "STATUS", "LATENCY", "TOK/S", "COST", "QUALITY", "PROFILE",
    ];
    let rows: Vec<[String; 8]> = report
        .providers
        .iter()
        .map(|r| {
            let status = if report.runs > 1
                && r.status == "error"
                && r.completed_runs > 0
                && r.completed_runs < report.runs
            {
                format!("{} ({}/{})", r.status, r.completed_runs, report.runs)
            } else {
                r.status.clone()
            };
            [
                r.name.clone(),
                r.model.clone(),
                status,
                r.latency_ms.map_or("-".into(), |ms| format!("{ms}ms")),
                r.tokens_per_sec.map_or("-".into(), |t| format!("{t:.1}")),
                r.cost_usd.map_or("-".into(), |c| format!("${c:.4}")),
                r.quality_ok
                    .map_or("-", |ok| if ok { "pass" } else { "fail" })
                    .into(),
                r.profile.clone().unwrap_or_else(|| "-".into()),
            ]
        })
        .collect();
    let mut w = H.map(str::len);
    for row in &rows {
        for (width, cell) in w.iter_mut().zip(row) {
            *width = (*width).max(cell.len());
        }
    }
    let fmt = |cols: &[&str], detail: Option<&str>| {
        let mut s = cols
            .iter()
            .enumerate()
            .map(|(i, c)| match i + 1 < cols.len() || detail.is_some() {
                true => format!("{c:<width$}", width = w[i]),
                false => (*c).to_string(),
            })
            .collect::<Vec<_>>()
            .join("  ");
        if let Some(d) = detail {
            s.push_str(&format!("  {d}"));
        }
        format!("{s}\n")
    };
    let mut out = fmt(&H, None);
    for (row, r) in rows.iter().zip(&report.providers) {
        let cols: Vec<&str> = row.iter().map(String::as_str).collect();
        out.push_str(&fmt(&cols, r.detail.as_deref()));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_quality_validates_rename_truncation_and_empty_output() {
        let good = "```rust\npub fn sum_pair(a: i32, b: i32) -> i32 {\n    a + b\n}\n```";
        assert!(check_quality(good, false));
        assert!(!check_quality(good, true));

        let with_think = format!("<think>rename add</think>\n{good}");
        assert!(check_quality(&with_think, false));

        let unfenced = "pub fn sum_pair(a: i32, b: i32) -> i32 {\n    a + b\n}";
        assert!(check_quality(unfenced, false));

        let unchanged = "```rust\npub fn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n```";
        assert!(!check_quality(unchanged, false));
        assert!(!check_quality("", false));
        assert!(!check_quality("   \n  ", false));
        assert!(!check_quality("```rust\nfn sum_pair() {}\n```", false));
    }

    #[test]
    fn median_u64_handles_empty_odd_and_even() {
        assert_eq!(median_u64(&mut []), None);
        assert_eq!(median_u64(&mut [42]), Some(42));
        assert_eq!(median_u64(&mut [30, 10, 20]), Some(20));
        assert_eq!(median_u64(&mut [40, 10, 30, 20]), Some(25));
    }

    #[test]
    fn format_table_aligns_columns_and_includes_detail() {
        let ok_row = BenchRow {
            name: "local".into(),
            model: "llada".into(),
            diffusion: true,
            profile: Some("fast".into()),
            status: "ok".into(),
            completed_runs: 1,
            latency_ms: Some(42),
            tokens_per_sec: Some(500.0),
            prompt_tokens: Some(40),
            completion_tokens: Some(21),
            cost_usd: Some(0.0002),
            quality_ok: Some(true),
            truncated: Some(false),
            detail: None,
        };
        let missing = BenchRow {
            name: "zenmux".into(),
            model: "llada-2.1".into(),
            diffusion: true,
            status: "missing_key".into(),
            detail: Some("set $ZENMUX_API_KEY".into()),
            ..Default::default()
        };
        let report = BenchReport {
            ok: true,
            runs: 1,
            spent_usd: 0.0002,
            providers: vec![ok_row, missing],
        };
        let table = format_table(&report);
        let lines: Vec<&str> = table.lines().collect();
        assert_eq!(lines.len(), 3);
        assert!(lines[0].starts_with("PROVIDER"));
        assert!(lines[0].contains("MODEL"));
        let model_col = lines[0].find("MODEL").unwrap();
        let status_col = lines[0].find("STATUS").unwrap();
        assert!(model_col < status_col);
        assert_eq!(lines[1].find("llada"), Some(model_col));
        assert_eq!(lines[2].find("llada-2.1"), Some(model_col));
        assert!(lines[1].contains("42ms"));
        assert!(lines[1].contains("500.0"));
        assert!(lines[1].contains("$0.0002"));
        assert!(lines[1].contains("pass"));
        assert!(lines[1].contains("fast"));
        assert!(lines[2].contains("missing_key"));
        assert!(lines[2].contains("set $ZENMUX_API_KEY"));
    }

    #[test]
    fn format_table_shows_model_override_and_partial_run_error_status() {
        let partial_pass = BenchRow {
            name: "fast".into(),
            model: "custom/model-override".into(),
            diffusion: false,
            status: "error".into(),
            completed_runs: 1,
            latency_ms: Some(25),
            tokens_per_sec: Some(120.0),
            prompt_tokens: Some(100),
            completion_tokens: Some(50),
            cost_usd: Some(0.0002),
            quality_ok: Some(true),
            truncated: Some(false),
            detail: Some("spend limit exceeded".into()),
            ..Default::default()
        };
        let partial_fail = BenchRow {
            name: "badq".into(),
            model: "other-model".into(),
            diffusion: false,
            status: "error".into(),
            completed_runs: 2,
            latency_ms: Some(30),
            quality_ok: Some(false),
            detail: Some("HTTP 500".into()),
            ..Default::default()
        };
        let zero_completed = BenchRow {
            name: "down".into(),
            model: "down-model".into(),
            diffusion: false,
            status: "error".into(),
            completed_runs: 0,
            detail: Some("connection refused".into()),
            ..Default::default()
        };
        let report = BenchReport {
            ok: false,
            runs: 3,
            spent_usd: 0.0002,
            providers: vec![partial_pass, partial_fail, zero_completed],
        };
        let table = format_table(&report);
        let lines: Vec<&str> = table.lines().collect();
        assert_eq!(lines.len(), 4);
        assert!(lines[1].contains("custom/model-override"));
        assert!(lines[1].contains("error (1/3)"));
        assert!(lines[1].contains("pass"));
        assert!(lines[1].contains("spend limit exceeded"));
        assert!(lines[2].contains("other-model"));
        assert!(lines[2].contains("error (2/3)"));
        assert!(lines[2].contains("fail"));
        assert!(lines[2].contains("HTTP 500"));
        assert!(lines[3].contains("down-model"));
        assert!(!lines[3].contains("error (0/3)"));
        assert!(lines[3].contains("connection refused"));
    }

    #[tokio::test]
    async fn run_bench_cancels_inflight_and_skips_remaining_runs_on_shutdown() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::time::{Duration, Instant};
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_bg = Arc::clone(&hits);
        let (second_seen_tx, second_seen_rx) = tokio::sync::oneshot::channel();
        tokio::spawn(async move {
            let mut second_tx = Some(second_seen_tx);
            for attempt in 1..=3 {
                let Ok((mut sock, _)) = listener.accept().await else {
                    break;
                };
                hits_bg.fetch_add(1, Ordering::SeqCst);
                let mut buf = [0u8; 4096];
                let _ = sock.read(&mut buf).await;
                if attempt == 1 {
                    let body = serde_json::json!({
                        "choices": [{
                            "message": {
                                "content": "```rust\npub fn sum_pair(a: i32, b: i32) -> i32 {\n    a + b\n}\n```"
                            },
                            "finish_reason": "stop"
                        }],
                        "usage": {"prompt_tokens": 10, "completion_tokens": 10}
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        body.len(),
                        body
                    );
                    let _ = sock.write_all(resp.as_bytes()).await;
                    let _ = sock.shutdown().await;
                } else {
                    if let Some(tx) = second_tx.take() {
                        let _ = tx.send(());
                    }
                    tokio::time::sleep(Duration::from_secs(30)).await;
                    let _ = sock.shutdown().await;
                }
            }
        });

        let cfg_toml = format!(
            "default = \"local\"\n\n[providers.local]\nbase_url = \"http://{addr}/v1\"\nmodel = \"test-model\"\ndiffusion = false\ntimeout_secs = 30\n"
        );
        let cfg = Config::from_file(toml::from_str(&cfg_toml).unwrap(), Vec::new()).unwrap();

        let (tx, rx) = tokio::sync::watch::channel(None);
        let opts = BenchOptions {
            provider: Some("local".into()),
            model: None,
            profile: None,
            extra: serde_json::Map::new(),
            temperature: Some(0.0),
            max_cost: None,
            runs: 3,
            verbose: false,
            concurrency: 1,
            shutdown: Some(rx),
        };

        let fire = tokio::spawn(async move {
            second_seen_rx.await.unwrap();
            let _ = tx.send(Some(143u8));
        });

        let started = Instant::now();
        let report = tokio::time::timeout(Duration::from_secs(2), run_bench(&cfg, &opts))
            .await
            .expect("run_bench should cancel promptly on shutdown")
            .unwrap();
        fire.await.unwrap();

        assert!(
            started.elapsed() < Duration::from_secs(1),
            "run_bench took {:?} to cancel",
            started.elapsed()
        );
        assert_eq!(hits.load(Ordering::SeqCst), 2, "third run must be skipped");
        assert!(!report.ok);
        assert_eq!(report.providers.len(), 1);
        assert_eq!(report.providers[0].completed_runs, 1);
        assert_eq!(report.providers[0].status, "error");
        assert!(report.providers[0]
            .detail
            .as_deref()
            .is_some_and(|d| d.contains("SIGTERM")));
    }
}
