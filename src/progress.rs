//! Zero-dependency TTY stderr progress line and shared progress callback.

use std::fmt;
use std::io::{self, Write};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Structured progress event emitted by long-running operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProgressEvent {
    /// Counted progress for a batch of items (files, jobs, providers).
    Progress {
        phase: &'static str,
        done: usize,
        total: usize,
        unit: &'static str,
    },
    /// Heartbeat for an indeterminate phase such as `--verify`.
    Phase {
        phase: &'static str,
        elapsed: Duration,
    },
}

/// Optional shared callback invoked on progress updates.
#[derive(Clone)]
pub struct ProgressSink(Arc<dyn Fn(ProgressEvent) + Send + Sync>);

impl ProgressSink {
    pub fn new(f: impl Fn(ProgressEvent) + Send + Sync + 'static) -> Self {
        Self(Arc::new(f))
    }

    pub fn emit(&self, event: ProgressEvent) {
        (self.0)(event);
    }
}

impl fmt::Debug for ProgressSink {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("ProgressSink(..)")
    }
}

/// Shared atomic counter that emits `0/total` on start and increments on each completion.
pub struct ProgressCounter {
    sink: Option<ProgressSink>,
    phase: &'static str,
    total: usize,
    unit: &'static str,
    done: AtomicUsize,
}

impl ProgressCounter {
    pub fn start(
        sink: Option<ProgressSink>,
        phase: &'static str,
        total: usize,
        unit: &'static str,
    ) -> Self {
        if let Some(s) = &sink {
            if total > 0 {
                s.emit(ProgressEvent::Progress {
                    phase,
                    done: 0,
                    total,
                    unit,
                });
            }
        }
        Self {
            sink,
            phase,
            total,
            unit,
            done: AtomicUsize::new(0),
        }
    }

    pub fn inc(&self) {
        if let Some(s) = &self.sink {
            let done = self.done.fetch_add(1, Ordering::Relaxed) + 1;
            s.emit(ProgressEvent::Progress {
                phase: self.phase,
                done,
                total: self.total,
                unit: self.unit,
            });
        }
    }
}

/// Enable live progress only on an interactive TTY stderr when `--quiet`,
/// `--json`, and `--verbose` are all inactive.
pub fn should_enable(stderr_is_tty: bool, quiet: bool, json: bool, verbose: bool) -> bool {
    stderr_is_tty && !quiet && !json && !verbose
}

/// Format a progress event as plain ASCII (no ANSI color codes).
pub fn format_event(event: &ProgressEvent, elapsed: Duration) -> String {
    match *event {
        ProgressEvent::Progress {
            phase,
            done,
            total,
            unit,
        } => {
            let label = if total == 1 {
                unit.strip_suffix('s').unwrap_or(unit)
            } else {
                unit
            };
            format!(
                "mercury: {phase} {done}/{total} {label} ({:.1}s)",
                elapsed.as_secs_f64()
            )
        }
        ProgressEvent::Phase { phase, elapsed } => {
            format!("mercury: {phase} ({:.1}s)", elapsed.as_secs_f64())
        }
    }
}

struct Inner {
    writer: Box<dyn Write + Send>,
    started: Instant,
    active: bool,
}

/// Single-line ANSI carriage-return status line on stderr (or a custom writer).
///
/// Clearing is idempotent and also runs on [`Drop`] so early error returns
/// never leave a stale status line behind.
pub struct ProgressLine {
    inner: Option<Arc<Mutex<Inner>>>,
}

impl ProgressLine {
    /// Create a stderr progress line that is active only when `enabled` is true.
    pub fn stderr(enabled: bool) -> Self {
        Self::with_writer(enabled, Box::new(io::stderr()))
    }

    /// Create a progress line backed by an arbitrary writer (useful for tests).
    pub fn with_writer(enabled: bool, writer: Box<dyn Write + Send>) -> Self {
        let inner = enabled.then(|| {
            Arc::new(Mutex::new(Inner {
                writer,
                started: Instant::now(),
                active: false,
            }))
        });
        Self { inner }
    }

    /// Returns a [`ProgressSink`] when enabled, or `None` when disabled.
    pub fn sink(&self) -> Option<ProgressSink> {
        let inner = Arc::clone(self.inner.as_ref()?);
        Some(ProgressSink::new(move |event| {
            render_event(&inner, &event);
        }))
    }

    /// Emit a progress event directly if enabled.
    pub fn emit(&self, event: ProgressEvent) {
        if let Some(inner) = &self.inner {
            render_event(inner, &event);
        }
    }

    /// Clear the active progress line if anything is currently displayed.
    pub fn clear(&self) {
        if let Some(inner) = &self.inner {
            if let Ok(mut state) = inner.lock() {
                if state.active {
                    let _ = state.writer.write_all(b"\r\x1b[K");
                    let _ = state.writer.flush();
                    state.active = false;
                }
            }
        }
    }
}

impl Drop for ProgressLine {
    fn drop(&mut self) {
        self.clear();
    }
}

fn render_event(inner: &Mutex<Inner>, event: &ProgressEvent) {
    if let Ok(mut state) = inner.lock() {
        let line = format_event(event, state.started.elapsed());
        let _ = write!(state.writer, "\r{line}\x1b[K");
        let _ = state.writer.flush();
        state.active = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Clone, Default)]
    struct SharedBuf(Arc<Mutex<Vec<u8>>>);

    impl SharedBuf {
        fn as_string(&self) -> String {
            String::from_utf8_lossy(&self.0.lock().unwrap()).into_owned()
        }
    }

    impl Write for SharedBuf {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn should_enable_gates_on_tty_and_flags() {
        assert!(should_enable(true, false, false, false));
        assert!(!should_enable(false, false, false, false));
        assert!(!should_enable(true, true, false, false));
        assert!(!should_enable(true, false, true, false));
        assert!(!should_enable(true, false, false, true));
        assert!(!should_enable(false, true, true, true));
    }

    #[test]
    fn format_event_uses_plain_ascii_and_singular_plural() {
        let one = format_event(
            &ProgressEvent::Progress {
                phase: "editing",
                done: 1,
                total: 1,
                unit: "files",
            },
            Duration::from_millis(1250),
        );
        assert_eq!(one, "mercury: editing 1/1 file (1.2s)");

        let many = format_event(
            &ProgressEvent::Progress {
                phase: "probing",
                done: 2,
                total: 3,
                unit: "providers",
            },
            Duration::from_millis(1800),
        );
        assert_eq!(many, "mercury: probing 2/3 providers (1.8s)");

        let verify = format_event(
            &ProgressEvent::Phase {
                phase: "verifying",
                elapsed: Duration::from_secs(12),
            },
            Duration::from_secs(99),
        );
        assert_eq!(verify, "mercury: verifying (12.0s)");
        // Plain ASCII only: no ANSI SGR color sequences.
        assert!(!many.contains('\x1b'));
        assert!(!verify.contains('\x1b'));
    }

    #[test]
    fn progress_line_renders_updates_and_clears_idempotently() {
        let buf = SharedBuf::default();
        let line = ProgressLine::with_writer(true, Box::new(buf.clone()));
        let sink = line.sink().expect("enabled progress returns sink");
        sink.emit(ProgressEvent::Progress {
            phase: "editing",
            done: 1,
            total: 3,
            unit: "files",
        });
        line.clear();
        let after_first_clear = buf.as_string();
        assert!(after_first_clear.contains("\rmercury: editing 1/3 files ("));
        assert!(after_first_clear.ends_with("\r\x1b[K"));
        // Second clear and drop are no-ops.
        line.clear();
        drop(line);
        assert_eq!(buf.as_string(), after_first_clear);
    }

    #[test]
    fn progress_line_clears_on_drop_and_is_silent_when_disabled() {
        let buf = SharedBuf::default();
        {
            let line = ProgressLine::with_writer(true, Box::new(buf.clone()));
            line.emit(ProgressEvent::Phase {
                phase: "verifying",
                elapsed: Duration::from_millis(500),
            });
        }
        let rendered = buf.as_string();
        assert!(rendered.contains("\rmercury: verifying (0.5s)\x1b[K"));
        assert!(rendered.ends_with("\r\x1b[K"));

        let disabled_buf = SharedBuf::default();
        let disabled = ProgressLine::with_writer(false, Box::new(disabled_buf.clone()));
        assert!(disabled.sink().is_none());
        disabled.emit(ProgressEvent::Progress {
            phase: "editing",
            done: 1,
            total: 2,
            unit: "files",
        });
        disabled.clear();
        drop(disabled);
        assert!(disabled_buf.as_string().is_empty());
    }
}
