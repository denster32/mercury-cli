//! Bounded Tokio `JoinSet` worker pool and in-order completion buffer shared by
//! `ops` and `batch`.

use std::collections::{BTreeMap, HashMap};
use std::future::Future;

use tokio::task::{Id, JoinError, JoinSet};

/// Executes an indexed sequence of async jobs on a multi-threaded Tokio
/// `JoinSet` with at most `concurrency` active tasks at a time.
///
/// Completions are yielded as `(index, Result<T, JoinError>)` as soon as each
/// task finishes, preventing slow earlier jobs from stalling worker slots.
pub(crate) struct WorkerPool<I, F, T> {
    iter: std::iter::Enumerate<I>,
    make_fut: F,
    concurrency: usize,
    set: JoinSet<T>,
    in_flight: HashMap<Id, usize>,
}

impl<Item, I, F, Fut, T> WorkerPool<I, F, T>
where
    I: Iterator<Item = Item>,
    F: FnMut(usize, Item) -> Fut,
    Fut: Future<Output = T> + Send + 'static,
    T: Send + 'static,
{
    pub(crate) fn new(
        items: impl IntoIterator<IntoIter = I>,
        concurrency: usize,
        make_fut: F,
    ) -> Self {
        Self {
            iter: items.into_iter().enumerate(),
            make_fut,
            concurrency: concurrency.max(1),
            set: JoinSet::new(),
            in_flight: HashMap::new(),
        }
    }

    fn fill(&mut self) {
        while self.set.len() < self.concurrency {
            let Some((idx, item)) = self.iter.next() else {
                break;
            };
            let handle = self.set.spawn((self.make_fut)(idx, item));
            self.in_flight.insert(handle.id(), idx);
        }
    }

    /// Wait for the next task to complete and immediately backfill the vacated
    /// worker slot so concurrency stays saturated while the caller handles the
    /// completion.
    pub(crate) async fn next(&mut self) -> Option<(usize, Result<T, JoinError>)> {
        self.fill();
        let outcome = self.set.join_next_with_id().await?;
        let result = match outcome {
            Ok((id, value)) => {
                let idx = self
                    .in_flight
                    .remove(&id)
                    .expect("completed task id must be tracked");
                (idx, Ok(value))
            }
            Err(err) => {
                let idx = self
                    .in_flight
                    .remove(&err.id())
                    .expect("failed task id must be tracked");
                (idx, Err(err))
            }
        };
        self.fill();
        Some(result)
    }
}

/// Buffers out-of-order `(index, T)` completions and yields contiguous ready
/// prefixes starting from index `0`.
pub(crate) struct OrderedBuffer<T> {
    next_idx: usize,
    ready: BTreeMap<usize, T>,
}

impl<T> OrderedBuffer<T> {
    pub(crate) fn new() -> Self {
        Self {
            next_idx: 0,
            ready: BTreeMap::new(),
        }
    }

    /// Insert a completed item at `idx` and invoke `emit` for every contiguous
    /// ready item starting at `next_idx`.
    pub(crate) fn push_and_drain(&mut self, idx: usize, value: T, mut emit: impl FnMut(T)) {
        if idx == self.next_idx {
            emit(value);
            self.next_idx += 1;
            while let Some(next_val) = self.ready.remove(&self.next_idx) {
                emit(next_val);
                self.next_idx += 1;
            }
        } else {
            self.ready.insert(idx, value);
        }
    }
}

/// Format a Tokio `JoinError` (panic or cancellation) for per-job error reports.
pub(crate) fn format_join_error(err: &JoinError) -> String {
    if err.is_panic() {
        format!("worker task panicked: {err}")
    } else if err.is_cancelled() {
        "worker task cancelled".to_string()
    } else {
        format!("worker task failed: {err}")
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use super::*;

    #[tokio::test]
    async fn enforces_concurrency_bound_and_handles_zero() {
        let active = Arc::new(AtomicUsize::new(0));
        let max_seen = Arc::new(AtomicUsize::new(0));
        let mut pool = WorkerPool::new(0..12usize, 3, {
            let active = active.clone();
            let max_seen = max_seen.clone();
            move |idx, _| {
                let active = active.clone();
                let max_seen = max_seen.clone();
                async move {
                    let cur = active.fetch_add(1, Ordering::SeqCst) + 1;
                    max_seen.fetch_max(cur, Ordering::SeqCst);
                    tokio::time::sleep(Duration::from_millis(15)).await;
                    active.fetch_sub(1, Ordering::SeqCst);
                    idx * 2
                }
            }
        });

        let mut results = vec![None; 12];
        while let Some((idx, res)) = pool.next().await {
            results[idx] = Some(res.unwrap());
        }
        assert!(max_seen.load(Ordering::SeqCst) <= 3);
        assert!(max_seen.load(Ordering::SeqCst) >= 2);
        let expected: Vec<Option<usize>> = (0..12).map(|i| Some(i * 2)).collect();
        assert_eq!(results, expected);

        // Concurrency 0 clamps to 1 and does not deadlock.
        let mut zero_pool = WorkerPool::new(0..3usize, 0, |idx, _| async move { idx });
        let mut count = 0;
        while let Some((idx, res)) = zero_pool.next().await {
            assert_eq!(res.unwrap(), idx);
            count += 1;
        }
        assert_eq!(count, 3);
    }

    #[tokio::test]
    async fn straggler_does_not_stall_other_workers() {
        let started = Instant::now();
        let mut pool = WorkerPool::new(0..10usize, 4, |idx, _| async move {
            let delay = if idx == 0 { 180 } else { 15 };
            tokio::time::sleep(Duration::from_millis(delay)).await;
            idx
        });

        let mut completion_order = Vec::new();
        while let Some((idx, res)) = pool.next().await {
            completion_order.push(res.unwrap());
            assert_eq!(completion_order.last().copied(), Some(idx));
        }
        let elapsed = started.elapsed();
        assert_eq!(completion_order.len(), 10);
        // Fast jobs behind idx=0 must finish before the 180ms straggler.
        assert_eq!(completion_order.last().copied(), Some(0));
        assert!(
            elapsed < Duration::from_millis(280),
            "expected near 180ms floor, took {elapsed:?}"
        );
    }

    #[tokio::test]
    async fn converts_panicked_task_without_aborting_others() {
        let mut pool = WorkerPool::new(0..5usize, 3, |idx, _| async move {
            if idx == 2 {
                panic!("boom at 2");
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
            idx
        });

        let mut ok_indices = Vec::new();
        let mut panicked = Vec::new();
        while let Some((idx, res)) = pool.next().await {
            match res {
                Ok(v) => {
                    assert_eq!(v, idx);
                    ok_indices.push(idx);
                }
                Err(err) => {
                    assert!(err.is_panic());
                    panicked.push((idx, format_join_error(&err)));
                }
            }
        }
        ok_indices.sort();
        assert_eq!(ok_indices, vec![0, 1, 3, 4]);
        assert_eq!(panicked.len(), 1);
        assert_eq!(panicked[0].0, 2);
        assert!(panicked[0].1.contains("boom at 2"));
    }

    #[test]
    fn ordered_buffer_drains_contiguous_prefixes() {
        let mut buf = OrderedBuffer::new();
        let mut emitted = Vec::new();

        buf.push_and_drain(1, "one", |v| emitted.push(v));
        buf.push_and_drain(3, "three", |v| emitted.push(v));
        assert!(emitted.is_empty());

        buf.push_and_drain(0, "zero", |v| emitted.push(v));
        assert_eq!(emitted, vec!["zero", "one"]);

        buf.push_and_drain(2, "two", |v| emitted.push(v));
        assert_eq!(emitted, vec!["zero", "one", "two", "three"]);
    }
}
