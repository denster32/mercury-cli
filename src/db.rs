//! SQLite thermal database — schema, CRUD operations, async writer actor, and shared types.
//!
//! This module owns the thermal schema (5 tables) and all public structs
//! that other modules import. SQLite ownership lives on a dedicated OS writer
//! thread that configures WAL mode for on-disk databases, coalesces queued
//! write commands into micro-batched transactions, and preserves strict
//! read-after-write ordering via a bounded FIFO command channel.

use chrono::Utc;
use rusqlite::{params, Connection, Result as SqlResult};
use serde::Serialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc as std_mpsc;
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Duration;
use thiserror::Error;
use tokio::sync::{mpsc, oneshot};

/// Default bounded capacity of the writer actor command channel.
pub const DEFAULT_CHANNEL_CAPACITY: usize = 1024;

/// Default maximum number of queued write commands coalesced into a single SQLite transaction.
pub const DEFAULT_MAX_BATCH_SIZE: usize = 128;

// ---------------------------------------------------------------------------
// Error types
// ---------------------------------------------------------------------------

/// Errors originating from the thermal database layer.
#[derive(Error, Debug)]
pub enum DbError {
    #[error("database error: {0}")]
    Sqlite(#[from] rusqlite::Error),

    #[error("thermal score {score} out of range [0.0, 1.0] for {file}:{line}")]
    ScoreOutOfRange { score: f64, file: String, line: u32 },

    #[error("cool zone lock conflict: {file} is locked by agent {locked_by}")]
    LockConflict { file: String, locked_by: String },

    #[error("database writer actor error: {0}")]
    Actor(String),
}

// ---------------------------------------------------------------------------
// Shared types
// ---------------------------------------------------------------------------

/// A single thermal score entry for a code region.
#[derive(Debug, Clone, Serialize)]
pub struct ThermalScore {
    pub id: i64,
    pub file_path: String,
    pub line_start: u32,
    pub line_end: u32,
    pub score: f64,
    pub score_type: String,
    pub source_command: String,
    pub source_agent_id: String,
    pub created_at: String,
    pub decay_factor: f64,
}

/// Input payload for upserting a thermal score entry.
#[derive(Debug, Clone)]
pub struct ThermalScoreUpsert {
    pub file_path: String,
    pub line_start: u32,
    pub line_end: u32,
    pub score: f64,
    pub score_type: String,
    pub source_command: String,
    pub source_agent_id: String,
}

/// Aggregated project-level thermal view per file.
#[derive(Debug, Clone, Serialize)]
pub struct ThermalAggregate {
    pub file_path: String,
    pub composite_score: f64,
    pub max_score: f64,
    pub agent_density: i32,
    pub last_updated: String,
    pub is_locked: bool,
}

/// Input payload for upserting a file-level thermal aggregate.
#[derive(Debug, Clone)]
pub struct AggregateUpsert {
    pub file_path: String,
    pub composite_score: f64,
    pub max_score: f64,
    pub agent_density: i32,
}

/// A single agent execution log entry.
#[derive(Debug, Clone, Serialize)]
pub struct AgentLogEntry {
    pub id: i64,
    pub agent_id: String,
    pub command: String,
    pub file_path: String,
    pub status: String,
    pub micro_heatmap: Option<String>,
    pub started_at: String,
    pub completed_at: Option<String>,
    pub tokens_used: i64,
    pub cost_usd: f64,
}

/// Global swarm state snapshot.
#[derive(Debug, Clone, Serialize)]
pub struct SwarmState {
    pub id: i64,
    pub total_agents_spawned: i64,
    pub active_agents: i64,
    pub total_tokens_used: i64,
    pub total_cost_usd: f64,
    pub global_temperature: f64,
    pub iteration_count: i64,
    pub started_at: String,
}

/// A cool-zone lock record.
#[derive(Debug, Clone, Serialize)]
pub struct CoolLock {
    pub file_path: String,
    pub line_start: u32,
    pub line_end: u32,
    pub locked_hash: String,
    pub locked_at: String,
    pub locked_by_agent: String,
}

/// Snapshot of writer actor transaction coalescing metrics.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WriterStats {
    pub transactions_committed: u64,
    pub write_commands_executed: u64,
}

#[derive(Default)]
struct WriterMetrics {
    transactions_committed: AtomicU64,
    write_commands_executed: AtomicU64,
}

impl WriterMetrics {
    fn snapshot(&self) -> WriterStats {
        WriterStats {
            transactions_committed: self.transactions_committed.load(Ordering::Relaxed),
            write_commands_executed: self.write_commands_executed.load(Ordering::Relaxed),
        }
    }
}

// ---------------------------------------------------------------------------
// Actor protocol
// ---------------------------------------------------------------------------

enum Reply<T> {
    Async(oneshot::Sender<Result<T, DbError>>),
    Sync(std_mpsc::SyncSender<Result<T, DbError>>),
    None,
}

impl<T> Reply<T> {
    fn send(self, value: Result<T, DbError>) {
        match self {
            Reply::Async(tx) => {
                let _ = tx.send(value);
            }
            Reply::Sync(tx) => {
                let _ = tx.send(value);
            }
            Reply::None => {}
        }
    }

    fn is_none(&self) -> bool {
        matches!(self, Reply::None)
    }
}

enum PendingReply {
    Unit(Reply<()>),
    RowId(Reply<i64>, i64),
}

impl PendingReply {
    fn send_ok(self) {
        match self {
            PendingReply::Unit(reply) => reply.send(Ok(())),
            PendingReply::RowId(reply, id) => reply.send(Ok(id)),
        }
    }

    fn send_err(self, message: &str) {
        match self {
            PendingReply::Unit(reply) => reply.send(Err(DbError::Actor(message.to_string()))),
            PendingReply::RowId(reply, _) => reply.send(Err(DbError::Actor(message.to_string()))),
        }
    }
}

enum DbTarget {
    OnDisk(PathBuf),
    InMemory,
}

enum DbCommand {
    // Writes (coalesced into micro-batched transactions)
    UpsertThermalScore {
        entry: ThermalScoreUpsert,
        reply: Reply<()>,
    },
    UpsertThermalScoresBatch {
        entries: Vec<ThermalScoreUpsert>,
        reply: Reply<()>,
    },
    UpdateDecayFactor {
        id: i64,
        new_decay: f64,
        reply: Reply<()>,
    },
    ApplyDecayMultiplier {
        multiplier: f64,
        reply: Reply<()>,
    },
    UpsertAggregate {
        entry: AggregateUpsert,
        reply: Reply<()>,
    },
    UpsertAggregatesBatch {
        entries: Vec<AggregateUpsert>,
        reply: Reply<()>,
    },
    LockAggregate {
        file_path: String,
        reply: Reply<()>,
    },
    UnlockAggregate {
        file_path: String,
        reply: Reply<()>,
    },
    IncrementDensity {
        file_path: String,
        reply: Reply<()>,
    },
    DecrementDensity {
        file_path: String,
        reply: Reply<()>,
    },
    LogAgentSpawn {
        agent_id: String,
        command: String,
        file_path: String,
        reply: Reply<i64>,
    },
    UpdateAgentStatus {
        log_id: i64,
        status: String,
        tokens_used: i64,
        cost_usd: f64,
        micro_heatmap: Option<String>,
        completed_at: Option<String>,
        reply: Reply<()>,
    },
    InitSwarm {
        reply: Reply<i64>,
    },
    UpdateSwarmState {
        swarm_id: i64,
        agents_spawned: i64,
        active: i64,
        tokens: i64,
        cost: f64,
        temperature: f64,
        iteration: i64,
        reply: Reply<()>,
    },
    AddCost {
        swarm_id: i64,
        tokens: i64,
        cost: f64,
        reply: Reply<()>,
    },
    InsertCoolLock {
        file_path: String,
        line_start: u32,
        line_end: u32,
        locked_hash: String,
        locked_by_agent: String,
        reply: Reply<()>,
    },
    RemoveCoolLock {
        file_path: String,
        line_start: u32,
        line_end: u32,
        reply: Reply<()>,
    },

    // Reads (strictly ordered after all prior writes)
    GetScoresForFile {
        file_path: String,
        reply: Reply<Vec<ThermalScore>>,
    },
    GetAllScores {
        reply: Reply<Vec<ThermalScore>>,
    },
    GetAllAggregates {
        reply: Reply<Vec<ThermalAggregate>>,
    },
    GetAggregate {
        file_path: String,
        reply: Reply<Option<ThermalAggregate>>,
    },
    GetAgentLogs {
        reply: Reply<Vec<AgentLogEntry>>,
    },
    GetActiveAgents {
        reply: Reply<Vec<AgentLogEntry>>,
    },
    AgentDensityAt {
        file_path: String,
        reply: Reply<i32>,
    },
    GetAllAgentDensities {
        reply: Reply<HashMap<String, i32>>,
    },
    GetSwarmState {
        reply: Reply<Option<SwarmState>>,
    },
    IsLocked {
        file_path: String,
        line_start: u32,
        line_end: u32,
        reply: Reply<bool>,
    },
    IsFileLocked {
        file_path: String,
        reply: Reply<bool>,
    },
    GetAllLocks {
        reply: Reply<Vec<CoolLock>>,
    },
    ZonesAbove {
        threshold: f64,
        reply: Reply<Vec<ThermalAggregate>>,
    },
    ZonesBelow {
        threshold: f64,
        reply: Reply<Vec<ThermalAggregate>>,
    },
    TotalCost {
        reply: Reply<f64>,
    },

    // Barriers and lifecycle
    Flush {
        reply: Reply<()>,
    },
    Shutdown {
        reply: Reply<()>,
    },

    #[cfg(test)]
    QueryPragmas {
        reply: Reply<(String, i64, i64)>,
    },
}

impl DbCommand {
    fn is_write(&self) -> bool {
        matches!(
            self,
            DbCommand::UpsertThermalScore { .. }
                | DbCommand::UpsertThermalScoresBatch { .. }
                | DbCommand::UpdateDecayFactor { .. }
                | DbCommand::ApplyDecayMultiplier { .. }
                | DbCommand::UpsertAggregate { .. }
                | DbCommand::UpsertAggregatesBatch { .. }
                | DbCommand::LockAggregate { .. }
                | DbCommand::UnlockAggregate { .. }
                | DbCommand::IncrementDensity { .. }
                | DbCommand::DecrementDensity { .. }
                | DbCommand::LogAgentSpawn { .. }
                | DbCommand::UpdateAgentStatus { .. }
                | DbCommand::InitSwarm { .. }
                | DbCommand::UpdateSwarmState { .. }
                | DbCommand::AddCost { .. }
                | DbCommand::InsertCoolLock { .. }
                | DbCommand::RemoveCoolLock { .. }
        )
    }
}

// ---------------------------------------------------------------------------
// Database handle
// ---------------------------------------------------------------------------

/// Handle communicating with a dedicated SQLite writer actor thread.
pub struct ThermalDb {
    tx: Option<mpsc::Sender<DbCommand>>,
    worker: Mutex<Option<JoinHandle<()>>>,
    metrics: Arc<WriterMetrics>,
}

impl ThermalDb {
    /// Open (or create) the thermal database at the given path on a dedicated writer thread.
    pub fn open(path: &Path) -> Result<Self, DbError> {
        Self::spawn_actor(
            DbTarget::OnDisk(path.to_path_buf()),
            DEFAULT_CHANNEL_CAPACITY,
            DEFAULT_MAX_BATCH_SIZE,
        )
    }

    /// Create an in-memory database (useful for tests) on a dedicated writer thread.
    pub fn in_memory() -> Result<Self, DbError> {
        Self::spawn_actor(
            DbTarget::InMemory,
            DEFAULT_CHANNEL_CAPACITY,
            DEFAULT_MAX_BATCH_SIZE,
        )
    }

    fn spawn_actor(
        target: DbTarget,
        channel_capacity: usize,
        max_batch_size: usize,
    ) -> Result<Self, DbError> {
        let capacity = channel_capacity.max(1);
        let max_batch = max_batch_size.max(1);
        let (tx, rx) = mpsc::channel(capacity);
        let (init_tx, init_rx) = std_mpsc::sync_channel::<Result<(), DbError>>(1);
        let metrics = Arc::new(WriterMetrics::default());
        let worker_metrics = Arc::clone(&metrics);

        let handle = thread::Builder::new()
            .name("mercury-sqlite-writer".to_string())
            .spawn(move || {
                let conn = match open_connection(target) {
                    Ok(conn) => {
                        let _ = init_tx.send(Ok(()));
                        conn
                    }
                    Err(err) => {
                        let _ = init_tx.send(Err(err));
                        return;
                    }
                };
                run_writer_loop(conn, rx, max_batch, worker_metrics);
            })
            .map_err(|err| DbError::Actor(format!("failed to spawn writer thread: {err}")))?;

        match init_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                tx: Some(tx),
                worker: Mutex::new(Some(handle)),
                metrics,
            }),
            Ok(Err(err)) => {
                let _ = handle.join();
                Err(err)
            }
            Err(_) => {
                let _ = handle.join();
                Err(DbError::Actor(
                    "writer thread terminated during initialization".to_string(),
                ))
            }
        }
    }

    /// Snapshot of writer actor transaction coalescing metrics.
    pub fn writer_stats(&self) -> WriterStats {
        self.metrics.snapshot()
    }

    fn sender(&self) -> Result<&mpsc::Sender<DbCommand>, DbError> {
        self.tx
            .as_ref()
            .ok_or_else(|| DbError::Actor("database writer actor has shut down".to_string()))
    }

    fn send_sync_cmd(&self, mut cmd: DbCommand) -> Result<(), DbError> {
        let tx = self.sender()?;
        loop {
            match tx.try_send(cmd) {
                Ok(()) => return Ok(()),
                Err(mpsc::error::TrySendError::Closed(_)) => {
                    return Err(DbError::Actor(
                        "database writer actor channel closed".to_string(),
                    ));
                }
                Err(mpsc::error::TrySendError::Full(returned)) => {
                    cmd = returned;
                    if tokio::runtime::Handle::try_current().is_err() {
                        return tx.blocking_send(cmd).map_err(|_| {
                            DbError::Actor("database writer actor channel closed".to_string())
                        });
                    }
                    // The writer runs on an independent OS thread, so yielding briefly
                    // avoids panicking on current_thread Tokio runtimes while still
                    // applying backpressure until space opens in the bounded channel.
                    thread::sleep(Duration::from_micros(50));
                }
            }
        }
    }

    fn request_sync<T>(&self, make_cmd: impl FnOnce(Reply<T>) -> DbCommand) -> Result<T, DbError> {
        let (reply_tx, reply_rx) = std_mpsc::sync_channel(1);
        self.send_sync_cmd(make_cmd(Reply::Sync(reply_tx)))?;
        reply_rx.recv().map_err(|_| {
            DbError::Actor("database writer actor dropped response channel".to_string())
        })?
    }

    async fn request_async<T>(
        &self,
        make_cmd: impl FnOnce(Reply<T>) -> DbCommand,
    ) -> Result<T, DbError> {
        let tx = self.sender()?;
        let (reply_tx, reply_rx) = oneshot::channel();
        tx.send(make_cmd(Reply::Async(reply_tx)))
            .await
            .map_err(|_| DbError::Actor("database writer actor channel closed".to_string()))?;
        reply_rx.await.map_err(|_| {
            DbError::Actor("database writer actor dropped response channel".to_string())
        })?
    }

    async fn enqueue_async(&self, cmd: DbCommand) -> Result<(), DbError> {
        let tx = self.sender()?;
        tx.send(cmd)
            .await
            .map_err(|_| DbError::Actor("database writer actor channel closed".to_string()))
    }

    /// Flush all prior queued writes synchronously and surface any background write error.
    pub fn flush(&self) -> Result<(), DbError> {
        self.request_sync(|reply| DbCommand::Flush { reply })
    }

    /// Flush all prior queued writes asynchronously and surface any background write error.
    pub async fn flush_async(&self) -> Result<(), DbError> {
        self.request_async(|reply| DbCommand::Flush { reply }).await
    }

    /// Flush all pending writes, stop the writer thread, and join it asynchronously.
    pub async fn shutdown(mut self) -> Result<(), DbError> {
        let flush_result = if self.tx.is_some() {
            self.request_async(|reply| DbCommand::Shutdown { reply })
                .await
        } else {
            Ok(())
        };
        self.tx.take();
        let handle = self.worker.lock().ok().and_then(|mut guard| guard.take());
        if let Some(handle) = handle {
            tokio::task::spawn_blocking(move || handle.join())
                .await
                .map_err(|err| DbError::Actor(format!("failed to join writer task: {err}")))?
                .map_err(|_| DbError::Actor("database writer thread panicked".to_string()))?;
        }
        flush_result
    }

    /// Flush all pending writes, stop the writer thread, and join it synchronously.
    pub fn shutdown_sync(mut self) -> Result<(), DbError> {
        let flush_result = if self.tx.is_some() {
            self.request_sync(|reply| DbCommand::Shutdown { reply })
        } else {
            Ok(())
        };
        self.tx.take();
        let handle = self.worker.lock().ok().and_then(|mut guard| guard.take());
        if let Some(handle) = handle {
            handle
                .join()
                .map_err(|_| DbError::Actor("database writer thread panicked".to_string()))?;
        }
        flush_result
    }

    #[cfg(test)]
    fn query_pragmas(&self) -> Result<(String, i64, i64), DbError> {
        self.request_sync(|reply| DbCommand::QueryPragmas { reply })
    }

    // -----------------------------------------------------------------------
    // thermal_map CRUD
    // -----------------------------------------------------------------------

    /// Insert or replace a thermal score entry.
    #[allow(clippy::too_many_arguments)]
    pub fn upsert_thermal_score(
        &self,
        file_path: &str,
        line_start: u32,
        line_end: u32,
        score: f64,
        score_type: &str,
        source_command: &str,
        source_agent_id: &str,
    ) -> Result<(), DbError> {
        let entry = ThermalScoreUpsert {
            file_path: file_path.to_string(),
            line_start,
            line_end,
            score,
            score_type: score_type.to_string(),
            source_command: source_command.to_string(),
            source_agent_id: source_agent_id.to_string(),
        };
        self.request_sync(|reply| DbCommand::UpsertThermalScore { entry, reply })
    }

    /// Insert or replace a thermal score entry asynchronously.
    #[allow(clippy::too_many_arguments)]
    pub async fn upsert_thermal_score_async(
        &self,
        file_path: &str,
        line_start: u32,
        line_end: u32,
        score: f64,
        score_type: &str,
        source_command: &str,
        source_agent_id: &str,
    ) -> Result<(), DbError> {
        let entry = ThermalScoreUpsert {
            file_path: file_path.to_string(),
            line_start,
            line_end,
            score,
            score_type: score_type.to_string(),
            source_command: source_command.to_string(),
            source_agent_id: source_agent_id.to_string(),
        };
        self.request_async(|reply| DbCommand::UpsertThermalScore { entry, reply })
            .await
    }

    /// Insert or replace a batch of thermal scores in a single transaction.
    pub fn upsert_thermal_scores_batch(
        &self,
        entries: Vec<ThermalScoreUpsert>,
    ) -> Result<(), DbError> {
        if entries.is_empty() {
            return Ok(());
        }
        self.request_sync(|reply| DbCommand::UpsertThermalScoresBatch { entries, reply })
    }

    /// Insert or replace a batch of thermal scores asynchronously in a single transaction.
    pub async fn upsert_thermal_scores_batch_async(
        &self,
        entries: Vec<ThermalScoreUpsert>,
    ) -> Result<(), DbError> {
        if entries.is_empty() {
            return Ok(());
        }
        self.request_async(|reply| DbCommand::UpsertThermalScoresBatch { entries, reply })
            .await
    }

    /// Get all thermal scores for a file.
    pub fn get_scores_for_file(&self, file_path: &str) -> Result<Vec<ThermalScore>, DbError> {
        let file_path = file_path.to_string();
        self.request_sync(|reply| DbCommand::GetScoresForFile { file_path, reply })
    }

    /// Get all thermal scores across all files.
    pub fn get_all_scores(&self) -> Result<Vec<ThermalScore>, DbError> {
        self.request_sync(|reply| DbCommand::GetAllScores { reply })
    }

    /// Get all thermal scores across all files asynchronously.
    pub async fn get_all_scores_async(&self) -> Result<Vec<ThermalScore>, DbError> {
        self.request_async(|reply| DbCommand::GetAllScores { reply })
            .await
    }

    /// Update the decay factor for a thermal score.
    pub fn update_decay_factor(&self, id: i64, new_decay: f64) -> Result<(), DbError> {
        self.request_sync(|reply| DbCommand::UpdateDecayFactor {
            id,
            new_decay,
            reply,
        })
    }

    /// Multiply `decay_factor` across all `thermal_map` rows in a single set-based statement.
    pub fn apply_decay_multiplier(&self, multiplier: f64) -> Result<(), DbError> {
        self.request_sync(|reply| DbCommand::ApplyDecayMultiplier { multiplier, reply })
    }

    /// Multiply `decay_factor` across all `thermal_map` rows asynchronously.
    pub async fn apply_decay_multiplier_async(&self, multiplier: f64) -> Result<(), DbError> {
        self.request_async(|reply| DbCommand::ApplyDecayMultiplier { multiplier, reply })
            .await
    }

    // -----------------------------------------------------------------------
    // thermal_aggregate CRUD
    // -----------------------------------------------------------------------

    /// Insert or replace an aggregate score for a file.
    pub fn upsert_aggregate(
        &self,
        file_path: &str,
        composite_score: f64,
        max_score: f64,
        agent_density: i32,
    ) -> Result<(), DbError> {
        let entry = AggregateUpsert {
            file_path: file_path.to_string(),
            composite_score,
            max_score,
            agent_density,
        };
        self.request_sync(|reply| DbCommand::UpsertAggregate { entry, reply })
    }

    /// Enqueue an aggregate upsert asynchronously without blocking a Tokio worker.
    pub async fn enqueue_upsert_aggregate(
        &self,
        file_path: &str,
        composite_score: f64,
        max_score: f64,
        agent_density: i32,
    ) -> Result<(), DbError> {
        let entry = AggregateUpsert {
            file_path: file_path.to_string(),
            composite_score,
            max_score,
            agent_density,
        };
        self.enqueue_async(DbCommand::UpsertAggregate {
            entry,
            reply: Reply::None,
        })
        .await
    }

    /// Insert or replace a batch of file aggregates in a single transaction.
    pub fn upsert_aggregates_batch(&self, entries: Vec<AggregateUpsert>) -> Result<(), DbError> {
        if entries.is_empty() {
            return Ok(());
        }
        self.request_sync(|reply| DbCommand::UpsertAggregatesBatch { entries, reply })
    }

    /// Insert or replace a batch of file aggregates asynchronously in a single transaction.
    pub async fn upsert_aggregates_batch_async(
        &self,
        entries: Vec<AggregateUpsert>,
    ) -> Result<(), DbError> {
        if entries.is_empty() {
            return Ok(());
        }
        self.request_async(|reply| DbCommand::UpsertAggregatesBatch { entries, reply })
            .await
    }

    /// Get all file aggregates ordered by composite score descending.
    pub fn get_all_aggregates(&self) -> Result<Vec<ThermalAggregate>, DbError> {
        self.request_sync(|reply| DbCommand::GetAllAggregates { reply })
    }

    /// Get all file aggregates ordered by composite score descending asynchronously.
    pub async fn get_all_aggregates_async(&self) -> Result<Vec<ThermalAggregate>, DbError> {
        self.request_async(|reply| DbCommand::GetAllAggregates { reply })
            .await
    }

    /// Get aggregate for a single file.
    pub fn get_aggregate(&self, file_path: &str) -> Result<Option<ThermalAggregate>, DbError> {
        let file_path = file_path.to_string();
        self.request_sync(|reply| DbCommand::GetAggregate { file_path, reply })
    }

    /// Get aggregate for a single file asynchronously.
    pub async fn get_aggregate_async(
        &self,
        file_path: &str,
    ) -> Result<Option<ThermalAggregate>, DbError> {
        let file_path = file_path.to_string();
        self.request_async(|reply| DbCommand::GetAggregate { file_path, reply })
            .await
    }

    /// Lock a file in the aggregate table.
    pub fn lock_aggregate(&self, file_path: &str) -> Result<(), DbError> {
        let file_path = file_path.to_string();
        self.request_sync(|reply| DbCommand::LockAggregate { file_path, reply })
    }

    /// Enqueue locking a file in the aggregate table asynchronously.
    pub async fn enqueue_lock_aggregate(&self, file_path: &str) -> Result<(), DbError> {
        self.enqueue_async(DbCommand::LockAggregate {
            file_path: file_path.to_string(),
            reply: Reply::None,
        })
        .await
    }

    /// Unlock a file in the aggregate table.
    pub fn unlock_aggregate(&self, file_path: &str) -> Result<(), DbError> {
        let file_path = file_path.to_string();
        self.request_sync(|reply| DbCommand::UnlockAggregate { file_path, reply })
    }

    /// Increment the agent density counter for a file.
    pub fn increment_density(&self, file_path: &str) -> Result<(), DbError> {
        let file_path = file_path.to_string();
        self.request_sync(|reply| DbCommand::IncrementDensity { file_path, reply })
    }

    /// Enqueue incrementing the agent density counter asynchronously.
    pub async fn enqueue_increment_density(&self, file_path: &str) -> Result<(), DbError> {
        self.enqueue_async(DbCommand::IncrementDensity {
            file_path: file_path.to_string(),
            reply: Reply::None,
        })
        .await
    }

    /// Decrement the agent density counter for a file.
    pub fn decrement_density(&self, file_path: &str) -> Result<(), DbError> {
        let file_path = file_path.to_string();
        self.request_sync(|reply| DbCommand::DecrementDensity { file_path, reply })
    }

    /// Enqueue decrementing the agent density counter asynchronously.
    pub async fn enqueue_decrement_density(&self, file_path: &str) -> Result<(), DbError> {
        self.enqueue_async(DbCommand::DecrementDensity {
            file_path: file_path.to_string(),
            reply: Reply::None,
        })
        .await
    }

    // -----------------------------------------------------------------------
    // agent_log CRUD
    // -----------------------------------------------------------------------

    /// Log a new agent spawn.
    pub fn log_agent_spawn(
        &self,
        agent_id: &str,
        command: &str,
        file_path: &str,
    ) -> Result<i64, DbError> {
        let agent_id = agent_id.to_string();
        let command = command.to_string();
        let file_path = file_path.to_string();
        self.request_sync(|reply| DbCommand::LogAgentSpawn {
            agent_id,
            command,
            file_path,
            reply,
        })
    }

    /// Log a new agent spawn asynchronously and return the inserted `log_id`.
    pub async fn log_agent_spawn_async(
        &self,
        agent_id: &str,
        command: &str,
        file_path: &str,
    ) -> Result<i64, DbError> {
        let agent_id = agent_id.to_string();
        let command = command.to_string();
        let file_path = file_path.to_string();
        self.request_async(|reply| DbCommand::LogAgentSpawn {
            agent_id,
            command,
            file_path,
            reply,
        })
        .await
    }

    /// Update an agent's status.
    pub fn update_agent_status(
        &self,
        log_id: i64,
        status: &str,
        tokens_used: i64,
        cost_usd: f64,
        micro_heatmap: Option<&str>,
    ) -> Result<(), DbError> {
        let completed_at = if status == "success" || status == "failed" {
            Some(Utc::now().to_rfc3339())
        } else {
            None
        };
        let status = status.to_string();
        let micro_heatmap = micro_heatmap.map(ToString::to_string);
        self.request_sync(|reply| DbCommand::UpdateAgentStatus {
            log_id,
            status,
            tokens_used,
            cost_usd,
            micro_heatmap,
            completed_at,
            reply,
        })
    }

    /// Enqueue an agent status update asynchronously for micro-batch coalescing.
    pub async fn enqueue_update_agent_status(
        &self,
        log_id: i64,
        status: &str,
        tokens_used: i64,
        cost_usd: f64,
        micro_heatmap: Option<&str>,
    ) -> Result<(), DbError> {
        let completed_at = if status == "success" || status == "failed" {
            Some(Utc::now().to_rfc3339())
        } else {
            None
        };
        self.enqueue_async(DbCommand::UpdateAgentStatus {
            log_id,
            status: status.to_string(),
            tokens_used,
            cost_usd,
            micro_heatmap: micro_heatmap.map(ToString::to_string),
            completed_at,
            reply: Reply::None,
        })
        .await
    }

    /// Get all agent log entries.
    pub fn get_agent_logs(&self) -> Result<Vec<AgentLogEntry>, DbError> {
        self.request_sync(|reply| DbCommand::GetAgentLogs { reply })
    }

    /// Get all agent log entries asynchronously.
    pub async fn get_agent_logs_async(&self) -> Result<Vec<AgentLogEntry>, DbError> {
        self.request_async(|reply| DbCommand::GetAgentLogs { reply })
            .await
    }

    /// Get active agents (spawned, running, or retrying).
    pub fn get_active_agents(&self) -> Result<Vec<AgentLogEntry>, DbError> {
        self.request_sync(|reply| DbCommand::GetActiveAgents { reply })
    }

    /// Get active agents asynchronously.
    pub async fn get_active_agents_async(&self) -> Result<Vec<AgentLogEntry>, DbError> {
        self.request_async(|reply| DbCommand::GetActiveAgents { reply })
            .await
    }

    /// Count agents currently targeting a specific file.
    pub fn agent_density_at(&self, file_path: &str) -> Result<i32, DbError> {
        let file_path = file_path.to_string();
        self.request_sync(|reply| DbCommand::AgentDensityAt { file_path, reply })
    }

    /// Count active agents grouped by file path in a single query.
    pub fn get_all_agent_densities(&self) -> Result<HashMap<String, i32>, DbError> {
        self.request_sync(|reply| DbCommand::GetAllAgentDensities { reply })
    }

    /// Count active agents grouped by file path asynchronously in a single query.
    pub async fn get_all_agent_densities_async(&self) -> Result<HashMap<String, i32>, DbError> {
        self.request_async(|reply| DbCommand::GetAllAgentDensities { reply })
            .await
    }

    // -----------------------------------------------------------------------
    // swarm_state CRUD
    // -----------------------------------------------------------------------

    /// Initialize a new swarm session.
    pub fn init_swarm(&self) -> Result<i64, DbError> {
        self.request_sync(|reply| DbCommand::InitSwarm { reply })
    }

    /// Initialize a new swarm session asynchronously.
    pub async fn init_swarm_async(&self) -> Result<i64, DbError> {
        self.request_async(|reply| DbCommand::InitSwarm { reply })
            .await
    }

    /// Get the current (latest) swarm state.
    pub fn get_swarm_state(&self) -> Result<Option<SwarmState>, DbError> {
        self.request_sync(|reply| DbCommand::GetSwarmState { reply })
    }

    /// Get the current (latest) swarm state asynchronously.
    pub async fn get_swarm_state_async(&self) -> Result<Option<SwarmState>, DbError> {
        self.request_async(|reply| DbCommand::GetSwarmState { reply })
            .await
    }

    /// Update swarm state counters.
    #[allow(clippy::too_many_arguments)]
    pub fn update_swarm_state(
        &self,
        swarm_id: i64,
        agents_spawned: i64,
        active: i64,
        tokens: i64,
        cost: f64,
        temperature: f64,
        iteration: i64,
    ) -> Result<(), DbError> {
        self.request_sync(|reply| DbCommand::UpdateSwarmState {
            swarm_id,
            agents_spawned,
            active,
            tokens,
            cost,
            temperature,
            iteration,
            reply,
        })
    }

    /// Enqueue a swarm state update asynchronously for micro-batch coalescing.
    #[allow(clippy::too_many_arguments)]
    pub async fn enqueue_update_swarm_state(
        &self,
        swarm_id: i64,
        agents_spawned: i64,
        active: i64,
        tokens: i64,
        cost: f64,
        temperature: f64,
        iteration: i64,
    ) -> Result<(), DbError> {
        self.enqueue_async(DbCommand::UpdateSwarmState {
            swarm_id,
            agents_spawned,
            active,
            tokens,
            cost,
            temperature,
            iteration,
            reply: Reply::None,
        })
        .await
    }

    /// Add cost and tokens to the current swarm session.
    pub fn add_cost(&self, swarm_id: i64, tokens: i64, cost: f64) -> Result<(), DbError> {
        self.request_sync(|reply| DbCommand::AddCost {
            swarm_id,
            tokens,
            cost,
            reply,
        })
    }

    // -----------------------------------------------------------------------
    // cool_locks CRUD
    // -----------------------------------------------------------------------

    /// Lock a code region as a verified cool zone.
    pub fn insert_cool_lock(
        &self,
        file_path: &str,
        line_start: u32,
        line_end: u32,
        locked_hash: &str,
        locked_by_agent: &str,
    ) -> Result<(), DbError> {
        let file_path = file_path.to_string();
        let locked_hash = locked_hash.to_string();
        let locked_by_agent = locked_by_agent.to_string();
        self.request_sync(|reply| DbCommand::InsertCoolLock {
            file_path,
            line_start,
            line_end,
            locked_hash,
            locked_by_agent,
            reply,
        })
    }

    /// Enqueue inserting a cool lock asynchronously.
    pub async fn enqueue_insert_cool_lock(
        &self,
        file_path: &str,
        line_start: u32,
        line_end: u32,
        locked_hash: &str,
        locked_by_agent: &str,
    ) -> Result<(), DbError> {
        self.enqueue_async(DbCommand::InsertCoolLock {
            file_path: file_path.to_string(),
            line_start,
            line_end,
            locked_hash: locked_hash.to_string(),
            locked_by_agent: locked_by_agent.to_string(),
            reply: Reply::None,
        })
        .await
    }

    /// Check if a file region is locked.
    pub fn is_locked(
        &self,
        file_path: &str,
        line_start: u32,
        line_end: u32,
    ) -> Result<bool, DbError> {
        let file_path = file_path.to_string();
        self.request_sync(|reply| DbCommand::IsLocked {
            file_path,
            line_start,
            line_end,
            reply,
        })
    }

    /// Check if an entire file is locked.
    pub fn is_file_locked(&self, file_path: &str) -> Result<bool, DbError> {
        let file_path = file_path.to_string();
        self.request_sync(|reply| DbCommand::IsFileLocked { file_path, reply })
    }

    /// Check if an entire file is locked asynchronously.
    pub async fn is_file_locked_async(&self, file_path: &str) -> Result<bool, DbError> {
        let file_path = file_path.to_string();
        self.request_async(|reply| DbCommand::IsFileLocked { file_path, reply })
            .await
    }

    /// Get all cool locks.
    pub fn get_all_locks(&self) -> Result<Vec<CoolLock>, DbError> {
        self.request_sync(|reply| DbCommand::GetAllLocks { reply })
    }

    /// Get all cool locks asynchronously.
    pub async fn get_all_locks_async(&self) -> Result<Vec<CoolLock>, DbError> {
        self.request_async(|reply| DbCommand::GetAllLocks { reply })
            .await
    }

    /// Remove a cool lock (e.g., if code is modified externally).
    pub fn remove_cool_lock(
        &self,
        file_path: &str,
        line_start: u32,
        line_end: u32,
    ) -> Result<(), DbError> {
        let file_path = file_path.to_string();
        self.request_sync(|reply| DbCommand::RemoveCoolLock {
            file_path,
            line_start,
            line_end,
            reply,
        })
    }

    /// Enqueue removing a cool lock asynchronously.
    pub async fn enqueue_remove_cool_lock(
        &self,
        file_path: &str,
        line_start: u32,
        line_end: u32,
    ) -> Result<(), DbError> {
        self.enqueue_async(DbCommand::RemoveCoolLock {
            file_path: file_path.to_string(),
            line_start,
            line_end,
            reply: Reply::None,
        })
        .await
    }

    // -----------------------------------------------------------------------
    // Utility queries
    // -----------------------------------------------------------------------

    /// Get files with composite score above a threshold.
    pub fn zones_above(&self, threshold: f64) -> Result<Vec<ThermalAggregate>, DbError> {
        self.request_sync(|reply| DbCommand::ZonesAbove { threshold, reply })
    }

    /// Get files with composite score above a threshold asynchronously.
    pub async fn zones_above_async(
        &self,
        threshold: f64,
    ) -> Result<Vec<ThermalAggregate>, DbError> {
        self.request_async(|reply| DbCommand::ZonesAbove { threshold, reply })
            .await
    }

    /// Get files with composite score below a threshold.
    pub fn zones_below(&self, threshold: f64) -> Result<Vec<ThermalAggregate>, DbError> {
        self.request_sync(|reply| DbCommand::ZonesBelow { threshold, reply })
    }

    /// Get files with composite score below a threshold asynchronously.
    pub async fn zones_below_async(
        &self,
        threshold: f64,
    ) -> Result<Vec<ThermalAggregate>, DbError> {
        self.request_async(|reply| DbCommand::ZonesBelow { threshold, reply })
            .await
    }

    /// Get total cost across all swarm sessions.
    pub fn total_cost(&self) -> Result<f64, DbError> {
        self.request_sync(|reply| DbCommand::TotalCost { reply })
    }
}

impl Drop for ThermalDb {
    fn drop(&mut self) {
        // Dropping the sender closes the channel so the writer thread drains
        // and commits every already-enqueued write before exiting.
        self.tx.take();
        if let Ok(mut guard) = self.worker.lock() {
            if let Some(handle) = guard.take() {
                let _ = handle.join();
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Dedicated SQLite writer thread
// ---------------------------------------------------------------------------

fn open_connection(target: DbTarget) -> Result<Connection, DbError> {
    let conn = match target {
        DbTarget::OnDisk(path) => {
            let conn = Connection::open(path)?;
            conn.execute_batch(
                "PRAGMA journal_mode = WAL;
                 PRAGMA synchronous = NORMAL;
                 PRAGMA busy_timeout = 5000;",
            )?;
            conn
        }
        DbTarget::InMemory => Connection::open_in_memory()?,
    };
    initialize_schema(&conn)?;
    Ok(conn)
}

fn initialize_schema(conn: &Connection) -> Result<(), DbError> {
    conn.execute_batch(
        "
        CREATE TABLE IF NOT EXISTS thermal_map (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            file_path TEXT NOT NULL,
            line_start INTEGER NOT NULL,
            line_end INTEGER NOT NULL,
            score REAL NOT NULL CHECK(score >= 0.0 AND score <= 1.0),
            score_type TEXT NOT NULL CHECK(score_type IN ('complexity', 'dependency', 'risk', 'churn', 'test_coverage')),
            source_command TEXT NOT NULL,
            source_agent_id TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            decay_factor REAL DEFAULT 1.0,
            UNIQUE(file_path, line_start, line_end, score_type)
        );

        CREATE TABLE IF NOT EXISTS thermal_aggregate (
            file_path TEXT PRIMARY KEY,
            composite_score REAL NOT NULL,
            max_score REAL NOT NULL,
            agent_density INTEGER DEFAULT 0,
            last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            is_locked BOOLEAN DEFAULT FALSE
        );

        CREATE TABLE IF NOT EXISTS agent_log (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            agent_id TEXT NOT NULL,
            command TEXT NOT NULL,
            file_path TEXT NOT NULL,
            status TEXT CHECK(status IN ('spawned', 'running', 'success', 'failed', 'retrying')),
            micro_heatmap JSON,
            started_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            completed_at TIMESTAMP,
            tokens_used INTEGER DEFAULT 0,
            cost_usd REAL DEFAULT 0.0
        );

        CREATE TABLE IF NOT EXISTS swarm_state (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            total_agents_spawned INTEGER DEFAULT 0,
            active_agents INTEGER DEFAULT 0,
            total_tokens_used INTEGER DEFAULT 0,
            total_cost_usd REAL DEFAULT 0.0,
            global_temperature REAL DEFAULT 1.0,
            iteration_count INTEGER DEFAULT 0,
            started_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS cool_locks (
            file_path TEXT NOT NULL,
            line_start INTEGER NOT NULL,
            line_end INTEGER NOT NULL,
            locked_hash TEXT NOT NULL,
            locked_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            locked_by_agent TEXT NOT NULL,
            PRIMARY KEY(file_path, line_start, line_end)
        );

        CREATE INDEX IF NOT EXISTS idx_thermal_score ON thermal_map(score DESC);
        CREATE INDEX IF NOT EXISTS idx_thermal_file ON thermal_map(file_path);
        CREATE INDEX IF NOT EXISTS idx_aggregate_score ON thermal_aggregate(composite_score DESC);
        ",
    )?;
    Ok(())
}

fn run_writer_loop(
    mut conn: Connection,
    mut rx: mpsc::Receiver<DbCommand>,
    max_batch_size: usize,
    metrics: Arc<WriterMetrics>,
) {
    let mut deferred: Option<DbCommand> = None;
    let mut pending_background_error: Option<String> = None;

    loop {
        let first = match deferred.take() {
            Some(cmd) => cmd,
            None => match rx.blocking_recv() {
                Some(cmd) => cmd,
                None => break,
            },
        };

        if first.is_write() {
            let mut batch = Vec::with_capacity(max_batch_size.min(32));
            batch.push(first);
            while batch.len() < max_batch_size {
                match rx.try_recv() {
                    Ok(cmd) if cmd.is_write() => batch.push(cmd),
                    Ok(non_write) => {
                        deferred = Some(non_write);
                        break;
                    }
                    Err(_) => break,
                }
            }
            execute_write_batch(&mut conn, batch, &metrics, &mut pending_background_error);
        } else {
            match first {
                DbCommand::Flush { reply } => {
                    let result = take_background_error(&mut pending_background_error);
                    reply.send(result);
                }
                DbCommand::Shutdown { reply } => {
                    let result = take_background_error(&mut pending_background_error);
                    reply.send(result);
                    break;
                }
                read_cmd => execute_read_command(&conn, read_cmd),
            }
        }
    }
}

fn take_background_error(slot: &mut Option<String>) -> Result<(), DbError> {
    match slot.take() {
        Some(message) => Err(DbError::Actor(message)),
        None => Ok(()),
    }
}

fn record_write_error(
    reply: Reply<()>,
    err: DbError,
    pending_background_error: &mut Option<String>,
) {
    if reply.is_none() {
        if pending_background_error.is_none() {
            *pending_background_error = Some(err.to_string());
        }
    } else {
        reply.send(Err(err));
    }
}

fn validate_score_entry(entry: &ThermalScoreUpsert) -> Result<(), DbError> {
    if !(0.0..=1.0).contains(&entry.score) {
        return Err(DbError::ScoreOutOfRange {
            score: entry.score,
            file: entry.file_path.clone(),
            line: entry.line_start,
        });
    }
    Ok(())
}

fn execute_write_batch(
    conn: &mut Connection,
    batch: Vec<DbCommand>,
    metrics: &WriterMetrics,
    pending_background_error: &mut Option<String>,
) {
    let batch_len = batch.len() as u64;
    let tx = match conn.transaction() {
        Ok(tx) => tx,
        Err(err) => {
            let message = format!("failed to begin write transaction: {err}");
            for cmd in batch {
                fail_write_command(cmd, &message, pending_background_error);
            }
            return;
        }
    };

    let mut pending_replies = Vec::with_capacity(batch.len());

    for cmd in batch {
        match cmd {
            DbCommand::UpsertThermalScore { entry, reply } => {
                if let Err(err) = validate_score_entry(&entry) {
                    record_write_error(reply, err, pending_background_error);
                    continue;
                }
                let res = tx.execute(
                    "INSERT OR REPLACE INTO thermal_map
                     (file_path, line_start, line_end, score, score_type, source_command, source_agent_id)
                     VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                    params![
                        entry.file_path,
                        entry.line_start,
                        entry.line_end,
                        entry.score,
                        entry.score_type,
                        entry.source_command,
                        entry.source_agent_id
                    ],
                );
                match res {
                    Ok(_) => pending_replies.push(PendingReply::Unit(reply)),
                    Err(err) => {
                        record_write_error(reply, DbError::Sqlite(err), pending_background_error)
                    }
                }
            }
            DbCommand::UpsertThermalScoresBatch { entries, reply } => {
                if let Some(err) = entries.iter().find_map(|e| validate_score_entry(e).err()) {
                    record_write_error(reply, err, pending_background_error);
                    continue;
                }
                let res = (|| -> Result<(), rusqlite::Error> {
                    let mut stmt = tx.prepare_cached(
                        "INSERT OR REPLACE INTO thermal_map
                         (file_path, line_start, line_end, score, score_type, source_command, source_agent_id)
                         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                    )?;
                    for entry in &entries {
                        stmt.execute(params![
                            entry.file_path,
                            entry.line_start,
                            entry.line_end,
                            entry.score,
                            entry.score_type,
                            entry.source_command,
                            entry.source_agent_id
                        ])?;
                    }
                    Ok(())
                })();
                match res {
                    Ok(()) => pending_replies.push(PendingReply::Unit(reply)),
                    Err(err) => {
                        record_write_error(reply, DbError::Sqlite(err), pending_background_error)
                    }
                }
            }
            DbCommand::UpdateDecayFactor {
                id,
                new_decay,
                reply,
            } => {
                let res = tx.execute(
                    "UPDATE thermal_map SET decay_factor = ?1 WHERE id = ?2",
                    params![new_decay, id],
                );
                match res {
                    Ok(_) => pending_replies.push(PendingReply::Unit(reply)),
                    Err(err) => {
                        record_write_error(reply, DbError::Sqlite(err), pending_background_error)
                    }
                }
            }
            DbCommand::ApplyDecayMultiplier { multiplier, reply } => {
                let res = tx.execute(
                    "UPDATE thermal_map SET decay_factor = decay_factor * ?1",
                    params![multiplier],
                );
                match res {
                    Ok(_) => pending_replies.push(PendingReply::Unit(reply)),
                    Err(err) => {
                        record_write_error(reply, DbError::Sqlite(err), pending_background_error)
                    }
                }
            }
            DbCommand::UpsertAggregate { entry, reply } => {
                let res = tx.execute(
                    "INSERT OR REPLACE INTO thermal_aggregate
                     (file_path, composite_score, max_score, agent_density, last_updated)
                     VALUES (?1, ?2, ?3, ?4, CURRENT_TIMESTAMP)",
                    params![
                        entry.file_path,
                        entry.composite_score,
                        entry.max_score,
                        entry.agent_density
                    ],
                );
                match res {
                    Ok(_) => pending_replies.push(PendingReply::Unit(reply)),
                    Err(err) => {
                        record_write_error(reply, DbError::Sqlite(err), pending_background_error)
                    }
                }
            }
            DbCommand::UpsertAggregatesBatch { entries, reply } => {
                let res = (|| -> Result<(), rusqlite::Error> {
                    let mut stmt = tx.prepare_cached(
                        "INSERT OR REPLACE INTO thermal_aggregate
                         (file_path, composite_score, max_score, agent_density, last_updated)
                         VALUES (?1, ?2, ?3, ?4, CURRENT_TIMESTAMP)",
                    )?;
                    for entry in &entries {
                        stmt.execute(params![
                            entry.file_path,
                            entry.composite_score,
                            entry.max_score,
                            entry.agent_density
                        ])?;
                    }
                    Ok(())
                })();
                match res {
                    Ok(()) => pending_replies.push(PendingReply::Unit(reply)),
                    Err(err) => {
                        record_write_error(reply, DbError::Sqlite(err), pending_background_error)
                    }
                }
            }
            DbCommand::LockAggregate { file_path, reply } => {
                let res = tx.execute(
                    "UPDATE thermal_aggregate SET is_locked = TRUE WHERE file_path = ?1",
                    params![file_path],
                );
                match res {
                    Ok(_) => pending_replies.push(PendingReply::Unit(reply)),
                    Err(err) => {
                        record_write_error(reply, DbError::Sqlite(err), pending_background_error)
                    }
                }
            }
            DbCommand::UnlockAggregate { file_path, reply } => {
                let res = tx.execute(
                    "UPDATE thermal_aggregate SET is_locked = FALSE WHERE file_path = ?1",
                    params![file_path],
                );
                match res {
                    Ok(_) => pending_replies.push(PendingReply::Unit(reply)),
                    Err(err) => {
                        record_write_error(reply, DbError::Sqlite(err), pending_background_error)
                    }
                }
            }
            DbCommand::IncrementDensity { file_path, reply } => {
                let res = tx.execute(
                    "UPDATE thermal_aggregate SET agent_density = agent_density + 1 WHERE file_path = ?1",
                    params![file_path],
                );
                match res {
                    Ok(_) => pending_replies.push(PendingReply::Unit(reply)),
                    Err(err) => {
                        record_write_error(reply, DbError::Sqlite(err), pending_background_error)
                    }
                }
            }
            DbCommand::DecrementDensity { file_path, reply } => {
                let res = tx.execute(
                    "UPDATE thermal_aggregate SET agent_density = MAX(0, agent_density - 1) WHERE file_path = ?1",
                    params![file_path],
                );
                match res {
                    Ok(_) => pending_replies.push(PendingReply::Unit(reply)),
                    Err(err) => {
                        record_write_error(reply, DbError::Sqlite(err), pending_background_error)
                    }
                }
            }
            DbCommand::LogAgentSpawn {
                agent_id,
                command,
                file_path,
                reply,
            } => {
                let res = tx.execute(
                    "INSERT INTO agent_log (agent_id, command, file_path, status)
                     VALUES (?1, ?2, ?3, 'spawned')",
                    params![agent_id, command, file_path],
                );
                match res {
                    Ok(_) => {
                        let row_id = tx.last_insert_rowid();
                        pending_replies.push(PendingReply::RowId(reply, row_id));
                    }
                    Err(err) => reply.send(Err(DbError::Sqlite(err))),
                }
            }
            DbCommand::UpdateAgentStatus {
                log_id,
                status,
                tokens_used,
                cost_usd,
                micro_heatmap,
                completed_at,
                reply,
            } => {
                let res = tx.execute(
                    "UPDATE agent_log SET status = ?1, tokens_used = ?2, cost_usd = ?3,
                     micro_heatmap = ?4, completed_at = ?5 WHERE id = ?6",
                    params![
                        status,
                        tokens_used,
                        cost_usd,
                        micro_heatmap,
                        completed_at,
                        log_id
                    ],
                );
                match res {
                    Ok(_) => pending_replies.push(PendingReply::Unit(reply)),
                    Err(err) => {
                        record_write_error(reply, DbError::Sqlite(err), pending_background_error)
                    }
                }
            }
            DbCommand::InitSwarm { reply } => {
                let res = tx.execute(
                    "INSERT INTO swarm_state (total_agents_spawned, active_agents, total_tokens_used, total_cost_usd)
                     VALUES (0, 0, 0, 0.0)",
                    [],
                );
                match res {
                    Ok(_) => {
                        let row_id = tx.last_insert_rowid();
                        pending_replies.push(PendingReply::RowId(reply, row_id));
                    }
                    Err(err) => reply.send(Err(DbError::Sqlite(err))),
                }
            }
            DbCommand::UpdateSwarmState {
                swarm_id,
                agents_spawned,
                active,
                tokens,
                cost,
                temperature,
                iteration,
                reply,
            } => {
                let res = tx.execute(
                    "UPDATE swarm_state SET total_agents_spawned = ?1, active_agents = ?2,
                     total_tokens_used = ?3, total_cost_usd = ?4, global_temperature = ?5,
                     iteration_count = ?6 WHERE id = ?7",
                    params![
                        agents_spawned,
                        active,
                        tokens,
                        cost,
                        temperature,
                        iteration,
                        swarm_id
                    ],
                );
                match res {
                    Ok(_) => pending_replies.push(PendingReply::Unit(reply)),
                    Err(err) => {
                        record_write_error(reply, DbError::Sqlite(err), pending_background_error)
                    }
                }
            }
            DbCommand::AddCost {
                swarm_id,
                tokens,
                cost,
                reply,
            } => {
                let res = tx.execute(
                    "UPDATE swarm_state SET total_tokens_used = total_tokens_used + ?1,
                     total_cost_usd = total_cost_usd + ?2 WHERE id = ?3",
                    params![tokens, cost, swarm_id],
                );
                match res {
                    Ok(_) => pending_replies.push(PendingReply::Unit(reply)),
                    Err(err) => {
                        record_write_error(reply, DbError::Sqlite(err), pending_background_error)
                    }
                }
            }
            DbCommand::InsertCoolLock {
                file_path,
                line_start,
                line_end,
                locked_hash,
                locked_by_agent,
                reply,
            } => {
                let res = tx.execute(
                    "INSERT OR REPLACE INTO cool_locks
                     (file_path, line_start, line_end, locked_hash, locked_by_agent)
                     VALUES (?1, ?2, ?3, ?4, ?5)",
                    params![
                        file_path,
                        line_start,
                        line_end,
                        locked_hash,
                        locked_by_agent
                    ],
                );
                match res {
                    Ok(_) => pending_replies.push(PendingReply::Unit(reply)),
                    Err(err) => {
                        record_write_error(reply, DbError::Sqlite(err), pending_background_error)
                    }
                }
            }
            DbCommand::RemoveCoolLock {
                file_path,
                line_start,
                line_end,
                reply,
            } => {
                let res = tx.execute(
                    "DELETE FROM cool_locks WHERE file_path = ?1 AND line_start = ?2 AND line_end = ?3",
                    params![file_path, line_start, line_end],
                );
                match res {
                    Ok(_) => pending_replies.push(PendingReply::Unit(reply)),
                    Err(err) => {
                        record_write_error(reply, DbError::Sqlite(err), pending_background_error)
                    }
                }
            }
            _ => unreachable!("non-write command passed to execute_write_batch"),
        }
    }

    match tx.commit() {
        Ok(()) => {
            metrics
                .transactions_committed
                .fetch_add(1, Ordering::Relaxed);
            metrics
                .write_commands_executed
                .fetch_add(batch_len, Ordering::Relaxed);
            for pending in pending_replies {
                pending.send_ok();
            }
        }
        Err(err) => {
            let message = format!("failed to commit write transaction: {err}");
            for pending in pending_replies {
                if matches!(&pending, PendingReply::Unit(r) if r.is_none())
                    && pending_background_error.is_none()
                {
                    *pending_background_error = Some(message.clone());
                }
                pending.send_err(&message);
            }
        }
    }
}

fn fail_write_command(
    cmd: DbCommand,
    message: &str,
    pending_background_error: &mut Option<String>,
) {
    let err = DbError::Actor(message.to_string());
    match cmd {
        DbCommand::UpsertThermalScore { reply, .. }
        | DbCommand::UpsertThermalScoresBatch { reply, .. }
        | DbCommand::UpdateDecayFactor { reply, .. }
        | DbCommand::ApplyDecayMultiplier { reply, .. }
        | DbCommand::UpsertAggregate { reply, .. }
        | DbCommand::UpsertAggregatesBatch { reply, .. }
        | DbCommand::LockAggregate { reply, .. }
        | DbCommand::UnlockAggregate { reply, .. }
        | DbCommand::IncrementDensity { reply, .. }
        | DbCommand::DecrementDensity { reply, .. }
        | DbCommand::UpdateAgentStatus { reply, .. }
        | DbCommand::UpdateSwarmState { reply, .. }
        | DbCommand::AddCost { reply, .. }
        | DbCommand::InsertCoolLock { reply, .. }
        | DbCommand::RemoveCoolLock { reply, .. } => {
            record_write_error(reply, err, pending_background_error);
        }
        DbCommand::LogAgentSpawn { reply, .. } | DbCommand::InitSwarm { reply } => {
            reply.send(Err(err));
        }
        _ => {}
    }
}

fn execute_read_command(conn: &Connection, cmd: DbCommand) {
    match cmd {
        DbCommand::GetScoresForFile { file_path, reply } => {
            let res = (|| -> Result<Vec<ThermalScore>, DbError> {
                let mut stmt = conn.prepare_cached(
                    "SELECT id, file_path, line_start, line_end, score, score_type,
                            source_command, source_agent_id, created_at, decay_factor
                     FROM thermal_map WHERE file_path = ?1 ORDER BY line_start",
                )?;
                let rows = stmt.query_map(params![file_path], map_thermal_score)?;
                rows.collect::<SqlResult<Vec<_>>>().map_err(DbError::from)
            })();
            reply.send(res);
        }
        DbCommand::GetAllScores { reply } => {
            let res = (|| -> Result<Vec<ThermalScore>, DbError> {
                let mut stmt = conn.prepare_cached(
                    "SELECT id, file_path, line_start, line_end, score, score_type,
                            source_command, source_agent_id, created_at, decay_factor
                     FROM thermal_map ORDER BY score DESC",
                )?;
                let rows = stmt.query_map([], map_thermal_score)?;
                rows.collect::<SqlResult<Vec<_>>>().map_err(DbError::from)
            })();
            reply.send(res);
        }
        DbCommand::GetAllAggregates { reply } => {
            let res = (|| -> Result<Vec<ThermalAggregate>, DbError> {
                let mut stmt = conn.prepare_cached(
                    "SELECT file_path, composite_score, max_score, agent_density, last_updated, is_locked
                     FROM thermal_aggregate ORDER BY composite_score DESC",
                )?;
                let rows = stmt.query_map([], map_thermal_aggregate)?;
                rows.collect::<SqlResult<Vec<_>>>().map_err(DbError::from)
            })();
            reply.send(res);
        }
        DbCommand::GetAggregate { file_path, reply } => {
            let res = (|| -> Result<Option<ThermalAggregate>, DbError> {
                let mut stmt = conn.prepare_cached(
                    "SELECT file_path, composite_score, max_score, agent_density, last_updated, is_locked
                     FROM thermal_aggregate WHERE file_path = ?1",
                )?;
                let mut rows = stmt.query_map(params![file_path], map_thermal_aggregate)?;
                match rows.next() {
                    Some(row) => Ok(Some(row?)),
                    None => Ok(None),
                }
            })();
            reply.send(res);
        }
        DbCommand::GetAgentLogs { reply } => {
            let res = (|| -> Result<Vec<AgentLogEntry>, DbError> {
                let mut stmt = conn.prepare_cached(
                    "SELECT id, agent_id, command, file_path, status, micro_heatmap,
                            started_at, completed_at, tokens_used, cost_usd
                     FROM agent_log ORDER BY started_at DESC",
                )?;
                let rows = stmt.query_map([], map_agent_log)?;
                rows.collect::<SqlResult<Vec<_>>>().map_err(DbError::from)
            })();
            reply.send(res);
        }
        DbCommand::GetActiveAgents { reply } => {
            let res = (|| -> Result<Vec<AgentLogEntry>, DbError> {
                let mut stmt = conn.prepare_cached(
                    "SELECT id, agent_id, command, file_path, status, micro_heatmap,
                            started_at, completed_at, tokens_used, cost_usd
                     FROM agent_log WHERE status IN ('spawned', 'running', 'retrying') ORDER BY started_at",
                )?;
                let rows = stmt.query_map([], map_agent_log)?;
                rows.collect::<SqlResult<Vec<_>>>().map_err(DbError::from)
            })();
            reply.send(res);
        }
        DbCommand::AgentDensityAt { file_path, reply } => {
            let res = conn
                .query_row(
                    "SELECT COUNT(*) FROM agent_log
                     WHERE file_path = ?1 AND status IN ('spawned', 'running', 'retrying')",
                    params![file_path],
                    |row| row.get(0),
                )
                .map_err(DbError::from);
            reply.send(res);
        }
        DbCommand::GetAllAgentDensities { reply } => {
            let res = (|| -> Result<HashMap<String, i32>, DbError> {
                let mut stmt = conn.prepare_cached(
                    "SELECT file_path, COUNT(*) FROM agent_log
                     WHERE status IN ('spawned', 'running', 'retrying')
                     GROUP BY file_path",
                )?;
                let rows = stmt.query_map([], |row| {
                    Ok((row.get::<_, String>(0)?, row.get::<_, i32>(1)?))
                })?;
                let mut map = HashMap::new();
                for row in rows {
                    let (file_path, count) = row?;
                    map.insert(file_path, count);
                }
                Ok(map)
            })();
            reply.send(res);
        }
        DbCommand::GetSwarmState { reply } => {
            let res = (|| -> Result<Option<SwarmState>, DbError> {
                let mut stmt = conn.prepare_cached(
                    "SELECT id, total_agents_spawned, active_agents, total_tokens_used,
                            total_cost_usd, global_temperature, iteration_count, started_at
                     FROM swarm_state ORDER BY id DESC LIMIT 1",
                )?;
                let mut rows = stmt.query_map([], |row| {
                    Ok(SwarmState {
                        id: row.get(0)?,
                        total_agents_spawned: row.get(1)?,
                        active_agents: row.get(2)?,
                        total_tokens_used: row.get(3)?,
                        total_cost_usd: row.get(4)?,
                        global_temperature: row.get(5)?,
                        iteration_count: row.get(6)?,
                        started_at: row.get(7)?,
                    })
                })?;
                match rows.next() {
                    Some(row) => Ok(Some(row?)),
                    None => Ok(None),
                }
            })();
            reply.send(res);
        }
        DbCommand::IsLocked {
            file_path,
            line_start,
            line_end,
            reply,
        } => {
            let res = conn
                .query_row(
                    "SELECT COUNT(*) FROM cool_locks
                     WHERE file_path = ?1
                       AND line_start <= ?3
                       AND line_end >= ?2",
                    params![file_path, line_start, line_end],
                    |row| row.get::<_, i32>(0),
                )
                .map(|count| count > 0)
                .map_err(DbError::from);
            reply.send(res);
        }
        DbCommand::IsFileLocked { file_path, reply } => {
            let res = conn
                .query_row(
                    "SELECT COUNT(*) FROM cool_locks WHERE file_path = ?1",
                    params![file_path],
                    |row| row.get::<_, i32>(0),
                )
                .map(|count| count > 0)
                .map_err(DbError::from);
            reply.send(res);
        }
        DbCommand::GetAllLocks { reply } => {
            let res = (|| -> Result<Vec<CoolLock>, DbError> {
                let mut stmt = conn.prepare_cached(
                    "SELECT file_path, line_start, line_end, locked_hash, locked_at, locked_by_agent
                     FROM cool_locks ORDER BY file_path, line_start",
                )?;
                let rows = stmt.query_map([], |row| {
                    Ok(CoolLock {
                        file_path: row.get(0)?,
                        line_start: row.get(1)?,
                        line_end: row.get(2)?,
                        locked_hash: row.get(3)?,
                        locked_at: row.get(4)?,
                        locked_by_agent: row.get(5)?,
                    })
                })?;
                rows.collect::<SqlResult<Vec<_>>>().map_err(DbError::from)
            })();
            reply.send(res);
        }
        DbCommand::ZonesAbove { threshold, reply } => {
            let res = (|| -> Result<Vec<ThermalAggregate>, DbError> {
                let mut stmt = conn.prepare_cached(
                    "SELECT file_path, composite_score, max_score, agent_density, last_updated, is_locked
                     FROM thermal_aggregate WHERE composite_score >= ?1 ORDER BY composite_score DESC",
                )?;
                let rows = stmt.query_map(params![threshold], map_thermal_aggregate)?;
                rows.collect::<SqlResult<Vec<_>>>().map_err(DbError::from)
            })();
            reply.send(res);
        }
        DbCommand::ZonesBelow { threshold, reply } => {
            let res = (|| -> Result<Vec<ThermalAggregate>, DbError> {
                let mut stmt = conn.prepare_cached(
                    "SELECT file_path, composite_score, max_score, agent_density, last_updated, is_locked
                     FROM thermal_aggregate WHERE composite_score < ?1 ORDER BY composite_score ASC",
                )?;
                let rows = stmt.query_map(params![threshold], map_thermal_aggregate)?;
                rows.collect::<SqlResult<Vec<_>>>().map_err(DbError::from)
            })();
            reply.send(res);
        }
        DbCommand::TotalCost { reply } => {
            let res = conn
                .query_row(
                    "SELECT COALESCE(SUM(total_cost_usd), 0.0) FROM swarm_state",
                    [],
                    |row| row.get(0),
                )
                .map_err(DbError::from);
            reply.send(res);
        }
        #[cfg(test)]
        DbCommand::QueryPragmas { reply } => {
            let res = (|| -> Result<(String, i64, i64), DbError> {
                let journal_mode: String =
                    conn.query_row("PRAGMA journal_mode;", [], |row| row.get(0))?;
                let synchronous: i64 =
                    conn.query_row("PRAGMA synchronous;", [], |row| row.get(0))?;
                let busy_timeout: i64 =
                    conn.query_row("PRAGMA busy_timeout;", [], |row| row.get(0))?;
                Ok((journal_mode, synchronous, busy_timeout))
            })();
            reply.send(res);
        }
        _ => unreachable!("non-read command passed to execute_read_command"),
    }
}

fn map_thermal_score(row: &rusqlite::Row<'_>) -> SqlResult<ThermalScore> {
    Ok(ThermalScore {
        id: row.get(0)?,
        file_path: row.get(1)?,
        line_start: row.get(2)?,
        line_end: row.get(3)?,
        score: row.get(4)?,
        score_type: row.get(5)?,
        source_command: row.get(6)?,
        source_agent_id: row.get(7)?,
        created_at: row.get(8)?,
        decay_factor: row.get(9)?,
    })
}

fn map_thermal_aggregate(row: &rusqlite::Row<'_>) -> SqlResult<ThermalAggregate> {
    Ok(ThermalAggregate {
        file_path: row.get(0)?,
        composite_score: row.get(1)?,
        max_score: row.get(2)?,
        agent_density: row.get(3)?,
        last_updated: row.get(4)?,
        is_locked: row.get(5)?,
    })
}

fn map_agent_log(row: &rusqlite::Row<'_>) -> SqlResult<AgentLogEntry> {
    Ok(AgentLogEntry {
        id: row.get(0)?,
        agent_id: row.get(1)?,
        command: row.get(2)?,
        file_path: row.get(3)?,
        status: row.get(4)?,
        micro_heatmap: row.get(5)?,
        started_at: row.get(6)?,
        completed_at: row.get(7)?,
        tokens_used: row.get(8)?,
        cost_usd: row.get(9)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_schema_creation() {
        let db = ThermalDb::in_memory().expect("should create in-memory db");
        let scores = db.get_all_scores().expect("should query empty table");
        assert!(scores.is_empty());
    }

    #[test]
    fn test_thermal_score_crud() {
        let db = ThermalDb::in_memory().unwrap();
        db.upsert_thermal_score("src/main.rs", 1, 50, 0.75, "complexity", "plan", "agent-1")
            .unwrap();
        let scores = db.get_scores_for_file("src/main.rs").unwrap();
        assert_eq!(scores.len(), 1);
        assert!((scores[0].score - 0.75).abs() < f64::EPSILON);
    }

    #[test]
    fn test_score_out_of_range() {
        let db = ThermalDb::in_memory().unwrap();
        let result = db.upsert_thermal_score("x.rs", 1, 10, 1.5, "complexity", "plan", "a1");
        assert!(matches!(result, Err(DbError::ScoreOutOfRange { .. })));
    }

    #[test]
    fn test_aggregate_crud() {
        let db = ThermalDb::in_memory().unwrap();
        db.upsert_aggregate("src/lib.rs", 0.65, 0.9, 2).unwrap();
        let agg = db.get_aggregate("src/lib.rs").unwrap().unwrap();
        assert!((agg.composite_score - 0.65).abs() < f64::EPSILON);
        assert_eq!(agg.agent_density, 2);
    }

    #[test]
    fn test_lock_unlock_aggregate_roundtrip() {
        let db = ThermalDb::in_memory().unwrap();
        db.upsert_aggregate("src/lib.rs", 0.65, 0.9, 2).unwrap();

        db.lock_aggregate("src/lib.rs").unwrap();
        let locked = db.get_aggregate("src/lib.rs").unwrap().unwrap();
        assert!(locked.is_locked);

        db.unlock_aggregate("src/lib.rs").unwrap();
        let unlocked = db.get_aggregate("src/lib.rs").unwrap().unwrap();
        assert!(!unlocked.is_locked);
    }

    #[test]
    fn test_cool_lock_crud() {
        let db = ThermalDb::in_memory().unwrap();
        db.insert_cool_lock("src/lib.rs", 1, 100, "abc123", "agent-1")
            .unwrap();
        assert!(db.is_locked("src/lib.rs", 10, 20).unwrap());
        assert!(!db.is_locked("src/other.rs", 1, 10).unwrap());
        db.remove_cool_lock("src/lib.rs", 1, 100).unwrap();
        assert!(!db.is_locked("src/lib.rs", 10, 20).unwrap());
    }

    #[test]
    fn test_swarm_state() {
        let db = ThermalDb::in_memory().unwrap();
        let id = db.init_swarm().unwrap();
        db.add_cost(id, 1000, 0.05).unwrap();
        let state = db.get_swarm_state().unwrap().unwrap();
        assert_eq!(state.total_tokens_used, 1000);
        assert!((state.total_cost_usd - 0.05).abs() < f64::EPSILON);
    }

    #[test]
    fn test_agent_log() {
        let db = ThermalDb::in_memory().unwrap();
        let log_id = db.log_agent_spawn("agent-1", "fix", "src/main.rs").unwrap();
        db.update_agent_status(log_id, "success", 500, 0.02, None)
            .unwrap();
        let logs = db.get_agent_logs().unwrap();
        assert_eq!(logs.len(), 1);
        assert_eq!(logs[0].status, "success");
    }

    #[test]
    fn test_retrying_counts_as_active_and_density() {
        let db = ThermalDb::in_memory().unwrap();
        let retrying = db
            .log_agent_spawn("agent-retry", "fix", "src/main.rs")
            .unwrap();
        let running = db
            .log_agent_spawn("agent-run", "fix", "src/main.rs")
            .unwrap();
        let done = db
            .log_agent_spawn("agent-done", "fix", "src/main.rs")
            .unwrap();

        db.update_agent_status(retrying, "retrying", 0, 0.0, None)
            .unwrap();
        db.update_agent_status(running, "running", 0, 0.0, None)
            .unwrap();
        db.update_agent_status(done, "success", 0, 0.0, None)
            .unwrap();

        let active = db.get_active_agents().unwrap();
        assert_eq!(active.len(), 2);
        assert!(active.iter().any(|entry| entry.status == "retrying"));
        assert!(active.iter().any(|entry| entry.status == "running"));

        let density = db.agent_density_at("src/main.rs").unwrap();
        assert_eq!(density, 2);

        let densities = db.get_all_agent_densities().unwrap();
        assert_eq!(densities.get("src/main.rs").copied(), Some(2));
    }

    #[test]
    fn test_zones_above_below() {
        let db = ThermalDb::in_memory().unwrap();
        db.upsert_aggregate("hot.rs", 0.85, 0.95, 3).unwrap();
        db.upsert_aggregate("cold.rs", 0.15, 0.2, 0).unwrap();
        db.upsert_aggregate("mid.rs", 0.5, 0.6, 1).unwrap();

        let hot = db.zones_above(0.7).unwrap();
        assert_eq!(hot.len(), 1);
        assert_eq!(hot[0].file_path, "hot.rs");

        let cold = db.zones_below(0.3).unwrap();
        assert_eq!(cold.len(), 1);
        assert_eq!(cold[0].file_path, "cold.rs");
    }

    #[test]
    fn test_on_disk_wal_and_pragmas() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("thermal.db");
        let db = ThermalDb::open(&db_path).unwrap();

        let (journal_mode, synchronous, busy_timeout) = db.query_pragmas().unwrap();
        assert_eq!(journal_mode.to_lowercase(), "wal");
        // SQLite PRAGMA synchronous: 0 = OFF, 1 = NORMAL, 2 = FULL
        assert_eq!(synchronous, 1);
        assert_eq!(busy_timeout, 5000);

        db.shutdown_sync().unwrap();

        // Confirm journal mode persisted on disk.
        let verify_conn = Connection::open(&db_path).unwrap();
        let disk_journal: String = verify_conn
            .query_row("PRAGMA journal_mode;", [], |row| row.get(0))
            .unwrap();
        assert_eq!(disk_journal.to_lowercase(), "wal");
    }

    #[tokio::test]
    async fn test_concurrent_writes_coalesce_and_remain_visible() {
        let dir = tempfile::tempdir().unwrap();
        let db_path = dir.path().join("coalesce.db");
        let db = Arc::new(ThermalDb::open(&db_path).unwrap());

        let total_writes = 64usize;
        let mut handles = Vec::with_capacity(total_writes);
        for i in 0..total_writes {
            let db = Arc::clone(&db);
            handles.push(tokio::spawn(async move {
                db.enqueue_upsert_aggregate(&format!("src/file_{i:03}.rs"), 0.5, 0.7, i as i32)
                    .await
                    .unwrap();
            }));
        }
        for handle in handles {
            handle.await.unwrap();
        }

        // Immediate read must see every enqueued write (strict read-after-write consistency).
        let aggregates = db.get_all_aggregates_async().await.unwrap();
        assert_eq!(aggregates.len(), total_writes);

        let stats = db.writer_stats();
        assert_eq!(stats.write_commands_executed, total_writes as u64);
        assert!(
            stats.transactions_committed < stats.write_commands_executed,
            "expected coalescing: {} transactions for {} writes",
            stats.transactions_committed,
            stats.write_commands_executed
        );
    }

    #[tokio::test]
    async fn test_validation_error_does_not_poison_writer_or_other_writes() {
        let db = Arc::new(ThermalDb::in_memory().unwrap());

        // Concurrently enqueue valid writes alongside an invalid out-of-range score.
        let (r1, r_bad, r2) = tokio::join!(
            db.upsert_thermal_score_async("src/a.rs", 1, 10, 0.4, "complexity", "plan", "a1"),
            db.upsert_thermal_score_async("src/bad.rs", 1, 10, 1.5, "complexity", "plan", "a1"),
            db.upsert_thermal_score_async("src/b.rs", 1, 10, 0.8, "risk", "plan", "a1"),
        );

        assert!(r1.is_ok());
        assert!(matches!(r_bad, Err(DbError::ScoreOutOfRange { .. })));
        assert!(r2.is_ok());

        // Subsequent writes must still succeed (actor is not poisoned).
        db.upsert_thermal_score_async("src/c.rs", 1, 10, 0.6, "churn", "plan", "a1")
            .await
            .unwrap();

        let scores = db.get_all_scores_async().await.unwrap();
        assert_eq!(scores.len(), 3);
        assert!(scores.iter().any(|s| s.file_path == "src/a.rs"));
        assert!(scores.iter().any(|s| s.file_path == "src/b.rs"));
        assert!(scores.iter().any(|s| s.file_path == "src/c.rs"));
        assert!(!scores.iter().any(|s| s.file_path == "src/bad.rs"));
    }

    #[tokio::test]
    async fn test_drop_and_shutdown_flush_pending_writes_to_disk() {
        let dir = tempfile::tempdir().unwrap();
        let drop_path = dir.path().join("drop_flush.db");
        {
            let db = ThermalDb::open(&drop_path).unwrap();
            for i in 0..25 {
                db.enqueue_upsert_aggregate(&format!("drop_{i}.rs"), 0.42, 0.84, 1)
                    .await
                    .unwrap();
            }
            // Drop without explicit flush/shutdown.
        }

        let reopened = ThermalDb::open(&drop_path).unwrap();
        let rows = reopened.get_all_aggregates_async().await.unwrap();
        assert_eq!(rows.len(), 25);

        for i in 25..50 {
            reopened
                .enqueue_upsert_aggregate(&format!("shutdown_{i}.rs"), 0.77, 0.91, 2)
                .await
                .unwrap();
        }
        reopened.shutdown().await.unwrap();

        let verify_conn = Connection::open(&drop_path).unwrap();
        let count: i64 = verify_conn
            .query_row("SELECT COUNT(*) FROM thermal_aggregate", [], |row| {
                row.get(0)
            })
            .unwrap();
        assert_eq!(count, 50);
    }
}
