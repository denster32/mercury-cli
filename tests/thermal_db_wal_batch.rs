use mercury_cli::db::{ThermalDb, ThermalScoreBatchEntry};
use mercury_cli::engine::{Scheduler, SchedulerConfig};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;
use tempfile::tempdir;

fn count_wal_commit_frames(db_path: &Path) -> usize {
    let mut wal_os = db_path.as_os_str().to_os_string();
    wal_os.push("-wal");
    let wal_path = PathBuf::from(wal_os);
    let Ok(wal_bytes) = fs::read(&wal_path) else {
        return 0;
    };
    if wal_bytes.len() < 32 {
        return 0;
    }
    let page_size = u32::from_be_bytes(wal_bytes[8..12].try_into().unwrap()) as usize;
    let salt = &wal_bytes[16..24];
    let frame_size = 24 + page_size;
    let mut commits = 0;
    let mut offset = 32;
    while offset + frame_size <= wal_bytes.len() {
        let header = &wal_bytes[offset..offset + 24];
        if &header[8..16] != salt {
            break;
        }
        let db_size = u32::from_be_bytes(header[4..8].try_into().unwrap());
        if db_size != 0 {
            commits += 1;
        }
        offset += frame_size;
    }
    commits
}

fn seed_benchmark_db(db: &ThermalDb, num_files: usize, agent_log_rows: usize) {
    let file_paths: Vec<String> = (0..num_files)
        .map(|i| format!("src/module_{:03}.rs", i))
        .collect();
    let score_types = ["complexity", "dependency", "risk", "churn"];
    let mut entries = Vec::with_capacity(num_files * score_types.len());
    for (i, file_path) in file_paths.iter().enumerate() {
        for (j, score_type) in score_types.iter().enumerate() {
            let score = 0.2 + ((i + j) % 8) as f64 * 0.1;
            entries.push(ThermalScoreBatchEntry {
                file_path: file_path.as_str(),
                line_start: 1,
                line_end: 1000,
                score,
                score_type,
                source_command: "plan",
                source_agent_id: "planner",
            });
        }
    }
    db.upsert_thermal_scores_batch(&entries).unwrap();

    db.with_transaction(|tx_db| -> Result<(), mercury_cli::db::DbError> {
        for i in 0..agent_log_rows {
            let file_path = &file_paths[i % num_files];
            let agent_id = format!("agent-{:04}", i);
            let log_id = tx_db.log_agent_spawn(&agent_id, "fix", file_path)?;
            let status = if i % 50 == 0 { "running" } else { "success" };
            tx_db.update_agent_status(log_id, status, 100, 0.001, None)?;
        }
        Ok(())
    })
    .unwrap();
}

#[test]
fn regression_decay_merge_and_batch_upsert_use_constant_transaction_count_on_disk() {
    for num_files in [10_usize, 100_usize] {
        let dir = tempdir().unwrap();
        let db_path = dir.path().join("thermal.db");
        let db = ThermalDb::open(&db_path).unwrap();

        let file_paths: Vec<String> = (0..num_files)
            .map(|i| format!("src/mod_{:03}.rs", i))
            .collect();
        let score_types = ["complexity", "dependency", "risk", "churn"];
        let mut entries = Vec::with_capacity(num_files * 4);
        for (i, file_path) in file_paths.iter().enumerate() {
            for (j, score_type) in score_types.iter().enumerate() {
                entries.push(ThermalScoreBatchEntry {
                    file_path: file_path.as_str(),
                    line_start: 1,
                    line_end: 1000,
                    score: 0.2 + ((i + j) % 8) as f64 * 0.1,
                    score_type,
                    source_command: "plan",
                    source_agent_id: "planner",
                });
            }
        }

        // 1. Batch score upsert must commit in exactly 1 transaction regardless of row count.
        let commits_before_upsert = count_wal_commit_frames(&db_path);
        db.upsert_thermal_scores_batch(&entries).unwrap();
        let commits_after_upsert = count_wal_commit_frames(&db_path);
        assert_eq!(
            commits_after_upsert - commits_before_upsert,
            1,
            "upsert_thermal_scores_batch for {num_files} files must commit in 1 transaction"
        );

        let scheduler = Scheduler::new(SchedulerConfig::default());

        // 2. Early-return decay (elapsed <= 0) must perform 0 write transactions.
        let commits_before_noop_decay = count_wal_commit_frames(&db_path);
        scheduler.run_decay_cycle(&db, 0.0).unwrap();
        let commits_after_noop_decay = count_wal_commit_frames(&db_path);
        assert_eq!(
            commits_after_noop_decay - commits_before_noop_decay,
            0,
            "run_decay_cycle with elapsed_seconds <= 0.0 must not write"
        );

        // 3. Normal run_decay_cycle must commit in exactly 1 transaction (1 SQL UPDATE).
        let commits_before_decay = count_wal_commit_frames(&db_path);
        scheduler.run_decay_cycle(&db, 60.0).unwrap();
        let commits_after_decay = count_wal_commit_frames(&db_path);
        assert_eq!(
            commits_after_decay - commits_before_decay,
            1,
            "run_decay_cycle for {num_files} files ({} rows) must commit in 1 transaction",
            num_files * 4
        );

        // 4. run_merge_cycle must commit in exactly 1 transaction regardless of file count.
        let commits_before_merge = count_wal_commit_frames(&db_path);
        scheduler.run_merge_cycle(&db, 1.0).unwrap();
        let commits_after_merge = count_wal_commit_frames(&db_path);
        assert_eq!(
            commits_after_merge - commits_before_merge,
            1,
            "run_merge_cycle for {num_files} files must commit in 1 transaction"
        );
        assert_eq!(db.get_all_aggregates().unwrap().len(), num_files);
    }
}

#[test]
fn wal_mode_allows_concurrent_reader_while_writer_transaction_is_open() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("thermal.db");
    let writer = ThermalDb::open(&db_path).unwrap();
    writer
        .upsert_thermal_score("src/lib.rs", 1, 10, 0.5, "complexity", "plan", "planner")
        .unwrap();

    let reader = ThermalDb::open(&db_path).unwrap();
    writer
        .with_transaction(|tx_db| -> Result<(), mercury_cli::db::DbError> {
            tx_db.upsert_thermal_score("src/new.rs", 1, 10, 0.9, "risk", "plan", "planner")?;
            // Reader sees the pre-commit consistent snapshot without SQLITE_BUSY.
            let visible = reader.get_all_scores()?;
            assert_eq!(visible.len(), 1);
            assert_eq!(visible[0].file_path, "src/lib.rs");
            Ok(())
        })
        .unwrap();

    // After commit, reader sees both rows.
    assert_eq!(reader.get_all_scores().unwrap().len(), 2);
}

#[test]
#[ignore = "on-disk benchmark; run with --ignored --nocapture"]
fn benchmark_on_disk_decay_and_merge_100_files() {
    let dir = tempdir().unwrap();
    let db_path = dir.path().join("thermal.db");
    let db = ThermalDb::open(&db_path).unwrap();
    seed_benchmark_db(&db, 100, 2000);

    let scheduler = Scheduler::new(SchedulerConfig::default());
    let mut decay_ms = Vec::new();
    let mut merge_ms = Vec::new();
    let mut total_ms = Vec::new();

    for _ in 0..3 {
        let t0 = Instant::now();
        scheduler.run_decay_cycle(&db, 60.0).unwrap();
        let t1 = Instant::now();
        scheduler.run_merge_cycle(&db, 1.0).unwrap();
        let t2 = Instant::now();

        let d = t1.duration_since(t0).as_secs_f64() * 1000.0;
        let m = t2.duration_since(t1).as_secs_f64() * 1000.0;
        decay_ms.push(d);
        merge_ms.push(m);
        total_ms.push(d + m);
    }

    let median = |mut v: Vec<f64>| {
        v.sort_by(|a, b| a.total_cmp(b));
        v[v.len() / 2]
    };

    let median_decay = median(decay_ms.clone());
    let median_merge = median(merge_ms.clone());
    let median_total = median(total_ms.clone());

    println!("decay_ms samples: {:?}", decay_ms);
    println!("merge_ms samples: {:?}", merge_ms);
    println!("total_ms samples: {:?}", total_ms);
    println!(
        "MEDIAN: decay={:.2} ms, merge={:.2} ms, total={:.2} ms",
        median_decay, median_merge, median_total
    );

    assert!(
        median_total < 100.0,
        "expected median total < 100 ms, got {:.2} ms",
        median_total
    );
}
