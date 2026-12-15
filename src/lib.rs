pub mod api;
pub mod db;
pub mod engine;
pub mod failure_parser;
pub mod repo;
pub mod swarm;
pub mod thermal;
pub mod verification;

// Re-export config types for integration tests.
pub use crate::db::ThermalDb;

/// Generate a collision-resistant run identifier formatted as `<utc_ms>-<pid>-<uuid8>`.
pub fn new_run_id() -> String {
    let timestamp = chrono::Utc::now().format("%Y%m%dT%H%M%S%.3fZ");
    let pid = std::process::id();
    let suffix = &uuid::Uuid::new_v4().simple().to_string()[..8];
    format!("{timestamp}-{pid}-{suffix}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_new_run_id_format_and_uniqueness() {
        let first = new_run_id();
        let second = new_run_id();
        assert_ne!(first, second);

        let parts: Vec<&str> = first.split('-').collect();
        assert_eq!(parts.len(), 3, "run_id should have 3 dash-separated parts");
        assert!(parts[0].ends_with('Z'));
        assert_eq!(parts[1], std::process::id().to_string());
        assert_eq!(parts[2].len(), 8);
        assert!(parts[2].chars().all(|c| c.is_ascii_hexdigit()));
    }
}
