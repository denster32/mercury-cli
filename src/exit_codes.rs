//! Typed CLI exit codes and error classification for Mercury CLI.
//!
//! Exit code contract:
//! - `0`: Success
//! - `1`: General internal or runtime failure
//! - `2`: Usage or argument validation error (including clap errors and invalid `--reasoning-effort`)
//! - `3`: Configuration missing or invalid (`config get` missing key, `config validate` failure, missing `.mercury/`)
//! - `4`: Verification or patch-application failure (`fix` did not apply or `final_bundle_verified == false`)
//! - `5`: External API, timeout, or budget exhaustion error

use std::process::ExitCode;

use serde_json::{json, Value};
use thiserror::Error;

use crate::api::ApiError;
use crate::engine::EngineError;
use crate::verification::VerificationError;

/// Typed process exit codes for Mercury CLI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum CliExitCode {
    /// Command completed successfully.
    Success = 0,
    /// General internal or runtime failure.
    GeneralError = 1,
    /// Usage or argument validation error.
    UsageError = 2,
    /// Configuration missing or invalid.
    ConfigError = 3,
    /// Verification or patch-application failure.
    VerificationFailed = 4,
    /// External API, timeout, or budget exhaustion error.
    ExternalApiError = 5,
}

impl CliExitCode {
    /// Return the raw numeric exit code.
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// Return the numeric exit code as an `i32` for process assertions.
    pub const fn as_i32(self) -> i32 {
        self as i32
    }
}

impl From<CliExitCode> for ExitCode {
    fn from(value: CliExitCode) -> Self {
        ExitCode::from(value.code())
    }
}

/// Typed top-level CLI error mapped deterministically to [`CliExitCode`].
#[derive(Debug, Error)]
pub enum CliError {
    /// General internal or runtime failure (exit code 1).
    #[error("{0}")]
    General(String),

    /// Usage or argument validation error (exit code 2).
    #[error("{0}")]
    Usage(String),

    /// Configuration missing or invalid (exit code 3).
    #[error("{0}")]
    ConfigError(String),

    /// Verification or patch-application failure (exit code 4).
    #[error("{0}")]
    VerificationFailed(String),

    /// External API, timeout, or budget exhaustion error (exit code 5).
    #[error("{0}")]
    ExternalApi(String),
}

impl CliError {
    /// Map this error variant to its typed [`CliExitCode`].
    pub const fn exit_code(&self) -> CliExitCode {
        match self {
            Self::General(_) => CliExitCode::GeneralError,
            Self::Usage(_) => CliExitCode::UsageError,
            Self::ConfigError(_) => CliExitCode::ConfigError,
            Self::VerificationFailed(_) => CliExitCode::VerificationFailed,
            Self::ExternalApi(_) => CliExitCode::ExternalApiError,
        }
    }

    /// Return a stable machine-readable error kind identifier.
    pub const fn kind(&self) -> &'static str {
        match self {
            Self::General(_) => "general_error",
            Self::Usage(_) => "usage_error",
            Self::ConfigError(_) => "config_error",
            Self::VerificationFailed(_) => "verification_failed",
            Self::ExternalApi(_) => "external_api_error",
        }
    }

    /// Render this error as a structured JSON error envelope for `--json` mode.
    pub fn to_json_envelope(&self) -> Value {
        json!({
            "error": {
                "code": self.exit_code().code(),
                "kind": self.kind(),
                "message": self.to_string(),
            }
        })
    }

    /// Convert an [`anyhow::Error`] into a typed [`CliError`], preserving any
    /// explicitly constructed [`CliError`] or classifying known domain errors.
    pub fn from_anyhow(err: anyhow::Error) -> Self {
        let err = match err.downcast::<Self>() {
            Ok(cli_err) => return cli_err,
            Err(err) => err,
        };

        let message = format!("{err:#}");

        for cause in err.chain() {
            if let Some(api_err) = cause.downcast_ref::<ApiError>() {
                return classify_api_error(api_err, message);
            }
            if let Some(engine_err) = cause.downcast_ref::<EngineError>() {
                return classify_engine_error(engine_err, message);
            }
            if let Some(VerificationError::Api(api_err)) = cause.downcast_ref::<VerificationError>()
            {
                return classify_api_error(api_err, message);
            }
            if cause.downcast_ref::<reqwest::Error>().is_some() {
                return Self::ExternalApi(message);
            }
            if cause.downcast_ref::<toml::de::Error>().is_some()
                || cause.downcast_ref::<toml_edit::TomlError>().is_some()
            {
                return Self::ConfigError(message);
            }
        }

        Self::General(message)
    }
}

fn classify_api_error(api_err: &ApiError, message: String) -> CliError {
    match api_err {
        ApiError::MissingApiKey(_) => CliError::ConfigError(message),
        ApiError::Http(_)
        | ApiError::ApiStatus { .. }
        | ApiError::JsonParse(_)
        | ApiError::SchemaViolation(_)
        | ApiError::BudgetExceeded { .. }
        | ApiError::MaxRetries(_) => CliError::ExternalApi(message),
    }
}

fn classify_engine_error(engine_err: &EngineError, message: String) -> CliError {
    match engine_err {
        EngineError::Api(api_err) => classify_api_error(api_err, message),
        EngineError::BudgetExceeded { .. } => CliError::ExternalApi(message),
        EngineError::VerificationFailed { .. }
        | EngineError::ParseError(_)
        | EngineError::TestFailure(_)
        | EngineError::LintFailure(_) => CliError::VerificationFailed(message),
        EngineError::Db(_)
        | EngineError::Thermal(_)
        | EngineError::Repo(_)
        | EngineError::Io(_) => CliError::General(message),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exit_code_table_matches_contract() {
        assert_eq!(CliExitCode::Success.code(), 0);
        assert_eq!(CliExitCode::GeneralError.code(), 1);
        assert_eq!(CliExitCode::UsageError.code(), 2);
        assert_eq!(CliExitCode::ConfigError.code(), 3);
        assert_eq!(CliExitCode::VerificationFailed.code(), 4);
        assert_eq!(CliExitCode::ExternalApiError.code(), 5);

        assert_eq!(ExitCode::from(CliExitCode::Success), ExitCode::from(0));
        assert_eq!(
            ExitCode::from(CliExitCode::VerificationFailed),
            ExitCode::from(4)
        );
    }

    #[test]
    fn from_anyhow_preserves_typed_cli_error() {
        let err: anyhow::Error = CliError::ConfigError("missing key".to_string()).into();
        let classified = CliError::from_anyhow(err);
        assert_eq!(classified.exit_code(), CliExitCode::ConfigError);
        assert_eq!(classified.to_string(), "missing key");
    }

    #[test]
    fn from_anyhow_classifies_api_and_budget_errors_as_external_api() {
        let status_err: anyhow::Error = ApiError::ApiStatus {
            status: 503,
            body: "unavailable".to_string(),
        }
        .into();
        assert_eq!(
            CliError::from_anyhow(status_err).exit_code(),
            CliExitCode::ExternalApiError
        );

        let budget_err: anyhow::Error = EngineError::BudgetExceeded {
            spent: 0.55,
            limit: 0.50,
        }
        .into();
        assert_eq!(
            CliError::from_anyhow(budget_err).exit_code(),
            CliExitCode::ExternalApiError
        );

        let missing_key: anyhow::Error =
            ApiError::MissingApiKey("INCEPTION_API_KEY".to_string()).into();
        assert_eq!(
            CliError::from_anyhow(missing_key).exit_code(),
            CliExitCode::ConfigError
        );
    }

    #[test]
    fn from_anyhow_classifies_verification_errors() {
        let err: anyhow::Error = EngineError::VerificationFailed {
            reason: "tests failed".to_string(),
        }
        .into();
        assert_eq!(
            CliError::from_anyhow(err).exit_code(),
            CliExitCode::VerificationFailed
        );
    }

    #[test]
    fn from_anyhow_falls_back_to_general_error() {
        let err = anyhow::anyhow!("unexpected runtime failure");
        assert_eq!(
            CliError::from_anyhow(err).exit_code(),
            CliExitCode::GeneralError
        );
    }

    #[test]
    fn json_envelope_contains_code_kind_and_message() {
        let err = CliError::VerificationFailed("patch not applied".to_string());
        let envelope = err.to_json_envelope();
        assert_eq!(envelope["error"]["code"], 4);
        assert_eq!(envelope["error"]["kind"], "verification_failed");
        assert_eq!(envelope["error"]["message"], "patch not applied");
    }
}
