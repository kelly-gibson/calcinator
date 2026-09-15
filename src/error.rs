//! Error types for calcinator.
use thiserror::Error;

/// Errors produced by builtin tools. Every tool returns `Result<Output,
/// ToolError>` so a tool failure becomes a model-visible tool error rather than
/// crashing the run.
#[derive(Debug, Error)]
pub enum ToolError {
    #[error("{0}")]
    Msg(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("http error: {0}")]
    Reqwest(#[from] reqwest::Error),
    #[error("task join error: {0}")]
    Join(#[from] tokio::task::JoinError),
    #[error("invalid argument: {0}")]
    Invalid(String),
    #[error("shell exited with status {status}: {stderr}")]
    Shell { status: String, stderr: String },
    #[error("harness/store error: {0}")]
    Anyhow(#[from] anyhow::Error),
}

impl ToolError {
    pub fn msg(s: impl Into<String>) -> Self {
        ToolError::Msg(s.into())
    }
}
