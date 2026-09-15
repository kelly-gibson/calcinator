//! `calcinator` — a coding and research agent harness built around two ideas:
//!
//! 1. **The Recursive Language Model (RLM).** Context is treated as *variables*
//!    (`ctx_*` tools) and work is delegated to *recursive subagents*
//!    (`spawn_sub_agent`), i.e. fresh model instances invoked as a function
//!    call from within the agent's own tool loop. Subagents run in a fresh
//!    context window and only a folded summary returns to the supervisor —
//!    keeping the window short and avoiding context rot over long-running work.
//!
//! 2. **The Continual Harness.** Supplemental prompts, memories, skills, and
//!    reusable subagent specifications are stored as durable, session-local
//!    state that the agent refines through small, evidence-backed updates
//!    (recorded in an append-only reflection log).
//!
//! Together these let `calcinator` do general, long-horizon coding and research work
//! while managing its own context. See `README.md` and `AGENTS.md`.

#![cfg_attr(docsrs, feature(doc_cfg))]

pub mod agent;
pub mod cli;
pub mod context;
pub mod error;
pub mod harness;
pub mod provider;
pub mod repl;
pub mod subagent;
pub mod tui;
pub mod tools;

use serde::{Deserialize, Serialize};
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, RwLock};

pub use crate::cli::Config;
pub use crate::error::ToolError;
pub use crate::harness::{
    ContinualHarness, HarnessState, MemoryEntry, SubAgentSpec, SupplementalPrompt, Skill,
    Reflection,
};
pub use crate::context::ContextStore;
pub use crate::provider::ModelFactory;

/// How a recursive subagent is seeded with context.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, Default, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum SubAgentMode {
    /// The subagent starts with a fresh context window; it sees only the task
    /// description (and any explicitly-piped variables). Context isolation.
    #[default]
    Isolated,
    /// The subagent inherits selected context variables from the supervisor
    /// (the RLM "prompt-as-a-variable" fold) as prior conversation turns, then
    /// receives the task. A forked continuation that yields one summary.
    Fork,
}

pub const CALCINATOR_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Terminal palette.
pub const COLORED: &str = "\x1b[38;5;33m";
pub const ANSI_RESET: &str = "\x1b[0m";

/// Maximum nesting depth for recursive subagents, to prevent runaway recursion.
pub const MAX_SUBAGENT_DEPTH: usize = 8;

/// Shared, interior-mutable state handed to every tool. Tools clone this cheaply
/// (it is a bundle of `Arc`s).
#[derive(Clone)]
pub struct CalcinatorState {
    pub factory: Arc<ModelFactory>,
    pub context: Arc<RwLock<ContextStore>>,
    pub harness: Arc<RwLock<ContinualHarness>>,
    /// Recursion depth counter for `spawn_sub_agent`.
    pub depth: Arc<AtomicUsize>,
    pub config: Arc<Config>,
}

impl CalcinatorState {
    pub fn with_factory(factory: ModelFactory, harness: ContinualHarness, config: Config) -> Self {
        Self {
            factory: Arc::new(factory),
            context: Arc::new(RwLock::new(ContextStore::load(harness.dir()))),
            harness: Arc::new(RwLock::new(harness)),
            depth: Arc::new(AtomicUsize::new(0)),
            config: Arc::new(config),
        }
    }

    /// Persist just the context variables to `.calcinator/ctx.json`.
    pub fn save_context(&self) {
        let dir = {
            let h = self.harness.read().unwrap();
            h.dir().to_path_buf()
        };
        if let Err(e) = self.context.read().unwrap().save(&dir) {
            tracing_or_eprint(&format!("calcinator: failed to save context: {e}"));
        }
    }

    pub fn default_max_turns(&self) -> usize {
        self.config.max_turns
    }

    /// Persist durable state (context variables + harness). Best-effort: logs
    /// failures rather than failing the run.
    pub fn save_all(&self) {
        let h = self.harness.read().unwrap();
        let dir = h.dir().to_path_buf();
        let ctx_dir = dir.clone();
        if let Err(e) = self.context.read().unwrap().save(&ctx_dir) {
            tracing_or_eprint(&format!("calcinator: failed to save context: {e}"));
        }
        if let Err(e) = h.save() {
            tracing_or_eprint(&format!("calcinator: failed to save harness: {e}"));
        }
    }
}

fn tracing_or_eprint(msg: &str) {
    if std::env::var("RUST_LOG").is_ok() {
        eprintln!("{msg}");
    }
}

/// Crate entry: run the configured front-end (TUI or plain REPL).
pub async fn run() -> anyhow::Result<()> {
    cli::run().await
}
