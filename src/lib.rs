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
pub mod plan;
pub mod pipeline;
pub mod prompts;
pub mod provider;
pub mod repl;
pub mod subagent;
pub mod tui;
pub mod tools;

use serde::{Deserialize, Serialize};
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, RwLock};

use crate::pipeline::Pipeline;
pub use crate::cli::Config;
pub use crate::error::ToolError;
pub use crate::harness::{
    ContinualHarness, HarnessState, MemoryEntry, SubAgentSpec, SupplementalPrompt, Skill,
    Reflection,
};
pub use crate::context::ContextStore;
pub use crate::provider::ModelFactory;
pub use crate::plan::{DagExecutor, Plan, PlanNode, ToolHandle, run_plan};
pub use crate::prompts::{PromptBrief, Template, TEMPLATES, route_template};
pub use crate::pipeline::{
    ContextPruner, Effect, ForwardModel, Pipeline as EfferenceLayer, Prediction,
    SensoryError, StateEstimator, SystemState, to_dynamic_pipelined,
};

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
    /// Efference layer: forward model + state estimator + corollary-discharge
    /// pruner. Updated on every tool call and persisted to
    /// `.calcinator/pipeline.json`.
    pub pipeline: Arc<RwLock<Pipeline>>,
    /// Recursion depth counter for `spawn_sub_agent`.
    pub depth: Arc<AtomicUsize>,
    pub config: Arc<Config>,
}

impl CalcinatorState {
    pub fn with_factory(factory: ModelFactory, harness: ContinualHarness, config: Config) -> Self {
        let dir = harness.dir().to_path_buf();
        Self {
            factory: Arc::new(factory),
            context: Arc::new(RwLock::new(ContextStore::load(&dir))),
            harness: Arc::new(RwLock::new(harness)),
            pipeline: Arc::new(RwLock::new(Pipeline::load(&dir))),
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

    /// Persist durable state (context variables + harness + efference layer).
    /// Best-effort: logs failures rather than failing the run.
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
        if let Err(e) = self.pipeline.write().unwrap().save(&dir) {
            tracing_or_eprint(&format!("calcinator: failed to save pipeline state: {e}"));
        }
    }

    #[cfg(test)]
    /// Build a fully-initialized state in a temp workspace. Only touches the
    /// model factory when a subagent is actually spawned — pure-tool (ctx,
    /// harness, pipeline) operations are fully offline.
    pub fn test_state(dir: std::path::PathBuf) -> Self {
        use crate::harness::ensure_harness;
        // A dummy key is enough: the reqwest client is lazy and never makes a
        // request unless a tool actually calls the model.
        unsafe { std::env::set_var("OPENAI_API_KEY", "test-key-for-unit-tests"); }
        let harness = ensure_harness(&dir).expect("ensure_harness in test_state");
        let factory = crate::ModelFactory::from_env().expect("from_env in test_state");
        Self::with_factory(factory, harness, crate::cli::Config { prompt: None, model: None, provider: "openai".into(), workspace: None, max_turns: 6, max_tokens: 128, tty: false, no_tty: true, check: false, list_tools: false, plan: None })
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
