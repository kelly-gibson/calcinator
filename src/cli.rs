//! Command-line interface and top-level run dispatch.

use crate::tools;
use anyhow::Context;
use clap::Parser;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};

/// `calcinator` — a coding & research agent harness (RLM + Continual Harness).
#[derive(Parser, Clone, Debug)]
#[command(
    name = "calcinator",
    bin_name = "calcinator",
    version,
    about = "A coding and research agent built around the Recursive Language Model and the Continual Harness."
)]
pub struct Config {
    /// Run a single prompt in text mode (non-interactive).
    #[arg(value_name = "PROMPT")]
    pub prompt: Option<String>,

    /// Model to use (e.g. `gpt-4o`, `google/gemini-2.0-flash`). Overrides OPENAI_MODEL.
    #[arg(long)]
    pub model: Option<String>,

    /// Provider backend: `openai` (OpenAI-compatible, default) or `poolside`
    /// (Poolside's `https://inference.poolside.ai/v1` endpoint, using the
    /// desktop app's credential store or `POOLSIDE_API_KEY`).
    #[arg(long, default_value = "openai")]
    pub provider: String,

    /// Session workspace directory holding `.calcinator/` (default: ~/.calcinator).
    #[arg(long, value_name = "DIR")]
    pub workspace: Option<PathBuf>,

    /// Max tool-execution turns for the main agent per prompt.
    #[arg(long, default_value_t = 50)]
    pub max_turns: usize,

    /// Max generation tokens per completion.
    #[arg(long, default_value_t = 8192)]
    pub max_tokens: u64,

    /// Force the TUI even if stdin is detected as non-tty (use with care).
    #[arg(long)]
    pub tty: bool,

    /// Force the text REPL instead of the TUI.
    #[arg(long)]
    pub no_tty: bool,

    /// Print harness + tool summary and exit (does not need a model key).
    #[arg(long)]
    pub check: bool,

    /// List known tool names and exit.
    #[arg(long)]
    pub list_tools: bool,

    /// Run a Phase-3 deliberative plan: a planner agent emits a JSON DAG of tool
    /// calls, then `DagExecutor` runs it deterministically through the efference
    /// pipeline (forward model + state estimator + corollary discharge).
    #[arg(long, value_name = "PLAN_GOAL")]
    pub plan: Option<String>,
}

/// The session root directory. The harness lives in `root/.calcinator/`.
pub fn default_workspace() -> PathBuf {
    // `CALCINATOR_WORKSPACE` is primary; `POOL_WORKSPACE` kept as a legacy alias.
    for var in ["CALCINATOR_WORKSPACE", "POOL_WORKSPACE"] {
        if let Ok(dir) = std::env::var(var) && !dir.is_empty() {
            return PathBuf::from(dir);
        }
    }
    std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("."))
}

/// Path to the `.calcinator/` state directory under a session root.
fn state_dir(root: &Path) -> PathBuf {
    root.join(".calcinator")
}

/// Entry point used by the binary.
pub async fn run() -> anyhow::Result<()> {
    let cfg = Config::parse();

    if cfg.list_tools {
        for n in tools::ALL_TOOL_NAMES {
            println!("{n}");
        }
        return Ok(());
    }

    let root = cfg.workspace.clone().unwrap_or_else(default_workspace);
    let dir = state_dir(&root);
    std::fs::create_dir_all(&dir).ok();

    if cfg.check {
        let harness = crate::harness::ensure_harness(&dir)?;
        let ctx = crate::ContextStore::load(&dir);
        println!("calcinator workspace: {}", root.display());
        println!("calcinator state dir: {}", dir.display());
        println!(
            "harness: {} prompts, {} memories, {} skills, {} subagents, {} reflections",
            harness.state.prompts.len(),
            harness.state.memories.len(),
            harness.state.skills.len(),
            harness.state.subagents.len(),
            harness.state.reflections.len(),
        );
        println!("context: {} variable(s)", ctx.vars.len());
        println!("tools: {} available", tools::ALL_TOOL_NAMES.len());
        // Don't require a model key for --check.
        return Ok(());
    }

    if cfg.provider != "openai" && cfg.provider != "poolside" {
        anyhow::bail!(
            "unsupported provider `{}` (use --provider openai | poolside)",
            cfg.provider
        );
    }

    let harness = crate::harness::ensure_harness(&dir)
        .with_context(|| format!("initializing harness in {}", dir.display()))?;
    let factory = crate::ModelFactory::from_config(&cfg.provider, cfg.model.as_deref())
        .context("building model factory (set OPENAI_API_KEY or POOLSIDE_API_KEY)")?;
    let state = crate::CalcinatorState::with_factory(factory, harness, cfg.clone());

    let agent = crate::agent::build_main_agent(&state);
    state.save_all();

    if let Some(goal) = &cfg.plan {
        // Phase-3: planner agent emits a JSON DAG, DagExecutor runs it.
        let summary = crate::plan::run_plan(&state, goal).await?;
        println!("{summary}");
        state.save_all();
        return Ok(());
    }

    if let Some(prompt) = &cfg.prompt {
        crate::repl::run_single(&state, &agent, prompt, cfg.max_turns).await?;
    } else if cfg.tty && std::io::stdin().is_terminal() {
        crate::tui::run(&state, &agent).await?;
    } else if cfg.no_tty {
        crate::repl::run_repl(&state, &agent, cfg.max_turns).await?;
    } else if std::io::stdin().is_terminal() {
        crate::tui::run(&state, &agent).await?;
    } else {
        crate::repl::run_repl(&state, &agent, cfg.max_turns).await?;
    }

    state.save_all();
    Ok(())
}
