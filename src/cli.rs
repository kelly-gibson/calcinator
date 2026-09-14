//! Command-line interface and top-level run dispatch.

use crate::tools;
use anyhow::Context;
use clap::Parser;
use std::io::IsTerminal;
use std::path::{Path, PathBuf};

/// `pool` — a coding & research agent harness (RLM + Continual Harness).
#[derive(Parser, Clone, Debug)]
#[command(
    name = "pool",
    bin_name = "pool",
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

    /// Provider backend. Only `openai` (OpenAI-compatible) is supported.
    #[arg(long, default_value = "openai")]
    pub provider: String,

    /// Session workspace directory holding `.pool/` (default: ~/.pool).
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
}

/// The session root directory. The harness lives in `root/.pool/`.
pub fn default_workspace() -> PathBuf {
    if let Ok(dir) = std::env::var("POOL_WORKSPACE") {
        return PathBuf::from(dir);
    }
    std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("."))
}

/// Path to the `.pool/` state directory under a session root.
fn pool_dir(root: &Path) -> PathBuf {
    root.join(".pool")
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
    let dir = pool_dir(&root);
    std::fs::create_dir_all(&dir).ok();

    if cfg.check {
        let harness = crate::harness::ensure_harness(&dir)?;
        let ctx = crate::ContextStore::load(&dir);
        println!("pool workspace: {}", root.display());
        println!("pool state dir: {}", dir.display());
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

    if cfg.provider != "openai" {
        anyhow::bail!("unsupported provider `{}` (set OPENAI_API_KEY + OPENAI_BASE_URL for openai)", cfg.provider);
    }

    let harness = crate::harness::ensure_harness(&dir)
        .with_context(|| format!("initializing harness in {}", dir.display()))?;
    let factory = crate::ModelFactory::from_env()
        .context("building model factory (set OPENAI_API_KEY)")?;
    let state = crate::PoolState::with_factory(factory, harness, cfg.clone());

    let agent = crate::agent::build_main_agent(&state);
    state.save_all();

    if let Some(prompt) = &cfg.prompt {
        crate::repl::run_single(&state, &agent, prompt).await?;
    } else if cfg.tty && std::io::stdin().is_terminal() {
        crate::tui::run(&state, &agent).await?;
    } else if cfg.no_tty {
        crate::repl::run_repl(&state, &agent).await?;
    } else if std::io::stdin().is_terminal() {
        crate::tui::run(&state, &agent).await?;
    } else {
        crate::repl::run_repl(&state, &agent).await?;
    }

    state.save_all();
    Ok(())
}
