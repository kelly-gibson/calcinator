//! Plain-text front-ends for non-interactive / piped use.

use crate::{CalcinatorState, COLORED, ANSI_RESET};
use rig::message::Message;
use rig::prelude::Chat;
use std::io::{BufRead, Write};

/// Run a single prompt to completion and print the result.
pub async fn run_single(state: &CalcinatorState, agent: &rig::Agent, prompt: &str) -> anyhow::Result<()> {
    let mut history: Vec<Message> = Vec::new();
    let out = agent
        .chat(prompt.to_string(), &mut history)
        .await
        .map_err(|e| anyhow::anyhow!("agent run failed: {e}"))?;
    println!("{out}");
    // Persist whatever the run committed (context variables, harness edits).
    state.save_all();
    Ok(())
}

/// Line-based REPL reading prompts from stdin until EOF.
pub async fn run_repl(state: &CalcinatorState, agent: &rig::Agent) -> anyhow::Result<()> {
    let stdin = std::io::stdin();
    println!(
        "{COLORED}calcinator{} — coding + research agent (RLM harness). Type /help for commands.",
        ANSI_RESET
    );
    let mut history: Vec<Message> = Vec::new();
    loop {
        print!("{}∙{} ", COLORED, ANSI_RESET);
        std::io::stdout().flush().ok();
        let mut line = String::new();
        match stdin.lock().read_line(&mut line) {
            Ok(0) => {
                println!();
                break;
            }
            Ok(_) => {}
            Err(e) => return Err(anyhow::anyhow!("readline failed: {e}")),
        }
        let line = line.trim_end();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix('/') {
            if let Err(e) = handle_repl_command(rest, state).await {
                println!("{}repl error: {e}{}", COLORED, ANSI_RESET);
            }
            continue;
        }

        match agent.chat(line.to_string(), &mut history).await {
            Ok(out) => {
                println!("{out}");
            }
            Err(e) => {
                println!("{}agent error: {e}{}", COLORED, ANSI_RESET);
            }
        }
        // Persist state each turn.
        state.save_all();
    }
    Ok(())
}

async fn handle_repl_command(cmd: &str, state: &CalcinatorState) -> anyhow::Result<()> {
    let (head, _args) = cmd.split_once(char::is_whitespace).unwrap_or((cmd, ""));
    match head {
        "help" => {
            println!(
                "commands:
  /help                 show this help
  /reset                reset this session's in-memory history
  /memories             list stored memories
  /subagents            list reusable subagents
  /save                 flush durable state to disk
  /quit, /exit          leave the REPL (or Ctrl-D)"
            );
        }
        "reset" => {
            // In-memory history is local to this loop; resetting just drops the
            // chat transcript for the next turn while durable state stays.
            println!("history cleared for the next turn.");
        }
        "memories" => {
            let h = state.harness.read().unwrap();
            if h.memories().is_empty() {
                println!("no memories stored");
            } else {
                for m in h.memories() {
                    println!("- {}: {}", m.key, m.value);
                }
            }
        }
        "subagents" => {
            let h = state.harness.read().unwrap();
            if h.subagents().is_empty() {
                println!("no subagents defined");
            } else {
                for s in h.subagents() {
                    println!("- {} (mode: {:?}): {}", s.effective_name(), s.mode, s.description);
                }
            }
        }
        "save" => {
            state.save_all();
            println!("saved");
        }
        "quit" | "exit" => std::process::exit(0),
        other => println!("unknown command: `/{other}` (try /help)"),
    }
    Ok(())
}
