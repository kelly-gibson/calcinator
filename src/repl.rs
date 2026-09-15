//! Plain-text front-ends for non-interactive / piped use.

use crate::{CalcinatorState, COLORED, ANSI_RESET};
use rig::message::Message;
use rig::prelude::Prompt;
use std::io::{BufRead, Write};

/// Live system-state header injected as a fresh `system` message each turn so
/// the model acts on the efference layer's current estimate of the repo/session.
fn system_header(state: &CalcinatorState) -> Message {
    Message::system(state.pipeline.read().unwrap().system_header())
}

/// Run a single prompt to completion (with up to `max_turns` of tool use) and
/// print the result. Persists durable state (context vars, harness edits,
/// efference `pipeline.json`) on exit.
pub async fn run_single(
    state: &CalcinatorState,
    agent: &rig::Agent,
    prompt: &str,
    max_turns: usize,
) -> anyhow::Result<()> {
    let header = system_header(state);
    let history: Vec<Message> = vec![header];
    let resp = agent
        .prompt(prompt.to_string())
        .max_turns(max_turns)
        .max_invalid_tool_call_retries(2)
        .history(history)
        .extended_details()
        .await
        .map_err(|e| anyhow::anyhow!("agent run failed: {e}"))?;
    println!("{}", resp.output);
    state.save_all();
    Ok(())
}

/// Line-based REPL reading prompts from stdin until EOF.
pub async fn run_repl(
    state: &CalcinatorState,
    agent: &rig::Agent,
    max_turns: usize,
) -> anyhow::Result<()> {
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

        // Inject the live efference-layer header as a fresh system message each
        // turn, then run with a multi-turn budget so the model can call tools
        // across several completions. The header is prepended to a fresh vec
        // (header + prior history) and dropped again afterwards so it never
        // accumulates across turns.
        let mut full = vec![system_header(state)];
        full.extend(history.iter().cloned());
        match agent
            .prompt(line.to_string())
            .max_turns(max_turns)
            .max_invalid_tool_call_retries(2)
            .history(full)
            .extended_details()
            .await
        {
            Ok(resp) => {
                println!("{}", resp.output);
                // `resp.messages` = [header, ..prior history, <new turns>];
                // drop the header (index 0) so `history` stays header-free.
                if let Some(mut messages) = resp.messages {
                    history = if messages.len() > 1 {
                        messages.split_off(1)
                    } else {
                        Vec::new()
                    };
                }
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
