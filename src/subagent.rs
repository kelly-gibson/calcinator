//! Recursive subagents (the RLM *programmatic tool /sub-agent calling* model).
//!
//! A subagent is a fresh `rig::Agent` with its own context window. The
//! supervisor invokes it via `spawn_sub_agent`; the subagent runs to completion
//! and only its final summary returns to the supervisor — the RLM "context
//! folding" primitive. Two context modes (per * Organizing Context in a
//! Multi-Agent Harness*):
//! - `isolated`: a clean window; the subagent sees only the task.
//! - `fork`: the named context variables are piped in as the subagent's prior
//!   conversation turns, then the task is appended as a user message — a
//!   continuation that keeps only the summary.

use crate::agent;
use crate::tools;
use crate::{CalcinatorState, SubAgentMode, SubAgentSpec, ToolError, MAX_SUBAGENT_DEPTH};
use rig::prelude::*;
use std::sync::atomic::Ordering;

/// Build a subagent `Agent` from a spec + resolved overrides.
pub fn build_subagent(
    state: &CalcinatorState,
    spec: &SubAgentSpec,
    model_override: Option<&str>,
) -> rig::Agent {
    let model = state
        .factory
        .resolve_model(model_override.or(spec.model.as_deref()));
    let preamble = assemble_preamble(spec);
    let max_tokens = spec.max_tokens.unwrap_or(state.config.max_tokens);
    let catalog = tools::catalog_filtered(state.clone(), &spec.tools);
    agent::new_agent(&state.factory, &preamble, &model, max_tokens, catalog)
}

fn assemble_preamble(spec: &SubAgentSpec) -> String {
    let mut p = spec.preamble.clone();
    if !spec.system.is_empty() {
        if !p.is_empty() {
            p.push_str("\n\n");
        }
        p.push_str(spec.system.trim());
    }
    if p.trim().is_empty() {
        p = format!(
            "You are a specialized subagent: {}. Return a concise, well-scoped final answer. Do your work carefully; you only get one summary back to the supervisor.",
            spec.description
        );
    }
    p
}

fn parse_mode(s: Option<&str>) -> Option<SubAgentMode> {
    match s.map(|s| s.to_ascii_lowercase()).as_deref() {
        Some("isolated") => Some(SubAgentMode::Isolated),
        Some("fork") => Some(SubAgentMode::Fork),
        Some(other) => {
            tracing_or_eprint(&format!(
                "calcinator: unknown subagent mode `{other}`, defaulting to isolated"
            ));
            None
        }
        None => None,
    }
}

fn tracing_or_eprint(msg: &str) {
    eprintln!("{msg}");
}

/// Run a named subagent to completion and return its summary.
pub async fn spawn(
    state: &CalcinatorState,
    name: &str,
    task: &str,
    mode_str: Option<&str>,
    task_vars: &[String],
    model: Option<&str>,
    max_turns: Option<usize>,
) -> Result<String, ToolError> {
    let mode = parse_mode(mode_str).unwrap_or_default();

    // Recursion depth guard (RLM nesting limit).
    let prev = state.depth.fetch_add(1, Ordering::SeqCst);
    if prev >= MAX_SUBAGENT_DEPTH {
        state.depth.fetch_sub(1, Ordering::SeqCst);
        return Err(ToolError::msg(format!(
            "subagent recursion depth limit ({MAX_SUBAGENT_DEPTH}) reached"
        )));
    }

    // Resolve the spec (must be registered).
    let spec = {
        let h = state.harness.read().unwrap();
        h.state
            .get_subagent(name)
            .cloned()
            .ok_or_else(|| {
                ToolError::msg(format!(
                    "no subagent named `{name}` is defined; register one with harness_define_subagent"
                ))
            })?
    };

    let agent = build_subagent(state, &spec, model);

    // Seed prior context for a `fork` subagent (and the live system-state header
    // for every subagent, so the efference loop is visible to delegates too).
    let mut history: Vec<Message> = Vec::new();
    history.push(Message::system(state.pipeline.read().unwrap().system_header()));
    if mode == SubAgentMode::Fork {
        for v in task_vars {
            let val = {
                let ctx = state.context.read().unwrap();
                ctx.get_owned(v)
            };
            match val {
                Some(v) => history.push(Message::user(format!(
                    "[context variable `{v}`]\n{v}"
                ))),
                None => {
                    state.depth.fetch_sub(1, Ordering::SeqCst);
                    return Err(ToolError::msg(format!(
                        "fork subagent requested missing context variable `{v}`"
                    )));
                }
            }
        }
    }

    let turns = max_turns
        .or(spec.max_turns)
        .unwrap_or(state.config.max_turns);

    let resp = agent
        .prompt(Message::user(task))
        .history(history)
        .max_turns(turns)
        .max_invalid_tool_call_retries(2)
        .extended_details()
        .await
        .map_err(|e| ToolError::msg(format!("subagent run failed: {e}")))?;

    state.depth.fetch_sub(1, Ordering::SeqCst);

    let out = resp.output().to_string();
    let usage = resp.usage();
    Ok(format!(
        "{out}\n\n[subagent `{name}` (mode: {mode:?}, turns: {turns}, model: {model}). usage: {input} in / {output} out tokens]",
        out = out,
        name = spec.effective_name(),
        mode = mode,
        turns = turns,
        model = model.unwrap_or(&state.factory.default_model),
        input = usage.input_tokens,
        output = usage.output_tokens
    ))
}
