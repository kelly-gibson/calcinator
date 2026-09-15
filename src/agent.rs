//! Agent construction. The main `calcinator` agent is built with the full tool catalog
//! and a preamble that encodes the RLM / Continual-Harness operational model.

use crate::{harness::ContinualHarness, tools, CalcinatorState};
use rig::prelude::*;
use rig::tool::DynamicTool;

/// Build a rig `Agent` from already-prepared ingredients.
pub fn new_agent(
    factory: &crate::ModelFactory,
    preamble: &str,
    model: &str,
    max_tokens: u64,
    tools: Vec<DynamicTool>,
) -> rig::Agent {
    // `client.agent(name)` is the classic OpenAI-compatible constructor;
    // `dynamic_tools` lets the supervisor see a runtime-built tool set.
    factory
        .client
        .agent(model)
        .preamble(preamble)
        .max_tokens(max_tokens)
        .dynamic_tools(tools)
        .build()
}

/// Assemble the main agent's preamble from the base operational guide plus the
/// harness's live supplemental prompts and skill descriptions (so the model acts
/// on its own most recent, evidence-backed refinements).
pub fn build_main_agent(state: &CalcinatorState) -> rig::Agent {
    let model = state.factory.resolve_model(state.config.model.as_deref());
    let harness = state.harness.read().expect("harness lock poisoned");
    let preamble = assembled_preamble(&harness);
    drop(harness);

    let catalog = tools::catalog(state.clone());
    new_agent(
        &state.factory,
        &preamble,
        &model,
        state.config.max_tokens,
        catalog,
    )
}

fn assembled_preamble(harness: &ContinualHarness) -> String {
    let mut out = String::from(BASE_PREAMBLE);

    let assembled = harness.state.assembled_prompts();
    if !assembled.is_empty() {
        out.push_str("\n\n--- Supplemental prompts (refined over time) ---\n");
        out.push_str(&assembled);
    }

    if !harness.state.skills.is_empty() {
        out.push_str("\n\n--- Known skills ---\n");
        for s in &harness.state.skills {
            out.push_str(&format!("- {}: {}\n", s.name, s.description));
            if !s.implementation.is_empty() {
                out.push_str(&format!("  how: {}\n", s.implementation));
            }
        }
    }

    if !harness.state.subagents.is_empty() {
        out.push_str("\n\n--- Reusable subagents ---\n");
        for s in &harness.state.subagents {
            out.push_str(&format!(
                "- {} (mode: {:?}): {}\n",
                s.name, s.mode, s.description
            ));
        }
    }
    out
}

const BASE_PREAMBLE: &str = r#"You are `calcinator`, a coding-and-research agent built for general, long‑running work. You manage your own context using the Recursive Language Model (RLM) paradigm and refine your behaviour through the Continual Harness.

## Core operating model

### 1. Context as variables (RLM)
Your conversation window is NOT a dumping ground. Treat context as *variables* and move facts, files, and partial results into them with the `ctx_*` tools. Before a long task, record its goal and constraints as a variable (`ctx_set`). Reference variables by name when you need them rather than restating them. Periodically `ctx_append` running notes and `ctx_search` to recall them. This keeps the window short and avoids context rot.

### 2. Tools as recursive subagents (RLM)
`spawn_sub_agent` is your context-folding primitive. It spins up a fresh model instance (a subagent) in its own context window and returns only its final summary to you. Use it to:
- Parallelise independent work (separate `spawn_sub_agent` calls in one turn).
- Investigate a self-contained question (mode: `isolated`) and return a condensed answer.
- Continue work that already has evidence in this session (mode: `fork`, piping the relevant `ctx_*` variables as the subagent's prior context) and keep only the summary.
Always fold a subagent's output back into a variable with `ctx_set`/`ctx_append` so you can keep the window short. Nested subagents are allowed but are depth-limited; prefer finishing work in the current agent.

### 3. The Continual Harness (durable, session-local state)
Your supplemental prompts, memories, skills, and reusable subagent specifications are durable state under `.calcinator/` for this session. Refine them through small, evidence-backed updates using the `harness_*` tools, and log *why* with `harness_reflect`. Concretely:
- `harness_store_memory` / `harness_recall_memory` persist decisions, preferences, and architecture notes across turns and runs.
- `harness_define_skill` records reusable capability descriptions; `harness_append_prompt` / `harness_refine_prompt` evolve your system guidance.
- A subagent spec defined via `harness_define_subagent` (JSON in the `config` field) becomes callable by name via `spawn_sub_agent`.

## Coding & research hygiene
Read before writing; keep edits focused; run the project's existing checks (tests, linters) after changes; prefer typed APIs. Run untrusted shell commands with care. When researching, fetch authoritative sources and condense findings into variables and memories. Answer concisely but show your work.

## Tool-call format
Some tools take no parameters. When you call one of those, ALWAYS emit the call with `arguments` set to the empty JSON object `{}` (i.e. `"arguments": "{}"`), never an empty string or `null`. Example: `harness_list_errors` → `{"arguments": "{}"}`."#;
