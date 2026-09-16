//! prompt-master principles, built into the `--plan` workflow.
//!
//! This module encodes the portable IP of the
//! [prompt-master](https://github.com/nidhinjs/prompt-master) skill directly
//! into calcinator's Phase-3 planner: a structured 9-dimension `PromptBrief`, a
//! 13-framework template registry (A–M) with routing logic, a model-recency
//! gate via `web_fetch`, a safe-techniques-only constraint, and a token-efficiency
//! audit. None of this is a standalone tool — it is guidance the planner agent
//! uses (and the DAG it emits exercises through the ordinary efference pipeline).
//!
//! A goal is detected as "prompt engineering" by [`is_prompt_engineering`]; when
//! so detected, [`prompt_engineering_preamble`] appends the full instruction set
//! (including the template registry) to the planner preamble so `--plan`
//! decomposes "write a prompt for X" into a DAG: extract brief → (clarify) →
//! route template → draft → web_fetch recency gate → token audit → assemble +
//! ctx_set + harness_store_memory. Each node is forward-model-checked, observed,
//! and pruned exactly like any coding task.

use serde::{Deserialize, Serialize};

/// The 9 dimensions prompt-master extracts before writing any prompt.
/// Stored as a JSON value in a `ctx_set` node so subagents can read/assert it.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Default)]
pub struct PromptBrief {
    /// Specific action — convert vague verbs to precise operations.
    pub task: String,
    /// Which AI system receives this prompt (Cursor, Midjourney, Claude…).
    pub target_tool: String,
    /// Shape, length, structure, filetype of the result.
    pub output_format: String,
    /// What MUST and MUST NOT happen, scope boundaries.
    pub constraints: String,
    /// What the user is providing alongside the prompt.
    pub input: String,
    /// Domain, project state, prior decisions from this session.
    pub context: String,
    /// Who reads the output and their technical level.
    pub audience: String,
    /// How to know the prompt worked — binary where possible.
    pub success_criteria: String,
    /// Desired input/output pairs for pattern lock.
    pub examples: String,
}

/// A prompt framework template (the prompt-master A–M library).
#[derive(Debug, Clone, Copy)]
pub struct Template {
    pub id: &'static str,
    pub name: &'static str,
    pub category: &'static str,
    pub best_for: &'static str,
}

/// The full 13-template library (A — M), in prompt-master order.
pub const TEMPLATES: &[Template] = &[
    Template { id: "A", name: "RTF", category: "short", best_for: "simple one-shot tasks" },
    Template { id: "B", name: "CO-STAR", category: "writing", best_for: "professional documents, business writing" },
    Template { id: "C", name: "RISEN", category: "project", best_for: "complex multi-step projects" },
    Template { id: "D", name: "CRISPE", category: "creative", best_for: "creative work, brand voice" },
    Template { id: "E", name: "Auditable Reasoning", category: "reasoning", best_for: "logic, math, analysis, debugging" },
    Template { id: "F", name: "Few-Shot", category: "structured", best_for: "consistent structured output, pattern replication" },
    Template { id: "G", name: "File-Scope", category: "coding-edit", best_for: "Cursor / Windsurf / Copilot — code editing" },
    Template { id: "H", name: "ReAct + Stop Conditions", category: "autonomous", best_for: "Claude Code / Devin — autonomous agents" },
    Template { id: "I", name: "Visual Descriptor", category: "image", best_for: "Midjourney / DALL-E / Stable Diffusion / Sora / Runway" },
    Template { id: "J", name: "Reference Image Editing", category: "image-edit", best_for: "editing an existing image with a reference" },
    Template { id: "K", name: "ComfyUI", category: "comfyui", best_for: "ComfyUI node-based image workflows" },
    Template { id: "L", name: "Prompt Decompiler", category: "adapt", best_for: "breaking down / adapting / splitting existing prompts" },
    Template { id: "M", name: "Current Claude Task Brief", category: "agent", best_for: "complex agentic tasks on current Claude models" },
];

/// Return the best-fit template id (A–M) for a brief's target + output signal.
pub fn route_template(target: &str, output_format: &str, category_hint: Option<&str>) -> &'static str {
    let t = target.to_ascii_lowercase();
    let o = output_format.to_ascii_lowercase();
    let hint = category_hint.unwrap_or("").to_ascii_lowercase();

    // Decompiler: the user explicitly asked to break down / adapt an existing prompt.
    if hint.contains("adapt") || hint.contains("decompile") || hint.contains("split")
        || t.contains("decompil")
        || (hint.contains("adapt") && o.contains("existing"))
    {
        return "L";
    }

    // Image / video generative tooling — distinguish "edit a reference" (J) from
    // "generate a new image" (I) and ComfyUI (K).
    let image_tool = t.contains("midjourney") || t.contains("dalle") || t.contains("dall-e")
        || t.contains("stable diffusion") || t.contains("sora") || t.contains("runway");
    if t.contains("comfyui") {
        return "K";
    }
    if image_tool {
        if o.contains("edit") || o.contains("change") || o.contains("angle") || o.contains("reference") {
            return "J";
        }
        return "I";
    }
    if (t.contains("reference image") || o.contains("edit"))
        && (t.contains("image") || o.contains("reference"))
    {
        return "J";
    }

    // Coding agents / editors.
    if t.contains("cursor") || t.contains("windsurf") || t.contains("copilot") {
        return "G";
    }
    if t.contains("claude code") || t.contains("devin") || t.contains("bolt") {
        return "H";
    }
    // Claude API → Claude Task Brief for complex agentic work.
    if t.contains("claude") {
        return "M";
    }

    // Content-shape overrides (stronger signal than the vendor).
    if o.contains("creative") || o.contains("brand") || o.contains("tone") {
        return "D";
    }
    if o.contains("reason") || o.contains("math") || o.contains("debug") || o.contains("analy") {
        return "E";
    }
    if o.contains("structured") || o.contains("table") || o.contains("json") || o.contains("csv") {
        return "F";
    }
    if o.contains("multi-step") || o.contains("sequence") || o.contains("workflow") {
        return "C";
    }

    // Generic chat-model fallback.
    if t.contains("chatgpt") || t.contains("gpt") || t.contains("gemini") {
        return "A";
    }
    "A"
}

/// Multi-word filler phrases removed verbatim (case-insensitive). These are
/// specific enough that substring removal can't mangle real content.
const MULTI_FILLERS: &[&str] = &[
    "please note that",
    "it is important to note that",
    "due to the fact",
    "as a means of",
    "in order to",
    "as mentioned previously",
    "make sure that",
    "be sure to",
    "kind of",
    "sort of",
];

/// Single-word fillers removed by whole-token match (word-boundary) so we never
/// eat substrings like "just" inside "justice" or "very" inside "everybody".
const SINGLE_FILLERS: &[&str] = &[
    "very",
    "really",
    "just",
    "simply",
    "actually",
    "basically",
    "basicly",
    "literally",
    "honestly",
];

/// Heuristic token-efficiency pass: strip fillers and collapse whitespace.
/// Conservative (never removes substantive content) — a starting point the
/// planner subagent can refine. Mirrors prompt-master's "strip every word that
/// doesn't change the output" audit.
pub fn audit_tokens(prompt: &str) -> String {
    let mut s = prompt.to_string();
    // 1) multi-word phrases (case-insensitive substring drain).
    for m in MULTI_FILLERS {
        loop {
            let idx = s.to_ascii_lowercase().find(m);
            match idx {
                Some(i) => {
                    s.drain(i..i + m.len());
                }
                None => break,
            }
        }
    }
    // 2) single-word tokens (word-boundary: trim trailing punctuation first).
    let singles: Vec<String> = SINGLE_FILLERS.iter().map(|s| s.to_ascii_lowercase()).collect();
    let cleaned: Vec<&str> = s
        .split_whitespace()
        .filter(|tok| {
            let t = tok.trim_end_matches(|c: char| !c.is_alphanumeric()).to_ascii_lowercase();
            !singles.iter().any(|f| f == &t)
        })
        .collect();
    let out = cleaned.join(" ");
    // collapse any runs of whitespace left by phrase removal.
    let mut collapsed = String::with_capacity(out.len());
    let mut prev_ws = false;
    for ch in out.chars() {
        if ch.is_whitespace() {
            if !prev_ws {
                collapsed.push(' ');
            }
            prev_ws = true;
        } else {
            collapsed.push(ch);
            prev_ws = false;
        }
    }
    collapsed.trim().to_string()
}

/// True when a `--plan` goal is a prompt-engineering request (activates the
/// prompt-master principles in the planner preamble).
pub fn is_prompt_engineering(goal: &str) -> bool {
    let g = goal.to_ascii_lowercase();
    let has_prompt = g.contains("prompt");
    has_prompt
        && (g.starts_with("write")
            || g.starts_with("help me write")
            || g.starts_with("generate")
            || g.starts_with("fix")
            || g.starts_with("optimize")
            || g.starts_with("improve")
            || g.starts_with("refine")
            || g.contains("prompt for ")
            || g.contains("prompt to ")
            || g.contains("fix my prompt")
            || g.contains("generate a prompt")
            || g.contains("help me write a prompt")
        )
}

/// The instruction block appended to the planner preamble when
/// [`is_prompt_engineering`] is true. Guides the planner to emit a DAG that
/// extracts a `PromptBrief`, optionally clarifies, routes a template, drafts,
/// runs a model-recency gate via `web_fetch`, audits tokens, and delivers the
/// result into context + memory. Framework names are *not* shown in the
/// delivered output. No literal JSON objects are embedded here (they would
/// compete with the "emit only the JSON plan" rule), and the JSON-only guard is
/// restated at the very end.
pub fn prompt_engineering_preamble() -> String {
    let registry = registry_table();
    format!(
        r#"--- PROMPT-ENGINEERING WORKFLOW (prompt-master principles) ---
If the user's request is to write / fix / improve / adapt / audit a prompt for some AI tool, expand it into a DAG that realizes the prompt-master pipeline. Do NOT activate these steps for ordinary coding tasks. The DAG must still be valid JSON — these notes only describe what the node tools should accomplish.

1. INTENT EXTRACTION — emit a ctx_set node with key "prompt_brief" and a value object holding the 9 dimensions of a PromptBrief: task, target_tool, output_format, constraints, input, context, audience, success_criteria, examples. Fill unknowns from the user's request; ask up to 3 clarifying questions via a spawn_sub_agent (fork) node ONLY if a critical dimension is unknown and cannot be inferred.
2. TEMPLATE ROUTING — choose ONE framework from the registry below by matching the target tool plus output shape. Framework names are internal: never surface them in the final delivered prompt. Prefer simpler, lower-fabrication techniques (role, few-shot, XML structure, grounding anchors, verification criteria). NEVER use Mixture-of-Experts, Tree/Graph of Thought, self-consistency, or layered chaining in a single-pass prompt.
3. DRAFT — a spawn_sub_agent (fork, seeded with prompt_brief) writes the prompt using the routed template.
4. MODEL RECURRENCY GATE — if the request mentions a model by name or needs "latest" behavior, call web_fetch on that provider's official docs and fold the current model/param facts back before finalizing (never invent a model slug, context size, or parameter).
5. TOKEN AUDIT — strip every word that does not change the output (fillers: please note that, due to the fact, in order to, very, really, just, simply, etc.); the audit step must output a leaner prompt.
6. DELIVER — a ctx_set node with key "prompt_final" holding the audited prompt, followed by a harness_store_memory node (key last_prompt::<target>) so the result is durable and retrievable. After these steps, the assembled output is the final copyable prompt block plus a one-line strategy note.

Template registry (id — framework — category — best for):
{registry}

Output ONLY the JSON plan object. Do not include the registry table, these notes, or any prose in your response."#,
        registry = registry,
    )
}

/// A markdown table of the 13 templates for the planner preamble.
pub fn registry_table() -> String {
    let mut rows = String::from("| id | framework | category | best for |\n|---|---|---|---|\n");
    for t in TEMPLATES {
        rows.push_str(&format!("| {} | {} | {} | {} |\n", t.id, t.name, t.category, t.best_for));
    }
    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn brief_round_trips_as_json() {
        let b = PromptBrief {
            task: "write a prompt".into(),
            target_tool: "Cursor".into(),
            output_format: "plain text, 1 prompt".into(),
            constraints: "no meta".into(),
            input: "refactor auth".into(),
            context: "node project".into(),
            audience: "senior dev".into(),
            success_criteria: "runs in cursor".into(),
            examples: "see ref".into(),
        };
        let v = serde_json::to_value(&b).unwrap();
        let back: PromptBrief = serde_json::from_value(v).unwrap();
        assert_eq!(back, b);
        assert_eq!(back.target_tool, "Cursor");
    }

    #[test]
    fn brief_default_is_empty() {
        let b = PromptBrief::default();
        assert!(b.task.is_empty() && b.target_tool.is_empty());
    }

    #[test]
    fn route_template_coding_agent_uses_react_or_file_scope() {
        assert_eq!(route_template("Claude Code", "build a CLI", None), "H");
        assert_eq!(route_template("Cursor", "edit auth module", None), "G");
        assert_eq!(route_template("GitHub Copilot", "fix types", None), "G");
        assert_eq!(route_template("Devin", "end-to-end test", None), "H");
    }

    #[test]
    fn route_template_image_tools() {
        assert_eq!(route_template("Midjourney", "a samurai in rain", None), "I");
        assert_eq!(route_template("DALL-E", "a logo", None), "I");
        assert_eq!(route_template("Stable Diffusion", "a landscape", None), "I");
        assert_eq!(route_template("ComfyUI", "node workflow", None), "K");
    }

    #[test]
    fn route_template_reference_image() {
        assert_eq!(route_template("Midjourney", "edit just the head angle", None), "J");
    }

    #[test]
    fn route_template_writing_and_reasoning() {
        assert_eq!(route_template("ChatGPT", "creative copy", Some("creative")), "D");
        assert_eq!(route_template("Claude", "debug this error", None), "M");
        assert_eq!(route_template("gpt-4o", "reason about this proof", None), "E");
        assert_eq!(route_template("ChatGPT", "structured table output", None), "F");
    }

    #[test]
    fn route_template_decompiler_when_adapting() {
        assert_eq!(route_template("any", "adapt existing prompt", Some("adapt")), "L");
    }

    #[test]
    fn route_template_multi_step_and_default() {
        assert_eq!(route_template("ChatGPT", "sequence of steps", None), "C");
        assert_eq!(route_template("unknown tool", "something", None), "A");
    }

    #[test]
    fn is_prompt_engineering_detects_requests() {
        assert!(is_prompt_engineering("write a prompt for Cursor to refactor auth"));
        assert!(is_prompt_engineering("fix my prompt for Midjourney"));
        assert!(is_prompt_engineering("help me write a prompt for Claude"));
        assert!(is_prompt_engineering("generate a prompt for DALL-E"));
        assert!(is_prompt_engineering("optimize this prompt for ChatGPT"));
        assert!(!is_prompt_engineering("build a todo app with React and Supabase"));
        assert!(!is_prompt_engineering("read Cargo.toml and summarize"));
        assert!(!is_prompt_engineering("write a test for the auth module"));
    }

    #[test]
    fn audit_tokens_strips_fillers_and_collapses() {
        let input = "Please note that due to the fact we need to simply handle this, really.";
        let out = audit_tokens(input);
        assert!(!out.contains("please note that"));
        assert!(!out.contains("due to the fact"));
        assert!(!out.contains("simply"));
        assert!(!out.contains("really"));
        assert!(!out.contains("  ")); // no double spaces
        assert!(out.contains("handle this")); // substantive content kept
    }

    #[test]
    fn audit_tokens_preserves_real_content() {
        let out = audit_tokens("Write a prompt for Cursor to refactor the auth module, producing a single HTML file.");
        assert!(out.contains("refactor the auth module"));
        assert!(out.contains("HTML file"));
    }

    #[test]
    fn registry_has_thirteen_templates() {
        assert_eq!(TEMPLATES.len(), 13);
        let ids: Vec<&str> = TEMPLATES.iter().map(|t| t.id).collect();
        assert_eq!(ids, vec!["A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M"]);
    }

    #[test]
    fn registry_table_contains_all_templates() {
        let table = registry_table();
        assert!(table.contains("| id | framework"));
        for t in TEMPLATES {
            assert!(table.contains(t.id), "table missing template {}", t.id);
            assert!(table.contains(t.name), "table missing name {}", t.name);
        }
    }

    #[test]
    fn prompt_engineering_preamble_includes_registry_and_rules() {
        let p = prompt_engineering_preamble();
        assert!(p.contains("PromptBrief"));
        assert!(p.contains("TEMPLATE ROUTING"));
        assert!(p.contains("MODEL RECURRENCY GATE"));
        assert!(p.contains("TOKEN AUDIT"));
        assert!(p.contains("| id | framework"));
        assert!(p.contains("web_fetch"));
        assert!(p.contains("last_prompt::"));
        // Safe-techniques constraint present.
        assert!(p.contains("Mixture-of-Experts"));
    }
}
