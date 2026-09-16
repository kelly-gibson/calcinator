//! Phase 3 — the deliberative planner.
//!
//! A fresh rig `Agent` (built by `crate::agent::new_agent`) is prompted to emit a
//! JSON DAG of tool calls describing a deterministic plan. `DagExecutor` then
//! executes that DAG by name through the efference pipeline: every node is run
//! through the forward model (pre-flight), the state estimator (reafference),
//! and the corollary-discharge pruner — so planning, action, and the model's own
//! actions share one predictive-control loop.
//!
//! Because [`ToolHandle::run`] invokes builtin tools *by name* without an LLM,
//! pure-tool DAGs (`ctx_set` → `ctx_get`) are unit-tested offline here.

use crate::pipeline::*;
use crate::{CalcinatorState, ToolError};
use anyhow::Context as _;
use rig::prelude::*;
use rig::tool::{Tool, ToolContext};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use crate::tools::{
    CtxAppend, CtxDelete, CtxGet, CtxList, CtxSet, Grep, HarnessClearErrors,
    HarnessDefineSkill, HarnessDefineSubagent, HarnessListErrors, HarnessListMemories,
    HarnessListPrompts, HarnessListSkills, HarnessListSubagents, HarnessRecallMemory,
    HarnessReflect, HarnessSave, HarnessStoreMemory, HarnessUpdatePrompt, Ls, ReadFile,
    RunShell, SpawnSubAgent, StrReplace, WebFetch, WriteFile,
};

// ---------------------------------------------------------------------------
// ToolHandle registry (deterministic, by-name dispatch for the executor).
// ---------------------------------------------------------------------------

/// The callable form of a builtin tool: invoked by name from a DAG.
pub type ToolCall = Arc<
    dyn Fn(&CalcinatorState, serde_json::Value) -> Pin<Box<dyn Future<Output = Result<String, ToolError>> + Send>>
        + Send
        + Sync,
>;

/// A reference to a builtin tool invokable synchronously by name, bypassing the
/// LLM. Used by [`DagExecutor`] to execute a plan's nodes directly.
pub struct ToolHandle {
    pub name: &'static str,
    pub run: ToolCall,
}

macro_rules! handle_entry {
    ($t:ty) => {
        ToolHandle {
            name: <$t as Tool>::NAME,
            run: Arc::new(
                |state: &CalcinatorState, args: serde_json::Value| -> Pin<Box<dyn Future<Output = Result<String, ToolError>> + Send>> {
                    let tool = <$t>::new(state.clone());
                    Box::pin(async move {
                        let parsed: <$t as Tool>::Args =
                            serde_json::from_str(&args.to_string())?;
                        tool.call(&mut ToolContext::new(), parsed).await
                    })
                },
            ),
        }
    };
}

/// All builtin tools, invocable by name from a DAG. Mirrors `tools::ALL_TOOL_NAMES`.
pub fn registry() -> Vec<ToolHandle> {
    vec![
        handle_entry!(ReadFile),
        handle_entry!(WriteFile),
        handle_entry!(StrReplace),
        handle_entry!(Ls),
        handle_entry!(Grep),
        handle_entry!(RunShell),
        handle_entry!(WebFetch),
        handle_entry!(CtxSet),
        handle_entry!(CtxGet),
        handle_entry!(CtxAppend),
        handle_entry!(CtxList),
        handle_entry!(CtxDelete),
        handle_entry!(SpawnSubAgent),
        handle_entry!(HarnessStoreMemory),
        handle_entry!(HarnessRecallMemory),
        handle_entry!(HarnessListMemories),
        handle_entry!(HarnessDefineSkill),
        handle_entry!(HarnessListSkills),
        handle_entry!(HarnessUpdatePrompt),
        handle_entry!(HarnessListPrompts),
        handle_entry!(HarnessDefineSubagent),
        handle_entry!(HarnessListSubagents),
        handle_entry!(HarnessReflect),
        handle_entry!(HarnessSave),
        handle_entry!(HarnessListErrors),
        handle_entry!(HarnessClearErrors),
    ]
}

// ---------------------------------------------------------------------------
// Plan (the DAG the planner emits).
// ---------------------------------------------------------------------------

/// One node in the plan DAG.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanNode {
    pub id: String,
    pub tool: String,
    pub args: serde_json::Value,
    #[serde(default)]
    pub depends_on: Vec<String>,
    /// Evidence-backed assertions (Phase 3). MVP supports `exit_code == 0`,
    /// `modified: <path>`, and `not modified: <path>`; unknown shapes are
    /// recorded but not enforced.
    #[serde(default)]
    pub asserts: Vec<String>,
}

/// A full plan. Accepts either `{"plan": [...]}` or a bare JSON array.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Plan {
    #[serde(default)]
    pub plan: Vec<PlanNode>,
}

impl Plan {
    /// Parse a planner's JSON output (already parsed to a `Value`).
    pub fn from_json_value(v: &serde_json::Value) -> anyhow::Result<Self> {
        if v.get("plan").is_some() {
            serde_json::from_value(v.clone()).context("parse plan object")
        } else if v.is_array() {
            serde_json::from_value(serde_json::json!({ "plan": v })).context("parse plan array")
        } else {
            Err(anyhow::anyhow!(
                "expected a plan: {{\"plan\":[...]}} or a JSON array; got {v}"
            ))
        }
    }

    /// Topological order (Kahn's algorithm). Errors on cycles / unknown deps /
    /// duplicate ids.
    pub fn topo_order(&self) -> anyhow::Result<Vec<&PlanNode>> {
        let mut by_id: HashMap<&str, usize> = HashMap::new();
        let mut indeg = vec![0usize; self.plan.len()];
        for (i, n) in self.plan.iter().enumerate() {
            if by_id.insert(n.id.as_str(), i).is_some() {
                anyhow::bail!("duplicate plan node id: {}", n.id);
            }
        }
        for (i, n) in self.plan.iter().enumerate() {
            for dep in &n.depends_on {
                match by_id.get(dep.as_str()) {
                    Some(_) => indeg[i] += 1,
                    None => anyhow::bail!("node `{}` depends on unknown id `{}`", n.id, dep),
                }
            }
        }
        let mut queue: Vec<&PlanNode> = self
            .plan
            .iter()
            .filter(|n| indeg[by_id[n.id.as_str()]] == 0)
            .collect();
        let mut order: Vec<&PlanNode> = Vec::with_capacity(self.plan.len());
        while let Some(node) = queue.pop() {
            order.push(node);
            for (i, n) in self.plan.iter().enumerate() {
                if n.depends_on.iter().any(|d| d == &node.id) {
                    indeg[i] -= 1;
                    if indeg[i] == 0 {
                        queue.push(n);
                    }
                }
            }
        }
        if order.len() != self.plan.len() {
            anyhow::bail!("plan contains a cycle");
        }
        Ok(order)
    }
}

/// Outcome of one DAG node.
#[derive(Debug)]
pub struct StepResult {
    pub id: String,
    pub tool: String,
    pub success: bool,
    pub output: String,
    pub effects: Vec<Effect>,
    pub spe: Option<SensoryError>,
    pub prediction: Prediction,
}

/// Deterministic DAG executor. Runs nodes in topological order, threading each
/// through the forward model and the state estimator.
pub struct DagExecutor;

impl DagExecutor {
    pub async fn run(state: &CalcinatorState, plan: &Plan) -> anyhow::Result<Vec<StepResult>> {
        let handles = registry();
        let mut by_name: HashMap<&str, &ToolHandle> = HashMap::new();
        for h in &handles {
            by_name.insert(h.name, h);
        }
        let mut results: Vec<StepResult> = Vec::with_capacity(plan.plan.len());

        for node in plan.topo_order()? {
            let prediction = ForwardModel::pre_flight(&node.tool, &node.args);

            if prediction.risk >= 1.0 {
                let mut pl = state.pipeline.write().expect("pipeline lock poisoned");
                pl.record_error(
                    &node.tool,
                    "forward model permitted",
                    "blocked",
                    &prediction.reason,
                );
                let spe = pl.estimator.state.errors.last().cloned();
                drop(pl);
                results.push(StepResult {
                    id: node.id.clone(),
                    tool: node.tool.clone(),
                    success: false,
                    output: format!("forward model blocked `{}`", node.tool),
                    effects: vec![],
                    spe,
                    prediction,
                });
                continue;
            }

            let handle = match by_name.get(node.tool.as_str()) {
                Some(h) => *h,
                None => {
                    let mut pl = state.pipeline.write().expect("pipeline lock poisoned");
                    pl.record_error(&node.tool, "registered tool", "unknown", "not in registry");
                    let spe = pl.estimator.state.errors.last().cloned();
                    drop(pl);
                    results.push(StepResult {
                        id: node.id.clone(),
                        tool: node.tool.clone(),
                        success: false,
                        output: format!("unknown tool `{}`", node.tool),
                        effects: vec![],
                        spe,
                        prediction,
                    });
                    continue;
                }
            };

            let raw = match (handle.run)(state, node.args.clone()).await {
                Ok(s) => s,
                Err(e) => {
                    let mut pl = state.pipeline.write().expect("pipeline lock poisoned");
                    pl.record_error(&node.tool, "tool invocation", "succeeded", &e.to_string());
                    let spe = pl.estimator.state.errors.last().cloned();
                    drop(pl);
                    results.push(StepResult {
                        id: node.id.clone(),
                        tool: node.tool.clone(),
                        success: false,
                        output: format!("tool `{}` failed: {e}", node.tool),
                        effects: vec![],
                        spe,
                        prediction,
                    });
                    continue;
                }
            };

            // Reafference (fold effects into state) + corollary discharge.
            let (effects, pruned) = {
                let mut pl = state.pipeline.write().expect("pipeline lock poisoned");
                let eff = pl.observe(&node.tool, &node.args, &raw);
                let exit = shell_exit_code(&raw);
                let pruned = pl.prune_output(&node.tool, raw, exit);
                (eff, pruned)
            };

            // MVP assertions.
            let failed = check_asserts(state, &node.asserts);
            let success = failed.is_empty();
            let spe = if !success {
                let mut pl = state.pipeline.write().expect("pipeline lock poisoned");
                for a in &failed {
                    pl.record_error(&node.tool, "assertion", "held", a);
                }
                pl.estimator.state.errors.last().cloned()
            } else {
                None
            };

            results.push(StepResult {
                id: node.id.clone(),
                tool: node.tool.clone(),
                success,
                output: pruned,
                effects,
                spe,
                prediction,
            });
        }

        // Persist the updated efference state + durable harness context.
        let ws_dir = state
            .harness
            .read()
            .expect("harness lock poisoned")
            .dir()
            .to_path_buf();
        let _ = state.pipeline.write().expect("pipeline lock poisoned").save(&ws_dir);
        state.save_all();
        Ok(results)
    }
}

/// MVP assertion evaluation (sync: only inspects the durable state estimator).
fn check_asserts(state: &CalcinatorState, asserts: &[String]) -> Vec<String> {
    let mut failed = Vec::new();
    let pl = state.pipeline.read().expect("pipeline lock poisoned");
    let st = &pl.estimator.state;
    for a in asserts {
        let a = a.trim();
        if a == "exit_code == 0" && st.last_exit_code != 0 {
            failed.push(format!(
                "assertion `exit_code == 0` failed (got {})",
                st.last_exit_code
            ));
        } else if let Some(path) = a
            .strip_prefix("modified: ")
            .or_else(|| a.strip_prefix("modified:"))
        {
            let path = path.trim();
            if !st.modified_files.contains(path) {
                failed.push(format!("assertion `modified: {path}` failed"));
            }
        } else if let Some(path) = a
            .strip_prefix("not modified: ")
            .or_else(|| a.strip_prefix("not modified:"))
        {
            let path = path.trim();
            if st.modified_files.contains(path) {
                failed.push(format!("assertion `not modified: {path}` failed"));
            }
        }
        // unknown assertion shapes are recorded-but-not-enforced (MVP)
    }
    failed
}

// ---------------------------------------------------------------------------
// Planner entry point (`calcinator --plan <GOAL>`).
// ---------------------------------------------------------------------------

/// Preamble for the planner agent: it must emit ONLY a JSON plan over the known
/// tools. Tool-catalog-aware so the emitted DAG is valid.
fn assemble_plan_preamble() -> String {
    let tools = crate::tools::ALL_TOOL_NAMES.join(", ");
    format!(
        r#"You are a planner. Given a goal, emit ONLY a single JSON object describing a
deterministic plan to reach it, then stop. Do not narrate. The plan is executed
by a deterministic executor that calls the listed tools in topological order.

Schema (JSON):
{{"plan": [
  {{"id": "n1", "tool": "<tool-name>", "args": {{...serde value...}},
    "depends_on": ["n0"], "asserts": ["exit_code == 0", "modified: path"]}}
]}}

Rules:
- Use ONLY tool names from this list: {tools}
- `args` must match each tool's JSON schema. For tools with no args, use {{}}.
- Order nodes with `depends_on` so reads follow writes; the executor rejects cycles.
- `asserts` are optional post-conditions; supported: "exit_code == 0",
  "modified: <path>", "not modified: <path>".
- After execution, the executor feeds each step through a forward model (which blocks
  destructive commands like `rm -rf /`), a state estimator (file/test/exit-code
  tracking), and a corollary-discharge pruner. Keep your plan safe and small.

Output only the JSON object."#
    )
}

/// Run a Phase-3 deliberative plan end-to-end: a planner agent emits a JSON DAG,
/// then [`DagExecutor`] runs it through the efference pipeline.
pub async fn run_plan(state: &CalcinatorState, goal: &str) -> anyhow::Result<String> {
    let model = state.factory.resolve_model(state.config.model.as_deref());
    let preamble = assemble_plan_preamble();
    // Activate the prompt-master principles (9-dim brief, template routing,
    // recency gate, token audit, deliver) when the goal is a prompt-engineering
    // request. Otherwise the planner runs as plain Phase-3 planning.
    let preamble = if crate::prompts::is_prompt_engineering(goal) {
        format!("{preamble}\n\n{}", crate::prompts::prompt_engineering_preamble())
    } else {
        preamble
    };
    // The planner emits JSON only; the executor (not the planner) calls tools.
    let agent = crate::agent::new_agent(
        &state.factory,
        &preamble,
        &model,
        state.config.max_tokens,
        vec![],
    );
    let resp = agent
        .prompt(goal)
        .max_turns(8)
        .max_invalid_tool_call_retries(2)
        .extended_details()
        .await
        .context("planner agent failed")?;
    let v: serde_json::Value =
        serde_json::from_str(resp.output()).context("planner did not emit valid JSON")?;
    let plan = Plan::from_json_value(&v)?;
    let results = DagExecutor::run(state, &plan).await?;
    Ok(summarize(&plan, &results))
}

fn summarize(plan: &Plan, results: &[StepResult]) -> String {
    let mut ok = 0usize;
    let mut fail = 0usize;
    let mut lines = Vec::new();
    lines.push(format!("Plan: {} node(s)", plan.plan.len()));
    for r in results {
        if r.success {
            ok += 1;
        } else {
            fail += 1;
        }
        let status = if r.success { "ok  " } else { "FAIL" };
        lines.push(format!("  [{status}] {} ({}) → {} char(s)", r.id, r.tool, r.output.len()));
        if let Some(spe) = &r.spe {
            lines.push(format!("        SPE: {} (expected: {})", spe.delta, spe.expected));
        }
    }
    lines.push(format!("summary: {ok} ok, {fail} failed"));
    lines.join("\n")
}

// ---------------------------------------------------------------------------
// Offline tests (no model calls).
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::collections::HashSet;
    use tempfile::TempDir;

    #[test]
    fn plan_from_array_and_object() {
        let arr = json!([
            { "id": "a", "tool": "ctx_set", "args": {"key":"foo","value":"bar"} },
            { "id": "b", "tool": "ctx_get", "args": {"key":"foo"}, "depends_on": ["a"] }
        ]);
        let plan = Plan::from_json_value(&arr).unwrap();
        assert_eq!(plan.plan.len(), 2);
        let obj = json!({ "plan": [arr[0].clone()] });
        assert!(Plan::from_json_value(&obj).is_ok());
    }

    #[test]
    fn topo_sort_orders_by_dependencies() {
        let plan = Plan {
            plan: vec![
                PlanNode {
                    id: "b".into(),
                    tool: "ctx_get".into(),
                    args: json!({}),
                    depends_on: vec!["a".into()],
                    asserts: vec![],
                },
                PlanNode {
                    id: "a".into(),
                    tool: "ctx_set".into(),
                    args: json!({}),
                    depends_on: vec![],
                    asserts: vec![],
                },
            ],
        };
        let order = plan.topo_order().unwrap();
        assert_eq!(order[0].id, "a");
        assert_eq!(order[1].id, "b");
    }

    #[test]
    fn topo_sort_detects_cycle() {
        let plan = Plan {
            plan: vec![
                PlanNode {
                    id: "a".into(),
                    tool: "ctx_set".into(),
                    args: json!({}),
                    depends_on: vec!["b".into()],
                    asserts: vec![],
                },
                PlanNode {
                    id: "b".into(),
                    tool: "ctx_get".into(),
                    args: json!({}),
                    depends_on: vec!["a".into()],
                    asserts: vec![],
                },
            ],
        };
        assert!(plan.topo_order().is_err());
    }

    #[tokio::test]
    async fn dag_executor_runs_pure_tool_dag() {
        // ctx_set → ctx_get: fully offline (no model calls).
        let dir = TempDir::new().unwrap();
        let state = CalcinatorState::test_state(dir.path().to_path_buf());
        let plan = Plan::from_json_value(&json!([
            { "id": "s1", "tool": "ctx_set", "args": {"key":"foo","value":"bar"}, "depends_on": [], "asserts": [] },
            { "id": "s2", "tool": "ctx_get", "args": {"key":"foo"}, "depends_on": ["s1"], "asserts": [] }
        ]))
        .unwrap();
        let results = DagExecutor::run(&state, &plan).await.unwrap();
        assert_eq!(results.len(), 2);
        assert!(results[0].success, "s1 ctx_set failed: {:?}", results[0].spe);
        // s2 (ctx_get) should have returned the value we set.
        let get = results.iter().find(|r| r.id == "s2").expect("s2 result");
        assert!(get.success, "s2 failed: {:?}", get.spe);
        assert!(get.output.contains("bar"), "got: {}", get.output);
    }

    #[tokio::test]
    async fn forward_model_blocks_destructive_plan_node() {
        let dir = TempDir::new().unwrap();
        let state = CalcinatorState::test_state(dir.path().to_path_buf());
        let plan = Plan::from_json_value(&json!([
            { "id": "x", "tool": "run_shell",
              "args": {"command":"rm -rf / --no-preserve-root"}, "depends_on": [], "asserts": [] }
        ]))
        .unwrap();
        let results = DagExecutor::run(&state, &plan).await.unwrap();
        assert!(!results[0].success);
        assert!(results[0].spe.is_some());
        assert!(results[0].output.contains("blocked"));
    }

    #[test]
    fn registry_has_all_tools() {
        let names: HashSet<&str> = registry().iter().map(|h| h.name).collect();
        for n in crate::tools::ALL_TOOL_NAMES {
            assert!(names.contains(n), "registry missing tool {n}");
        }
        assert_eq!(names.len(), crate::tools::ALL_TOOL_NAMES.len());
    }

    #[tokio::test]
    async fn harness_list_errors_tool_runs_offline() {
        use crate::tools::HarnessListErrors;
        use rig::tool::Tool;
        let dir = TempDir::new().unwrap();
        let state = CalcinatorState::test_state(dir.path().to_path_buf());
        let tool = HarnessListErrors::new(state.clone());
        let mut ctx = ToolContext::new();
        let out = tool.call(&mut ctx, ()).await;
        assert!(out.is_ok(), "harness_list_errors body failed: {out:?}");
        assert!(
            out.unwrap().contains("no prediction errors recorded"),
            "expected empty-error message"
        );
    }
}
