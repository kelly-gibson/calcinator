//! Efference-copy layer over the agent's tool loop, mirroring Internal Control
//! Theory / predictive processing:
//!
//! - `ForwardModel`: a predictive simulator. A duplicate copy of an outgoing
//!   command is checked *before* execution to predict risk (the efference copy).
//! - `StateEstimator`: a Kalman-style ground-truth snapshot of the repo /
//!   session, updated from each tool's observed side effects (reafference).
//!   Durable across turns.
//! - `ContextPruner`: corollary discharge — filters self-generated operational
//!   noise out of tool output before it reaches the context window.
//! - `SensoryError` (SPE): the prediction-error signal when observed output
//!   diverges from expectation; fed back to the planner.
//!
//! `to_dynamic_pipelined` wraps every tool so the main agent *and* every
//! recursive subagent run through the same predictive-control loop. The
//! structured (non-text) side lives in `plan` (`ToolHandle` registry +
//! `DagExecutor`).

use crate::ToolError;
use rig::tool::{DynamicTool, IntoToolOutput, Tool, ToolContext, ToolExecutionError};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::path::Path;
use std::sync::{Arc, RwLock};

// ---------------------------------------------------------------------------
// Observable side-effects of a tool call.
// ---------------------------------------------------------------------------

/// A structured side-effect observed by the [`StateEstimator`]. Derived
/// *deterministically* from the tool's arguments (and, for shells, its exit code)
/// — never by scraping free-form stdout.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Effect {
    FileWrite {
        path: String,
    },
    FileEdit {
        path: String,
    },
    FileDelete {
        path: String,
    },
    /// `exit_code < 0` means "did not run" (pre-flight blocked execution).
    ShellExec {
        command: String,
        exit_code: i32,
    },
    TestRun {
        failed: Vec<String>,
        exit_code: i32,
    },
    SubagentSpawn {
        name: String,
    },
    NoOp,
}

/// A single prediction-error observation fed back to the planner (the
/// cerebellar *Sensory Prediction Error*).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SensoryError {
    pub tool: String,
    /// What the forward model (or a declared assertion) expected.
    pub expected: String,
    /// What was actually observed.
    pub actual: String,
    /// A concise diff the planner can act on directly.
    pub delta: String,
    pub at: u64,
}

/// Durable, single-source-of-truth snapshot of the session/repo state,
/// independent of the raw chat log (so chat history can be truncated without
/// losing ground truth). Persisted at `.calcinator/pipeline.json`.
#[derive(Debug, Clone, Serialize, Default, Deserialize)]
pub struct SystemState {
    pub active_subtask: String,
    pub modified_files: BTreeSet<String>,
    pub failing_tests: Vec<String>,
    pub last_exit_code: i32,
    pub git_branch: String,
    pub observations: u64,
    /// Prediction errors observed so far this session.
    pub errors: Vec<SensoryError>,
}

impl SystemState {
    pub fn load(dir: &Path) -> Self {
        let path = dir.join("pipeline.json");
        std::fs::read_to_string(&path)
            .ok()
            .and_then(|s| serde_json::from_str(&s).ok())
            .unwrap_or_default()
    }

    pub fn save(&self, dir: &Path) -> anyhow::Result<()> {
        atomic_write(dir, "pipeline.json", serde_json::to_string_pretty(self)?.as_bytes())
    }

    /// Concise state header injected into the system prompt each turn.
    pub fn to_system_header(&self) -> String {
        let active: &str = if self.active_subtask.is_empty() {
            "(working)"
        } else {
            &self.active_subtask
        };
        let files = if self.modified_files.is_empty() {
            "none".to_string()
        } else {
            self.modified_files.iter().cloned().collect::<Vec<_>>().join(", ")
        };
        let tests = if self.failing_tests.is_empty() {
            "all passing".to_string()
        } else {
            self.failing_tests.join(", ")
        };
        format!(
            "=== ESTIMATED SYSTEM STATE ===\n\
             Active Subtask : {active}\n\
             Modified Files : {files}\n\
             Failing Tests  : {tests}\n\
             Last Exit Code : {code}\n\
             Recent Errors  : {n}\n\
             ===============================",
            active = active,
            files = files,
            tests = tests,
            code = self.last_exit_code,
            n = self.errors.len(),
        )
    }
}

/// Atomic temp-file + rename writer (mirrors the harness / context stores).
fn atomic_write(dir: &Path, name: &str, bytes: &[u8]) -> anyhow::Result<()> {
    std::fs::create_dir_all(dir)?;
    let tmp = dir.join(format!(".{name}.tmp"));
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, dir.join(name))?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Forward model (efference copy / pre-flight simulator).
// ---------------------------------------------------------------------------

/// A forward-model prediction about an impending tool call.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Prediction {
    /// `1.0` => refuse to execute (catastrophic risk predicted).
    pub risk: f32,
    pub confidence: f32,
    pub predicted: Vec<Effect>,
    pub reason: String,
}

/// Stateless predictive simulator. Runs cheap, deterministic checks on the
/// command *args* (a copy of the outgoing command) before execution.
pub struct ForwardModel;

impl ForwardModel {
    pub fn pre_flight(name: &str, args: &serde_json::Value) -> Prediction {
        match name {
            "run_shell" => {
                Self::pre_flight_shell(args.get("command").and_then(|v| v.as_str()).unwrap_or(""))
            }
            "write_file" | "str_replace" | "read_file" | "ls" | "grep" | "web_fetch" => {
                Self::pre_flight_path(name, args.get("path").and_then(|v| v.as_str()))
            }
            "spawn_sub_agent" => Prediction {
                risk: 0.0,
                confidence: 0.3,
                predicted: vec![],
                reason: "subagent spawn is bounded by the harness depth guard".into(),
            },
            _ => Prediction {
                risk: 0.0,
                confidence: 0.5,
                predicted: vec![],
                reason: "no forward model registered".into(),
            },
        }
    }

    fn pre_flight_shell(command: &str) -> Prediction {
        let low = command.to_lowercase();
        const BLOCKED: &[&str] = &[
            "rm -rf /",
            "rm -rf ~",
            "rm -rf /*",
            ":(){",
            ":(){:|:&",
            "mkfs",
            "dd if=/dev/zero of=",
            "of=/dev/sd",
            ">/dev/sd",
            "shutdown",
            "reboot",
            "poweroff",
            "halt -p",
            "chmod -r 777 /",
            "curl ",
            "wget ",
            "shutdown -",
            "fdisk ",
        ];
        for bad in BLOCKED {
            if low.contains(bad) {
                return Prediction {
                    risk: 1.0,
                    confidence: 0.95,
                    predicted: vec![],
                    reason: format!("blocked destructive command: {command}"),
                };
            }
        }
        Prediction {
            risk: 0.0,
            confidence: 0.9,
            predicted: vec![],
            reason: "command appears safe".into(),
        }
    }

    fn pre_flight_path(tool: &str, path: Option<&str>) -> Prediction {
        if let Some(p) = path
            && (p.contains("../") || p.starts_with('/'))
        {
            return Prediction {
                risk: 0.8,
                confidence: 0.9,
                predicted: vec![],
                reason: format!("{tool}: path escapes workspace: {p}"),
            };
        }
        Prediction {
            risk: 0.0,
            confidence: 0.9,
            predicted: vec![],
            reason: "path within workspace".into(),
        }
    }
}

// ---------------------------------------------------------------------------
// State estimator (reafference → ground-truth snapshot).
// ---------------------------------------------------------------------------

/// Updates [`SystemState`] from a tool's observed effects.
#[derive(Debug, Default)]
pub struct StateEstimator {
    pub state: SystemState,
}

impl StateEstimator {
    pub fn new(state: SystemState) -> Self {
        Self { state }
    }

    /// Derive structured effects from `(name, args, text)` and fold them into the
    /// ground-truth snapshot. Returns the derived effects.
    pub fn observe(&mut self, name: &str, args: &serde_json::Value, text: &str) -> Vec<Effect> {
        let effects = derive_effects(name, args, text);
        for e in &effects {
            match e {
                Effect::FileWrite { path }
                | Effect::FileEdit { path }
                | Effect::FileDelete { path } => {
                    self.state.modified_files.insert(path.clone());
                }
                Effect::ShellExec { exit_code, .. } => {
                    self.state.last_exit_code = *exit_code;
                    if *exit_code != 0 {
                        self.state.errors.push(SensoryError {
                            tool: name.to_string(),
                            expected: "command exits 0".into(),
                            actual: format!("exit code {exit_code}"),
                            delta: extract_error_tail(text, 8),
                            at: self.state.observations,
                        });
                    }
                }
                Effect::TestRun { failed, exit_code } => {
                    self.state.last_exit_code = *exit_code;
                    for f in failed {
                        if !self.state.failing_tests.contains(f) {
                            self.state.failing_tests.push(f.clone());
                        }
                    }
                    if *exit_code != 0 || !failed.is_empty() {
                        self.state.errors.push(SensoryError {
                            tool: name.to_string(),
                            expected: "all tests pass".into(),
                            actual: format!(
                                "exit code {exit_code}, {} failing test(s)",
                                failed.len()
                            ),
                            delta: extract_error_tail(text, 8),
                            at: self.state.observations,
                        });
                    }
                }
                Effect::SubagentSpawn { .. } | Effect::NoOp => {}
            }
        }
        self.state.observations += 1;
        effects
    }
}

/// Deterministically derive structured effects from a tool call's args (+ the
/// shell's exit status line, which `run_shell` already embeds for us).
fn derive_effects(name: &str, args: &serde_json::Value, text: &str) -> Vec<Effect> {
    let get = |k: &str| args.get(k).and_then(|v| v.as_str()).map(str::to_string);
    let mut out: Vec<Effect> = match name {
        "run_shell" => {
            let command = get("command").unwrap_or_default();
            let code = shell_exit_code(text);
            if is_test_cmd(&command) {
                let failed = extract_failed_tests(text);
                vec![Effect::TestRun { failed, exit_code: code }]
            } else {
                vec![Effect::ShellExec { command, exit_code: code }]
            }
        }
        "write_file" => get("path").map(|p| vec![Effect::FileWrite { path: p }]).unwrap_or_default(),
        "str_replace" => get("path").map(|p| vec![Effect::FileEdit { path: p }]).unwrap_or_default(),
        "spawn_sub_agent" => get("name")
            .or_else(|| get("subagent"))
            .filter(|n| !n.is_empty())
            .map(|n| vec![Effect::SubagentSpawn { name: n }])
            .unwrap_or_default(),
        _ => vec![],
    };
    if out.is_empty() {
        out.push(Effect::NoOp);
    }
    out
}

pub(crate) fn shell_exit_code(text: &str) -> i32 {
    // `run_shell` appends a single `[exit code N]` marker on failure (using the
    // raw numeric code, not `ExitStatus::Display`, to avoid the doubled
    // "exit status: exit status: N" prefix). Some test runners also emit an
    // "exit status: N" line of their own, so accept either marker; the last one
    // wins (a trailing run_shell marker is authoritative). No marker => 0.
    let code = rfind_exit_code(text, "[exit code ");
    if let Some(c) = code {
        return c;
    }
    if let Some(c) = rfind_exit_code(text, "exit status:") {
        return c;
    }
    0
}

/// Find the last occurrence of `marker` in `text` and parse the trailing integer
/// (allowing a leading `-` for negative codes), skipping any non-digit prefix.
fn rfind_exit_code(text: &str, marker: &str) -> Option<i32> {
    let idx = text.rfind(marker)?;
    let rest = &text[idx + marker.len()..];
    let num: String = rest
        .chars()
        .skip_while(|c| !c.is_ascii_digit() && *c != '-')
        .take_while(|c| c.is_ascii_digit() || *c == '-')
        .collect();
    if num.is_empty() {
        None
    } else {
        num.parse().ok()
    }
}

fn is_test_cmd(command: &str) -> bool {
    let c = command.to_ascii_lowercase();
    c.contains("pytest")
        || c.contains("cargo test")
        || c.contains("cargo nextest")
        || c.contains("go test")
        || c.contains("npm test")
        || c.contains("jest")
        || c.contains("mix test")
}

fn extract_failed_tests(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("FAILED ") {
            let name = rest.split_once(" - ").map(|(n, _)| n).unwrap_or(rest);
            out.push(name.to_string());
        }
    }
    out
}

fn extract_error_tail(text: &str, n: usize) -> String {
    let lines: Vec<&str> = text.lines().collect();
    let start = lines.len().saturating_sub(n);
    lines[start..].join("\n")
}

// ---------------------------------------------------------------------------
// Corollary discharge (context pruning).
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct ContextPruner {
    pub max_bytes: usize,
    pub max_lines: usize,
}

impl Default for ContextPruner {
    fn default() -> Self {
        Self {
            max_bytes: 8_192,
            max_lines: 128,
        }
    }
}

impl ContextPruner {
    /// Deterministically strip routine operational noise from tool output.
    /// Errors are preserved verbatim (truncated to a tail); routine successes on
    /// predictable tools are attenuated to a one-line summary.
    pub fn prune(&self, name: &str, text: String, exit_code: i32) -> String {
        if exit_code != 0 || is_error_text(&text) {
            return self.tail(&text, 24);
        }
        match name {
            "file_write"
            | "str_replace"
            | "harness_save"
            | "harness_store_memory"
            | "harness_update_prompt"
            | "harness_define_skill"
            | "harness_define_subagent"
            | "harness_list_errors"
            | "harness_clear_errors"
            | "ctx_set"
            | "ctx_delete" => {
                let len = text.len();
                format!(
                    "{name}: ok ({len} chars attenuated by corollary discharge)"
                )
            }
            _ => self.head_tail(&text),
        }
    }

    fn head_tail(&self, text: &str) -> String {
        let lines: Vec<&str> = text.lines().collect();
        if lines.len() <= 24 {
            return self.byte_budget(text);
        }
        let head = &lines[..12.min(lines.len())];
        let tail = &lines[lines.len().saturating_sub(12)..];
        let suppressed = lines.len().saturating_sub(head.len() + tail.len());
        format!(
            "{}\n\n[... {} lines attenuated ...]\n\n{}",
            head.join("\n"),
            suppressed,
            tail.join("\n")
        )
    }

    fn tail(&self, text: &str, n: usize) -> String {
        let lines: Vec<&str> = text.lines().collect();
        let start = lines.len().saturating_sub(n);
        lines[start..].join("\n")
    }

    fn byte_budget(&self, text: &str) -> String {
        if text.len() <= self.max_bytes {
            return text.to_string();
        }
        let mut end = self.max_bytes;
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        let mut s = text[..end].to_string();
        s.push_str("\n… output truncated");
        s
    }
}

fn is_error_text(text: &str) -> bool {
    let l = text.to_ascii_lowercase();
    l.contains("traceback")
        || l.contains("error:")
        || l.contains("failed")
        || l.contains("exception")
}

// ---------------------------------------------------------------------------
// Pipeline (estimator + pruner), durable.
// ---------------------------------------------------------------------------

#[derive(Debug, Default)]
pub struct Pipeline {
    pub estimator: StateEstimator,
    pub pruner: ContextPruner,
}

impl Pipeline {
    pub fn load(dir: &Path) -> Self {
        Self {
            estimator: StateEstimator::new(SystemState::load(dir)),
            pruner: ContextPruner::default(),
        }
    }

    pub fn save(&self, dir: &Path) -> anyhow::Result<()> {
        self.estimator.state.save(dir)
    }

    /// Observe a tool call (reafference) and return its corollary-discharged
    /// output that the model will actually see.
    pub fn observe_and_prune(&mut self, name: &str, args: &serde_json::Value, text: String) -> String {
        let effects = self.estimator.observe(name, args, &text);
        let exit_code = shell_exit_code(&text);
        let _ = effects; // folded into state inside `observe`
        self.pruner.prune(name, text, exit_code)
    }

    /// Fold a tool call's effects into the state estimator only (no pruning).
    pub fn observe(&mut self, name: &str, args: &serde_json::Value, text: &str) -> Vec<Effect> {
        self.estimator.observe(name, args, text)
    }

    /// Corollary-discharge pruning only.
    pub fn prune_output(&self, name: &str, text: String, exit_code: i32) -> String {
        self.pruner.prune(name, text, exit_code)
    }

    pub fn system_header(&self) -> String {
        self.estimator.state.to_system_header()
    }

    /// Record a sensory prediction error (e.g. from a failed assertion).
    pub fn record_error(&mut self, tool: &str, expected: &str, actual: &str, delta: &str) {
        self.estimator.state.errors.push(SensoryError {
            tool: tool.to_string(),
            expected: expected.to_string(),
            actual: actual.to_string(),
            delta: delta.to_string(),
            at: self.estimator.state.observations,
        });
    }
}

// ---------------------------------------------------------------------------
// The efference-copy seam: wrap any `Tool` so every call is preceded by the
// forward model and followed by observation + pruning.
// ---------------------------------------------------------------------------

/// Wrap a typed tool as a `DynamicTool` whose execution is gated by the
/// forward model and recorded by the pipeline. Used by both `catalog()` (main
/// agent) and `catalog_filtered()` (subagents), so the whole hierarchy runs
/// through the predictive-control loop.
pub fn to_dynamic_pipelined<T>(
    tool: T,
    pipeline: Arc<RwLock<Pipeline>>,
) -> DynamicTool
where
    T: Tool<Output = String> + Clone + 'static,
{
    let name = T::NAME.to_string();
    let description = tool.description();
    let parameters = tool.parameters();
    DynamicTool::new(
        name,
        description,
        parameters,
        move |ctx: &mut ToolContext, args: serde_json::Value| {
            let tool = tool.clone();
            let pipeline = pipeline.clone();
            Box::pin(async move {
                // Parse args (`T::Args` only satisfies `for<'de> Deserialize<'de>`,
                // so we parse from a string like rig's parser). Some providers emit
                // `{}`, `null`, or `""` for tools that take no parameters; serde_json
                // deserializes the unit type `()` from `null` (not `{}`), so try the
                // raw value, then `{}`, then `null` to accept any of these forms for
                // zero-arg tools while still validating real args for struct tools.
                let parsed: T::Args = serde_json::from_str(&args.to_string())
                    .or_else(|_| serde_json::from_str("{}"))
                    .or_else(|_| serde_json::from_str("null"))
                    .map_err(ToolExecutionError::from_error)?;

                // --- Forward model (efference copy / pre-flight) ---
                let prediction = ForwardModel::pre_flight(T::NAME, &args);
                if prediction.risk >= 1.0 {
                    return Err(ToolExecutionError::from_error(ToolError::msg(format!(
                        "forward model blocked `{}`: {}",
                        T::NAME, prediction.reason
                    ))));
                }

                let out = match tool.call(ctx, parsed).await {
                    Ok(s) => s,
                    Err(e) => return Err(tool.map_error(e)),
                };

                // --- Reafference + corollary discharge ---
                let pruned = {
                    let mut pl = pipeline.write().expect("pipeline lock poisoned");
                    pl.observe_and_prune(T::NAME, &args, out)
                };
                pruned.into_tool_output()
            })
        },
    )
}

// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::io::Write;
    use tempfile::TempDir;

    #[test]
    fn forward_model_blocks_destructive_shell() {
        let pred = ForwardModel::pre_flight(
            "run_shell",
            &json!({ "command": "rm -rf / --no-preserve-root" }),
        );
        assert!(pred.risk >= 1.0, "should block destructive shell");
    }

    #[test]
    fn forward_model_allows_safe_shell() {
        let pred = ForwardModel::pre_flight("run_shell", &json!({ "command": "echo hello" }));
        assert!(pred.risk < 1.0);
    }

    #[test]
    fn forward_model_flags_path_escape() {
        let pred = ForwardModel::pre_flight(
            "write_file",
            &json!({ "path": "../../secret.toml", "content": "x" }),
        );
        assert!(pred.risk >= 0.5);
    }

    #[test]
    fn pruner_keeps_errors_verbatim() {
        let p = ContextPruner::default();
        let out = p.prune("run_shell", "boom\nTraceback (most recent call last):\nFile a\nerror: boom".into(), 1);
        assert!(out.contains("Traceback"));
        assert!(out.contains("error: boom"));
    }

    #[test]
    fn pruner_attenuates_routine_success() {
        let p = ContextPruner::default();
        let out = p.prune("file_write", "wrote 4096 bytes".into(), 0);
        assert!(out.contains("attenuated"), "got: {out}");
    }

    #[test]
    fn pruner_head_tails_large_output() {
        let p = ContextPruner::default();
        let big = "line\n".repeat(500);
        let out = p.prune("read_file", big, 0);
        assert!(out.contains("attenuated"));
    }

    #[test]
    fn estimator_round_trips_and_records_tests() {
        let dir = TempDir::new().unwrap();
        let mut pl = Pipeline::load(dir.path());
        // Simulate a failing pytest run (text embeds "exit status: 1").
        let text = "FAILED test_x.py::test_a - assert False\nexit status: 1".to_string();
        let eff = pl.estimator.observe(
            "run_shell",
            &json!({ "command": "pytest tests/" }),
            &text,
        );
        assert_eq!(pl.estimator.state.last_exit_code, 1);
        assert!(pl.estimator.state.failing_tests.contains(&"test_x.py::test_a".into()));
        assert!(!pl.estimator.state.errors.is_empty());
        assert!(matches!(eff[0], Effect::TestRun { .. }));

        // Persist + reload.
        pl.save(dir.path()).unwrap();
        let again = Pipeline::load(dir.path());
        assert_eq!(again.estimator.state.failing_tests, pl.estimator.state.failing_tests);
        assert_eq!(again.estimator.state.last_exit_code, 1);
    }

    #[test]
    fn system_state_load_corrupt_falls_back() {
        let dir = TempDir::new().unwrap();
        let mut d = dir.path().to_path_buf();
        d.push("pipeline.json");
        let mut f = std::fs::File::create(&d).unwrap();
        let _ = f.write_all(b"{ not valid json");
        let st = SystemState::load(dir.path());
        assert!(st.modified_files.is_empty());
        assert_eq!(st.last_exit_code, 0);
    }

    #[test]
    fn system_header_renders() {
        let mut s = SystemState::default();
        s.failing_tests.push("test_a".into());
        s.last_exit_code = 1;
        let h = s.to_system_header();
        assert!(h.contains("Failing Tests  : test_a"));
        assert!(h.contains("Last Exit Code : 1"));
    }
}
