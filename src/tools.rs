//! calcinator's tool set.
//!
//! Four families of tools:
//! - **Coding / research** primitives (`read_file`, `write_file`, `str_replace`,
//!   `ls`, `grep`, `run_shell`, `web_fetch`).
//! - **RLM context-as-variable** tools (`ctx_set`, `ctx_get`, `ctx_append`,
//!   `ctx_list`, `ctx_delete`).
//! - **Recursive subagent** dispatch (`spawn_sub_agent`) — the RLM context-folding
//!   call, supporting `isolated` and `fork` context modes.
//! - **Continual Harness** tools (`harness_store_memory`, `harness_recall_memory`,
//!   `harness_define_skill`, `harness_update_prompt`, `harness_define_subagent`,
//!   `harness_reflect`, `harness_save`).

use crate::error::ToolError;
use crate::pipeline::to_dynamic_pipelined;
use crate::subagent;
use crate::{CalcinatorState, SubAgentSpec};
use rig::tool::{
    DynamicTool, IntoToolOutput, Tool, ToolContext, ToolExecutionError,
};
use serde::Deserialize;
use serde_json::json;

// ===========================================================================
// Adapter: convert a typed `Tool` into a runtime `DynamicTool`.
// ===========================================================================

/// Wrap any `Tool + Clone + 'static` as a [`DynamicTool`] so an agent can be
/// built from a runtime-selected tool set (e.g. a subagent's whitelist).
pub fn to_dynamic<T>(tool: T) -> DynamicTool
where
    T: Tool + Clone + 'static,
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
            Box::pin(async move {
                // `Tool::Args` only requires `Deserialize<'de>`, not
                // `DeserializeOwned`, so parse from a string (like rig's own
                // arg parser) rather than `from_value`. Some providers emit
                // `{}`, `null`, or `""` for zero-arg tools; serde_json
                // deserializes the unit type `()` from `null` (not `{}`), so try
                // the raw value, then `{}`, then `null` to accept any of these
                // forms while still validating real args for struct tools.
                let parsed: T::Args = serde_json::from_str(&args.to_string())
                    .or_else(|_| serde_json::from_str("{}"))
                    .or_else(|_| serde_json::from_str("null"))
                    .map_err(ToolExecutionError::from_error)?;
                match tool.call(ctx, parsed).await {
                    Ok(out) => out.into_tool_output(),
                    Err(e) => Err(tool.map_error(e)),
                }
            })
        },
    )
}

// ===========================================================================
// Declarative tool definition macro.
//
// `self` is not macro-hygienic across the definition/call boundary, so the
// body receives the tool receiver under a caller-chosen name (`recv`). Bodies
// that don't need the receiver pass `_` and the macro discards it.
// ===========================================================================

macro_rules! define_tool {
    ($(#[$m:meta])* $name:ident,
     $tool_name:literal,
     $args:ty,
     $desc:literal,
     { $($params:tt)* },
     |$recv:tt, $ctx:tt, $a:tt| $body:expr) => {
        $(#[$m])*
        #[derive(Clone)]
        pub struct $name {
            pub state: CalcinatorState,
        }
        impl $name {
            pub fn new(state: CalcinatorState) -> Self {
                Self { state }
            }
            pub const TOOL_NAME: &'static str = $tool_name;
        }
        impl Tool for $name {
            const NAME: &'static str = $tool_name;
            type Error = ToolError;
            type Args = $args;
            type Output = String;

            fn description(&self) -> String {
                $desc.into()
            }
            fn parameters(&self) -> serde_json::Value {
                json!({ $($params)* })
            }
            async fn call(
                &self,
                $ctx: &mut ToolContext,
                $a: Self::Args,
            ) -> Result<String, ToolError> {
                let $recv = self;
                $body
            }
        }
    };
}

fn truncate(text: &str, max: usize) -> String {
    let mut s = text.to_string();
    if s.len() > max {
        s.truncate(max);
        while !s.is_char_boundary(s.len()) {
            s.pop();
        }
        s.push_str("\n… output truncated");
    }
    s
}

// ---------------------------------------------------------------------------
// Coding tools
// ---------------------------------------------------------------------------

define_tool!(
    /// Read a file as UTF-8 text.
    ReadFile, "read_file", ReadFileArgs,
    "Read a UTF-8 file from the current project. Returns truncated text.",
    {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "File path to read."},
            "offset": {"type": "integer", "description": "Byte offset to start from (default 0)."},
            "limit": {"type": "integer", "description": "Max bytes to read (default 64000)."}
        },
        "required": ["path"]
    },
    |_, _, a| {
        let path = std::path::Path::new(&a.path);
        let offset = a.offset.unwrap_or(0) as usize;
        let limit = a.limit.unwrap_or(64_000) as usize;
        let bytes = tokio::fs::read(path).await?;
        let text = String::from_utf8_lossy(&bytes);
        let start = offset.min(text.len());
        let mut end = (start + limit).min(text.len());
        while !text.is_char_boundary(end) {
            end -= 1;
        }
        Ok(text[start..end].to_string())
    });
#[derive(Deserialize)]
pub struct ReadFileArgs {
    path: String,
    offset: Option<u64>,
    limit: Option<u64>,
}

define_tool!(
    /// Write (overwrite) a file.
    WriteFile, "write_file", WriteFileArgs,
    "Create or replace a UTF-8 file in the current project.",
    {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "content": {"type": "string"}
        },
        "required": ["path", "content"]
    },
    |_, _, a| {
        if let Some(parent) = std::path::Path::new(&a.path).parent() {
            tokio::fs::create_dir_all(parent).await?;
        }
        tokio::fs::write(&a.path, a.content).await?;
        Ok(format!("wrote {}", a.path))
    });
#[derive(Deserialize)]
pub struct WriteFileArgs {
    path: String,
    content: String,
}

define_tool!(
    /// In-place string replacement; fails if `old` is not uniquely present.
    StrReplace, "str_replace", StrReplaceArgs,
    "Replace the first occurrence of `old` with `new` in a file. Errors if `old` is absent or ambiguous.",
    {
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "old": {"type": "string"},
            "new": {"type": "string"}
        },
        "required": ["path", "old", "new"]
    },
    |_, _, a| {
        let contents = tokio::fs::read_to_string(&a.path).await?;
        let count = count_matches::count(&contents, &a.old);
        if count == 0 {
            return Err(ToolError::msg(format!("`old` not found in {}", a.path)));
        }
        if count > 1 {
            return Err(ToolError::msg(format!(
                "`old` matched {} times in {}; expected exactly 1",
                count, a.path
            )));
        }
        let updated = contents.replacen(&a.old, &a.new, 1);
        tokio::fs::write(&a.path, updated).await?;
        Ok(format!("replaced 1 occurrence in {}", a.path))
    });
#[derive(Deserialize)]
pub struct StrReplaceArgs {
    path: String,
    old: String,
    new: String,
}
mod count_matches {
    pub fn count(hay: &str, needle: &str) -> usize {
        if needle.is_empty() {
            return 0;
        }
        let mut c = 0usize;
        let mut start = 0usize;
        while let Some(idx) = hay[start..].find(needle) {
            c += 1;
            start += idx + 1;
        }
        c
    }
}

define_tool!(
    /// List directory contents.
    Ls, "ls", LsArgs,
    "List files/directories. Default non-recursive.",
    {
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Directory to list (default cwd)."},
            "recursive": {"type": "boolean", "description": "Recurse into subdirectories."},
            "limit": {"type": "integer", "description": "Max entries to return (default 200)."}
        },
        "required": []
    },
    |_, _, a| {
        let base = std::path::PathBuf::from(a.path.as_deref().unwrap_or("."));
        let recursive = a.recursive.unwrap_or(false);
        let limit = a.limit.unwrap_or(200) as usize;
        let out = tokio::task::spawn_blocking(move || walk(&base, recursive, limit))
            .await?;
        Ok(out)
    });
#[derive(Deserialize)]
pub struct LsArgs {
    path: Option<String>,
    recursive: Option<bool>,
    limit: Option<u64>,
}
fn walk(base: &std::path::Path, recursive: bool, limit: usize) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut stack = vec![(base.to_path_buf(), String::new())];
    while let Some((dir, prefix)) = stack.pop() {
        let entries = match std::fs::read_dir(&dir) {
            Ok(e) => e,
            Err(e) => {
                out.push(format!("{prefix}[error reading dir: {e}]"));
                continue;
            }
        };
        for entry in entries.flatten() {
            if out.len() >= limit {
                out.push(format!("{prefix}… [limit reached]"));
                return out.join("\n");
            }
            let name = entry.file_name().to_string_lossy().into_owned();
            let ft = match entry.file_type() {
                Ok(f) => f,
                Err(e) => {
                    out.push(format!("{prefix}📄 {name} [type error: {e}]"));
                    continue;
                }
            };
            let is_dir = ft.is_dir();
            out.push(format!(
                "{}{}{}",
                prefix,
                if is_dir { "📁 " } else { "📄 " },
                name
            ));
            if is_dir && recursive {
                stack.push((entry.path(), format!("{prefix}  ")));
            }
        }
    }
    out.join("\n")
}

define_tool!(
    /// Grep files for a substring.
    Grep, "grep", GrepArgs,
    "Search file contents. Case-insensitive substring match, limited results.",
    {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "path": {"type": "string", "description": "Root directory (default cwd)."},
            "case_insensitive": {"type": "boolean", "description": "Default true."},
            "limit": {"type": "integer", "description": "Max matches (default 50)."}
        },
        "required": ["query"]
    },
    |_, _, a| {
        let root = std::path::PathBuf::from(a.path.as_deref().unwrap_or("."));
        let q = a.query.clone();
        let case_insensitive = a.case_insensitive.unwrap_or(true);
        let limit = a.limit.unwrap_or(50) as usize;
        let needle = if case_insensitive { q.to_lowercase() } else { q.clone() };
        let out = tokio::task::spawn_blocking(move || {
            let mut results: Vec<String> = Vec::new();
            let mut stack = vec![root];
            'outer: while let Some(dir) = stack.pop() {
                let entries = match std::fs::read_dir(&dir) { Ok(e) => e, Err(_) => continue };
                for entry in entries.flatten() {
                    if results.len() >= limit {
                        break 'outer;
                    }
                    let path = entry.path();
                    let ft = match entry.file_type() { Ok(f) => f, Err(_) => continue };
                    if ft.is_dir() {
                        stack.push(path);
                    } else if ft.is_file() {
                        let s = match std::fs::read_to_string(&path) {
                            Ok(s) => s,
                            Err(_) => continue,
                        };
                        let hay = if case_insensitive { s.to_lowercase() } else { s.clone() };
                        let mut start = 0usize;
                        while let Some(idx) = hay[start..].find(&needle) {
                            if results.len() >= limit {
                                break 'outer;
                            }
                            let abs = start + idx;
                            let line_no = s[..abs].matches('\n').count() + 1;
                            let ls = s[..abs].rfind('\n').map(|p| p + 1).unwrap_or(0);
                            let le = s[abs..].find('\n').map(|p| abs + p).unwrap_or(s.len());
                            results.push(format!(
                                "{}:{}: {}",
                                path.display(),
                                line_no,
                                s[ls..le].trim()
                            ));
                            start = abs + 1;
                        }
                    }
                }
            }
            results
        })
        .await?;
        Ok(if out.is_empty() {
            "no matches".into()
        } else {
            out.join("\n")
        })
    });
#[derive(Deserialize)]
pub struct GrepArgs {
    query: String,
    path: Option<String>,
    case_insensitive: Option<bool>,
    limit: Option<u64>,
}

define_tool!(
    /// Run a shell command (bash) with a timeout.
    RunShell, "run_shell", RunShellArgs,
    "Run a shell command in the current project directory via bash and return stdout/stderr.",
    {
        "type": "object",
        "properties": {
            "command": {"type": "string"},
            "timeout_secs": {"type": "integer", "description": "Default 120."}
        },
        "required": ["command"]
    },
    |_, _, a| {
        let timeout = std::time::Duration::from_secs(a.timeout_secs.unwrap_or(120));
        let child = tokio::process::Command::new("bash")
            .args(["-lc", &a.command])
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()?;
        let output = tokio::time::timeout(timeout, child.wait_with_output()).await;
        let output = match output {
            Ok(Ok(o)) => o,
            Ok(Err(e)) => return Err(ToolError::msg(format!("failed to run command: {e}"))),
            Err(_) => {
                return Err(ToolError::msg(format!(
                    "command timed out after {:?}",
                    timeout
                )))
            }
        };
        let mut text = String::from_utf8_lossy(&output.stdout).into_owned();
        let stderr = String::from_utf8_lossy(&output.stderr);
        if !stderr.is_empty() {
            text.push_str("\nstderr:\n");
            text.push_str(&stderr);
        }
        if !output.status.success() {
            // Append the raw numeric code; `ExitStatus`'s Display already reads
            // "exit status: N", so formatting it directly would double the prefix.
            let code = output.status.code().unwrap_or(-1);
            text.push_str(&format!("\n[exit code {code}]"));
        }
        Ok(truncate(&text, 20_000))
    });
#[derive(Deserialize)]
pub struct RunShellArgs {
    command: String,
    timeout_secs: Option<u64>,
}

define_tool!(
    /// Fetch a URL's body via HTTP.
    WebFetch, "web_fetch", WebFetchArgs,
    "Fetch the text content of a URL with an HTTP GET. Truncated to 64k.",
    {
        "type": "object",
        "properties": {
            "url": {"type": "string"},
            "timeout_secs": {"type": "integer", "description": "Default 30."}
        },
        "required": ["url"]
    },
    |_, _, a| {
        let client = reqwest::Client::builder()
            .user_agent(format!("calcinator/{}", crate::CALCINATOR_VERSION))
            .timeout(std::time::Duration::from_secs(a.timeout_secs.unwrap_or(30)))
            .build()?;
        let resp = client.get(&a.url).send().await?;
        let status = resp.status();
        let text = resp.text().await?;
        Ok(format!("HTTP {status}\n\n{}", truncate(&text, 64_000)))
    });
#[derive(Deserialize)]
pub struct WebFetchArgs {
    url: String,
    timeout_secs: Option<u64>,
}

// ---------------------------------------------------------------------------
// RLM context-as-variable tools
// ---------------------------------------------------------------------------

define_tool!(
    /// Set or overwrite a context variable.
    CtxSet, "ctx_set", CtxSetArgs,
    "Store or overwrite a named context variable. Move facts, decisions, and partial results out of the conversation window.",
    {
        "type": "object",
        "properties": {
            "key": {"type": "string"},
            "value": {"description": "Any JSON value; strings stored as-is, objects/arrays stored as compact JSON."}
        },
        "required": ["key", "value"]
    },
    |this, _, a| {
        {
            let mut ctx = this.state.context.write().unwrap();
            let stored = match &a.value {
                serde_json::Value::String(s) => s.clone(),
                other => serde_json::to_string(other)
                    .unwrap_or_else(|_| other.to_string()),
            };
            ctx.set(&a.key, stored);
        }
        this.state.save_context();
        Ok(format!("set `{}`", a.key))
    });
#[derive(Deserialize)]
pub struct CtxSetArgs {
    key: String,
    value: serde_json::Value,
}

define_tool!(
    /// Read a context variable.
    CtxGet, "ctx_get", CtxGetArgs,
    "Read and return a named context variable, or an error if missing.",
    {
        "type": "object",
        "properties": { "key": {"type": "string"} },
        "required": ["key"]
    },
    |this, _, a| {
        let ctx = this.state.context.read().unwrap();
        match ctx.get_owned(&a.key) {
            Some(v) => Ok(v),
            None => Err(ToolError::msg(format!("context variable `{}` not found", a.key))),
        }
    });
#[derive(Deserialize)]
pub struct CtxGetArgs {
    key: String,
}

define_tool!(
    /// Append to (or create) a context variable.
    CtxAppend, "ctx_append", CtxAppendArgs,
    "Append text to a context variable, creating it if necessary. Good for threaded running notes.",
    {
        "type": "object",
        "properties": {
            "key": {"type": "string"},
            "value": {"type": "string"}
        },
        "required": ["key", "value"]
    },
    |this, _, a| {
        {
            let mut ctx = this.state.context.write().unwrap();
            ctx.append(&a.key, &a.value);
        }
        this.state.save_context();
        Ok(format!("appended to `{}`", a.key))
    });
#[derive(Deserialize)]
pub struct CtxAppendArgs {
    key: String,
    value: String,
}

define_tool!(
    /// List or search context variables.
    CtxList, "ctx_list", CtxListArgs,
    "List context variables, optionally searching keys/values by a query.",
    {
        "type": "object",
        "properties": { "query": {"type": "string", "description": "Optional search filter."} },
        "required": []
    },
    |this, _, a| {
        let ctx = this.state.context.read().unwrap();
        let query = a.query.unwrap_or_default();
        let entries: Vec<String> = if query.trim().is_empty() {
            ctx.vars.iter()
                .map(|(k, v)| format!("{k} ({})", v.chars().count()))
                .collect()
        } else {
            ctx.search(&query)
                .iter()
                .map(|(k, v)| format!("{k} ({})", v.chars().count()))
                .collect()
        };
        Ok(if entries.is_empty() {
            "no context variables".into()
        } else {
            format!("{} variable(s):\n{}", entries.len(), entries.join("\n"))
        })
    });
#[derive(Deserialize)]
pub struct CtxListArgs {
    query: Option<String>,
}

define_tool!(
    /// Delete a context variable.
    CtxDelete, "ctx_delete", CtxDeleteArgs,
    "Delete a named context variable.",
    {
        "type": "object",
        "properties": { "key": {"type": "string"} },
        "required": ["key"]
    },
    |this, _, a| {
        {
            let mut ctx = this.state.context.write().unwrap();
            ctx.delete(&a.key);
        }
        this.state.save_context();
        Ok(format!("deleted `{}`", a.key))
    });
#[derive(Deserialize)]
pub struct CtxDeleteArgs {
    key: String,
}

// ---------------------------------------------------------------------------
// Recursive subagent dispatch (RLM context folding)
// ---------------------------------------------------------------------------

define_tool!(
    /// Spawn a recursive subagent (a fresh model instance as a function call).
    SpawnSubAgent, "spawn_sub_agent", SpawnSubAgentArgs,
    "Spawn a fresh subagent to do focused work in its own context window and return a summary. mode `isolated` (default) is for independent questions; `fork` seeds the subagent with the named `task_vars` context variables as prior context (use it to continue work that already has evidence here). Nested spawns are depth-limited.",
    {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "Subagent spec name (must be defined via harness_define_subagent)."},
            "task": {"type": "string", "description": "The task/prompt to give the subagent."},
            "mode": {"type": "string", "description": "isolated (default) or fork."},
            "task_vars": {"type": "array", "items": {"type": "string"}, "description": "Context variable names to pipe into a fork subagent as prior context."},
            "model": {"type": "string", "description": "Optional model override."},
            "max_turns": {"type": "integer", "description": "Optional max subagent turns (default 20)."}
        },
        "required": ["task"]
    },
    |this, _, a| {
        subagent::spawn(
            &this.state,
            a.name.as_deref(),
            &a.task,
            a.mode.as_deref(),
            &a.task_vars,
            a.model.as_deref(),
            a.max_turns,
        )
        .await
    });
#[derive(Deserialize)]
pub struct SpawnSubAgentArgs {
    /// Optional registered subagent spec name. If omitted or unknown, an ad-hoc
    /// subagent is built from the bare `task` — this is how a planner-emitted
    /// DAG can delegate work without pre-registering a spec.
    name: Option<String>,
    task: String,
    mode: Option<String>,
    #[serde(default)]
    task_vars: Vec<String>,
    model: Option<String>,
    max_turns: Option<usize>,
}

// ---------------------------------------------------------------------------
// Continual Harness tools
// ---------------------------------------------------------------------------

define_tool!(
    /// Store or update a durable memory entry.
    HarnessStoreMemory, "harness_store_memory", HarnessStoreMemoryArgs,
    "Store or overwrite a durable memory entry (key/value/tags). Use for decisions, preferences, and architecture notes.",
    {
        "type": "object",
        "properties": {
            "key": {"type": "string"},
            "value": {"type": "string"},
            "tags": {"type": "array", "items": {"type": "string"}, "description": "Optional tags."}
        },
        "required": ["key", "value"]
    },
    |this, _, a| {
        let mut h = this.state.harness.write().unwrap();
        h.store_memory(&a.key, &a.value, &a.tags);
        h.save()?;
        Ok(format!("stored memory `{}`", a.key))
    });
#[derive(Deserialize)]
pub struct HarnessStoreMemoryArgs {
    key: String,
    value: String,
    #[serde(default)]
    tags: Vec<String>,
}

define_tool!(
    /// Recall a memory by fuzzy substring search.
    HarnessRecallMemory, "harness_recall_memory", HarnessRecallMemoryArgs,
    "Recall durable memories matching a query (case-insensitive substring over key/value/tags).",
    {
        "type": "object",
        "properties": { "query": {"type": "string"} },
        "required": ["query"]
    },
    |this, _, a| {
        let h = this.state.harness.read().unwrap();
        let hits = h.state.search_memories(&a.query);
        Ok(if hits.is_empty() {
            "no matching memories".into()
        } else {
            hits.iter()
                .map(|m| format!("- {}: {}", m.key, m.value))
                .collect::<Vec<_>>()
                .join("\n")
        })
    });
#[derive(Deserialize)]
pub struct HarnessRecallMemoryArgs {
    query: String,
}

define_tool!(
    /// List all memories.
    HarnessListMemories, "harness_list_memories", (), "List all stored memories with their tags.",
    {"type":"object","properties":{},"required":[]},
    |this, _, _| {
        let h = this.state.harness.read().unwrap();
        Ok(if h.memories().is_empty() {
            "no memories stored".into()
        } else {
            h.memories()
                .iter()
                .map(|m| format!("- {} [{}]: {}", m.key, m.tags.join(","), m.value))
                .collect::<Vec<_>>()
                .join("\n")
        })
    });

define_tool!(
    /// Define or update a skill description.
    HarnessDefineSkill, "harness_define_skill", HarnessDefineSkillArgs,
    "Define or update a reusable skill (name, description, implementation notes).",
    {
        "type":"object",
        "properties": {
            "name": {"type":"string"},
            "description": {"type":"string"},
            "implementation": {"type":"string"}
        },
        "required":["name","description","implementation"]
    },
    |this, _, a| {
        let mut h = this.state.harness.write().unwrap();
        h.define_skill(&a.name, &a.description, &a.implementation);
        h.save()?;
        Ok(format!("defined/updated skill `{}`", a.name))
    });
#[derive(Deserialize)]
pub struct HarnessDefineSkillArgs {
    name: String,
    description: String,
    implementation: String,
}

define_tool!(
    /// List skills.
    HarnessListSkills, "harness_list_skills", (), "List all stored skills.",
    {"type":"object","properties":{},"required":[]},
    |this, _, _| {
        let h = this.state.harness.read().unwrap();
        Ok(if h.skills().is_empty() {
            "no skills defined".into()
        } else {
            h.skills()
                .iter()
                .map(|s| format!("- {}: {}", s.name, s.description))
                .collect::<Vec<_>>()
                .join("\n")
        })
    });

define_tool!(
    /// Append/update a supplemental system prompt snippet (evidence-backed).
    HarnessUpdatePrompt, "harness_update_prompt", HarnessUpdatePromptArgs,
    "Define or refine a supplemental system prompt snippet. Provide the `evidence` that motivated the change so refinements are auditable.",
    {
        "type":"object",
        "properties": {
            "name": {"type":"string"},
            "content": {"type":"string"},
            "evidence": {"type":"string"}
        },
        "required":["name","content","evidence"]
    },
    |this, _, a| {
        let mut h = this.state.harness.write().unwrap();
        h.add_prompt(&a.name, &a.content, &a.evidence);
        h.save()?;
        Ok(format!("updated prompt `{}`", a.name))
    });
#[derive(Deserialize)]
pub struct HarnessUpdatePromptArgs {
    name: String,
    content: String,
    evidence: String,
}

define_tool!(
    /// List supplemental prompts.
    HarnessListPrompts, "harness_list_prompts", (), "List all supplemental prompts (name + evidence).",
    {"type":"object","properties":{},"required":[]},
    |this, _, _| {
        let h = this.state.harness.read().unwrap();
        Ok(if h.prompts().is_empty() {
            "no supplemental prompts".into()
        } else {
            h.prompts()
                .iter()
                .map(|p| format!("- {} (evidence: {}): {}", p.name, p.evidence, p.content))
                .collect::<Vec<_>>()
                .join("\n")
        })
    });

define_tool!(
    /// Define a reusable subagent from a JSON spec (SubAgentSpec).
    HarnessDefineSubagent, "harness_define_subagent", HarnessDefineSubagentArgs,
    "Define a reusable subagent specification. `config` is a JSON object: name, description, mode (isolated|fork), preamble, system, tools (whitelist or []), model, max_turns, max_tokens.",
    {
        "type":"object",
        "properties": {
            "config": {"type":"string", "description":"JSON object matching the SubAgentSpec."}
        },
        "required":["config"]
    },
    |this, _, a| {
        let spec: SubAgentSpec = serde_json::from_str(&a.config)
            .map_err(|e| ToolError::msg(format!("invalid subagent spec: {e}")))?;
        let name = spec.effective_name().to_string();
        let mut h = this.state.harness.write().unwrap();
        h.define_subagent(spec);
        h.save()?;
        Ok(format!("defined subagent `{name}`"))
    });
#[derive(Deserialize)]
pub struct HarnessDefineSubagentArgs {
    config: String,
}

define_tool!(
    /// List reusable subagents.
    HarnessListSubagents, "harness_list_subagents", (), "List all defined subagent specifications.",
    {"type":"object","properties":{},"required":[]},
    |this, _, _| {
        let h = this.state.harness.read().unwrap();
        Ok(if h.subagents().is_empty() {
            "no subagents defined".into()
        } else {
            h.subagents()
                .iter()
                .map(|s| format!("- {} (mode: {:?}): {}", s.effective_name(), s.mode, s.description))
                .collect::<Vec<_>>()
                .join("\n")
        })
    });

define_tool!(
    /// Record an evidence-backed refinement.
    HarnessReflect, "harness_reflect", HarnessReflectArgs,
    "Record an evidence-backed refinement to prompts, memories, skills, or subagents. target in {prompt,memory,skill,subagent}.",
    {
        "type":"object",
        "properties": {
            "target": {"type":"string"},
            "name": {"type":"string"},
            "evidence": {"type":"string"},
            "before": {"type":"string"},
            "after": {"type":"string"}
        },
        "required":["target","name","evidence","before","after"]
    },
    |this, _, a| {
        let mut h = this.state.harness.write().unwrap();
        h.reflect(&a.target, &a.name, &a.evidence, &a.before, &a.after);
        h.save()?;
        Ok(format!("recorded reflection on `{}` `{}`", a.target, a.name))
    });
#[derive(Deserialize)]
pub struct HarnessReflectArgs {
    target: String,
    name: String,
    evidence: String,
    before: String,
    after: String,
}

define_tool!(
    /// Persist all harness state to disk.
    HarnessSave, "harness_save", (), "Persist the harness state and context variables to disk now.",
    {"type":"object","properties":{},"required":[]},
    |this, _, _| {
        this.state.save_all();
        Ok("saved".into())
    });

define_tool!(
    /// List prediction errors (Sensory Prediction Errors) recorded by the
    /// efference layer, with their tool, expectation, observation, and delta.
    HarnessListErrors, "harness_list_errors", (), "List prediction errors (SPEs) recorded by the efference pipeline.", {"type":"object","properties":{},"required":[]},
    |this, _, _| {
        let pl = this.state.pipeline.read().unwrap();
        let errs = &pl.estimator.state.errors;
        if errs.is_empty() {
            Ok("no prediction errors recorded".into())
        } else {
            Ok(errs.iter().enumerate().map(|(i, e)| format!(
                "#{} [{}] tool `{}` expected: {}, observed: {}, delta: {}",
                i, e.at, e.tool, e.expected, e.actual, e.delta
            )).collect::<Vec<_>>().join("\n"))
        }
    });

define_tool!(
    /// Clear the recorded prediction-error log. Use this after inspecting /
    /// acting on the SPEs so each planning cycle starts with a clean sheet.
    HarnessClearErrors, "harness_clear_errors", (), "Clear the efference layer's recorded prediction errors.", {"type":"object","properties":{},"required":[]},
    |this, _, _| {
        let mut pl = this.state.pipeline.write().unwrap();
        let n = pl.estimator.state.errors.len();
        pl.estimator.state.errors.clear();
        pl.save(this.state.harness.read().unwrap().dir())?;
        Ok(format!("cleared {n} prediction error(s)"))
    });

// ---------------------------------------------------------------------------
// Catalogue
// ---------------------------------------------------------------------------

pub const ALL_TOOL_NAMES: &[&str] = &[
    "read_file", "write_file", "str_replace", "ls", "grep", "run_shell", "web_fetch",
    "ctx_set", "ctx_get", "ctx_append", "ctx_list", "ctx_delete",
    "spawn_sub_agent",
    "harness_store_memory", "harness_recall_memory", "harness_list_memories",
    "harness_define_skill", "harness_list_skills", "harness_update_prompt",
    "harness_list_prompts", "harness_define_subagent", "harness_list_subagents",
    "harness_reflect", "harness_save",
    "harness_list_errors", "harness_clear_errors",
];

/// Build the full dynamic tool catalog for the main agent. Every tool is
/// wrapped with the efference pipeline (forward model + state estimator +
/// corollary discharge) so the supervisor's and subagents' actions are all
/// predicted, observed, and pruned the same way.
pub fn catalog(state: CalcinatorState) -> Vec<DynamicTool> {
    let s = state.clone();
    let pl = state.pipeline.clone();
    let mut v: Vec<DynamicTool> = Vec::with_capacity(ALL_TOOL_NAMES.len());
    v.push(to_dynamic_pipelined(ReadFile::new(s.clone()), pl.clone()));
    v.push(to_dynamic_pipelined(WriteFile::new(s.clone()), pl.clone()));
    v.push(to_dynamic_pipelined(StrReplace::new(s.clone()), pl.clone()));
    v.push(to_dynamic_pipelined(Ls::new(s.clone()), pl.clone()));
    v.push(to_dynamic_pipelined(Grep::new(s.clone()), pl.clone()));
    v.push(to_dynamic_pipelined(RunShell::new(s.clone()), pl.clone()));
    v.push(to_dynamic_pipelined(WebFetch::new(s.clone()), pl.clone()));
    v.push(to_dynamic_pipelined(CtxSet::new(s.clone()), pl.clone()));
    v.push(to_dynamic_pipelined(CtxGet::new(s.clone()), pl.clone()));
    v.push(to_dynamic_pipelined(CtxAppend::new(s.clone()), pl.clone()));
    v.push(to_dynamic_pipelined(CtxList::new(s.clone()), pl.clone()));
    v.push(to_dynamic_pipelined(CtxDelete::new(s.clone()), pl.clone()));
    v.push(to_dynamic_pipelined(SpawnSubAgent::new(s.clone()), pl.clone()));
    v.push(to_dynamic_pipelined(HarnessStoreMemory::new(s.clone()), pl.clone()));
    v.push(to_dynamic_pipelined(HarnessRecallMemory::new(s.clone()), pl.clone()));
    v.push(to_dynamic_pipelined(HarnessListMemories::new(s.clone()), pl.clone()));
    v.push(to_dynamic_pipelined(HarnessDefineSkill::new(s.clone()), pl.clone()));
    v.push(to_dynamic_pipelined(HarnessListSkills::new(s.clone()), pl.clone()));
    v.push(to_dynamic_pipelined(HarnessUpdatePrompt::new(s.clone()), pl.clone()));
    v.push(to_dynamic_pipelined(HarnessListPrompts::new(s.clone()), pl.clone()));
    v.push(to_dynamic_pipelined(HarnessDefineSubagent::new(s.clone()), pl.clone()));
    v.push(to_dynamic_pipelined(HarnessListSubagents::new(s.clone()), pl.clone()));
    v.push(to_dynamic_pipelined(HarnessReflect::new(s.clone()), pl.clone()));
    v.push(to_dynamic_pipelined(HarnessSave::new(s.clone()), pl.clone()));
    v.push(to_dynamic_pipelined(HarnessListErrors::new(s.clone()), pl.clone()));
    v.push(to_dynamic_pipelined(HarnessClearErrors::new(s.clone()), pl.clone()));
    v
}

/// Build a tool set containing only the named tools (empty list = all tools).
pub fn catalog_filtered(state: CalcinatorState, allowed: &[String]) -> Vec<DynamicTool> {
    if allowed.is_empty() {
        return catalog(state);
    }
    let allowed_set: Vec<&str> = allowed.iter().map(String::as_str).collect();
    catalog(state)
        .into_iter()
        .filter(|t| allowed_set.iter().any(|a| *a == t.name()))
        .collect()
}
