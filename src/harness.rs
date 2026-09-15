//! The Continual Harness.
//!
//! Implements the second pillar of `calcinator` — *durable, session-local state that
//! the agent refines through small, evidence-backed updates*. A harness persists
//! four kinds of supplemental state, all of which the supervisor can mutate at
//! runtime and all of which survive between runs:
//!
//! - **Supplemental prompts** — extra preamble snippets appended to the agent's
//!   system prompt, each annotated with the evidence that justified it.
//! - **Memories** — durable facts/decisions the agent stores and recalls
//!   (analogous to the "memory agent" context mode in *Organizing Context in a
//!   Multi-Agent Harness*).
//! - **Skills** — reusable capability descriptions (how/when to invoke a tool or
//!   subagent).
//! - **Subagent specifications** — reusable subagent definitions, including the
//!   `isolated`/`fork` context mode used by the RLM recursive-call mechanism.
//! - **Reflections** — an append-only log of evidence-backed refinements, so
//!   every state mutation carries the observation that motivated it.
//!
//! State lives locally by default (under the session directory); see
//! [`ContinualHarness::load`].

use crate::SubAgentMode;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

/// A supplemental system-prompt snippet.
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq, Eq)]
pub struct SupplementalPrompt {
    pub name: String,
    /// The text appended to the preamble.
    pub content: String,
    /// Free-text evidence motivating this prompt (used by `harness_refine_prompt`).
    pub evidence: String,
}

/// A durable memory entry.
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq, Eq)]
pub struct MemoryEntry {
    pub key: String,
    pub value: String,
    #[serde(default)]
    pub tags: Vec<String>,
}

/// A reusable skill description.
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq, Eq)]
pub struct Skill {
    pub name: String,
    pub description: String,
    /// How to invoke / when to apply the skill.
    pub implementation: String,
}

/// Evidence-backed refinement of harness state.
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq, Eq)]
pub struct Reflection {
    /// What was refined: `prompt`, `memory`, `skill`, or `subagent`.
    pub target: String,
    pub name: String,
    pub evidence: String,
    pub before: String,
    pub after: String,
}

/// A reusable subagent specification (deepagents-style *SubAgent* object).
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq, Eq)]
pub struct SubAgentSpec {
    pub name: String,
    pub description: String,
    /// `isolated` = fresh context window; `fork` = seeded with selected context
    /// variables (the RLM "prompt-as-variable" fold).
    #[serde(default)]
    pub mode: SubAgentMode,
    /// System prompt for the subagent.
    pub preamble: String,
    /// Extra instructions appended after `preamble`.
    pub system: String,
    /// Allowed tool names. Empty = all tools (the full catalog).
    #[serde(default)]
    pub tools: Vec<String>,
    /// Optional model override.
    pub model: Option<String>,
    /// Optional max-turns override.
    #[serde(default)]
    pub max_turns: Option<usize>,
    /// Optional max-tokens override.
    #[serde(default)]
    pub max_tokens: Option<u64>,
}

impl SubAgentSpec {
    pub fn effective_name(&self) -> &str {
        if self.name.is_empty() {
            "default"
        } else {
            &self.name
        }
    }
}

/// The consolidated durable state of the Continual Harness.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct HarnessState {
    #[serde(default)]
    pub prompts: Vec<SupplementalPrompt>,
    #[serde(default)]
    pub memories: Vec<MemoryEntry>,
    #[serde(default)]
    pub skills: Vec<Skill>,
    #[serde(default)]
    pub subagents: Vec<SubAgentSpec>,
    #[serde(default)]
    pub reflections: Vec<Reflection>,
}

impl HarnessState {
    /// Concatenate every supplemental prompt (in order) into one preamble
    /// fragment.
    pub fn assembled_prompts(&self) -> String {
        self.prompts
            .iter()
            .filter(|p| !p.content.trim().is_empty())
            .map(|p| p.content.trim_end())
            .collect::<Vec<_>>()
            .join("\n\n")
    }

    /// Memory recall by exact key.
    pub fn get_memory(&self, key: &str) -> Option<&MemoryEntry> {
        self.memories.iter().find(|m| m.key == key)
    }

    /// Fuzzy, case-insensitive substring recall over key/value/tags.
    pub fn search_memories(&self, query: &str) -> Vec<&MemoryEntry> {
        if query.trim().is_empty() {
            return self.memories.iter().collect();
        }
        let q = query.to_lowercase();
        self.memories
            .iter()
            .filter(|m| {
                m.key.to_lowercase().contains(&q)
                    || m.value.to_lowercase().contains(&q)
                    || m.tags.iter().any(|t| t.to_lowercase().contains(&q))
            })
            .collect()
    }

    pub fn get_skill(&self, name: &str) -> Option<&Skill> {
        self.skills.iter().find(|s| s.name == name)
    }

    pub fn get_subagent(&self, name: &str) -> Option<&SubAgentSpec> {
        self.subagents.iter().find(|s| s.effective_name() == name)
    }
}

/// The Continual Harness: durable, session-local state + an append-only
/// reflection log. `load` is forgiving (missing/corrupt state → fresh harness).
pub struct ContinualHarness {
    pub dir: PathBuf,
    pub state: HarnessState,
    seq: AtomicU64,
}

impl ContinualHarness {
    const STATE_FILE: &'static str = "state.json";

    /// Load (or initialise) a harness rooted at `dir`.
    pub fn load(dir: impl Into<PathBuf>) -> Self {
        let dir = dir.into();
        let state = std::fs::read_to_string(dir.join(Self::STATE_FILE))
            .ok()
            .and_then(|s| serde_json::from_str::<HarnessState>(&s).ok())
            .unwrap_or_default();
        let last_seq = state.reflections.len() as u64;
        Self {
            dir,
            state,
            seq: AtomicU64::new(last_seq),
        }
    }

    /// Atomic write of the harness state (temp file + rename).
    pub fn save(&self) -> anyhow::Result<()> {
        std::fs::create_dir_all(&self.dir)?;
        let tmp = self.dir.join(format!(".{}.tmp", Self::STATE_FILE));
        let json = serde_json::to_string_pretty(&self.state)?;
        std::fs::write(&tmp, json)?;
        std::fs::rename(&tmp, self.dir.join(Self::STATE_FILE))?;
        Ok(())
    }

    fn next_seq(&self) -> u64 {
        self.seq.fetch_add(1, Ordering::SeqCst)
    }

    // ---- supplemental prompts ----
    pub fn add_prompt(&mut self, name: &str, content: &str, evidence: &str) {
        let before = self
            .state
            .prompts
            .iter()
            .find(|p| p.name == name)
            .map(|p| p.content.clone())
            .unwrap_or_default();
        if let Some(p) = self.state.prompts.iter_mut().find(|p| p.name == name) {
            p.content = content.to_string();
            p.evidence = evidence.to_string();
        } else {
            self.state.prompts.push(SupplementalPrompt {
                name: name.to_string(),
                content: content.to_string(),
                evidence: evidence.to_string(),
            });
        }
        self.state.reflections.push(Reflection {
            target: "prompt".into(),
            name: name.to_string(),
            evidence: evidence.to_string(),
            before,
            after: content.to_string(),
        });
    }

    pub fn prompts(&self) -> &[SupplementalPrompt] {
        &self.state.prompts
    }

    // ---- memories ----
    pub fn store_memory(&mut self, key: &str, value: &str, tags: &[String]) {
        let before = self
            .state
            .memories
            .iter()
            .find(|m| m.key == key)
            .map(|m| m.value.clone())
            .unwrap_or_default();
        if let Some(m) = self.state.memories.iter_mut().find(|m| m.key == key) {
            m.value = value.to_string();
            m.tags = tags.to_vec();
        } else {
            self.state.memories.push(MemoryEntry {
                key: key.to_string(),
                value: value.to_string(),
                tags: tags.to_vec(),
            });
        }
        self.state.reflections.push(Reflection {
            target: "memory".into(),
            name: key.to_string(),
            evidence: format!("stored memory `{key}`"),
            before,
            after: value.to_string(),
        });
    }

    pub fn memories(&self) -> &[MemoryEntry] {
        &self.state.memories
    }

    // ---- skills ----
    pub fn define_skill(&mut self, name: &str, description: &str, implementation: &str) {
        let before = self
            .state
            .skills
            .iter()
            .find(|s| s.name == name)
            .map(|s| s.description.clone())
            .unwrap_or_default();
        if let Some(s) = self.state.skills.iter_mut().find(|s| s.name == name) {
            s.description = description.to_string();
            s.implementation = implementation.to_string();
        } else {
            self.state.skills.push(Skill {
                name: name.to_string(),
                description: description.to_string(),
                implementation: implementation.to_string(),
            });
        }
        self.state.reflections.push(Reflection {
            target: "skill".into(),
            name: name.to_string(),
            evidence: "defined/updated skill".into(),
            before,
            after: description.to_string(),
        });
    }

    pub fn skills(&self) -> &[Skill] {
        &self.state.skills
    }

    // ---- subagents ----
    pub fn define_subagent(&mut self, spec: SubAgentSpec) {
        let name = spec.effective_name().to_string();
        let before = self
            .state
            .subagents
            .iter()
            .find(|s| s.effective_name() == name)
            .map(|s| serde_json::to_string(s).unwrap_or_default())
            .unwrap_or_default();
        if let Some(s) = self
            .state
            .subagents
            .iter_mut()
            .find(|s| s.effective_name() == name)
        {
            *s = spec;
        } else {
            self.state.subagents.push(spec);
        }
        self.state.reflections.push(Reflection {
            target: "subagent".into(),
            name,
            evidence: "defined/updated subagent".into(),
            before,
            after: "spec updated".into(),
        });
    }

    pub fn remove_subagent(&mut self, name: &str) -> bool {
        let before = self.state.subagents.iter().find(|s| s.effective_name() == name);
        if before.is_none() {
            return false;
        }
        let before = serde_json::to_string(before.unwrap()).unwrap_or_default();
        self.state.subagents.retain(|s| s.effective_name() != name);
        self.state.reflections.push(Reflection {
            target: "subagent".into(),
            name: name.to_string(),
            evidence: "removed subagent".into(),
            before,
            after: String::new(),
        });
        true
    }

    pub fn subagents(&self) -> &[SubAgentSpec] {
        &self.state.subagents
    }

    // ---- reflections ----
    pub fn reflect(&mut self, target: &str, name: &str, evidence: &str, before: &str, after: &str) {
        self.state.reflections.push(Reflection {
            target: target.to_string(),
            name: name.to_string(),
            evidence: evidence.to_string(),
            before: before.to_string(),
            after: after.to_string(),
        });
        let _ = self.next_seq();
    }

    pub fn reflections(&self) -> &[Reflection] {
        &self.state.reflections
    }

    /// Convenience: the directory holding the harness.
    pub fn dir(&self) -> &Path {
        &self.dir
    }
}

/// Ensure the session root + harness dir exists and return the harness.
pub fn ensure_harness(dir: impl AsRef<Path>) -> anyhow::Result<ContinualHarness> {
    std::fs::create_dir_all(dir.as_ref())?;
    Ok(ContinualHarness::load(dir.as_ref().to_path_buf()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    fn tmp_harness() -> ContinualHarness {
        ContinualHarness::load(tempdir().unwrap().path().to_path_buf())
    }

    #[test]
    fn prompt_upsert_and_persistence() {
        let dir = tempdir().unwrap();
        let mut h = ContinualHarness::load(dir.path().to_path_buf());
        h.add_prompt("rust_style", "Prefer typed APIs.", "observed untyped code");
        h.add_prompt("rust_style", "Prefer typed, explicit APIs.", "refined after evidence");
        assert_eq!(h.prompts().len(), 1);
        assert_eq!(h.prompts()[0].content, "Prefer typed, explicit APIs.");
        h.save().unwrap();
        let reloaded = ContinualHarness::load(dir.path().to_path_buf());
        assert_eq!(reloaded.prompts().len(), 1);
        assert_eq!(reloaded.prompts()[0].evidence, "refined after evidence");
        assert_eq!(reloaded.reflections().len(), 2);
    }

    #[test]
    fn memory_store_recall_and_search() {
        let mut h = tmp_harness();
        h.store_memory("db_url", "postgres://localhost/db", &["infra".into()]);
        h.store_memory("color", "blue", &["pref".into()]);
        assert_eq!(h.state.get_memory("db_url").unwrap().value, "postgres://localhost/db");
        let found = h.state.search_memories("BLUE");
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].key, "color");
    }

    #[test]
    fn skill_upsert_and_subagent_round_trip() {
        let dir = tempdir().unwrap();
        let mut h = ContinualHarness::load(dir.path().to_path_buf());
        h.define_skill("grep", "Search files", "use the grep tool over paths");
        assert!(h.state.get_skill("grep").is_some());

        let spec = SubAgentSpec {
            name: "fixer".into(),
            description: "implement a fix".into(),
            mode: SubAgentMode::Fork,
            preamble: "You implement fixes.".into(),
            system: String::new(),
            tools: vec!["read_file".into(), "run_shell".into()],
            model: None,
            max_turns: Some(12),
            max_tokens: None,
        };
        h.define_subagent(spec);
        assert_eq!(h.state.get_subagent("fixer").unwrap().mode, SubAgentMode::Fork);
        h.remove_subagent("fixer");
        assert!(h.state.get_subagent("fixer").is_none());
        h.save().unwrap();
        let reloaded = ContinualHarness::load(dir.path().to_path_buf());
        assert!(reloaded.state.get_subagent("fixer").is_none());
        assert_eq!(reloaded.state.get_skill("grep").unwrap().description, "Search files");
    }

    #[test]
    fn corrupt_state_falls_back_to_default() {
        let dir = tempdir().unwrap();
        std::fs::write(dir.path().join("state.json"), "{ not valid json").unwrap();
        let h = ContinualHarness::load(dir.path().to_path_buf());
        assert!(h.prompts().is_empty());
    }
}
