//! RLM context management: the *prompt-as-a-variable* layer.
//!
//! In the Recursive Language Model, the model's context is not dumped verbatim
//! into the rolling chat window; instead the supervisor reads, writes, and
//! transforms *named variables* in a durable key/value store through tools.
//!
//! These `ctx_*` tools let the model proactively move context out of the
//! conversation and into (cheap, searchable) variables, and pipe pieces of it
//! back in only when needed — which is what keeps the context window short and
//! avoids context rot over long, long-running sessions.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::Path;

/// The variable store backing the RLM REPL.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ContextStore {
    #[serde(default)]
    pub vars: BTreeMap<String, String>,
}

impl ContextStore {
    /// Load (or empty-init) the store from `dir/ctx.json`.
    pub fn load(dir: impl AsRef<Path>) -> Self {
        std::fs::read_to_string(dir.as_ref().join("ctx.json"))
            .ok()
            .and_then(|s| serde_json::from_str::<Self>(&s).ok())
            .unwrap_or_default()
    }

    /// Persist the store atomically.
    pub fn save(&self, dir: impl AsRef<Path>) -> anyhow::Result<()> {
        let dir = dir.as_ref();
        std::fs::create_dir_all(dir)?;
        let tmp = dir.join(".ctx.json.tmp");
        let json = serde_json::to_string_pretty(self)?;
        std::fs::write(&tmp, json)?;
        std::fs::rename(&tmp, dir.join("ctx.json"))?;
        Ok(())
    }

    pub fn get(&self, key: &str) -> Option<&str> {
        self.vars.get(key).map(String::as_str)
    }

    /// Read a variable, returning the raw value (for tool args that want it).
    pub fn get_owned(&self, key: &str) -> Option<String> {
        self.vars.get(key).cloned()
    }

    /// Set/overwrite a variable.
    pub fn set(&mut self, key: &str, value: String) {
        self.vars.insert(key.to_string(), value);
    }

    /// Append `suffix` to an existing variable (newline-separated), creating it
    /// if absent.
    pub fn append(&mut self, key: &str, suffix: &str) -> String {
        let v = self.vars.entry(key.to_string()).or_default();
        if !v.is_empty() && !v.ends_with('\n') {
            v.push('\n');
        }
        v.push_str(suffix);
        v.clone()
    }

    pub fn delete(&mut self, key: &str) -> bool {
        self.vars.remove(key).is_some()
    }

    pub fn keys(&self) -> impl Iterator<Item = &String> {
        self.vars.keys()
    }

    /// Fuzzy, case-insensitive search over keys and values.
    pub fn search(&self, query: &str) -> Vec<(&String, &String)> {
        if query.trim().is_empty() {
            return self.vars.iter().collect();
        }
        let q = query.to_lowercase();
        self.vars
            .iter()
            .filter(|(k, v)| k.to_lowercase().contains(&q) || v.to_lowercase().contains(&q))
            .collect()
    }

    /// Fold a slice of conversation text into a single concise variable via the
    /// supplied summarizer. The summarizer is expected to be cheap (or itself a
    /// subagent call in production); for tests it can be a plain function. This
    /// is the "context folding" primitive of the RLM.
    pub fn fold(
        &mut self,
        key: &str,
        chunks: impl IntoIterator<Item = String>,
        summarize: &dyn Fn(String) -> String,
    ) -> String {
        let combined = chunks.into_iter().collect::<Vec<_>>().join("\n\n---\n\n");
        let summary = summarize(combined);
        self.set(key, summary.clone());
        summary
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn set_get_append_delete_and_persist() {
        let dir = tempdir().unwrap();
        let mut ctx = ContextStore::load(dir.path());
        ctx.set("task", "write a README".to_string());
        ctx.append("task", "mention the RLM.");
        let v = ctx.get("task").unwrap();
        assert!(v.contains("write a README"));
        assert!(v.contains("mention the RLM."));

        ctx.save(dir.path()).unwrap();
        let reloaded = ContextStore::load(dir.path());
        assert!(reloaded.get("task").unwrap().contains("RLM"));

        assert!(ctx.delete("task"));
        assert!(!ctx.delete("task"));
    }

    #[test]
    fn search_and_fold() {
        let mut ctx = ContextStore::default();
        ctx.set("a", "alpha".into());
        ctx.set("b", "beta".into());
        let hits: Vec<String> = ctx.search("AL").into_iter().map(|(k, _v)| k.clone()).collect();
        assert!(hits.contains(&"a".to_string()));

        let summary = ctx.fold("sum", ["x".to_string(), "y".to_string()], &|s| {
            format!("len={}", s.len())
        });
        assert_eq!(summary, "len=9");
        assert_eq!(ctx.get("sum").unwrap(), "len=9");
    }

    #[test]
    fn corrupt_ctx_falls_back() {
        let dir = tempdir().unwrap();
        std::fs::write(dir.path().join("ctx.json"), "garbage").unwrap();
        let ctx = ContextStore::load(dir.path());
        assert!(ctx.vars.is_empty());
    }
}
