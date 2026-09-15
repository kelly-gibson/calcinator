//! Provider/model factory.
//!
//! Two backends are supported:
//!  - **`openai`**: any OpenAI-compatible endpoint. Reads `OPENAI_API_KEY`,
//!    `OPENAI_BASE_URL`, and optionally `OPENAI_MODEL` (defaults to `gpt-4o`).
//!  - **`poolside`**: the Poolside inference endpoint
//!    (`https://inference.poolside.ai/v1`, OpenAI-compatible). The bearer token
//!    is read from the same credential store the Poolside desktop app uses —
//!    `~/.config/poolside/credentials.json` — or, failing that, the
//!    `POOLSIDE_API_KEY` env var. Default model `poolside/laguna-s-2.1`.
//!
//! `--provider poolside --model laguna-s-2.1` selects the Poolside backend;
//! `--provider openai --model gpt-4o` selects the OpenAI backend.

use anyhow::Context;
use rig::client::ProviderClient;
use rig::providers::openai;
use serde::Deserialize;
use std::path::PathBuf;

/// Which provider backend the harness talks to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Provider {
    OpenAI,
    Poolside,
}

impl std::str::FromStr for Provider {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_ascii_lowercase().as_str() {
            "openai" => Ok(Provider::OpenAI),
            "poolside" => Ok(Provider::Poolside),
            other => Err(anyhow::anyhow!(
                "unknown provider `{other}` (expected `openai` or `poolside`)"
            )),
        }
    }
}

/// Poolside inference endpoint (OpenAI-compatible completions API).
const POOLSIDE_BASE_URL: &str = "https://inference.poolside.ai/v1";
/// Default Poolside model id (matches the desktop app's `poolside/laguna-s-2.1`).
const POOLSIDE_DEFAULT_MODEL: &str = "poolside/laguna-s-2.1";

/// A single credential record in `~/.config/poolside/credentials.json`.
#[derive(Debug, Deserialize)]
struct PoolsideCredential {
    #[allow(dead_code)]
    #[serde(rename = "type")]
    kind: String,
    #[allow(dead_code)]
    api_url: Option<String>,
    token: Option<String>,
    #[allow(dead_code)]
    #[serde(rename = "serviceMode")]
    service_mode: Option<String>,
}

/// Resolve a Poolside bearer token. Prefer `POOLSIDE_API_KEY`; otherwise read
/// the first api-key entry from the desktop app's credential store.
fn poolside_api_key() -> anyhow::Result<String> {
    if let Ok(token) = std::env::var("POOLSIDE_API_KEY") && !token.is_empty() {
        return Ok(token);
    }    let config_dir = std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HOME")
                .or_else(|| std::env::var_os("USERPROFILE"))
                .map(|h| PathBuf::from(h).join(".config"))
        })
        .unwrap_or_else(|| PathBuf::from("."))
        .join("poolside");
    let creds_path = config_dir.join("credentials.json");

    let data = std::fs::read_to_string(&creds_path).with_context(|| {
        format!(
            "could not read Poolside credentials from {} (set POOLSIDE_API_KEY or authenticate with the Poolside CLI)",
            creds_path.display()
        )
    })?;
    let creds: Vec<PoolsideCredential> = serde_json::from_str(&data)
        .with_context(|| format!("malformed Poolside credentials at {}", creds_path.display()))?;

    creds
        .into_iter()
        .find_map(|c| c.token)
        .filter(|t| !t.is_empty())
        .ok_or_else(|| {
            anyhow::anyhow!(
                "no Poolside API token found in {} (authenticate with the Poolside CLI or set POOLSIDE_API_KEY)",
                creds_path.display()
            )
        })
}

#[derive(Clone)]
pub struct ModelFactory {
    pub client: openai::CompletionsClient,
    pub default_model: String,
    pub provider: Provider,
}

impl ModelFactory {
    /// Build from env: `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_MODEL`.
    pub fn from_env() -> anyhow::Result<Self> {
        let client = openai::CompletionsClient::from_env().map_err(|e| {
            anyhow::anyhow!("failed to build OpenAI client from env (set OPENAI_API_KEY): {e}")
        })?;
        let default_model =
            std::env::var("OPENAI_MODEL").unwrap_or_else(|_| openai::GPT_4O.to_string());
        Ok(Self {
            client,
            default_model,
            provider: Provider::OpenAI,
        })
    }

    /// Build a client for the Poolside inference endpoint (OpenAI-compatible).
    /// The bearer token comes from `~/.config/poolside/credentials.json` or the
    /// `POOLSIDE_API_KEY` env var; `POOLSIDE_MODEL` optionally overrides the
    /// default model (`poolside/laguna-s-2.1`).
    pub fn from_poolside() -> anyhow::Result<Self> {
        let token = poolside_api_key()?;
        let client = openai::CompletionsClient::builder()
            .api_key(token)
            .base_url(POOLSIDE_BASE_URL)
            .build()
            .map_err(|e| anyhow::anyhow!("failed to build Poolside client: {e}"))?;
        let default_model =
            std::env::var("POOLSIDE_MODEL").unwrap_or_else(|_| POOLSIDE_DEFAULT_MODEL.to_string());
        Ok(Self {
            client,
            default_model,
            provider: Provider::Poolside,
        })
    }

    /// Dispatch on `--provider` and optionally override the model.
    pub fn from_config(provider: &str, model_override: Option<&str>) -> anyhow::Result<Self> {
        let prov: Provider = provider.parse()?;
        let mut factory = match prov {
            Provider::OpenAI => Self::from_env(),
            Provider::Poolside => Self::from_poolside(),
        }?;
        if let Some(model) = model_override {
            factory.default_model = model.to_string();
        }
        Ok(factory)
    }

    /// Resolve a model name string, falling back to the configured default.
    pub fn resolve_model(&self, override_: Option<&str>) -> String {
        override_
            .map(str::to_string)
            .unwrap_or_else(|| self.default_model.clone())
    }
}
