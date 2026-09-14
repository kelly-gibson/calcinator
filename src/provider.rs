//! Provider/model factory. Reads `OPENAI_API_KEY` and `OPENAI_BASE_URL` (so any
//! OpenAI-compatible endpoint — including local/OSS — works) and optionally
//! `OPENAI_MODEL`.

use rig::client::ProviderClient;
use rig::providers::openai;

#[derive(Clone)]
pub struct ModelFactory {
    pub client: openai::CompletionsClient,
    pub default_model: String,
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
        })
    }

    /// Resolve a model name string, falling back to the configured default.
    pub fn resolve_model(&self, override_: Option<&str>) -> String {
        override_.map(str::to_string).unwrap_or_else(|| self.default_model.clone())
    }
}
