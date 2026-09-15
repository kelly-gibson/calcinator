# AGENTS.md — developer guide for `calcinator`

This file is the on-boarding + working guide for contributors editing the
`calcinator` harness itself.

## Toolchain & environment

- **Rust**: nightly (`rustc 1.100.0-nightly`). Edition 2024.
- **Provider**: OpenAI-compatible, selectable via `--provider`. `openai` reads
  `OPENAI_API_KEY` and honors `OPENAI_BASE_URL` (so local/OSS endpoints work) and
  `OPENAI_MODEL`. `poolside` reads the bearer token from
  `~/.config/poolside/credentials.json` or `POOLSIDE_API_KEY`, targets
  `https://inference.poolside.ai/v1`, and defaults to `poolside/laguna-s-2.1`
  (`POOLSIDE_MODEL` to override).

## Build / test commands

```bash
cargo build            # → ./target/debug/calcinator
cargo test             # unit tests (lib only; no model calls)
cargo clippy --all     # strictness
```

`cargo build` must be **`Finished` with zero errors**. `cargo test` must be
**green**. Warnings are acceptable but should be addressed; there must be no
`unused_crate_dependencies` (every `[dependencies]` entry is used by the lib).

Quick API sanity without a model:

```bash
cargo build
./target/debug/calcinator --check        # prints harness + tool summary, no key needed
./target/debug/calcinator --list-tools   # prints the 24 tool names
```

## Where the rig 0.42 API is pinned

**The published crates.io `rig = "0.42"` is the source of truth.** The
`rig-src` clone at `/tmp/rig-src` is `main`/branch-divergent and is **NOT**
API-compatible (it uses `client.completion_model()`, `AgentBuilder::new(model)`,
`chat()->PromptResponse`, etc.). Do **not** model new code on rig-src; re-read the
published crate at `~/.cargo/registry/src/.../rig-{core,agent}-0.42.0/` if a
signature is in doubt.

Verified 0.42 surface used by this codebase:

- `openai::CompletionsClient::from_env()` (reads `OPENAI_API_KEY` +
  `OPENAI_BASE_URL`) via `rig::client::ProviderClient`.
- `client.agent(model: impl Into<String>).preamble(&str).max_tokens(u64)
  .dynamic_tools(Vec<DynamicTool>).build() -> rig::Agent` (via
  `rig::prelude::AgentClientExt`).
- `Agent: Prompt + Chat + StreamingPrompt`.
  - `agent.chat(msg, &mut Vec<Message>) -> Result<String, PromptError>`
    (appends committed messages — used by the REPL).
  - `agent.prompt(msg).max_turns(n).extended_details().await
    -> Result<PromptResponse>` where `PromptResponse.output() -> &str`,
    `.usage() -> Usage` (`input_tokens`/`output_tokens`), `.messages() ->
    Option<&[Message]>` (used by subagents + TUI).
  - `agent.stream_prompt(msg).history(Vec<Message>).max_turns(n).await`
    yields a `StreamingResult` (`Stream<Item = Result<MultiTurnStreamItem, _>>`).
- `Tool` trait: `const NAME: &'static str; type Error: std::error::Error +
  WasmCompatSend + WasmCompatSync + 'static; type Args:
  for<'de> Deserialize<'de> + WasmCompatSend + WasmCompatSync; type Output:
  IntoToolOutput; async fn call(&self, &mut ToolContext, Args)`.
- `DynamicTool::new(name, desc, parameters, callback)` where the callback is
  `Fn(&mut ToolContext, serde_json::Value) -> WasmBoxedFuture<Result<ToolOutput,
  ToolExecutionError>>`.
- Stream items: `MultiTurnStreamItem::{StreamAssistantItem(StreamedAssistantContent::Text|ToolCall{..}), ToolExecutionCommitted{..}, StreamUserItem{..}, CompletionCall(..), ModelTurnRetried{..}, FinalResponse(PromptResponse)}`
  (see `src/tui.rs`).

## Module map

- `lib.rs` — `SubAgentMode`, `CalcinatorState` (Arc-shared `ModelFactory` +
  `RwLock<ContextStore>` + `RwLock<ContinualHarness>` + `AtomicUsize` depth),
  `run()`.
- `cli.rs` — `clap::Parser` `Config`, async `run()` (dispatch to TUI/REPL/single).
- `provider.rs` — `ModelFactory::from_env()` (openai) + `from_poolside()` (Poolside
  endpoint, token from `~/.config/poolside/credentials.json` or `POOLSIDE_API_KEY`,
  default model `poolside/laguna-s-2.1`) + `from_config(provider, model_override)`
  + `resolve_model()`.
- `agent.rs` — `new_agent(...)` low-level builder; `build_main_agent(...)`
  assembles the preamble (base RLM/CH guide + supplemental prompts + skills +
  subagent names from the harness) and the full tool `catalog`.
- `tools.rs` — the 24 `Tool` impls (via the `define_tool!` macro), the
  `to_dynamic<T: Tool + Clone + 'static>` adapter, `catalog()` and
  `catalog_filtered(state, &[String])`.
- `subagent.rs` — `build_subagent(spec, model_override)` and
  `spawn(...)` (depth guard via `state.depth`, `isolated`/`fork` seeding of
  `task_vars` as prior `Message::user` turns, runs `agent.prompt(...).max_turns
  (...).extended_details().await`).
- `context.rs` — `ContextStore` (BTreeMap variables + `set/get/append/delete/
  search/fold`).
- `harness.rs` — `ContinualHarness` (`HarnessState` serialized to
  `.calcinator/state.json`; `load`/`save` are graceful on corrupt/missing;
  evidence-backed `add_prompt`/`store_memory`/`define_skill`/`define_subagent`/
  `reflect`).
- `tui.rs` / `repl.rs` — front-ends.

## Conventions when adding a tool

1. Add the tool struct + `Args` (a `pub struct` — arg structs must be `pub`
   because they appear in the public `Tool::Args` associated type) + a
   `define_tool!` invocation. Keep the body in `|this, _, a| { ... }` where
   `this` is `&self` (macro hygiene: use `this`, not `self`).
2. Register it in `ALL_TOOL_NAMES` and the `catalog(...)` function.
3. If the tool mutates durable state, call `this.state.save_context()` or
   `this.state.save_all()` inside the body and append a `Reflection` via the
   harness helper for evidence-backed auditing.
4. For subagent-restricted tools, the spec's `tools` whitelist is matched
   against `DynamicTool::name()` in `catalog_filtered`.

## State persistence

- State lives under the workspace dir (`~/.calcinator` by default; `$CALCINATOR_WORKSPACE` or
  `--workspace` override). Files: `state.json` (harness) and `ctx.json` (context
  variables). Writes are atomic (temp file + rename). `calcinator --check` must work
  without a model key; loading corrupt state falls back to defaults (tested).

## Testing

Tests are `#[cfg(test)] mod` inline. They cover:
`ContextStore` get/set/append/list/search/fold + corrupt-fallback + round-trip,
and `ContinualHarness` prompt upsert+evidence+round-trip, memory store/recall,
skill + subagent round-trip, and corrupt-state fallback.

Add tests for any new mutating operation (load/save round-trip + evidence log).
No network/model is required for the unit suite.
