# calcinator — a coding & research agent harness (RLM + Continual Harness)

`calcinator` is a long-running coding and research agent built in Rust on
[`rig`](https://github.com/0xPlaygrounds/rig) (v0.42). It is organised around
two core abstractions:

1. **The Recursive Language Model (RLM)** — *context as variables* and *tools as
   recursive subagents*. The supervisor doesn't dump its whole transcript into the
   rolling window; it moves facts, decisions and partial results into named
   variables (`ctx_*`) and delegates focused work to fresh model instances
   (`spawn_sub_agent`) that run in their own context window and return only a
   folded summary. Prompt-as-a-variable, programmatic tool/sub-agent calling,
   inside a persistent REPL.

2. **The Continual Harness** — supplemental prompts, memories, skills and
   reusable subagent specifications are stored as **durable, session-local** state
   (under `.calcinator/`) that the agent refines through small, evidence-backed updates
   (recorded in an append-only reflection log).

> Inspiration: [RLM (Prime Intellect)](https://www.primeintellect.ai/blog/rlm),
> [Continual Harness (arXiv:2605.09998)](https://arxiv.org/abs/2605.09998),
> [Organizing Context in a Multi-Agent Harness](https://share.google/NOcORdyFCfZugGool),
> and the excellent [`ratcode`](https://github.com/orhun/ratcode) reference
> implementation.

## Requirements

- Rust nightly (`rustc 1.100.0-nightly` / `cargo 1.100.0-nightly`), edition 2024.
- A provider backend:
  - **OpenAI-compatible** (`--provider openai`, default): set `OPENAI_API_KEY` and
    (optionally) `OPENAI_BASE_URL` to point at a local/OSS server. `OPENAI_MODEL`
    overrides the default (`gpt-4o`).
  - **Poolside** (`--provider poolside`): uses the Poolside inference endpoint
    (`https://inference.poolside.ai/v1`, OpenAI-compatible). The bearer token is
    picked up automatically from the same credential store the Poolside desktop
    app uses — `~/.config/poolside/credentials.json` (authenticate with the
    Poolside CLI) — or you can pass it explicitly via `POOLSIDE_API_KEY`.
    `POOLSIDE_MODEL` overrides the default (`poolside/laguna-s-2.1`).

## Build & test

```bash
cargo build          # dev binary at ./target/debug/calcinator
cargo test           # unit tests for ContextStore + ContinualHarness
cargo clippy --all   # (optional)
```

## Run

```bash
# Interactive TUI (stdin is a tty)
./target/debug/calcinator

# Force the text REPL even on a tty
./target/debug/calcinator --no-tty

# Single prompt, non-interactive (good for pipes / scripts)
./target/debug/calcinator "read Cargo.toml and summarize its dependencies"

# Use the Poolside provider ("just like the desktop app")
./target/debug/calcinator --provider poolside --model laguna-s-2.1 "explain the RLM harness"

# Per-project session state
CALCINATOR_WORKSPACE=/my/project ./target/debug/calcinator
```

## CLI

```
calcinator [OPTIONS] [PROMPT]
  --model <MODEL>        Model override (e.g. gpt-4o, google/gemini-2.0-flash)
  --provider openai|poolside  Provider backend (default openai; poolside uses ~/.config/poolside credentials)
  --workspace <DIR>      Session workspace (default: $CALCINATOR_WORKSPACE or ~/.calcinator)
  --max-turns <N>        Main-agent tool-loop turns per prompt (default 50)
  --max-tokens <N>       Generation tokens per completion (default 8192)
  --tty / --no-tty       Force TUI / force REPL
  --plan <GOAL>          Phase-3: emit a JSON tool-call DAG, then execute it
  --check                Print harness + tool summary and exit (no key needed)
  --list-tools           List known tool names and exit
  -V, --version          Print version
```

## Predictive-control / efference layer

On top of RLM + the Continual Harness, every tool call (in the supervisor
**and** in every recursive subagent) flows through a small per-cycle loop
mirroring Internal Control Theory:

- **Forward model** — a cheap pre-flight check on a *copy* of the outgoing
  command (the efference copy) that blocks obviously destructive actions
  (e.g. `rm -rf /`, `mkfs`) and flags workspace-escaping paths.
- **State estimator** — a Kalman-style snapshot of repo/session ground truth
  (modified files, failing tests, last exit code, observation count) updated
  from each tool's *observed* side effects (reafference). Persisted to
  `.calcinator/pipeline.json` so it survives window truncation.
- **Corollary discharge** — a deterministic pruner that strips routine
  operational noise from tool output before it reaches the model's context
  window (head/tail truncation; error traces preserved).
- **Sensory Prediction Error (SPE)** — the prediction-error signal logged when
  observation diverges from expectation (e.g. a non-zero exit code, a failed
  assertion). Inspect with `harness_list_errors`, clear with
  `harness_clear_errors`.

Each turn the model also receives an `=== ESTIMATED SYSTEM STATE ===` system
header (injected by the TUI/REPL/subagent entry points) so it acts on the
current ground-truth estimate rather than a stale transcript.

## Workspace / durable state

Defaults to `~/.calcinator` (or `$CALCINATOR_WORKSPACE`). It holds:

```
.calcinator/
├── state.json          # ContinualHarness state (prompts, memories, skills,
│                       # subagent specs, reflections)
├── ctx.json            # RLM context variables (ContextStore)
└── pipeline.json       # efference layer: SystemState (files, tests, exit code,
                        # observations, SPE log)
```

State is loaded at startup and saved after each turn (and on exit). Corrupt or
missing state degrades gracefully to a fresh harness.

## Architecture

```
src/
  lib.rs        crate root: SubAgentMode, CalcinatorState, run()
  cli.rs        clap Config + async run() dispatch (TUI vs REPL vs single-shot)
  provider.rs   ModelFactory: openai-compatible client from env
  agent.rs      new_agent() builder + build_main_agent() (preamble wires RLM+CH)
  tools.rs      26 tools across 5 families + to_dynamic/to_dynamic_pipelined + catalog()
  subagent.rs   build_subagent() + spawn() (isolated/fork modes, depth guard)
  context.rs    ContextStore: RLM variables (get/set/append/list/search/fold)
  harness.rs    ContinualHarness: durable prompts/memories/skills/subagents
  tui.rs        ratatui streaming UI (ratcode-derived)
  repl.rs       line-based REPL + single-shot prompt mode
  pipeline.rs   efference layer: ForwardModel + StateEstimator + ContextPruner (SPE)
  plan.rs       Phase-3 planner: Plan/PlanNode DAG + ToolHandle registry + DagExecutor
  main.rs       thin async entry point
```

### Tool families

| Family | Tools |
|---|---|
| Coding/research | `read_file`, `write_file`, `str_replace`, `ls`, `grep`, `run_shell`, `web_fetch` |
| RLM context vars | `ctx_set`, `ctx_get`, `ctx_append`, `ctx_list`, `ctx_delete` |
| Recursive subagents | `spawn_sub_agent` (`mode: isolated \| fork`, `task_vars`, `model`, `max_turns`) |
| Continual Harness | `harness_store_memory`, `harness_recall_memory`, `harness_list_memories`, `harness_define_skill`, `harness_list_skills`, `harness_update_prompt`, `harness_list_prompts`, `harness_define_subagent`, `harness_list_subagents`, `harness_reflect`, `harness_save` |
| Efference layer | `harness_list_errors`, `harness_clear_errors` (inspect/clear prediction errors + the live `pipeline.json` state) |

### RLM in practice

- **Context as variables.** Before a long task, record its goal as `ctx_set`;
  append running notes with `ctx_append`; recall with `ctx_get`/`ctx_list`/`ctx_search`.
- **Subagents as function calls.** `spawn_sub_agent` runs a fresh model in its own
  window. Use `isolated` for parallelizable, self-contained questions and `fork`
  to continue work that already has evidence — piping named `task_vars` as the
  subagent's prior turns. Subagents are depth-limited (`MAX_SUBAGENT_DEPTH = 8`)
  and may optionally restrict their tool set via the spec's `tools` whitelist.
- **Folding.** A subagent returns only its final summary; the supervisor is
  expected to fold that summary back into a `ctx_*` variable to keep the window
  short.

### Continual Harness in practice

- `harness_store_memory` / `harness_recall_memory` persist facts across turns
  and runs.
- `harness_update_prompt` (with `evidence`) evolves the agent's supplemental
  system guidance; `harness_define_skill` records reusable capabilities.
- `harness_define_subagent` registers a `SubAgentSpec` (JSON) which then becomes
  callable by name via `spawn_sub_agent`.
- Every mutating operation is appended to a `reflections` log (target, name,
  evidence, before, after) so the harness's evolution is auditable.

## License

Apache-2.0
