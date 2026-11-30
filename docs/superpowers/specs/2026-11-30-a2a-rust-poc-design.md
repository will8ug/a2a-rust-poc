# A2A Rust PoC — Design

Date: 2026-11-30
Status: approach agreed in conversation (hub topology, Writer + Editor roles); builder check complete; awaiting final sign-off.

## Intent and why

Prove out the A2A protocol in Rust using the official SDK (`github.com/a2aproject/a2a-rs`), as a minimal baseline to grow from. A client crate orchestrates two LLM-backed agent crates over A2A; all LLM access is OpenAI-compatible and injected at runtime, so the same build runs unchanged against OpenAI, OpenRouter, vLLM, or Ollama.

"Minimal at first" is explicit: the PoC's value is a small, correct, testable foundation — not features. Everything below is optimized for that.

## Goals

- Cargo workspace with exactly 3 member crates: `client`, `writer-agent`, `editor-agent`.
- Hub flow: the client sends the user prompt to Writer, forwards Writer's draft to Editor, prints the improved result.
- Each agent performs one OpenAI-compatible chat completion per request, configured at runtime from exactly three env vars: `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`.
- Unit tests with a mocked LLM (in-process fake OpenAI endpoint): `cargo test` is hermetic — no network, no real key.
- Mirror the SDK's own quickstart example for server/client structure.

## Non-goals (v1)

- Nested delegation (the "chain" shape): an A2A **server** — one of our card-exposing agents — making its own outbound A2A **client** call mid-task (e.g., Writer calling Editor from inside its executor). Terminology note: in A2A every call is client-role → server-role, and our v1 client crate is an A2A client ("Client Agent" in the spec's terms) — so its calls are agent-to-agent at the protocol level. What v1 defers is not "agent-to-agent" per se, but a *server* also playing the client role mid-task. Deliberately deferred to v2; the design keeps the door open (executor is a thin shell over a testable handler).
- Streaming/SSE — `message/send` only.
- gRPC, TLS, auth between agents; push notifications; multi-turn / `input-required` flows.
- A shared 4th crate. The 3-crate layout is the human partner's explicit requirement; the duplicated cost is honestly ~150+ lines per agent (`llm.rs` + `agent.rs` + `main.rs` + card + tests). (Accepted cost — see builder-check resolutions for the mitigation.)

## Anti-goals (failure even if it "works")

- Tests that need a real LLM key or any network access.
- Silently picking up ambient `OPENAI_*` env vars (async-openai's default config does this — a known footgun; we wire config explicitly).
- Framework creep: no agent frameworks, no gRPC, no deps beyond the SDK crates, `async-openai`, `tokio`, `axum`, `futures`, `serde_json` (+ `wiremock` dev; small helpers like `anyhow`/`async-stream` at the builder's discretion).

## Constraints (research-verified against primary sources)

**Official SDK crates** — beware unrelated crates named `a2a-rs` / `a2a-sdk` on crates.io; only the `-lf`-suffixed ones are a2aproject's. crates.io is in sync with GitHub main (all published 2026-11-26), so version deps, no git pin:

```toml
a2a        = { package = "a2a-lf",        version = "0.4.3" }  # core types, imported by both sides
a2a_client = { package = "a2a-client-lf", version = "0.3.0" }  # client crate only
a2a_server = { package = "a2a-server-lf", version = "0.6.0" }  # agent crates only
tokio = { version = "1", features = ["full"] }; axum = "0.8"; futures = "0.3"; serde_json = "1"
```

**Toolchain:** Rust 1.100.1, edition 2024. The SDK itself is edition 2024, MSRV 1.85 — compatible.

**Server shape** (`a2a_server`): implement `AgentExecutor` — `fn execute(&self, ctx: ExecutorContext) -> BoxStream<'static, Result<StreamResponse, A2AError>>` (a **sync** method returning a stream; async work needs a channel or `async-stream`) plus `cancel`. Wrap in `DefaultRequestHandler::new(executor, InMemoryTaskStore::new())`; mount `jsonrpc::jsonrpc_router`, `rest::rest_router`, `agent_card::agent_card_router` on an `axum::Router`; serve with `axum::serve`. The agent card is served at `/.well-known/agent-card.json` via `StaticAgentCard::new(card)`. Reference: `examples/src/quickstart/{agent,server}.rs`.

**Client shape** (`a2a_client`): `AgentCardResolver::new(None).resolve(base_url)` fetches the card; `A2AClientFactory::builder().build().create_from_card(&card)` picks a transport; `client.send_message(&SendMessageRequest { message, configuration: None, metadata: None, tenant: None })` → `SendMessageResponse::Task(Task) | Message(Message)`. Key types in `a2a`: `Message::new(Role::User, vec![Part::text("...")])`, `Task`, `TaskState`, `Role`. Reference: `examples/src/quickstart/client.rs`.

**LLM access** (`async-openai` 0.43, feature `chat-completion`; types live in `async_openai::types::chat`):

```rust
let config = OpenAIConfig::new()
    .with_api_base(base.trim_end_matches('/')) // base MUST include /v1; crate appends "/chat/completions" verbatim
    .with_api_key(key);
let client = Client::with_config(config);
// request: CreateChatCompletionRequestArgs::default().model(model).messages([...]).build()?
// response: client.chat().create(request) -> choices[0].message.content: Option<String>
```

Base-URL examples to document for the user: OpenAI `https://api.openai.com/v1`, OpenRouter `https://openrouter.ai/api/v1`, vLLM `http://<host>:8000/v1`, Ollama `http://<host>:11434/v1`. The model is per-request (the crate reads no model env var).

**Edition-2024 note:** `std::env::set_var` is `unsafe` — env reading stays in `main`; unit tests take explicit params and never mutate the environment.

**Executor error note:** executor failures surface to A2A callers as generic `INTERNAL_ERROR` (the server sanitizes internal errors) — acceptable for the PoC; the agent logs details locally.

## Approaches considered (picked in conversation)

1. **Topology — hub vs chain.** Hub: the client orchestrates both agents (two client→agent hops). Chain: Writer — itself an A2A *server* — also acts as an A2A *client* mid-task and calls Editor (nested delegation). **Picked: hub** — least code that still proves the protocol end-to-end; chain is the planned v2 step (user's pick).
2. **LLM client — async-openai vs hand-rolled reqwest vs `genai`/`rig`.** **Picked: async-openai 0.43** — typed against the OpenAI spec, de-facto standard, first-class custom base URL. Alternatives rejected: hand-rolled = re-implementing schemas/retries for one POST; genai/rig = extra abstraction layers overkill for a PoC.
3. **Mocked tests — in-process fake HTTP server vs trait + mockall vs record/replay.** **Picked: wiremock 0.6** mounted at `/v1/chat/completions`, with the client's base URL pointed at the mock (`server.uri() + "/v1"`). Exercises the real URL-concat and serde wire path — the exact class of OpenAI-compatible breakage — and is hermetic and idiomatic in `#[tokio::test]`. Trait seam (`LlmClient`) optional later for pure-logic tests; record/replay rejected (no maintained Rust tooling).
4. **Env vars — `LLM_*` explicit vs `OPENAI_*` implicit.** **Picked: `LLM_BASE_URL` / `LLM_API_KEY` / `LLM_MODEL`**, wired explicitly. Provider-neutral naming matches the OpenAI-compatible-but-not-OpenAI-specific intent, and avoids the crate's implicit `OPENAI_API_KEY`/`OPENAI_BASE_URL` pickup (which would make "same build, any backend" untrue).

## The design

### Workspace layout

- Root `Cargo.toml` becomes a **virtual workspace** manifest; the untouched `cargo new` stub (`src/main.rs` + root package) is removed. Shared versions live in `[workspace.dependencies]`.
- `crates/client` — lib + bin: the lib exposes the orchestration (`run_flow(writer_url, editor_url, prompt)`), the bin is a thin CLI over it, and the end-to-end test drives the lib. Named plainly `client` to avoid colliding with the SDK's `a2a_client` import name.
- `crates/writer-agent`, `crates/editor-agent` — lib + bin each (lib so tests can reach the executor/handler).

### Agent crates (identical shape; only prompts differ)

- `llm.rs` (~50 lines, duplicated per agent): `client_for(base_url, api_key) -> Client<OpenAIConfig>` (trims trailing `/`) and `async fn chat(client, model, system, user) -> Result<String, OpenAIError>` — one completion call; returns the first choice's content.
- `agent.rs`: executor struct implementing `AgentExecutor`. All real logic lives in one **async handler fn** (e.g. `async fn handle(&self, ctx) -> Result<String, AgentError>`); `execute` bridges into it (channel or `async-stream`, builder's choice), then emits the completion following the quickstart's event sequence — final `Task`/status with `TaskState::Completed` carrying the text as the agent `Message` (plus an initial `Working` update if the quickstart does; mirror it). `cancel` emits a Canceled status. Errors map to the SDK's internal-error path.
- `main.rs`: reads the three `LLM_*` vars — `LLM_BASE_URL` and `LLM_MODEL` required (missing → clear error, non-zero exit); `LLM_API_KEY` falls back to `"dummy"` with a warning, since OpenAI-compatible local providers (vLLM/Ollama) accept any non-empty key (README documents this) — then builds the executor, the `AgentCard` (name, description, version `0.1.0`; interface URL at `{served-base}/jsonrpc`; `AgentInterface::new` auto-sets `protocol_version`), mounts the three routers, serves. Defaults: Writer binds `127.0.0.1:8001`, Editor `127.0.0.1:8002`; overridable via `AGENT_BIND_ADDR` (my call — handy for running instances side-by-side and for future integration tests).
- System prompts: Writer — "draft a short piece (~150 words) from the user's prompt; output only the piece." Editor — "you receive a draft; return an improved version; output only the improved text." (Exact wording = builder's polish.)

### Client crate

- Usage: `cargo run -p client -- "a haiku about the sea"`.
- Agent URLs default to `http://127.0.0.1:8001` / `http://127.0.0.1:8002`, overridable via `WRITER_AGENT_URL` / `EDITOR_AGENT_URL` (my call — keeps the three `LLM_*` vars the only *required* runtime input; the client makes no LLM calls itself).
- Flow: resolve Writer card → `send_message` → extract text (`SendMessageResponse::Task(t)` → `t.status.message`; or `Message(m)` → its text parts) → print the draft (labeled); repeat with Editor, passing the draft; print the final. Errors: printed, non-zero exit.

### Tests (must-have: mocked LLM)

Per agent crate, `#[tokio::test]` against the handler with a wiremock server:

- Happy path: mock `POST /v1/chat/completions` → 200 with a canned completion (`id`, `object`, `created`, `model`, `choices[{index, message{role, content}, finish_reason}]`); assert the handler returns the canned text, and via a body matcher that the request carried the configured model plus the expected system/user messages. `expect(1)` asserts the LLM was actually called.
- Error path: mock 500 → the handler returns an error (no panic).
- Config wiring: `client_for` trims trailing slash; base URL includes `/v1` — cheap pure asserts.

The executor stream is a thin shell over the tested handler. No env mutation in tests (edition 2024).

**End-to-end (promoted to v1 — my call, see builder-check resolutions):** one hermetic integration test, in the client crate's `tests/`: start both agents on ephemeral ports (wiremock LLM behind each), drive the real `run_flow` orchestration in-process, assert the final text. Rationale: unit tests alone never touch the A2A wire — card fetch, transport selection, jsonrpc mount, response extraction — and proving that wire is the PoC's stated purpose.

### README (part of done)

- Run instructions: two terminals for the agents, one for the client; the three `LLM_*` vars; the `/v1` base-URL table (OpenAI / OpenRouter / vLLM / Ollama); `cargo test` needs no key.

## Builder-check resolutions (2026-11-30)

An independent builder-check review raised four questions; resolved as follows:

1. **How the plan gets the real SDK API surface.** The execution environment has network access to crates.io and GitHub, but none of the SDK crates are cached locally yet — every signature in this doc is research-transcribed, not yet locally verified. **The plan's first task is therefore a verification spike**: add the deps, `cargo fetch`, read the real sources under `~/.cargo/registry/src/...`, and clone `github.com/a2aproject/a2a-rs` to transcribe `examples/src/quickstart/{agent,server,client}.rs` exactly. The plan must carry verified signatures; implementers must not invent them.
2. **Acceptance bar.** The three `LLM_*` vars exist precisely so the human partner runs it live against their own OpenAI-compatible provider — a real three-process run is expected at their desk, not in CI. Build + tests stay hermetic; README accuracy is part of done. Because unit tests never touch the A2A wire, the hermetic end-to-end test was promoted into v1 (my call — flagged for sign-off).
3. **Is "exactly 3 crates" a rule?** Yes — the human partner's explicit requirement when commissioning this PoC, not a doc-internal preference. Corrected cost: duplication is ~150+ lines per agent, not just `llm.rs`. Mitigation: keep the two agent crates structurally identical so a diff shows only prompts, ports, names, and card fields. No external rubric exists beyond this doc and the agreed conversation.
4. **Are the pinned versions load-bearing?** They are the SDK repo's own current pins (read from its workspace `Cargo.toml` on main; all published 2026-11-26 as a mutually consistent set) — treat as strict pins, not floors. The verification spike doubles as dependency-resolution verification; if `cargo` disagrees, bump minimally and record it in the plan, never silently.

## What's left to the builder

- Exact executor event sequence and `ExecutorContext` details — mirror `examples/src/quickstart/{agent,server}.rs`; keep the executor a thin shell over the testable handler.
- Async bridge into `execute` (mpsc channel vs `async-stream` crate).
- Prompt wording polish.
- Wiremock fixture JSON details (shape above is verified for async-openai 0.43; build with `serde_json::json!`).
- Small dependency choices (`anyhow` vs `Box<dyn Error>`; `async-stream` vs channel).
- Any compile-time frictions the SDK surfaces (e.g. trait bounds on the executor struct) — resolve in the SDK examples' favor.
