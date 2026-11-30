# A2A PoC v2 — Agentic Chat Reorganization — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Reorganize the PoC into three agents with LLM-driven routing: a one-shot `chat-agent` CLI whose LLM answers directly or calls `write`/`research` tools over A2A, the unchanged single-duty `writer-agent`, and a new `researcher-agent` wrapping the Tavily search API.

**Architecture:** The v1 hub dies: `crates/client` is renamed `chat-agent` and its `run_flow` is replaced by an agentic function-calling loop (max 5 rounds); `crates/editor-agent` is deleted and `crates/researcher-agent` (pure Tavily tool, no LLM) takes its port. Writer behavior is untouched (card copy only). Every commit stays green; the three-crate count is the end state, not a per-commit invariant (intermediates may hold four members).

**Tech Stack:** Rust edition 2024; the v1 pinned set unchanged (`a2a-lf 0.4.3` / `a2a-client-lf 0.3.0` / `a2a-server-lf 0.6.0`, `async-openai 0.43` `chat-completion`, `axum 0.8`, `tokio 1`, `futures 0.3`, `async-stream 0.3`; dev `wiremock 0.6`, `serde_json 1`); one new dep, workspace-pinned: `reqwest = { version = "0.13", default-features = false, features = ["json", "rustls-tls"] }` (already in the graph via the SDK; rustls matches the tree's existing TLS stack).

**Spec:** `docs/superpowers/specs/2026-11-30-a2a-agentic-reorg-design.md` — read it first, including the Builder-check resolutions (they pin the feed-back rule, verbatim presentation, stderr trace, timeouts, empty-results contract, and commit sequencing). The v1 plan/spec remain the record of what exists today.

All third-party wire contracts below were verified this session against primary sources: Tavily against docs.tavily.com; the function-calling surface against the vendored `async-openai-0.43.0` source; wiremock against the vendored `0.6.5` source. If fetched crate source disagrees with anything here, the crate source wins — fix the code and report the discrepancy.

## Global Constraints

- End state: exactly three member crates — `chat-agent`, `writer-agent`, `researcher-agent`. Editor is deleted. Interim commits may hold four members while all tests stay green (spec resolution 7).
- Env contract: `LLM_BASE_URL` / `LLM_MODEL` required by **chat-agent and writer-agent** (`LLM_API_KEY` falls back to `"dummy"` with warning; base URL must include `/v1`); **`TAVILY_API_KEY` required by researcher-agent** (clear error naming it) and it reads nothing else. Nothing anywhere reads `OPENAI_*`.
- Ports: writer `127.0.0.1:8001` (unchanged); researcher `127.0.0.1:8002` (the freed slot); chat defaults `WRITER_AGENT_URL` / `RESEARCHER_AGENT_URL` to those, blank values fall back (v1 pattern).
- Loop: max 5 tool rounds → `ChatError::MaxRounds`. Tool-execution failures (agent down, Tavily failing, invalid tool arguments, unknown tool) are **fed back to the model as tool-result strings** — they never abort (spec resolution 4). Only chat-LLM transport errors, `MaxRounds`, and `NoText` abort with exit 1.
- The writer's piece is presented verbatim: `CHAT_SYSTEM_PROMPT` forbids rewriting the `write` result (spec resolution 5).
- Tool-call trace on stderr (`→ <tool>(…)` per execution); stdout is only the final answer (spec resolution 6).
- Timeouts: CLI flow timeout 300 s; the Tavily `reqwest::Client` carries a 30 s per-request timeout (spec resolution 8).
- Tavily 200 with empty `results` → `Ok("No results found for '<query>'.")` — success, not failure (spec resolution 3).
- All v1 hardening carries over unchanged: redacted `Debug`, key trim, ambient org/project blanking, whitespace guards, non-Completed task guard, `.expect(1..)` only on retry-eligible error paths (reqwest does **not** auto-retry, so Tavily error tests use strict `.expect(1)`).
- Tests hermetic: wiremock on loopback only; no env mutation; no real keys.
- README rewrite matches the partner's simplified current style: Prerequisites / Configure / Run / Optional overrides / Test, short lines, no behavior-note paragraphs, no per-provider guidance; one line noting routing needs a function-calling-capable backend.
- Conventional commits, one per task step-group as written.

## Review Focus

The five input classes this reorganization introduces that happy paths alone would not cover, each pinned to its owning task:

1. The model returns invalid JSON in tool arguments (or missing `topic`/`query`) → a tool-result error string is fed back, the loop recovers; no panic, no abort. Pinned: Task 4 `invalid_arguments_fed_back`.
2. Tavily returns 200 with `results: []` (normal for obscure queries) → the honest `Ok("No results found for '<query>'.")` success, never an indistinguishable hard failure. Pinned: Task 2 `search_reports_no_results`.
3. A downstream agent is down (nothing listening) → the failure is fed back as a tool error and the chat model still composes a final answer (exit 0), never a bare abort. Pinned: Task 4 `downstream_failure_fed_back`.
4. A model that never stops calling tools → `ChatError::MaxRounds`, exit 1, after exactly 5 rounds. Pinned: Task 4 `max_rounds_exceeded_errors`.
5. The final chat round returns empty/whitespace content → `ChatError::NoText`, never an empty success printed as an answer. Pinned: Task 4 `final_answer_requires_text`.

Carried-over classes (already pinned by surviving v1 tests): `/v1`+trailing-slash base URLs, blank env overrides, no-text/whitespace message guards, non-Completed task guard, missing-env errors. New wire-level class: Tavily Bearer auth — pinned by Task 2's `matchers::header` assert.

## Verified interface facts (shared; transcribed from primary sources)

```rust
// Tavily (docs.tavily.com, verified 2026-11-30)
// POST {base}/search   header: Authorization: Bearer <TAVILY_API_KEY>
// body: {"query": "...", "max_results": 5}
// 200 -> {"query": ..., "results": [{"title": str, "url": str, "content": str, "score": f64, ...}], ...}

// async-openai 0.43 (vendored source, all fields pub -> direct construction)
use async_openai::types::chat::{
    ChatCompletionTool, ChatCompletionTools, ChatCompletionMessageToolCalls,
    ChatCompletionRequestAssistantMessage, ChatCompletionRequestMessage,
    ChatCompletionRequestToolMessage, CreateChatCompletionRequestArgs, FunctionObject,
};
ChatCompletionTool { function: FunctionObject { name: String, description: Option<String>, parameters: Option<serde_json::Value> } }
// request: CreateChatCompletionRequestArgs::default().model(m).messages(msgs).tools(vec![ChatCompletionTools::Function(tool)]).build()?
//   (no tool_choice needed; the default is "auto")
// response: choices[0].message.tool_calls: Option<Vec<ChatCompletionMessageToolCalls>>
//   ChatCompletionMessageToolCalls::Function(ChatCompletionMessageToolCall { id: String, function: FunctionCall })
//   FunctionCall { name: String, arguments: String }   // arguments is a JSON *string* — may be invalid JSON
// assistant echo message: ChatCompletionRequestAssistantMessage { content: Option<..>, tool_calls: Some(vec), .. }
// tool result:      ChatCompletionRequestToolMessage { content: ChatCompletionRequestToolMessageContent::Text(String), tool_call_id: String }
//   — construct via ChatCompletionRequestToolMessageArgs::default().content(s).tool_call_id(id).build()?

// wiremock 0.6.5 (vendored source)
// matchers::header(key, value) -> HeaderExactMatcher  (exact single-value match)
// trait Match: Send + Sync { fn matches(&self, request: &Request) -> bool }  (Mock::given also needs Debug)
// wiremock::Request { url, method, headers, body: Vec<u8> } with body_json::<T: DeserializeOwned>()

// reqwest 0.13 (already in the graph via the SDK)
// Client::builder().timeout(Duration::from_secs(30)).build()?
// client.post(url).bearer_auth(key).json(&body).send().await?.status() / .json::<T>().await?
```

---

### Task 1: Rename `client` → `chat-agent` (mechanical, all green)

**Files:**
- Rename: `crates/client` → `crates/chat-agent` (`git mv`)
- Modify: `crates/chat-agent/Cargo.toml` (package name), root `Cargo.toml` (members), `crates/chat-agent/src/main.rs` + `crates/chat-agent/tests/e2e.rs` (lib-name imports `client::` → `chat_agent::`)

**Interfaces:**
- Consumes: nothing new.
- Produces: crate/package `chat-agent` (lib `chat_agent`, bin `chat-agent`); all later tasks refer to this name. `cargo run -p chat-agent` replaces `cargo run -p client` from here on.

- [ ] **Step 1: `git mv crates/client crates/chat-agent`, then edit manifests and imports**

Root `Cargo.toml` members: `crates/chat-agent` replaces `crates/client`. `crates/chat-agent/Cargo.toml`: `name = "chat-agent"` (lib name becomes `chat_agent` automatically). In `src/main.rs` and `tests/e2e.rs`, change every `client::` / `use client::` reference to `chat_agent::` (the v1 files use `use client::run_flow;` etc.).

- [ ] **Step 2: Run `cargo test --workspace` — expect the same 32 passed / 0 failed as before the rename; `cargo build --workspace` — expect success**

- [ ] **Step 3: Commit** — `refactor: rename client crate to chat-agent (no behavior change)`

### Task 2: researcher-agent skeleton + `tavily.rs` (Tavily mocked; 4 members transiently)

**Files:**
- Create: `crates/researcher-agent/Cargo.toml`, `crates/researcher-agent/src/lib.rs` (`pub mod tavily;`), `crates/researcher-agent/src/tavily.rs` (implementation + inline tests)
- Modify: root `Cargo.toml` (members += `crates/researcher-agent`; `[workspace.dependencies]` += the pinned `reqwest`)

**Interfaces:**
- Consumes: workspace deps only.
- Produces (used by Tasks 3, 4):
  - `pub const DEFAULT_TAVILY_BASE_URL: &str = "https://api.tavily.com";`
  - `pub struct TavilyConfig { pub base_url: String, pub api_key: String }` with `from_lookup(lookup: impl Fn(&str) -> Option<String>) -> Result<Self, String>` — requires `TAVILY_API_KEY` (error: `"TAVILY_API_KEY is required (get a free key at https://app.tavily.com)"`); `base_url` always the default constant (construction-injected for tests via struct literal — no env var for it).
  - `pub fn tavily_client_for() -> reqwest::Client` — `Client::builder().timeout(Duration::from_secs(30)).build()`, panicking never (unwrap on build is fine here: no I/O involved in building).
  - `pub enum TavilyError { Http(reqwest::Error), Status(u16) }` with `From<reqwest::Error>`, `Display` (`"Tavily request failed: {0}"` / `"Tavily returned HTTP status {0}"`), `std::error::Error`. Debug redacts nothing (the key never appears in errors).
  - `pub async fn search(config: &TavilyConfig, client: &reqwest::Client, query: &str) -> Result<String, TavilyError>` — POST `{config.base_url}/search` with `bearer_auth(&config.api_key)` and `{"query": query, "max_results": 5}`; non-2xx → `Status(code)`; deserialize `results` and format each as `"{title} — {url}\n{content}"` (content truncated to 300 chars at a word boundary or hard slice — builder's choice, test pins a short content so either passes) joined by `"\n\n"`; empty/missing `results` → `Ok(format!("No results found for '{query}'."))`.

- [ ] **Step 1: Write the failing tests in `tavily.rs`**

Shared fixture (verified wire shape):

```rust
fn tavily_json(results: serde_json::Value) -> serde_json::Value {
    serde_json::json!({ "query": "a2a protocol", "results": results, "response_time": 0.1 })
}
```

Tests:
1. `from_lookup_requires_api_key` — map-backed lookup (v1 pattern); missing → `unwrap_err().contains("TAVILY_API_KEY")`; present → `api_key` round-trips, `base_url == DEFAULT_TAVILY_BASE_URL`.
2. `search_formats_results` — wiremock: `Mock::given(method("POST")).and(path("/search")).and(matchers::header("authorization", "Bearer test-key")).and(body_partial_json(json!({"query": "a2a protocol", "max_results": 5}))).respond_with(200 + two-result body).expect(1)` → `Ok` of the exact formatted string (`"Title A — https://a.example\nFirst snippet"` + `"\n\n"` + second block, contents kept short); `server.verify().await`.
3. `search_reports_no_results` — mock 200 with `"results": []` → `Ok("No results found for 'a2a protocol'.")`; `.expect(1)` + verify.
4. `search_maps_http_error` — mock 500 → `Err` matching `TavilyError::Status(500)`; `.expect(1)` (reqwest does not retry).

- [ ] **Step 2: Run `cargo test -p researcher-agent` — expect FAIL (tavily module absent)**

- [ ] **Step 3: Implement `tavily.rs` per the Interfaces block.** Deserialize into a small `#[derive(Deserialize)] struct TavilyResponse { results: Vec<TavilyResult> }` / `struct TavilyResult { title: String, url: String, content: String }` (extra fields ignored by default).

- [ ] **Step 4: Run `cargo test -p researcher-agent` — expect PASS (4 tests); `cargo test --workspace` — expect all green (4-member intermediate)**

- [ ] **Step 5: Commit** — `feat(researcher-agent): tavily client with mocked wire tests`

### Task 3: researcher-agent `agent.rs` + `server.rs` + `main.rs` (mirrors writer's shape)

**Files:**
- Create: `crates/researcher-agent/src/{agent.rs, server.rs, main.rs}`
- Modify: `src/lib.rs` (`pub mod agent; pub mod server;` + `pub use server::{DEFAULT_BIND_ADDR, agent_card, router};`)

**Interfaces:**
- Consumes: `tavily::{TavilyConfig, tavily_client_for, search}` (Task 2); the writer crate's file shapes as the template (`crates/writer-agent/src/{agent.rs, server.rs, main.rs}` — verified working).
- Produces (used by Task 4's loop tests):
  - `pub struct ResearcherAgent { config: TavilyConfig, tavily: reqwest::Client }` + `pub fn new(config: TavilyConfig, tavily: reqwest::Client) -> Self` + `pub async fn handle(&self, query: &str) -> Result<String, TavilyError>`
  - `impl AgentExecutor for ResearcherAgent` — identical event shape to writer's: no-text guard (single internal-error event), else `Working` → single ArtifactUpdate (`artifact_id: "response"`, `append: Some(false)`, `last_chunk: Some(true)`, parts = the formatted results) → `Completed`; `handle` error → `A2AError::internal(format!("Tavily call failed: {e}"))` + local `eprintln!`.
  - `pub const DEFAULT_BIND_ADDR: &str = "127.0.0.1:8002";`
  - `pub fn agent_card(base_url: &str) -> AgentCard` — name `"Researcher"`, description `"Searches the web with Tavily and returns the top results."`, version `"0.1.0"`, `streaming/push Some(false)`, one skill (`id "search"`, name `"Search"`, description `"Searches the web for the query in the message."`, tags `["search"]`, examples `Some(["What's new with the A2A protocol?"])`), text/plain modes, jsonrpc+rest interfaces.
  - `pub fn router(agent: ResearcherAgent, card: AgentCard) -> axum::Router` — canonical mount (identical to writer's).
- `main.rs`: `TavilyConfig::from_lookup(|k| std::env::var(k).ok())` → error exit(1); `AGENT_BIND_ADDR` override; listening line printed only after a successful bind; `axum::serve`. No `LLM_*` read anywhere.

- [ ] **Step 1: Write the failing tests** — `agent.rs`: mirror writer's four executor tests (`execute_streams_working_artifact_completed` with a wiremock Tavily returning one result and the artifact text asserted; `execute_message_without_text_errors_without_calling_llm` with `.expect(0)` + verify; `execute_maps_tavily_error_to_error_event` — mock 500 → `Working` then `Err`, `.expect(1)`; `cancel_yields_canceled_status`). `server.rs`: mirror writer's card test asserting name, version, both interface URLs, both `protocol_binding`s, both capability flags, `DEFAULT_BIND_ADDR`, description, and every skill field.

- [ ] **Step 2: Run `cargo test -p researcher-agent` — expect FAIL**

- [ ] **Step 3: Implement the three files per Interfaces (writer is the template; adapt the LLM seams to the Tavily seam).**

- [ ] **Step 4: Run `cargo test -p researcher-agent` — expect PASS; `cargo build -p researcher-agent` — expect success; smoke: `TAVILY_API_KEY=dummy cargo run -q -p researcher-agent` prints the listening line on `:8002` (kill after a few seconds)**

- [ ] **Step 5: Commit** — `feat(researcher-agent): executor, card, routers, main serve loop`

### Task 4: chat-agent `llm.rs` + `chat.rs` — the agentic routing loop (the heart of v2)

**Files:**
- Create: `crates/chat-agent/src/llm.rs` (byte-identical copy of `crates/writer-agent/src/llm.rs`), `crates/chat-agent/src/chat.rs` (implementation + inline tests)
- Modify: `crates/chat-agent/src/lib.rs` (`pub mod llm; pub mod chat;`), `crates/chat-agent/Cargo.toml` (add `async-openai` + promote `serde_json` to a regular dependency — tool schemas and arguments parsing are production code; add dev-dep `researcher-agent = { path = "../researcher-agent" }`), root nothing.

The old `run_flow`/`FlowOutput`/`tests/e2e.rs` stay green and untouched in this task; they die in Task 5. `lib.rs` gains `pub(crate)` on `send_text` (currently private) — `chat.rs` calls it.

**Interfaces:**
- Consumes: `llm::{chat-adjacent types, client_for, LlmConfig, LlmError}` (the copy), `lib::{send_text}` (A2A hop: resolve card → factory → `message/send` → `response_text`, non-Completed guard included), researcher's `router`/`agent_card`/`ResearcherAgent`/`tavily_client_for`/`TavilyConfig` and writer's equivalents (dev-deps, for the in-process routers in tests).
- Produces (used by Task 5's `main.rs`):
  - `pub const CHAT_SYSTEM_PROMPT: &str` — pinned copy (below).
  - `pub const MAX_TOOL_ROUNDS: usize = 5;`
  - `pub enum ChatError { OpenAi(OpenAIError), MaxRounds, NoChoices, NoText }` with `From<OpenAIError>`, `Display` (`"chat request failed: {0}"` / `"exceeded {MAX_TOOL_ROUNDS} tool rounds"` / `"the model returned no choices"` / `"the model returned no text"`), `std::error::Error`.
  - `pub fn tools() -> Vec<ChatCompletionTools>` — the two schemas, pinned (below).
  - `pub async fn answer(llm: &Client<OpenAIConfig>, model: &str, writer_url: &str, researcher_url: &str, prompt: &str) -> Result<String, ChatError>` — the loop, pinned (below).

`CHAT_SYSTEM_PROMPT` (pinned; the verbatim rule is load-bearing — spec resolution 5):

```text
You are a chat agent with two tools. Answer plain questions and hold normal
conversation directly. When the user asks you to write, draft, or compose a
short piece (a story, poem, or haiku), call the write tool instead of writing
it yourself. When the user asks for current or web information, or asks you
to search the web, call the research tool. When a tool returns a result,
reproduce it faithfully in your reply: for the write tool, present the
writer's piece exactly as returned, with at most a one-line introduction;
never rewrite or shorten it. For the research tool, cite the result URLs.
If a tool reports an error, tell the user plainly instead of inventing an
answer.
```

`tools()` (pinned JSON schemas):

```text
write:  parameters { "type": "object", "properties": { "topic": { "type": "string", "description": "What to write the piece about" } }, "required": ["topic"] }
        description "Ask a dedicated writer agent to compose a short piece (story, poem, or haiku) from a topic."
research: parameters { "type": "object", "properties": { "query": { "type": "string", "description": "The web search query" } }, "required": ["query"] }
        description "Search the web for current information and return the top results."
```

`answer` loop (pinned):

```text
messages = [ChatCompletionRequestSystemMessage::from(CHAT_SYSTEM_PROMPT), user(prompt)]
for round in 0..MAX_TOOL_ROUNDS:
    request = CreateChatCompletionRequestArgs::default().model(model)
        .messages(messages.clone()).tools(tools()).build()?            // no tool_choice; default is auto
    response = llm.chat().create(request).await?
    message = response.choices.first().ok_or(NoChoices)?
    if message.tool_calls is None or empty:
        return message.content trimmed-nonempty else Err(NoText)
    messages.push(ChatCompletionRequestAssistantMessage with those tool_calls)  // echo the assistant turn
    for call in message.tool_calls (handle only the Function variant):
        eprintln!("→ {name}({arguments})")                                    // stderr trace (spec resolution 6)
        result = execute_tool(call, writer_url, researcher_url).await        // -> String, ALWAYS (feed-back rule)
        eprintln!("← {name}: {}", one-line summary of result)
        messages.push(ChatCompletionRequestToolMessage { content: result, tool_call_id: call.id })
Err(MaxRounds)
```

`execute_tool` (pinned semantics, private): parse `call.function.arguments` with `serde_json::from_str::<Value>` — on parse failure or a missing/non-string/blank field, return the string `format!("invalid arguments for {name}: expected {{\"topic\": ...}}")` (or the research equivalent). Match the name: `"write"` → `send_text(writer_url, topic)` — `Ok(text)` passes through, `Err(e)` becomes `format!("write tool failed: {e}")`; `"research"` → same over `researcher_url` with the query; any other name → `format!("unknown tool: {name}")`. Never returns `Result` — always a `String` the model sees.

- [ ] **Step 1: Write the failing tests in `chat.rs`**

Shared test helpers (pinned):

```rust
// wiremock Match: distinguishes chat-LLM rounds by message count.
#[derive(Debug)]
struct MessageCount(usize);
impl wiremock::Match for MessageCount {
    fn matches(&self, request: &wiremock::Request) -> bool {
        request.body_json::<serde_json::Value>()
            .map(|v| v["messages"].as_array().is_some_and(|m| m.len() == self.0))
            .unwrap_or(false)
    }
}

fn tool_call_json(name: &str, arguments: &str) -> serde_json::Value  // message with tool_calls[{id:"call_1", type:"function", function:{name, arguments}}]
fn plain_json(content: &str) -> serde_json::Value                     // message with plain content
// both wrapped in the standard completion envelope: {"id","object","created","model","choices":[{index, message, finish_reason}]}
```

Tests (each spawns whatever real routers it needs on ephemeral ports — the v1 e2e pattern; writer's LLM/Tavily behind their own wiremocks):
1. `write_tool_round_trips_to_writer` — chat-LLM mock: `MessageCount(2)` → tool_call `write` with arguments `{"topic":"a sleepy dragon story"}`; `MessageCount(4)` → plain `"Here is your story…"`. Real writer router in-process, its LLM mock pinning `WRITER_SYSTEM_PROMPT` + the topic on the wire. Assert `answer(...) == Ok("Here is your story…")`; all mocks verified.
2. `research_tool_round_trips_to_researcher` — same shape with `research` / `{"query":"a2a protocol news"}`; real researcher router + wiremock Tavily (Bearer + query pinned). Assert the final text; all verified.
3. `direct_answer_skips_agents` — chat-LLM mock (any request) → plain `"Paris is the capital of France."`; spawn both routers with their downstream mocks mounted `.expect(0)`; assert the answer equals the plain text and both verifies pass (no A2A call happened).
4. `invalid_arguments_fed_back` — round 1 returns `write` with arguments `"not json"`; round 2 (`MessageCount(4)`) → plain recovery answer. No writer router needed (the tool never fires); assert the recovered answer.
5. `downstream_failure_fed_back` — round 1 returns `write`; `writer_url = "http://127.0.0.1:9"` (nothing listens → connection refused); round 2 (`MessageCount(4)`) → plain answer acknowledging the failure. Assert recovery (exit path is `Ok`, never `Err`).
6. `max_rounds_exceeded_errors` — chat-LLM mock (any request) always returns the `write` tool_call; writer_url dead port (errors feed back, loop continues). Assert `Err(ChatError::MaxRounds)`; the chat mock's `.expect(5)` + verify pins the round count.
7. `final_answer_requires_text` — chat-LLM mock returns plain message with `"content": "   "` → `Err(ChatError::NoText)`.

- [ ] **Step 2: Run `cargo test -p chat-agent` — expect FAIL (chat module absent)**

- [ ] **Step 3: Implement `chat.rs` per Interfaces.** Copy `llm.rs` byte-identical from writer. Keep `execute_tool` private. `send_text` stays in `lib.rs`, now `pub(crate)`.

- [ ] **Step 4: Run `cargo test -p chat-agent` — expect PASS (new chat tests + carried lib/main tests + the still-alive hub e2e); `cargo test --workspace` — all green**

- [ ] **Step 5: Commit** — `feat(chat-agent): agentic function-calling loop over write/research tools`

### Task 5: chat `main.rs` rework + surgery completion (editor deleted; end-state 3 members)

**Files:**
- Modify: `crates/chat-agent/src/main.rs` (CLI over `answer`), `crates/chat-agent/src/lib.rs` (remove `run_flow` + `FlowOutput`; keep `send_text`/`response_text`), `crates/chat-agent/Cargo.toml` (drop `editor-agent` dev-dep)
- Delete: `crates/chat-agent/tests/e2e.rs` (the v1 hub flow), `crates/editor-agent/` (whole crate)
- Modify: root `Cargo.toml` (members: drop editor)

**Interfaces:**
- Consumes: `chat::{answer, ChatError}` (Task 4); v1 CLI plumbing that carries over verbatim: `parse_prompt`/`PromptArg`/`USAGE` (exact-one-arg + `--help`), the blank-value-filtered env-lookup pattern.
- Produces: the v2 CLI: `cargo run -p chat-agent -- "<prompt>"` → prints `=== Chat ===\n{answer}\n`; end-state workspace (3 members).

`main.rs` changes (pinned): `agent_urls(lookup) -> (String, String)` now reads `WRITER_AGENT_URL` / `RESEARCHER_AGENT_URL` (defaults `http://127.0.0.1:8001` / `:8002`, blank values fall back — same test, renamed + new default for the second slot); config via `LlmConfig::from_lookup` (same error/exit(1) and `LLM: {cfg:?}` echo); the flow timeout rises to `Duration::from_secs(300)` with the message `"error: timed out after 300s waiting for the agents"`; success prints `=== Chat ===\n{answer}\n`; errors print `error: {e}` + exit(1); tool trace lines come from `chat.rs` on stderr.

- [ ] **Step 1: Update `main.rs` and its inline tests together** — `agent_urls` reads `WRITER_AGENT_URL` / `RESEARCHER_AGENT_URL` with defaults `http://127.0.0.1:8001` / `:8002` (blank values fall back); its test asserts the new names and defaults; the timeout rises to `Duration::from_secs(300)` with the pinned message; success prints `=== Chat ===\n{answer}\n`. Run `cargo test -p chat-agent` — the `parse_prompt`/`format_flow` tests carry over unchanged; `agent_urls` passes with its updated asserts (a rename has no meaningful red — the green run is the check)

- [ ] **Step 2: Remove `run_flow`/`FlowOutput` from `lib.rs`, delete `tests/e2e.rs`, delete `crates/editor-agent`, drop it from members and from chat's dev-deps**

- [ ] **Step 3: Run `cargo test --workspace` — expect ALL PASS at the 3-member end state (writer + researcher + chat suites); `cargo build --workspace` — success**

- [ ] **Step 4: Commit** — `feat(chat-agent): one-shot CLI over the agentic loop; remove hub flow and editor agent`

### Task 6: writer card copy (identity strings only)

**Files:**
- Modify: `crates/writer-agent/src/server.rs` (card strings + the two matching test assertions)

**Interfaces:**
- Consumes: nothing new.
- Produces: card description `"Writes a short piece from your prompt."`; skill description `"Writes the short piece asked for by the message."` (card name `"Writer"`, skill `id "write"`/name `"Write"`, tags, examples, and `WRITER_SYSTEM_PROMPT` all unchanged — spec resolution 5).

- [ ] **Step 1: Update the two strings in `agent_card` and the two assertions in the card test (they are pinned by name in the existing test), run `cargo test -p writer-agent` — expect PASS (the assertions move with the strings in the same change; watch the test fail first by changing only the card strings, then update the asserts)**

- [ ] **Step 2: Commit** — `chore(writer-agent): align card copy with the single write duty`

### Task 7: README rewrite + final verification

**Files:**
- Modify: `README.md`

**Interfaces:**
- Consumes: everything above.
- Produces: the run instructions in the partner's simplified style.

- [ ] **Step 1: Rewrite `README.md` matching the current simplified shape exactly** — sections: Prerequisites (add one line: a Tavily API key for the researcher, free at https://app.tavily.com); Configure (the `LLM_*` table rows stay, noting they are read by the chat and writer agents; add the `TAVILY_API_KEY` row, researcher only); Run (three terminals: writer with the `LLM_*` vars on `:8001`; researcher with `TAVILY_API_KEY` on `:8002`; chat with the `LLM_*` vars; then the two example prompts as commented commands — `cargo run -p chat-agent -- "Write a 50-word bedtime story about a sleepy dragon."` and `cargo run -p chat-agent -- "What's new with the A2A protocol? Search the web and summarize."` — plus one line: tool calls are traced on stderr, and routing requires a backend/model with OpenAI function-calling support); Optional overrides (`AGENT_BIND_ADDR` row trimmed to writer/researcher, `WRITER_AGENT_URL`, `RESEARCHER_AGENT_URL`); Test (unchanged, incl. the `NO_PROXY` line).

- [ ] **Step 2: Run `cargo test --workspace` — expect ALL PASS; `cargo build --workspace` — success, zero warnings**

- [ ] **Step 3: Live smoke if keys allow** (partner's desk is the acceptance bar — not a gate): with a mocked or real Tavily+LLM, run the three terminals and both README prompts. Record the outcome in the ledger either way.

- [ ] **Step 4: Commit** — `docs: README for the agentic reorganization`
