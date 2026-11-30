# A2A PoC v2 — Agentic Chat Reorganization — Design

Date: 2026-11-30
Status: approach agreed in conversation (one-shot chat, single-duty writer, pure-tool researcher, function-calling routing); builder check complete (8 questions, all resolved - see Builder-check resolutions); awaiting final sign-off.

Supersedes the v1 hub design (`2026-11-30-a2a-rust-poc-design.md`) for everything it touches: the hard-coded `run_flow` hub and the `editor-agent` are removed; the v1 doc remains the record of what was built first.

## Intent and why

Evolve the PoC from a hard-coded hub into a genuinely agentic flow: the entry point becomes a **chat agent** whose LLM decides, per request, whether to answer directly, delegate a piece of writing to the writer agent, or delegate a web search to a new researcher agent. This demonstrates the A2A "Client Agent / host" pattern with real LLM-driven tool routing — the step the v1 design deferred (its "v2/v3" note). Still minimal, still hermetically tested.

The human partner's simplification drives the shape: the writer keeps exactly one duty (write a short piece from a topic — its v1 behavior, unchanged), the editor's duty is removed entirely, and the routing decision lives in one place: the chat agent's LLM.

## Goals

- Exactly three crates/agents:
  - **`chat-agent`** (renamed from `client`) — a one-shot CLI chat agent: LLM direct chat + function-calling routing loop over two A2A tools; client-role (no agent card, nothing serves it).
  - **`writer-agent`** — unchanged behavior: writes a short piece from the incoming prompt (v1 code and tests carry over as-is).
  - **`researcher-agent`** (new, replaces `editor-agent`) — calls the Tavily search API and returns formatted results; no LLM of its own.
- One-shot CLI: `cargo run -p chat-agent -- "<prompt>"` → the chat LLM answers directly or calls tools over A2A → final answer printed → exit.
- Tools offered to the chat LLM (OpenAI function calling): `write(topic)`, `research(query)`.
- New env var: `TAVILY_API_KEY` (researcher only). The v1 `LLM_*` contract is unchanged and is now read by chat-agent and writer-agent.
- Hermetic tests throughout: Tavily mocked with wiremock; the chat LLM's tool-calling mocked with wiremock at the OpenAI-compatible layer; A2A hops exercised against real in-process agent servers (the v1 e2e pattern).
- README rewritten: three-terminal run, the two recommended routing prompts, tool behavior notes.

## Non-goals

- Multi-turn conversation / REPL — explicitly deferred by the human partner (one-shot picked).
- The editor/improve duty — removed entirely; not deferred, deleted.
- Streaming, auth, TLS, gRPC (unchanged from v1 non-goals).
- The chat agent serving A2A (no card; it is the spec's "Client Agent" in client role).
- LLM synthesis inside the researcher — it stays a pure tool; composing the final answer is the chat agent's job.

## Anti-goals (unchanged from v1)

- Tests that need a real LLM key, a real Tavily key, or non-loopback network.
- Ambient `OPENAI_*` env pickup (v1 hardening carries over: explicit `LLM_*` wiring, org/project blanked, key trimmed and redacted).
- Framework creep. One dependency addition is allowed and pinned: `reqwest` (workspace-pinned; already in the graph via the SDK) for the Tavily call. Nothing else.

## Constraints

- Keep the v1 pinned versions and rulings (SDK set `a2a-lf 0.4.3` / `a2a-client-lf 0.3.0` / `a2a-server-lf 0.6.0`, `async-openai 0.43` `chat-completion`, `axum 0.8`, `tokio 1`, `futures 0.3`, `async-stream 0.3`, dev `wiremock 0.6` + `serde_json 1`; retries read as logical completions; error tests pin "at least one call" `.expect(1..)`; whitespace guards; redacted Debug).
- **Tavily wire contract (verified against docs.tavily.com, 2026-11-30):** `POST https://api.tavily.com/search`, header `Authorization: Bearer <TAVILY_API_KEY>`, body `{"query": "...", "max_results": 5}`, response `{"query": "...", "results": [{"title": str, "url": str, "content": str, "score": float, ...}], "response_time": ...}`. Non-2xx → error. The base URL is construction-injected (default `https://api.tavily.com`), so tests point it at wiremock — same seam pattern as `llm::client_for`; no extra env var.
- **Function-calling wire (verified against async-openai 0.43 source):** request `.tools([...])` + `.tool_choice(...)` (`ChatCompletionTools::Function(ChatCompletionTool { function })`); response `choices[0].message.tool_calls: Option<Vec<ChatCompletionMessageToolCalls>>` with `Function(ChatCompletionMessageToolCall { id, function: FunctionCall { name, arguments } })` — `arguments` is a JSON string the chat agent must parse (and tolerate invalid JSON by feeding an error back to the model); tool results go back as `ChatCompletionRequestToolMessage { content, tool_call_id }` after the assistant `tool_calls` message.
- Env contract: chat-agent and writer-agent require `LLM_BASE_URL` / `LLM_MODEL` (`LLM_API_KEY` falls back to `"dummy"` with warning); researcher-agent requires `TAVILY_API_KEY` (clear error naming it) and reads nothing else.
- Ports: writer keeps `127.0.0.1:8001`; researcher takes the freed `127.0.0.1:8002`; chat defaults `WRITER_AGENT_URL` / `RESEARCHER_AGENT_URL` to those (blank values fall back, as in v1).
- Chat loop bound: at most 5 tool rounds, then a clear error ("exceeded max tool rounds").
- CLI contract carries over from v1's client: exactly one prompt argument, `--help`/`-h`, exit 2 usage / 1 error, 120 s flow timeout.

## Approaches considered (picked in conversation)

1. **Routing mechanism** — OpenAI function calling in the chat LLM (picked) vs. text directives parsed by the chat agent (fragile) vs. writer-side LLM duty inference (probabilistic, untestable, contradicts "the chat agent does the routing").
2. **Writer duties** — merged two-duty writer with a duty-transport mechanism (A2A metadata vs text prefix, both designed) vs. single-duty writer (picked by the human partner: simpler; the duty-transport question dissolves; writer code and tests carry over unchanged).
3. **Chat interactivity** — one-shot CLI (picked) vs. REPL with conversation history (deferred as a non-goal).
4. **Researcher shape** — pure Tavily tool with no LLM (picked) vs. LLM-synthesized results (rejected: hides the tool boundary, doubles the env requirements, moves synthesis out of the chat agent where it belongs).

## The design

### Repo surgery

- `git mv crates/client crates/chat-agent` (manifest rename: package `chat-agent`, lib name `chat_agent`); the old `run_flow`/`FlowOutput` are replaced by the chat loop; `response_text` (artifact extraction) carries over unchanged for reading both agents' replies.
- Delete `crates/editor-agent` entirely.
- Create `crates/researcher-agent` (same file shape as writer: `tavily.rs` / `agent.rs` / `server.rs` / `main.rs` / `lib.rs`).
- `crates/writer-agent`: no functional change. Card copy tweak only: description becomes `"Writes a short piece from your prompt."`, skill description `"Writes the short piece asked for by the message."` (its behavior, prompts, and tests are untouched).
- The v1 `llm.rs` is duplicated into chat-agent unchanged (agent-agnostic; the no-4th-crate constraint from v1 stands — the accepted duplication cost).

### researcher-agent

- `tavily.rs`: `TavilyConfig::from_lookup` (requires `TAVILY_API_KEY`, error names it); `tavily_client_for(base_url, api_key) -> reqwest::Client` (trailing-slash trim, same hygiene as `llm::client_for`); `async fn search(client: &reqwest::Client, api_key: &str, query: &str) -> Result<String, TavilyError>` — POST `{base}/search` with Bearer header and `{"query", "max_results": 5}`, formats the response as `title — url\ncontent` blocks joined by blank lines (top results, snippet truncated ~300 chars). `TavilyError` maps transport errors and non-2xx statuses (name the status; the body's `detail` if parseable), with `Display` + `std::error::Error`.
- `agent.rs`: `ResearcherAgent { tavily: reqwest::Client, api_key: String }` with `async fn handle(&self, query) -> Result<String, TavilyError>` and the same `AgentExecutor` event shape as the writer (Working → single artifact `"response"` with the formatted results → Completed; no-text guard incl. whitespace-only; error → `A2AError::internal` + local `eprintln`).
- `server.rs` / `main.rs`: same canonical shape as writer's; `DEFAULT_BIND_ADDR = "127.0.0.1:8002"`; card name `"Researcher"`, one skill (`id "search"`, tags `["search"]`, examples `["What's new with the A2A protocol?"]`), `streaming: Some(false)`.
- Tests (wiremock Tavily at `/search`):
  - `search_formats_results` — mock 200 with the verified response shape (incl. Bearer-header + query/max_results body asserts) → formatted text asserted exactly.
  - `search_maps_http_error` — mock 500 → `Err` (retry note: reqwest does not auto-retry; `.expect(1)`).
  - `from_lookup_requires_api_key` — closure pattern, error names `TAVILY_API_KEY`.
  - Executor tests mirroring writer's: happy stream (Working/artifact/Completed, text pinned), no-text guard with `.expect(0)` + verify, cancel → Canceled, Tavily-500 → Working then `Err`.

### chat-agent

- `chat.rs`: the agentic loop —
  ```
  answer(llm, model, writer_url, researcher_url, prompt) -> Result<String, ChatError>
  ```
  messages = `[system: CHAT_SYSTEM_PROMPT, user: prompt]`; up to 5 rounds: request with `.tools([write, research])`; if the response carries `tool_calls`, execute each `Function` call — `write` → parse `{"topic"}` → A2A `send_message` to `writer_url` → artifact text via `response_text`; `research` → `{"query"}` → `researcher_url`; unknown name or unparsable arguments → feed the model a tool-result error string and continue — then loop; if no `tool_calls`, return the message content (empty → error). Exceeding 5 rounds → `ChatError::MaxRounds`. `A2A` send/extract reuses the v1 `send_text` (card resolve → factory → `message/send` → `response_text`, non-Completed guard included).
- `CHAT_SYSTEM_PROMPT` (copy pinned at plan time): answer plain questions directly; when the user asks you to write/draft a piece, call `write`; when they ask for current/web information or to search, call `research`; after tool results, compose the final answer yourself.
- Tool schemas (pinned at plan time): `write(topic: string, required — "Ask for a short written piece: a story, haiku, or poem from a topic")`; `research(query: string, required — "Search the web for current information")`. Descriptions are what make the README prompts route reliably.
- `main.rs`: v1 client CLI carries over (exact-one-arg parsing with `--help`, blank-env URL fallbacks, 120 s timeout, `error:` + exit codes); prints the final answer (labeled `=== Chat ===`); reads `LLM_*` (its own direct-chat LLM) and `WRITER_AGENT_URL` / `RESEARCHER_AGENT_URL`.
- Tests (all hermetic; the chat LLM is async-openai, so wiremock at the OpenAI-compatible layer provides scripted tool-call rounds):
  - `write_tool_round_trips_to_writer` — chat-LLM round 1 scripted `tool_calls: [write(topic="a sleepy dragon story")]`, round 2 final text; the REAL writer router runs in-process on an ephemeral port with a wiremock writer-LLM that pins its system prompt + the topic on the wire; assert the returned answer and every mock's expectations.
  - `research_tool_round_trips_to_researcher` — same shape with `research(query=...)`, real researcher router + wiremock Tavily.
  - `direct_answer_skips_agents` — chat-LLM answers with plain content round 1; both downstream mocks `.expect(0)` + verify.
  - `unknown_tool_fed_back_as_error` — round 1 `tool_calls: [bogus]` → round 2 final; assert the loop recovered.
  - `max_rounds_exceeded_errors` — scripted to always return tool calls → `ChatError::MaxRounds`.
  - Tool-call wire fixtures use the exact async-openai 0.43 response shape (`choices[0].message.tool_calls[{id, type: "function", function: {name, arguments}}]`).
- These round-trip tests ARE the e2e (real A2A hops, real routers) — no separate crown test needed beyond them.

### README

- Run: three terminals — writer (`LLM_*` envs, `:8001`), researcher (`TAVILY_API_KEY`, `:8002`), chat (`LLM_*` envs, no other credentials).
- Configure table gains the `TAVILY_API_KEY` row (the `LLM_*` rows and `/v1` table carry over; note that the researcher needs neither `LLM_*` var).
- The two recommended prompts (pinned):
  - **Writer:** `Write a 50-word bedtime story about a sleepy dragon.`
  - **Researcher:** `What's new with the A2A protocol? Search the web and summarize.`
- Style: match the partner's simplified README shape exactly (Prerequisites / Configure / Run / Optional overrides / Test, short lines, no behavior-note paragraphs). One added line under Configure: routing requires a function-calling-capable backend. The tool-call stderr trace is mentioned once, next to the example commands.

## Builder-check resolutions (2026-11-30)

An independent builder check raised eight questions; none required the human partner - resolved as follows (mine unless noted):

1. **Tool-capable backends.** Routing depends on the provider implementing OpenAI `tools`. The build stays provider-agnostic. The README stays as simple as the partner's current version (their explicit call): no per-provider guidance, just one line noting that the chat agent's routing requires a backend/model with OpenAI function-calling support. Which backend the partner runs live is their call and changes nothing built.
2. **Acceptance bar - unchanged from v1.** Hermetic suite = automated gate; the real three-terminal run at the partner's desk = acceptance. The README points to Tavily's free key signup; `max_results: 5` is well inside the API's defaults (verified).
3. **Tavily 200 with empty `results`** (normal for obscure queries): `search` returns `Ok("No results found for '<query>'.")` - the tool succeeds with an honest answer the chat model can relay, never a confusing hard failure. Pinned by a test.
4. **Downstream failures feed back to the model** (my call; v1's abort rule is superseded): a failed tool execution - writer down, Tavily 5xx, non-Completed task, unparsable arguments, unknown tool - becomes a tool-result error string the model sees and can recover from. Only a chat-LLM transport failure or `MaxRounds` aborts with exit 1. A downstream-failure test case pins it.
5. **The writer's piece is presented verbatim** (my call): `CHAT_SYSTEM_PROMPT` instructs the model to reproduce the `write` result exactly (a brief intro line allowed, no rewriting) - the demo must show the delegated artifact, not a recomposition. Also corrected: the writer's card-copy tweak DOES touch its two card assertions in `server.rs` tests ("tests untouched" was wrong); `WRITER_SYSTEM_PROMPT` itself is unchanged - a model-generated topic reads naturally as "the user's prompt" to the writer.
6. **Tool calls are visible on stderr** (my call): each round prints a trace line like `-> write(topic=...)` / `-> research(query=...)`; stdout stays the clean `=== Chat ===` answer. Without this, a live run cannot show routing happened. README documents the trace.
7. **Commit sequencing**: "exactly three crates" is the END state, not a per-commit invariant; intermediate commits may transiently hold four members while every commit stays green (add researcher -> rework chat -> delete editor).
8. **Timeouts** (my call): CLI flow timeout raised to 300 s (up to 5 provider rounds, each possibly retried, plus a real web search); the Tavily `reqwest::Client` gets its own 30 s per-request timeout so a stalled search reports as a Tavily error, not a silent budget burn.

## What's left to the builder

- Exact `CHAT_SYSTEM_PROMPT` wording and tool JSON-schema copy (pinned at plan time; behavior verified by the routing tests).
- Tavily snippet truncation length and result formatting details.
- `TavilyError` / `ChatError` variants beyond what the tests pin.
- Tool-call fixture JSON details for the scripted chat-LLM mocks.
- Any compile frictions in the `git mv` rename (lib name `chat_agent`, bin name `chat-agent`).
