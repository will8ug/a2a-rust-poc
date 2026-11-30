# A2A Rust PoC

A minimal proof-of-concept of the [A2A protocol](https://a2a-protocol.org) in Rust.

## Prerequisites

- Rust 1.85+ (edition 2024; this repo was built with 1.100).

## Configure

| Variable | Meaning | Notes |
|---|---|---|
| `LLM_BASE_URL` | OpenAI-compatible endpoint base URL | **Must include the `/v1` prefix** — the client library appends `/chat/completions` verbatim. A trailing `/` is trimmed for you. |
| `LLM_API_KEY` | API key | For local providers any non-empty string works; if unset, `"dummy"` is used with a warning. |
| `LLM_MODEL` | Model name | Sent with every completion request. |

## Run

```bash
# Terminal 1 — the writer agent, with the LLM credentials:
LLM_BASE_URL=https://api.openai.com/v1 \
LLM_API_KEY=sk-... \
LLM_MODEL=gpt-4o-mini \
cargo run -p writer-agent          # listens on 127.0.0.1:8001

# Terminal 2 — the editor agent, same credentials:
LLM_BASE_URL=https://api.openai.com/v1 \
LLM_API_KEY=sk-... \
LLM_MODEL=gpt-4o-mini \
cargo run -p editor-agent          # listens on 127.0.0.1:8002

# Terminal 3 — the client, no LLM credentials needed:
cargo run -p client -- "a haiku about the sea"
```

## Optional overrides

| Variable | Default | Meaning |
|---|---|---|
| `AGENT_BIND_ADDR` | `127.0.0.1:8001` (writer) / `127.0.0.1:8002` (editor) | Bind address for an agent. Note the agent card advertises `http://<bind>` — if you bind `0.0.0.0` to accept remote connections, set `WRITER_AGENT_URL`/`EDITOR_AGENT_URL` on the client to the real host, and set `NO_PROXY` if you route loopback traffic through a proxy. Also note the agents forward their error text (including provider messages) to A2A callers — fine on loopback, worth knowing when the port is reachable remotely. |
| `WRITER_AGENT_URL` | `http://127.0.0.1:8001` | Where the client looks for the writer agent (absolute URL including scheme; trailing `/` is trimmed). |
| `EDITOR_AGENT_URL` | `http://127.0.0.1:8002` | Where the client looks for the editor agent. |

## Test

```bash
cargo test --workspace
```

If your shell exports `HTTP_PROXY`/`HTTPS_PROXY`, also set `NO_PROXY=127.0.0.1,localhost` — the HTTP clients in the stack honor proxy variables and do not bypass loopback automatically.
