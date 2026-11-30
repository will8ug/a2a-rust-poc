//! The chat agent's core: an LLM loop that answers directly or routes
//! through the two A2A tools (`write`, `research`).

use async_openai::{
    Client,
    config::OpenAIConfig,
    error::OpenAIError,
    types::chat::{
        ChatCompletionMessageToolCalls, ChatCompletionRequestAssistantMessage,
        ChatCompletionRequestMessage, ChatCompletionRequestSystemMessage,
        ChatCompletionRequestToolMessage, ChatCompletionRequestUserMessage, ChatCompletionTool,
        ChatCompletionTools, CreateChatCompletionRequestArgs, FunctionObject,
    },
};

use crate::send_text;

/// The chat agent's persona: answer directly or route to a tool; when the
/// write tool returns a piece, present it verbatim (the copy is pinned by
/// the plan — it is load-bearing for the verbatim-presentation rule).
pub const CHAT_SYSTEM_PROMPT: &str =
    "You are a chat agent with two tools. Answer plain questions and hold normal
conversation directly. When the user asks you to write, draft, or compose a
short piece (a story, poem, or haiku), call the write tool instead of writing
it yourself. When the user asks for current or web information, or asks you
to search the web, call the research tool. When a tool returns a result,
reproduce it faithfully in your reply: for the write tool, present the
writer's piece exactly as returned, with at most a one-line introduction;
never rewrite or shorten it. For the research tool, cite the result URLs.
If a tool reports an error, tell the user plainly instead of inventing an
answer.";

/// The most tool-call rounds one chat turn may take before giving up.
pub const MAX_TOOL_ROUNDS: usize = 5;

/// Failure modes of one chat turn. Tool-execution failures never appear
/// here — they are fed back to the model as tool-result strings.
#[derive(Debug)]
pub enum ChatError {
    OpenAi(OpenAIError),
    MaxRounds,
    NoChoices,
    NoText,
}

impl From<OpenAIError> for ChatError {
    fn from(e: OpenAIError) -> Self {
        ChatError::OpenAi(e)
    }
}

impl std::fmt::Display for ChatError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ChatError::OpenAi(e) => write!(f, "chat request failed: {e}"),
            ChatError::MaxRounds => write!(f, "exceeded {MAX_TOOL_ROUNDS} tool rounds"),
            ChatError::NoChoices => write!(f, "the model returned no choices"),
            ChatError::NoText => write!(f, "the model returned no text"),
        }
    }
}

impl std::error::Error for ChatError {}

/// The two A2A tools the model may call. `tool_choice` is left unset: with
/// tools present the provider defaults to `auto`, which is the routing.
pub fn tools() -> Vec<ChatCompletionTools> {
    vec![
        ChatCompletionTools::Function(ChatCompletionTool {
            function: FunctionObject {
                name: "write".to_string(),
                description: Some(
                    "Ask a dedicated writer agent to compose a short piece (story, poem, or haiku) from a topic."
                        .to_string(),
                ),
                parameters: Some(serde_json::json!({
                    "type": "object",
                    "properties": {
                        "topic": {
                            "type": "string",
                            "description": "What to write the piece about"
                        }
                    },
                    "required": ["topic"]
                })),
                strict: None,
            },
        }),
        ChatCompletionTools::Function(ChatCompletionTool {
            function: FunctionObject {
                name: "research".to_string(),
                description: Some(
                    "Search the web for current information and return the top results.".to_string(),
                ),
                parameters: Some(serde_json::json!({
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "The web search query"
                        }
                    },
                    "required": ["query"]
                })),
                strict: None,
            },
        }),
    ]
}

/// One chat turn: answer `prompt` directly, or route through the tools
/// until the model replies without a tool call — at most
/// [`MAX_TOOL_ROUNDS`] rounds. Every tool failure is a tool-result string
/// the model sees (the feed-back rule); only chat-LLM errors, no choices,
/// no text, and exhausted rounds abort.
pub async fn answer(
    llm: &Client<OpenAIConfig>,
    model: &str,
    writer_url: &str,
    researcher_url: &str,
    prompt: &str,
) -> Result<String, ChatError> {
    let mut messages: Vec<ChatCompletionRequestMessage> = vec![
        ChatCompletionRequestSystemMessage::from(CHAT_SYSTEM_PROMPT).into(),
        ChatCompletionRequestUserMessage::from(prompt).into(),
    ];
    for _round in 0..MAX_TOOL_ROUNDS {
        let request = CreateChatCompletionRequestArgs::default()
            .model(model)
            .messages(messages.clone())
            .tools(tools())
            .build()?;
        let response = llm.chat().create(request).await?;
        let message = response
            .choices
            .first()
            .ok_or(ChatError::NoChoices)?
            .message
            .clone();

        let Some(calls) = message.tool_calls.filter(|calls| !calls.is_empty()) else {
            // A reply without tool calls is the final answer.
            return message
                .content
                .map(|text| text.trim().to_string())
                .filter(|text| !text.is_empty())
                .ok_or(ChatError::NoText);
        };

        // Echo the assistant turn so the tool results below answer its calls.
        messages.push(
            ChatCompletionRequestAssistantMessage {
                tool_calls: Some(calls.clone()),
                ..Default::default()
            }
            .into(),
        );
        for call in &calls {
            // Only the Function variant carries a JSON-arguments call; our
            // two tools are functions, so a custom call cannot occur against
            // them — skip anything else.
            let call = match call {
                ChatCompletionMessageToolCalls::Function(call) => call,
                ChatCompletionMessageToolCalls::Custom(_) => continue,
            };
            let name = call.function.name.as_str();
            let arguments = call.function.arguments.as_str();
            eprintln!("→ {name}({arguments})");
            let result = execute_tool(name, arguments, writer_url, researcher_url).await;
            eprintln!("← {name}: {}", one_line(&result));
            messages.push(
                ChatCompletionRequestToolMessage {
                    content: result.into(),
                    tool_call_id: call.id.clone(),
                }
                .into(),
            );
        }
    }
    Err(ChatError::MaxRounds)
}

/// Execute one tool call by name. `Ok` text passes through; every failure —
/// unparsable arguments, a missing or blank field, an unknown name, a
/// downstream A2A error — becomes the string the model sees: this never
/// returns `Result`, never aborts the turn (the feed-back rule).
async fn execute_tool(
    name: &str,
    arguments: &str,
    writer_url: &str,
    researcher_url: &str,
) -> String {
    match name {
        "write" => match text_field(arguments, "topic") {
            Some(topic) => match send_text(writer_url, &topic).await {
                Ok(text) => text,
                Err(e) => format!("write tool failed: {e}"),
            },
            None => "invalid arguments for write: expected {\"topic\": ...}".to_string(),
        },
        "research" => match text_field(arguments, "query") {
            Some(query) => match send_text(researcher_url, &query).await {
                Ok(text) => text,
                Err(e) => format!("research tool failed: {e}"),
            },
            None => "invalid arguments for research: expected {\"query\": ...}".to_string(),
        },
        other => format!("unknown tool: {other}"),
    }
}

/// The tool's single text argument: the JSON object's `field` as a
/// non-blank string. Anything else — unparsable JSON, a missing or
/// non-string or blank field — is `None`, which `execute_tool` reports to
/// the model as invalid arguments.
fn text_field(arguments: &str, field: &str) -> Option<String> {
    let value = serde_json::from_str::<serde_json::Value>(arguments).ok()?;
    let text = value.get(field)?.as_str()?.trim();
    (!text.is_empty()).then(|| text.to_string())
}

/// The trace's one-line view of a tool result: line breaks flatten to
/// spaces so each execution prints exactly one line.
fn one_line(text: &str) -> String {
    text.lines().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::client_for;
    use researcher_agent::agent::ResearcherAgent;
    use researcher_agent::tavily::{TavilyConfig, tavily_client_for};
    use researcher_agent::{agent_card as researcher_card, router as researcher_router};
    use tokio::net::TcpListener;
    use wiremock::matchers::{body_partial_json, header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};
    use writer_agent::agent::{WRITER_SYSTEM_PROMPT, WriterAgent};
    use writer_agent::llm::client_for as writer_client_for;
    use writer_agent::{agent_card as writer_card, router as writer_router};

    /// Match chat requests whose `messages` array holds exactly `.0`
    /// entries — the discriminator between the loop's rounds.
    #[derive(Debug)]
    struct MessageCount(usize);

    impl wiremock::Match for MessageCount {
        fn matches(&self, request: &wiremock::Request) -> bool {
            request
                .body_json::<serde_json::Value>()
                .map(|v| v["messages"].as_array().is_some_and(|m| m.len() == self.0))
                .unwrap_or(false)
        }
    }

    /// The standard completion envelope around `message`.
    fn envelope(message: serde_json::Value) -> serde_json::Value {
        serde_json::json!({
            "id": "chatcmpl-test", "object": "chat.completion", "created": 0, "model": "test-model",
            "choices": [{ "index": 0, "message": message, "finish_reason": "stop" }]
        })
    }

    /// A completion whose message calls tool `name` with raw `arguments`.
    fn tool_call_json(name: &str, arguments: &str) -> serde_json::Value {
        envelope(serde_json::json!({
            "role": "assistant",
            "content": null,
            "tool_calls": [{
                "id": "call_1", "type": "function",
                "function": { "name": name, "arguments": arguments }
            }]
        }))
    }

    /// A completion whose message is plain `content`.
    fn plain_json(content: &str) -> serde_json::Value {
        envelope(serde_json::json!({ "role": "assistant", "content": content }))
    }

    /// The real writer router in-process on an ephemeral port, its LLM
    /// pointed at `llm_base` (a wiremock URI including `/v1`).
    async fn spawn_writer(llm_base: &str) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let base = format!("http://{addr}");
        let app = writer_router(
            WriterAgent::new(
                writer_client_for(llm_base, "dummy"),
                "test-model".to_string(),
            ),
            writer_card(&base),
        );
        tokio::spawn(async move {
            axum::serve(listener, app)
                .await
                .expect("writer agent server");
        });
        base
    }

    /// The real researcher router in-process on an ephemeral port, its
    /// Tavily pointed at `tavily_base` (a wiremock URI).
    async fn spawn_researcher(tavily_base: &str) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let base = format!("http://{addr}");
        let app = researcher_router(
            ResearcherAgent::new(
                TavilyConfig {
                    base_url: tavily_base.to_string(),
                    api_key: "test-key".to_string(),
                },
                tavily_client_for(),
            ),
            researcher_card(&base),
        );
        tokio::spawn(async move {
            axum::serve(listener, app)
                .await
                .expect("researcher agent server");
        });
        base
    }

    /// The writer's mocked LLM endpoint: pins the system prompt + user
    /// text on the wire and answers `reply` (the v1 e2e pattern).
    async fn writer_llm_mock(reply: &str, system: &str, user: &str) -> MockServer {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(body_partial_json(serde_json::json!({
                "model": "test-model",
                "messages": [
                    { "role": "system", "content": system },
                    { "role": "user", "content": user }
                ]
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(plain_json(reply)))
            .expect(1)
            .mount(&server)
            .await;
        server
    }

    #[tokio::test]
    async fn write_tool_round_trips_to_writer() {
        // Round 1 (system + user): the model calls the write tool.
        let chat_llm = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(MessageCount(2))
            .respond_with(ResponseTemplate::new(200).set_body_json(tool_call_json(
                "write",
                r#"{"topic":"a sleepy dragon story"}"#,
            )))
            .expect(1)
            .mount(&chat_llm)
            .await;
        // Round 2 (the echoed assistant turn + the tool result): plain text.
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(MessageCount(4))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(plain_json("Here is your story…")),
            )
            .expect(1)
            .mount(&chat_llm)
            .await;

        // The real writer, its LLM mock pinning the writer's system prompt
        // and the topic on the wire.
        let writer_llm =
            writer_llm_mock("MOCK STORY", WRITER_SYSTEM_PROMPT, "a sleepy dragon story").await;
        let writer_base = spawn_writer(&format!("{}/v1", writer_llm.uri())).await;

        // The researcher is never called: a dead URL would surface as a
        // failed round if it were.
        let llm = client_for(&format!("{}/v1", chat_llm.uri()), "dummy");
        let out = answer(
            &llm,
            "test-model",
            &writer_base,
            "http://127.0.0.1:9",
            "write me a story about a sleepy dragon",
        )
        .await
        .unwrap();

        assert_eq!(out, "Here is your story…");
        chat_llm.verify().await;
        writer_llm.verify().await;
    }

    #[tokio::test]
    async fn research_tool_round_trips_to_researcher() {
        // Round 1: the model calls the research tool.
        let chat_llm = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(MessageCount(2))
            .respond_with(ResponseTemplate::new(200).set_body_json(tool_call_json(
                "research",
                r#"{"query":"a2a protocol news"}"#,
            )))
            .expect(1)
            .mount(&chat_llm)
            .await;
        // Round 2: the plain answer.
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(MessageCount(4))
            .respond_with(ResponseTemplate::new(200).set_body_json(plain_json(
                "Latest A2A protocol news: https://a2a.example/news.",
            )))
            .expect(1)
            .mount(&chat_llm)
            .await;

        // The real researcher behind wiremock Tavily: the bearer key and
        // the query are pinned on the wire.
        let tavily = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/search"))
            .and(header("authorization", "Bearer test-key"))
            .and(body_partial_json(serde_json::json!({
                "query": "a2a protocol news", "max_results": 5
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "query": "a2a protocol news",
                "results": [
                    { "title": "A2A Protocol News", "url": "https://a2a.example/news",
                      "content": "The latest on the A2A protocol.", "score": 0.9 }
                ],
                "response_time": 0.1
            })))
            .expect(1)
            .mount(&tavily)
            .await;

        let researcher_base = spawn_researcher(&tavily.uri()).await;

        // The writer is never called: a dead URL would surface as a failed
        // round if it were.
        let llm = client_for(&format!("{}/v1", chat_llm.uri()), "dummy");
        let out = answer(
            &llm,
            "test-model",
            "http://127.0.0.1:9",
            &researcher_base,
            "what's new with the a2a protocol?",
        )
        .await
        .unwrap();

        assert_eq!(out, "Latest A2A protocol news: https://a2a.example/news.");
        chat_llm.verify().await;
        tavily.verify().await;
    }

    #[tokio::test]
    async fn direct_answer_skips_agents() {
        // The chat LLM answers directly, any request.
        let chat_llm = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200)
                    .set_body_json(plain_json("Paris is the capital of France.")),
            )
            .expect(1)
            .mount(&chat_llm)
            .await;

        // Both downstream agents run with their mocks mounted `.expect(0)`:
        // a plain question must never reach either.
        let writer_llm = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(plain_json("never called")))
            .expect(0)
            .mount(&writer_llm)
            .await;
        let writer_base = spawn_writer(&format!("{}/v1", writer_llm.uri())).await;

        let tavily = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/search"))
            .respond_with(ResponseTemplate::new(200).set_body_json(serde_json::json!({
                "query": "x", "results": [], "response_time": 0.1
            })))
            .expect(0)
            .mount(&tavily)
            .await;
        let researcher_base = spawn_researcher(&tavily.uri()).await;

        let llm = client_for(&format!("{}/v1", chat_llm.uri()), "dummy");
        let out = answer(
            &llm,
            "test-model",
            &writer_base,
            &researcher_base,
            "What is the capital of France?",
        )
        .await
        .unwrap();

        assert_eq!(out, "Paris is the capital of France.");
        chat_llm.verify().await;
        writer_llm.verify().await;
        tavily.verify().await;
    }

    #[tokio::test]
    async fn invalid_arguments_fed_back() {
        // Round 1 calls write with arguments that are not JSON: the failure
        // is fed back as the tool result, and the model recovers in round 2.
        let chat_llm = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(MessageCount(2))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(tool_call_json("write", "not json")),
            )
            .expect(1)
            .mount(&chat_llm)
            .await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(MessageCount(4))
            .respond_with(ResponseTemplate::new(200).set_body_json(plain_json(
                "Sorry — I could not run the write tool. Could you rephrase?",
            )))
            .expect(1)
            .mount(&chat_llm)
            .await;

        // No writer router: the tool never fires (the arguments never
        // parse), so both agent URLs stay dead and uncontacted.
        let llm = client_for(&format!("{}/v1", chat_llm.uri()), "dummy");
        let out = answer(
            &llm,
            "test-model",
            "http://127.0.0.1:9",
            "http://127.0.0.1:9",
            "write me a story",
        )
        .await
        .unwrap();

        assert_eq!(
            out,
            "Sorry — I could not run the write tool. Could you rephrase?"
        );
        chat_llm.verify().await;
    }

    #[tokio::test]
    async fn downstream_failure_fed_back() {
        // Round 1 calls write; round 2 acknowledges the failure.
        let chat_llm = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(MessageCount(2))
            .respond_with(ResponseTemplate::new(200).set_body_json(tool_call_json(
                "write",
                r#"{"topic":"a sleepy dragon story"}"#,
            )))
            .expect(1)
            .mount(&chat_llm)
            .await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .and(MessageCount(4))
            .respond_with(ResponseTemplate::new(200).set_body_json(plain_json(
                "Sorry, the writer agent is unreachable right now.",
            )))
            .expect(1)
            .mount(&chat_llm)
            .await;

        // Nothing listens on port 9: the write tool fails, the failure is
        // fed back as a tool result, and the loop still ends in Ok — a
        // downstream failure never aborts the turn.
        let llm = client_for(&format!("{}/v1", chat_llm.uri()), "dummy");
        let out = answer(
            &llm,
            "test-model",
            "http://127.0.0.1:9",
            "http://127.0.0.1:9",
            "write me a story",
        )
        .await
        .unwrap();

        assert_eq!(out, "Sorry, the writer agent is unreachable right now.");
        chat_llm.verify().await;
    }

    #[tokio::test]
    async fn max_rounds_exceeded_errors() {
        // The model never stops calling the write tool; each round's
        // dead-port failure feeds back and the loop runs on.
        let chat_llm = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(tool_call_json(
                "write",
                r#"{"topic":"a sleepy dragon story"}"#,
            )))
            .expect(5)
            .mount(&chat_llm)
            .await;

        let llm = client_for(&format!("{}/v1", chat_llm.uri()), "dummy");
        let err = answer(
            &llm,
            "test-model",
            "http://127.0.0.1:9",
            "http://127.0.0.1:9",
            "write me a story",
        )
        .await
        .unwrap_err();

        assert!(
            matches!(err, ChatError::MaxRounds),
            "expected MaxRounds, got {err:?}"
        );
        // Exactly MAX_TOOL_ROUNDS chat rounds, pinned by the mock.
        chat_llm.verify().await;
    }

    #[tokio::test]
    async fn final_answer_requires_text() {
        // A plain reply with whitespace-only content is no answer — the
        // same hardening as the writer's blank-content guard.
        let chat_llm = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(plain_json("   ")))
            .expect(1)
            .mount(&chat_llm)
            .await;

        let llm = client_for(&format!("{}/v1", chat_llm.uri()), "dummy");
        let err = answer(
            &llm,
            "test-model",
            "http://127.0.0.1:9",
            "http://127.0.0.1:9",
            "hello",
        )
        .await
        .unwrap_err();

        assert!(
            matches!(err, ChatError::NoText),
            "expected NoText, got {err:?}"
        );
        chat_llm.verify().await;
    }
}
