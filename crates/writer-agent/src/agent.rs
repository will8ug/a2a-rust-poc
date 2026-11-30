use a2a::event::{StreamResponse, TaskArtifactUpdateEvent, TaskStatusUpdateEvent};
use a2a::*;
use a2a_server::{AgentExecutor, ExecutorContext};
use async_openai::{Client, config::OpenAIConfig};
use futures::stream::BoxStream;

use crate::llm::{LlmError, chat};

/// The writer's persona, sent as the system prompt of every completion.
pub const WRITER_SYSTEM_PROMPT: &str = "You are a writer. Draft a short piece (150 words or fewer) from the user's prompt. Output only the piece itself, with no preamble or commentary.";

/// The agent's logic: one LLM client, the model to use, and the
/// [`AgentExecutor`] shell that streams its answer as A2A events.
pub struct WriterAgent {
    llm: Client<OpenAIConfig>,
    model: String,
}

impl WriterAgent {
    pub fn new(llm: Client<OpenAIConfig>, model: String) -> Self {
        Self { llm, model }
    }

    /// One writer turn: draft a short piece from the prompt.
    pub async fn handle(&self, prompt: &str) -> Result<String, LlmError> {
        chat(&self.llm, &self.model, WRITER_SYSTEM_PROMPT, prompt).await
    }
}

impl AgentExecutor for WriterAgent {
    fn execute(
        &self,
        ctx: ExecutorContext,
    ) -> BoxStream<'static, Result<StreamResponse, A2AError>> {
        let (task_id, context_id) = ctx.task_info();
        let prompt = ctx
            .message
            .as_ref()
            .and_then(Message::text)
            .map(str::trim)
            // Whitespace-only text is no prompt at all — guard it out too.
            .filter(|text| !text.is_empty())
            .map(str::to_string);
        // The stream is 'static: move owned copies of the client and model in.
        let agent = WriterAgent::new(self.llm.clone(), self.model.clone());

        Box::pin(async_stream::stream! {
            let Some(prompt) = prompt else {
                yield Err(A2AError::internal("incoming message contains no text"));
                return;
            };
            yield Ok(status(&task_id, &context_id, TaskState::Working, None));
            match agent.handle(&prompt).await {
                Ok(text) => {
                    yield Ok(chunk(&task_id, &context_id, &text));
                    yield Ok(status(&task_id, &context_id, TaskState::Completed, None));
                }
                Err(e) => {
                    // Log the failure locally; the wire carries this message
                    // to the caller too (A2AError's message is copied verbatim
                    // into the JSON-RPC error).
                    eprintln!("LLM call failed: {e}");
                    yield Err(A2AError::internal(format!("LLM call failed: {e}")));
                }
            }
        })
    }

    fn cancel(&self, ctx: ExecutorContext) -> BoxStream<'static, Result<StreamResponse, A2AError>> {
        let (task_id, context_id) = ctx.task_info();
        Box::pin(async_stream::stream! {
            yield Ok(status(&task_id, &context_id, TaskState::Canceled, None));
        })
    }
}

/// A status update for the task, with an optional message from the agent.
fn status(
    task_id: &str,
    context_id: &str,
    state: TaskState,
    message: Option<&str>,
) -> StreamResponse {
    StreamResponse::StatusUpdate(TaskStatusUpdateEvent {
        task_id: task_id.to_string(),
        context_id: context_id.to_string(),
        status: TaskStatus {
            state,
            message: message.map(|text| Message::new(Role::Agent, vec![Part::text(text)])),
            timestamp: None,
        },
        metadata: None,
    })
}

/// The whole answer as one artifact chunk (start and end of the artifact).
fn chunk(task_id: &str, context_id: &str, text: &str) -> StreamResponse {
    StreamResponse::ArtifactUpdate(TaskArtifactUpdateEvent {
        task_id: task_id.to_string(),
        context_id: context_id.to_string(),
        artifact: Artifact {
            artifact_id: "response".to_string(),
            name: None,
            description: None,
            parts: vec![Part::text(text)],
            metadata: None,
            extensions: None,
        },
        append: Some(false),
        last_chunk: Some(true),
        metadata: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::client_for;
    use futures::StreamExt;
    use std::collections::HashMap;
    use wiremock::matchers::{body_partial_json, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn test_ctx(message: Option<Message>) -> ExecutorContext {
        ExecutorContext {
            message,
            task_id: "t1".into(),
            stored_task: None,
            context_id: "c1".into(),
            metadata: None,
            user: None,
            service_params: HashMap::new(),
            tenant: None,
        }
    }

    fn completion_json(content: &str) -> serde_json::Value {
        serde_json::json!({
            "id": "chatcmpl-test", "object": "chat.completion", "created": 0, "model": "test-model",
            "choices": [{ "index": 0, "message": { "role": "assistant", "content": content }, "finish_reason": "stop" }]
        })
    }

    async fn collect(
        stream: BoxStream<'static, Result<StreamResponse, A2AError>>,
    ) -> Vec<Result<StreamResponse, A2AError>> {
        let mut events = Vec::new();
        let mut stream = stream;
        while let Some(item) = stream.next().await {
            events.push(item);
        }
        events
    }

    fn agent_for(llm_uri: &str) -> WriterAgent {
        WriterAgent::new(
            client_for(&format!("{llm_uri}/v1"), "k"),
            "test-model".into(),
        )
    }

    #[tokio::test]
    async fn execute_streams_working_artifact_completed() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            // Spec: the request must carry the model AND the writer's system
            // prompt plus the incoming prompt (pins the Task 5 substitution
            // table's highest-risk row).
            .and(body_partial_json(serde_json::json!({
                "model": "test-model",
                "messages": [
                    { "role": "system", "content": WRITER_SYSTEM_PROMPT },
                    { "role": "user", "content": "a haiku about the sea" }
                ]
            })))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(completion_json("Hello from mock")),
            )
            .expect(1)
            .mount(&server)
            .await;

        let events = collect(agent_for(&server.uri()).execute(test_ctx(Some(Message::new(
            Role::User,
            vec![Part::text("a haiku about the sea")],
        )))))
        .await;

        assert_eq!(
            events.len(),
            3,
            "expected Working, ArtifactUpdate, Completed"
        );
        assert!(
            matches!(&events[0], Ok(StreamResponse::StatusUpdate(u))
                if u.status.state == TaskState::Working && u.task_id == "t1" && u.context_id == "c1"),
            "first event should be a Working status for the request's task: {:?}",
            events[0]
        );
        match &events[1] {
            Ok(StreamResponse::ArtifactUpdate(u)) => {
                assert_eq!((u.task_id.as_str(), u.context_id.as_str()), ("t1", "c1"));
                assert_eq!(u.artifact.artifact_id, "response");
                assert_eq!(u.artifact.parts[0].as_text(), Some("Hello from mock"));
                assert_eq!(u.append, Some(false));
                assert_eq!(u.last_chunk, Some(true));
            }
            other => panic!("expected ArtifactUpdate, got {other:?}"),
        }
        assert!(
            matches!(&events[2], Ok(StreamResponse::StatusUpdate(u)) if u.status.state == TaskState::Completed),
            "last event should be a Completed status: {:?}",
            events[2]
        );
        server.verify().await;
    }

    #[tokio::test]
    async fn execute_message_without_text_errors_without_calling_llm() {
        let server = MockServer::start().await;
        // The mock must never be hit; `verify()` panics if it was.
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(completion_json("unused")))
            .expect(0)
            .mount(&server)
            .await;

        let agent = agent_for(&server.uri());
        let cases = [
            // A message with no text parts...
            test_ctx(Some(Message::new(
                Role::User,
                vec![Part::data(serde_json::json!({"note": "no text"}))],
            ))),
            // ...a whitespace-only text part...
            test_ctx(Some(Message::new(Role::User, vec![Part::text("   ")]))),
            // ...and no message at all.
            test_ctx(None),
        ];
        for ctx in cases {
            let events = collect(agent.execute(ctx)).await;
            assert_eq!(
                events.len(),
                1,
                "a text-less message must yield a single error event"
            );
            assert!(
                events[0].is_err(),
                "expected an A2AError, got {:?}",
                events[0]
            );
        }
        server.verify().await;
    }

    #[tokio::test]
    async fn execute_maps_llm_error_to_error_event() {
        let server = MockServer::start().await;
        // async-openai retries 5xx (up to 3 extra attempts, hard-coded);
        // pin "at least one call", not the count.
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(500))
            .expect(1..)
            .mount(&server)
            .await;

        let events = collect(agent_for(&server.uri()).execute(test_ctx(Some(Message::new(
            Role::User,
            vec![Part::text("hello")],
        )))))
        .await;

        assert_eq!(events.len(), 2, "expected Working then an error event");
        assert!(
            matches!(&events[0], Ok(StreamResponse::StatusUpdate(u)) if u.status.state == TaskState::Working),
            "first event should be Working: {:?}",
            events[0]
        );
        assert!(
            events[1].is_err(),
            "LLM failure must surface as an error event, got {:?}",
            events[1]
        );
        server.verify().await;
    }

    #[tokio::test]
    async fn cancel_yields_canceled_status() {
        let agent = WriterAgent::new(
            client_for("http://127.0.0.1:9/v1", "k"),
            "test-model".into(),
        );
        let events = collect(agent.cancel(test_ctx(None))).await;
        assert_eq!(events.len(), 1);
        assert!(
            matches!(&events[0], Ok(StreamResponse::StatusUpdate(u)) if u.status.state == TaskState::Canceled),
            "cancel should yield a Canceled status: {:?}",
            events[0]
        );
    }
}
