use a2a::event::{StreamResponse, TaskArtifactUpdateEvent, TaskStatusUpdateEvent};
use a2a::*;
use a2a_server::{AgentExecutor, ExecutorContext};
use futures::stream::BoxStream;

use crate::tavily::{TavilyConfig, TavilyError, search};

/// The agent's logic: the Tavily config, a shared HTTP client, and the
/// [`AgentExecutor`] shell that streams its results as A2A events.
pub struct ResearcherAgent {
    config: TavilyConfig,
    tavily: reqwest::Client,
}

impl ResearcherAgent {
    pub fn new(config: TavilyConfig, tavily: reqwest::Client) -> Self {
        Self { config, tavily }
    }

    /// One researcher turn: search the web for the query.
    pub async fn handle(&self, query: &str) -> Result<String, TavilyError> {
        search(&self.config, &self.tavily, query).await
    }
}

impl AgentExecutor for ResearcherAgent {
    fn execute(
        &self,
        ctx: ExecutorContext,
    ) -> BoxStream<'static, Result<StreamResponse, A2AError>> {
        let (task_id, context_id) = ctx.task_info();
        let query = ctx
            .message
            .as_ref()
            .and_then(Message::text)
            .map(str::trim)
            // Whitespace-only text is no query at all — guard it out too.
            .filter(|text| !text.is_empty())
            .map(str::to_string);
        // The stream is 'static: move owned copies of the config and client
        // in (TavilyConfig is plain data with public fields — no Clone, so
        // rebuild it here).
        let agent = ResearcherAgent::new(
            TavilyConfig {
                base_url: self.config.base_url.clone(),
                api_key: self.config.api_key.clone(),
            },
            self.tavily.clone(),
        );

        Box::pin(async_stream::stream! {
            let Some(query) = query else {
                yield Err(A2AError::internal("incoming message contains no text"));
                return;
            };
            yield Ok(status(&task_id, &context_id, TaskState::Working, None));
            match agent.handle(&query).await {
                Ok(text) => {
                    yield Ok(chunk(&task_id, &context_id, &text));
                    yield Ok(status(&task_id, &context_id, TaskState::Completed, None));
                }
                Err(e) => {
                    // Log the failure locally; the wire carries this message
                    // to the caller too (A2AError's message is copied verbatim
                    // into the JSON-RPC error).
                    eprintln!("Tavily call failed: {e}");
                    yield Err(A2AError::internal(format!("Tavily call failed: {e}")));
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
    use crate::tavily::tavily_client_for;
    use futures::StreamExt;
    use std::collections::HashMap;
    use wiremock::matchers::{body_partial_json, header, method, path};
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

    /// Verified Tavily wire shape: `{"query", "results", "response_time"}`.
    fn tavily_json(results: serde_json::Value) -> serde_json::Value {
        serde_json::json!({
            "query": "What's new with the A2A protocol?",
            "results": results,
            "response_time": 0.1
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

    fn agent_for(tavily_uri: &str) -> ResearcherAgent {
        ResearcherAgent::new(
            TavilyConfig {
                base_url: tavily_uri.to_string(),
                api_key: "test-key".to_string(),
            },
            tavily_client_for(),
        )
    }

    #[tokio::test]
    async fn execute_streams_working_artifact_completed() {
        let server = MockServer::start().await;
        // Spec: the request must carry the bearer key AND the incoming query
        // (pins the Tavily seam's highest-risk row).
        Mock::given(method("POST"))
            .and(path("/search"))
            .and(header("authorization", "Bearer test-key"))
            .and(body_partial_json(serde_json::json!({
                "query": "What's new with the A2A protocol?", "max_results": 5
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(tavily_json(
                serde_json::json!([
                    { "title": "A2A Protocol News", "url": "https://a2a.example/news",
                      "content": "The latest on the A2A protocol.", "score": 0.9 }
                ]),
            )))
            .expect(1)
            .mount(&server)
            .await;

        let events = collect(agent_for(&server.uri()).execute(test_ctx(Some(Message::new(
            Role::User,
            vec![Part::text("What's new with the A2A protocol?")],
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
                assert_eq!(
                    u.artifact.parts[0].as_text(),
                    Some(
                        "A2A Protocol News — https://a2a.example/news\nThe latest on the A2A protocol."
                    )
                );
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
            .and(path("/search"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(tavily_json(serde_json::json!([]))),
            )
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
    async fn execute_maps_tavily_error_to_error_event() {
        let server = MockServer::start().await;
        // reqwest does not auto-retry, so exactly one call must have flown.
        Mock::given(method("POST"))
            .and(path("/search"))
            .respond_with(ResponseTemplate::new(500))
            .expect(1)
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
            "Tavily failure must surface as an error event, got {:?}",
            events[1]
        );
        server.verify().await;
    }

    #[tokio::test]
    async fn cancel_yields_canceled_status() {
        let agent = ResearcherAgent::new(
            TavilyConfig {
                base_url: "http://127.0.0.1:9".into(),
                api_key: "k".into(),
            },
            tavily_client_for(),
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
