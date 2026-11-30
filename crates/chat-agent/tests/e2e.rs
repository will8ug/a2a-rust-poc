//! Hermetic end-to-end test: the real client flow against the real agent
//! servers, with both LLM endpoints mocked by wiremock. No network beyond
//! loopback, no real key — `cargo test` proves the whole A2A stack.

use editor_agent::agent::{EDITOR_SYSTEM_PROMPT, EditorAgent};
use editor_agent::llm::client_for as editor_client_for;
use editor_agent::{agent_card as editor_card, router as editor_router};
use tokio::net::TcpListener;
use wiremock::matchers::{body_partial_json, method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};
use writer_agent::agent::{WRITER_SYSTEM_PROMPT, WriterAgent};
use writer_agent::llm::client_for as writer_client_for;
use writer_agent::{agent_card as writer_card, router as writer_router};

use chat_agent::run_flow;

fn completion_json(content: &str) -> serde_json::Value {
    serde_json::json!({
        "id": "chatcmpl-test", "object": "chat.completion", "created": 0, "model": "test-model",
        "choices": [{ "index": 0, "message": { "role": "assistant", "content": content }, "finish_reason": "stop" }]
    })
}

/// A mocked OpenAI-compatible endpoint that answers `reply`, and insists the
/// request carried `system` + `user` on the wire — pinning the hub's chaining:
/// the writer must receive the original prompt, the editor the writer's draft.
async fn mock_llm(reply: &str, system: &str, user: &str) -> MockServer {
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
        .respond_with(ResponseTemplate::new(200).set_body_json(completion_json(reply)))
        .expect(1)
        .mount(&server)
        .await;
    server
}

#[tokio::test]
async fn hub_flow_runs_end_to_end_with_mocked_llms() {
    // 1. Two mocked OpenAI-compatible LLM endpoints.
    let writer_llm = mock_llm("MOCK DRAFT", WRITER_SYSTEM_PROMPT, "a haiku about the sea").await;
    let editor_llm = mock_llm("MOCK FINAL", EDITOR_SYSTEM_PROMPT, "MOCK DRAFT").await;

    // 2. The real writer agent server on an ephemeral port, its LLM pointed
    //    at the mock; the card advertises the port actually bound.
    let writer_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let writer_addr = writer_listener.local_addr().unwrap();
    let writer_base = format!("http://{writer_addr}");
    let writer_app = writer_router(
        WriterAgent::new(
            writer_client_for(&format!("{}/v1", writer_llm.uri()), "dummy"),
            "test-model".into(),
        ),
        writer_card(&writer_base),
    );
    tokio::spawn(async move {
        axum::serve(writer_listener, writer_app)
            .await
            .expect("writer agent server");
    });

    // 3. The real editor agent server likewise.
    let editor_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let editor_addr = editor_listener.local_addr().unwrap();
    let editor_base = format!("http://{editor_addr}");
    let editor_app = editor_router(
        EditorAgent::new(
            editor_client_for(&format!("{}/v1", editor_llm.uri()), "dummy"),
            "test-model".into(),
        ),
        editor_card(&editor_base),
    );
    tokio::spawn(async move {
        axum::serve(editor_listener, editor_app)
            .await
            .expect("editor agent server");
    });

    // 4. The real hub flow: client -> writer -> client -> editor.
    let out = tokio::time::timeout(
        std::time::Duration::from_secs(30),
        run_flow(&writer_base, &editor_base, "a haiku about the sea"),
    )
    .await
    .expect("hub flow timed out")
    .unwrap();

    // 5. Both texts survived the full A2A round trips.
    assert_eq!(out.draft, "MOCK DRAFT");
    assert_eq!(out.final_text, "MOCK FINAL");

    // 6. Each LLM was called exactly once.
    writer_llm.verify().await;
    editor_llm.verify().await;
}
