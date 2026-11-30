use async_openai::{
    Client,
    config::OpenAIConfig,
    error::OpenAIError,
    types::chat::{
        ChatCompletionRequestSystemMessage, ChatCompletionRequestUserMessage,
        CreateChatCompletionRequestArgs,
    },
};

/// Runtime LLM configuration, wired from the three provider-neutral `LLM_*`
/// env vars. Nothing here reads `OPENAI_*` — the `LLM_*` vars are the single
/// source of truth so the same build runs against OpenAI, OpenRouter, vLLM,
/// or Ollama unchanged.
#[derive(Clone)]
pub struct LlmConfig {
    pub base_url: String,
    pub api_key: String,
    pub model: String,
}

impl std::fmt::Debug for LlmConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LlmConfig")
            .field("base_url", &self.base_url)
            .field("api_key", &"[redacted]")
            .field("model", &self.model)
            .finish()
    }
}

impl LlmConfig {
    /// Build a config via a lookup closure (`main` passes `std::env::var`);
    /// tests pass a map-backed closure so no environment is ever mutated.
    pub fn from_lookup(lookup: impl Fn(&str) -> Option<String>) -> Result<Self, String> {
        let base_url = lookup("LLM_BASE_URL").ok_or_else(|| {
            "LLM_BASE_URL is required (OpenAI-compatible base URL including the /v1 prefix, e.g. https://api.openai.com/v1)"
                .to_string()
        })?;
        let model = lookup("LLM_MODEL").ok_or_else(|| "LLM_MODEL is required".to_string())?;
        let api_key = lookup("LLM_API_KEY").unwrap_or_else(|| {
            eprintln!("warning: LLM_API_KEY not set; using \"dummy\" (fine for local providers)");
            "dummy".to_string()
        });
        Ok(LlmConfig {
            base_url,
            api_key,
            model,
        })
    }
}

/// Build an async-openai client for an OpenAI-compatible endpoint. The base
/// URL must include the `/v1` prefix (the crate appends `/chat/completions`
/// verbatim); a trailing slash is trimmed so it never becomes `//`.
pub fn client_for(base_url: &str, api_key: &str) -> Client<OpenAIConfig> {
    Client::with_config(
        OpenAIConfig::new()
            .with_api_base(base_url.trim_end_matches('/'))
            .with_api_key(api_key.trim())
            // `OpenAIConfig::new()` seeds org/project from ambient
            // OPENAI_ORG_ID / OPENAI_PROJECT_ID; blank them so nothing
            // ambient leaks into requests (headers() skips empty values).
            .with_org_id(String::new())
            .with_project_id(String::new()),
    )
}

/// Failure modes of one chat completion.
#[derive(Debug)]
pub enum LlmError {
    OpenAi(OpenAIError),
    NoChoices,
    NoText,
}

impl From<OpenAIError> for LlmError {
    fn from(e: OpenAIError) -> Self {
        LlmError::OpenAi(e)
    }
}

impl std::fmt::Display for LlmError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            LlmError::OpenAi(e) => write!(f, "LLM request failed: {e}"),
            LlmError::NoChoices => write!(f, "LLM returned no choices"),
            LlmError::NoText => write!(f, "LLM returned no text"),
        }
    }
}

impl std::error::Error for LlmError {}

/// One chat completion: system + user prompt in, the first choice's text out.
///
/// async-openai's default executor transparently retries 429/5xx/connect
/// errors up to 3 additional times, so one `chat` call is one *logical*
/// completion, not necessarily one HTTP request.
pub async fn chat(
    llm: &Client<OpenAIConfig>,
    model: &str,
    system: &str,
    user: &str,
) -> Result<String, LlmError> {
    let request = CreateChatCompletionRequestArgs::default()
        .model(model)
        .messages([
            ChatCompletionRequestSystemMessage::from(system).into(),
            ChatCompletionRequestUserMessage::from(user).into(),
        ])
        .build()?;
    let response = llm.chat().create(request).await?;
    let choice = response.choices.first().ok_or(LlmError::NoChoices)?;
    // Whitespace-only content is no answer either - error instead of
    // surfacing an empty success later with a misleading message.
    choice
        .message
        .content
        .clone()
        .map(|text| text.trim().to_string())
        .filter(|text| !text.is_empty())
        .ok_or(LlmError::NoText)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use wiremock::matchers::{body_partial_json, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    fn lookup(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> + use<> {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        move |k| map.get(k).cloned()
    }

    fn completion_json(content: &str) -> serde_json::Value {
        completion_with_content(serde_json::json!(content))
    }

    fn completion_with_content(content: serde_json::Value) -> serde_json::Value {
        serde_json::json!({
            "id": "chatcmpl-test", "object": "chat.completion", "created": 0, "model": "test-model",
            "choices": [{ "index": 0, "message": { "role": "assistant", "content": content }, "finish_reason": "stop" }]
        })
    }

    fn empty_choices_json() -> serde_json::Value {
        serde_json::json!({
            "id": "chatcmpl-test", "object": "chat.completion", "created": 0, "model": "test-model",
            "choices": []
        })
    }

    #[test]
    fn from_lookup_requires_base_url_and_model() {
        // Missing base URL: error names the variable.
        let err = LlmConfig::from_lookup(lookup(&[("LLM_API_KEY", "k"), ("LLM_MODEL", "m")]))
            .unwrap_err();
        assert!(
            err.contains("LLM_BASE_URL"),
            "error should name LLM_BASE_URL: {err}"
        );

        // Missing model: error names the variable.
        let err = LlmConfig::from_lookup(lookup(&[
            ("LLM_BASE_URL", "http://x/v1"),
            ("LLM_API_KEY", "k"),
        ]))
        .unwrap_err();
        assert!(
            err.contains("LLM_MODEL"),
            "error should name LLM_MODEL: {err}"
        );

        // Missing key: falls back to "dummy".
        let cfg = LlmConfig::from_lookup(lookup(&[
            ("LLM_BASE_URL", "http://x/v1"),
            ("LLM_MODEL", "m"),
        ]))
        .unwrap();
        assert_eq!(cfg.api_key, "dummy");

        // All set: values round-trip.
        let cfg = LlmConfig::from_lookup(lookup(&[
            ("LLM_BASE_URL", "http://x/v1"),
            ("LLM_API_KEY", "k"),
            ("LLM_MODEL", "m"),
        ]))
        .unwrap();
        assert_eq!(cfg.base_url, "http://x/v1");
        assert_eq!(cfg.api_key, "k");
        assert_eq!(cfg.model, "m");
    }

    #[tokio::test]
    async fn chat_returns_first_choice_text() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            // Spec: assert the request carried the configured model AND the
            // expected system/user messages (the wire format `chat` builds).
            .and(body_partial_json(serde_json::json!({
                "model": "test-model",
                "messages": [
                    { "role": "system", "content": "system prompt" },
                    { "role": "user", "content": "hi" }
                ]
            })))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(completion_json("Hello from mock")),
            )
            .expect(1)
            .mount(&server)
            .await;

        let llm = client_for(&format!("{}/v1", server.uri()), "k");
        let out = chat(&llm, "test-model", "system prompt", "hi")
            .await
            .unwrap();
        assert_eq!(out, "Hello from mock");
        server.verify().await;
    }

    #[tokio::test]
    async fn client_for_accepts_trailing_slash() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(completion_json("Hello from mock")),
            )
            .expect(1)
            .mount(&server)
            .await;

        // Trailing slash in the base URL must not produce `//chat/completions`.
        let llm = client_for(&format!("{}/v1/", server.uri()), "k");
        let out = chat(&llm, "test-model", "system prompt", "hi")
            .await
            .unwrap();
        assert_eq!(out, "Hello from mock");
        server.verify().await;
    }

    #[test]
    fn llm_debug_redacts_api_key() {
        let cfg = LlmConfig::from_lookup(lookup(&[
            ("LLM_BASE_URL", "http://x/v1"),
            ("LLM_API_KEY", "sk-super-secret"),
            ("LLM_MODEL", "m"),
        ]))
        .unwrap();
        let debug = format!("{cfg:?}");
        assert!(
            !debug.contains("sk-super-secret"),
            "Debug must not leak the key: {debug}"
        );
        assert!(
            debug.contains("[redacted]"),
            "Debug should mark the key redacted: {debug}"
        );
    }

    #[tokio::test]
    async fn client_for_trims_api_key_whitespace() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(completion_json("Hello from mock")),
            )
            .expect(1)
            .mount(&server)
            .await;

        // A key with trailing whitespace (common from .env files) must be
        // trimmed, not turned into a per-request header-parse panic.
        let llm = client_for(&format!("{}/v1", server.uri()), "k \n");
        let out = chat(&llm, "test-model", "system prompt", "hi")
            .await
            .unwrap();
        assert_eq!(out, "Hello from mock");
        server.verify().await;
    }

    #[tokio::test]
    async fn chat_errors_on_null_and_blank_content() {
        for content in [serde_json::Value::Null, serde_json::json!("   ")] {
            let server = MockServer::start().await;
            Mock::given(method("POST"))
                .and(path("/v1/chat/completions"))
                .respond_with(
                    ResponseTemplate::new(200).set_body_json(completion_with_content(content)),
                )
                .expect(1)
                .mount(&server)
                .await;

            let llm = client_for(&format!("{}/v1", server.uri()), "k");
            let err = chat(&llm, "test-model", "system prompt", "hi")
                .await
                .unwrap_err();
            assert!(
                matches!(err, LlmError::NoText),
                "expected NoText, got {err:?}"
            );
            server.verify().await;
        }
    }

    #[tokio::test]
    async fn chat_maps_http_error() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            // async-openai's default executor retries 5xx (up to 3 extra
            // attempts, hard-coded); pin "at least one call", not the count.
            .respond_with(ResponseTemplate::new(500))
            .expect(1..)
            .mount(&server)
            .await;

        let llm = client_for(&format!("{}/v1", server.uri()), "k");
        let err = chat(&llm, "test-model", "system prompt", "hi")
            .await
            .unwrap_err();
        assert!(
            matches!(err, LlmError::OpenAi(_)),
            "expected OpenAi error, got {err:?}"
        );
        server.verify().await;
    }

    #[tokio::test]
    async fn chat_errors_on_empty_choices() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/v1/chat/completions"))
            .respond_with(ResponseTemplate::new(200).set_body_json(empty_choices_json()))
            .expect(1)
            .mount(&server)
            .await;

        let llm = client_for(&format!("{}/v1", server.uri()), "k");
        let err = chat(&llm, "test-model", "system prompt", "hi")
            .await
            .unwrap_err();
        assert!(
            matches!(err, LlmError::NoChoices),
            "expected NoChoices, got {err:?}"
        );
        server.verify().await;
    }
}
