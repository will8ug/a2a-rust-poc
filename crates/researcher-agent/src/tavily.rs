//! Tavily web-search client: config, shared HTTP client, and one-shot `search`.

use serde::{Deserialize, Serialize};
use std::fmt;
use std::time::Duration;

/// Default Tavily API base URL. Tests inject a wiremock URI through the
/// `TavilyConfig` struct literal instead — there is no env var for it.
pub const DEFAULT_TAVILY_BASE_URL: &str = "https://api.tavily.com";

/// Runtime Tavily configuration. `TAVILY_API_KEY` is the only required var;
/// the base URL is always the pinned default, so production and tests differ
/// only by construction, never by environment.
pub struct TavilyConfig {
    pub base_url: String,
    pub api_key: String,
}

impl fmt::Debug for TavilyConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TavilyConfig")
            .field("base_url", &self.base_url)
            .field("api_key", &"[redacted]")
            .finish()
    }
}

impl TavilyConfig {
    /// Build a config via a lookup closure (`main` passes `std::env::var`);
    /// tests pass a map-backed closure so no environment is ever mutated.
    pub fn from_lookup(lookup: impl Fn(&str) -> Option<String>) -> Result<Self, String> {
        // Trim like the LLM key: whitespace-padded keys (common from .env
        // files) would otherwise travel in the bearer header and surface
        // as an opaque Tavily 401.
        let api_key = lookup("TAVILY_API_KEY")
            .map(|key| key.trim().to_string())
            .ok_or_else(|| {
                "TAVILY_API_KEY is required (get a free key at https://app.tavily.com)".to_string()
            })?;
        Ok(TavilyConfig {
            base_url: DEFAULT_TAVILY_BASE_URL.to_string(),
            api_key,
        })
    }
}

/// Build the shared Tavily HTTP client (30 s per-request timeout). Building a
/// client does no I/O, so the expect can never fire.
pub fn tavily_client_for() -> reqwest::Client {
    reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .build()
        .expect("reqwest::Client::build does no I/O and cannot fail")
}

/// Failure modes of one Tavily search. The API key only ever travels in the
/// `Authorization` header, so derived `Debug` cannot leak it.
#[derive(Debug)]
pub enum TavilyError {
    Http(reqwest::Error),
    Status(u16),
}

impl From<reqwest::Error> for TavilyError {
    fn from(e: reqwest::Error) -> Self {
        TavilyError::Http(e)
    }
}

impl fmt::Display for TavilyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TavilyError::Http(e) => write!(f, "Tavily request failed: {e}"),
            TavilyError::Status(code) => write!(f, "Tavily returned HTTP status {code}"),
        }
    }
}

impl std::error::Error for TavilyError {}

/// Tavily search request body.
#[derive(Serialize)]
struct SearchRequest<'a> {
    query: &'a str,
    max_results: u8,
}

/// Tavily search response — only the fields we consume; extras are ignored.
/// `results` defaults to empty when the field is missing entirely.
#[derive(Deserialize)]
struct TavilyResponse {
    #[serde(default)]
    results: Vec<TavilyResult>,
}

#[derive(Deserialize)]
struct TavilyResult {
    title: String,
    url: String,
    content: String,
}

/// One Tavily search: POST `{base_url}/search` with the bearer key, then
/// format each result as `"{title} — {url}\n{content}"` joined by a blank
/// line; empty or missing `results` yields the pinned no-results line.
pub async fn search(
    config: &TavilyConfig,
    client: &reqwest::Client,
    query: &str,
) -> Result<String, TavilyError> {
    let response = client
        .post(format!("{}/search", config.base_url))
        .bearer_auth(&config.api_key)
        .json(&SearchRequest {
            query,
            max_results: 5,
        })
        .send()
        .await?;
    let status = response.status();
    if !status.is_success() {
        return Err(TavilyError::Status(status.as_u16()));
    }
    let body: TavilyResponse = response.json().await?;
    if body.results.is_empty() {
        return Ok(format!("No results found for '{query}'."));
    }
    Ok(body
        .results
        .iter()
        .map(|result| {
            format!(
                "{} — {}\n{}",
                result.title,
                result.url,
                truncate_content(&result.content, 300)
            )
        })
        .collect::<Vec<_>>()
        .join("\n\n"))
}

/// Keep `content` within `max` characters, cutting at the last word boundary
/// inside the limit when one exists (hard slice otherwise); never splits a
/// multi-byte character. Tavily snippets can run long — 300 chars keeps each
/// formatted block readable for the model that consumes it.
fn truncate_content(content: &str, max: usize) -> String {
    if content.chars().count() <= max {
        return content.to_string();
    }
    let truncated: String = content.chars().take(max).collect();
    match truncated.rfind(char::is_whitespace) {
        Some(idx) if idx > 0 => truncated[..idx].to_string(),
        _ => truncated,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use wiremock::matchers::{body_partial_json, header, method, path};
    use wiremock::{Mock, MockServer, ResponseTemplate};

    /// Map-backed lookup (v1 pattern): no environment is ever mutated.
    fn lookup(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> + use<> {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        move |k| map.get(k).cloned()
    }

    /// Verified Tavily wire shape: `{"query", "results", "response_time"}`.
    fn tavily_json(results: serde_json::Value) -> serde_json::Value {
        serde_json::json!({ "query": "a2a protocol", "results": results, "response_time": 0.1 })
    }

    #[test]
    fn from_lookup_requires_api_key() {
        // Missing key: error names the variable.
        let err = TavilyConfig::from_lookup(lookup(&[])).unwrap_err();
        assert!(
            err.contains("TAVILY_API_KEY"),
            "error should name TAVILY_API_KEY: {err}"
        );

        // Present: the key round-trips and the base URL is the pinned default.
        let cfg = TavilyConfig::from_lookup(lookup(&[("TAVILY_API_KEY", "test-key")])).unwrap();
        assert_eq!(cfg.api_key, "test-key");
        assert_eq!(cfg.base_url, DEFAULT_TAVILY_BASE_URL);
    }

    #[test]
    fn from_lookup_trims_api_key_whitespace() {
        // A key with surrounding whitespace (common from .env files) is
        // trimmed before storing, like the LLM key — the pad would otherwise
        // travel in the bearer header and come back as an opaque Tavily 401.
        let cfg = TavilyConfig::from_lookup(lookup(&[("TAVILY_API_KEY", "  test-key \n")]))
            .expect("padded key should still configure");
        assert_eq!(cfg.api_key, "test-key");
    }

    #[tokio::test]
    async fn search_formats_results() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/search"))
            .and(header("authorization", "Bearer test-key"))
            .and(body_partial_json(serde_json::json!({
                "query": "a2a protocol", "max_results": 5
            })))
            .respond_with(ResponseTemplate::new(200).set_body_json(tavily_json(
                serde_json::json!([
                    { "title": "Title A", "url": "https://a.example", "content": "First snippet", "score": 0.9 },
                    { "title": "Title B", "url": "https://b.example", "content": "Second snippet", "score": 0.8 }
                ]),
            )))
            .expect(1)
            .mount(&server)
            .await;

        // Base URL is construction-injected via the struct literal, never env.
        let config = TavilyConfig {
            base_url: server.uri(),
            api_key: "test-key".to_string(),
        };
        let client = tavily_client_for();
        let out = search(&config, &client, "a2a protocol").await.unwrap();
        assert_eq!(
            out,
            "Title A — https://a.example\nFirst snippet\n\nTitle B — https://b.example\nSecond snippet"
        );
        server.verify().await;
    }

    #[tokio::test]
    async fn search_reports_no_results() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/search"))
            .respond_with(
                ResponseTemplate::new(200).set_body_json(tavily_json(serde_json::json!([]))),
            )
            .expect(1)
            .mount(&server)
            .await;

        let config = TavilyConfig {
            base_url: server.uri(),
            api_key: "test-key".to_string(),
        };
        let client = tavily_client_for();
        let out = search(&config, &client, "a2a protocol").await.unwrap();
        assert_eq!(out, "No results found for 'a2a protocol'.");
        server.verify().await;
    }

    #[tokio::test]
    async fn search_maps_http_error() {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path("/search"))
            .respond_with(ResponseTemplate::new(500))
            // reqwest does not auto-retry: exactly one request must have flown.
            .expect(1)
            .mount(&server)
            .await;

        let config = TavilyConfig {
            base_url: server.uri(),
            api_key: "test-key".to_string(),
        };
        let client = tavily_client_for();
        let err = search(&config, &client, "a2a protocol").await.unwrap_err();
        assert!(
            matches!(err, TavilyError::Status(500)),
            "expected Status(500), got: {err:?}"
        );
        server.verify().await;
    }
}
