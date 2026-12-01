use std::time::Duration;

use chat_agent::chat::answer;
use chat_agent::llm::{LlmConfig, client_for};

/// Usage text, shared by the no-args, extra-args, and --help paths.
const USAGE: &str = "usage: chat-agent <prompt>";

/// Where the client finds each agent: `WRITER_AGENT_URL` / `RESEARCHER_AGENT_URL`
/// override the defaults the two agents listen on.
fn agent_urls(lookup: impl Fn(&str) -> Option<String>) -> (String, String) {
    // A blank value is as good as an unset one: fall back to the default
    // instead of resolving against an empty URL.
    let lookup = |k: &str| lookup(k).filter(|v| !v.trim().is_empty());
    let writer = lookup("WRITER_AGENT_URL").unwrap_or_else(|| "http://127.0.0.1:8001".to_string());
    let researcher =
        lookup("RESEARCHER_AGENT_URL").unwrap_or_else(|| "http://127.0.0.1:8002".to_string());
    (writer, researcher)
}

/// The prompt from CLI args: exactly one argument. `--help`/`-h` prints
/// usage on stdout; missing or extra args are usage errors — extra args
/// must never be silently truncated.
enum PromptArg {
    Prompt(String),
    Help,
    UsageError,
}

fn parse_prompt(args: &[String]) -> PromptArg {
    match args {
        [] | [_, _, ..] => PromptArg::UsageError,
        [one] if one == "--help" || one == "-h" => PromptArg::Help,
        [one] => PromptArg::Prompt(one.clone()),
    }
}

/// The CLI's output: the chat agent's final answer.
fn format_chat(answer: &str) -> String {
    format!("=== Chat ===\n{answer}\n")
}

#[tokio::main]
async fn main() {
    dotenvy::dotenv().ok();
    
    let args: Vec<String> = std::env::args().skip(1).collect();
    let prompt = match parse_prompt(&args) {
        PromptArg::Help => {
            println!("{USAGE}");
            std::process::exit(0);
        }
        PromptArg::UsageError => {
            eprintln!("{USAGE}");
            std::process::exit(2);
        }
        PromptArg::Prompt(prompt) => prompt,
    };

    // The three `LLM_*` vars configure this crate's own LLM — the model
    // that answers directly and decides when to route to a tool.
    let cfg = match LlmConfig::from_lookup(|k| std::env::var(k).ok()) {
        Ok(cfg) => cfg,
        Err(msg) => {
            eprintln!("{msg}");
            std::process::exit(1);
        }
    };
    // The likeliest live-run misconfiguration is a wrong base URL or model;
    // echo the resolved config (key redacted) so it is visible.
    println!("LLM: {cfg:?}");

    let (writer_url, researcher_url) = agent_urls(|k| std::env::var(k).ok());
    let llm = client_for(&cfg.base_url, &cfg.api_key);

    // No layer in the stack sets its own timeout; bound the whole turn so a
    // stuck hop fails visibly instead of hanging the CLI. 300s: one turn may
    // span several model calls plus agent round trips.
    let turn = tokio::time::timeout(
        Duration::from_secs(300),
        answer(&llm, &cfg.model, &writer_url, &researcher_url, &prompt),
    );
    match turn.await {
        Ok(Ok(text)) => print!("{}", format_chat(&text)),
        Ok(Err(e)) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
        Err(_) => {
            eprintln!("error: timed out after 300s waiting for the agents");
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn lookup(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> + use<> {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        move |k| map.get(k).cloned()
    }

    #[test]
    fn agent_urls_default_and_override() {
        // No env set: both defaults.
        let (writer, researcher) = agent_urls(lookup(&[]));
        assert_eq!(writer, "http://127.0.0.1:8001");
        assert_eq!(researcher, "http://127.0.0.1:8002");

        // Both overridden.
        let (writer, researcher) = agent_urls(lookup(&[
            ("WRITER_AGENT_URL", "http://10.0.0.5:9001"),
            ("RESEARCHER_AGENT_URL", "http://10.0.0.6:9002"),
        ]));
        assert_eq!(writer, "http://10.0.0.5:9001");
        assert_eq!(researcher, "http://10.0.0.6:9002");

        // Only one overridden: the other keeps its default.
        let (writer, researcher) = agent_urls(lookup(&[("RESEARCHER_AGENT_URL", "http://x:1")]));
        assert_eq!(writer, "http://127.0.0.1:8001");
        assert_eq!(researcher, "http://x:1");

        // A blank override falls back to the default, not to an empty URL.
        let (writer, researcher) = agent_urls(lookup(&[("WRITER_AGENT_URL", "  ")]));
        assert_eq!(writer, "http://127.0.0.1:8001");
        assert_eq!(researcher, "http://127.0.0.1:8002");
    }

    #[test]
    fn parse_prompt_requires_exactly_one_arg() {
        // No args: usage error.
        assert!(matches!(parse_prompt(&[]), PromptArg::UsageError));
        // Extra args: usage error — never silently truncate a prompt.
        assert!(matches!(
            parse_prompt(&["a".to_string(), "b".to_string()]),
            PromptArg::UsageError
        ));
        // Exactly one arg: the prompt.
        assert!(matches!(
            parse_prompt(&["a".to_string()]),
            PromptArg::Prompt(p) if p == "a"
        ));
    }

    #[test]
    fn parse_prompt_help_flags() {
        assert!(matches!(
            parse_prompt(&["--help".to_string()]),
            PromptArg::Help
        ));
        assert!(matches!(parse_prompt(&["-h".to_string()]), PromptArg::Help));
        // --help plus anything else is still a usage error.
        assert!(matches!(
            parse_prompt(&["--help".to_string(), "extra".to_string()]),
            PromptArg::UsageError
        ));
    }

    #[test]
    fn format_chat_labels_block() {
        assert_eq!(format_chat("A"), "=== Chat ===\nA\n");
    }
}
