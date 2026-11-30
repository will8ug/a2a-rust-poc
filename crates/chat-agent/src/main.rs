use std::time::Duration;

/// Usage text, shared by the no-args, extra-args, and --help paths.
const USAGE: &str = "usage: client <prompt>";

/// Where the client finds each agent: `WRITER_AGENT_URL` / `EDITOR_AGENT_URL`
/// override the defaults the two agents listen on.
fn agent_urls(lookup: impl Fn(&str) -> Option<String>) -> (String, String) {
    // A blank value is as good as an unset one: fall back to the default
    // instead of resolving against an empty URL.
    let lookup = |k: &str| lookup(k).filter(|v| !v.trim().is_empty());
    let writer = lookup("WRITER_AGENT_URL").unwrap_or_else(|| "http://127.0.0.1:8001".to_string());
    let editor = lookup("EDITOR_AGENT_URL").unwrap_or_else(|| "http://127.0.0.1:8002".to_string());
    (writer, editor)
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

/// The CLI's output: the writer's draft, then the editor's final text.
fn format_flow(out: &chat_agent::FlowOutput) -> String {
    format!(
        "=== Draft (Writer) ===\n{}\n\n=== Final (Editor) ===\n{}\n",
        out.draft, out.final_text
    )
}

#[tokio::main]
async fn main() {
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

    let (writer_url, editor_url) = agent_urls(|k| std::env::var(k).ok());

    // No layer in the stack sets its own timeout; bound the whole flow so a
    // stuck hop fails visibly instead of hanging the CLI.
    let flow = tokio::time::timeout(
        Duration::from_secs(120),
        run_flow(&writer_url, &editor_url, &prompt),
    );
    match flow.await {
        Ok(Ok(out)) => print!("{}", format_flow(&out)),
        Ok(Err(e)) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
        Err(_) => {
            eprintln!("error: timed out after 120s waiting for the agents");
            std::process::exit(1);
        }
    }
}

use chat_agent::run_flow;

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
        let (writer, editor) = agent_urls(lookup(&[]));
        assert_eq!(writer, "http://127.0.0.1:8001");
        assert_eq!(editor, "http://127.0.0.1:8002");

        // Both overridden.
        let (writer, editor) = agent_urls(lookup(&[
            ("WRITER_AGENT_URL", "http://10.0.0.5:9001"),
            ("EDITOR_AGENT_URL", "http://10.0.0.6:9002"),
        ]));
        assert_eq!(writer, "http://10.0.0.5:9001");
        assert_eq!(editor, "http://10.0.0.6:9002");

        // Only one overridden: the other keeps its default.
        let (writer, editor) = agent_urls(lookup(&[("EDITOR_AGENT_URL", "http://x:1")]));
        assert_eq!(writer, "http://127.0.0.1:8001");
        assert_eq!(editor, "http://x:1");

        // A blank override falls back to the default, not to an empty URL.
        let (writer, editor) = agent_urls(lookup(&[("WRITER_AGENT_URL", "  ")]));
        assert_eq!(writer, "http://127.0.0.1:8001");
        assert_eq!(editor, "http://127.0.0.1:8002");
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
    fn format_flow_labels_blocks_in_order() {
        let out = chat_agent::FlowOutput {
            draft: "D".to_string(),
            final_text: "F".to_string(),
        };
        assert_eq!(
            format_flow(&out),
            "=== Draft (Writer) ===\nD\n\n=== Final (Editor) ===\nF\n"
        );
    }
}
