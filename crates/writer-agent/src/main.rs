use writer_agent::{
    agent::WriterAgent,
    llm::{LlmConfig, client_for},
    server::{DEFAULT_BIND_ADDR, agent_card, router},
};

#[tokio::main]
async fn main() {
    dotenvy::dotenv().ok();

    // The three `LLM_*` vars are the only required runtime input; nothing
    // here reads `OPENAI_*`.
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

    let bind = std::env::var("AGENT_BIND_ADDR").unwrap_or_else(|_| DEFAULT_BIND_ADDR.to_string());
    let base_url = format!("http://{bind}");

    let listener = match tokio::net::TcpListener::bind(&bind).await {
        Ok(listener) => listener,
        Err(e) => {
            eprintln!("failed to bind {bind}: {e}");
            std::process::exit(1);
        }
    };
    // Printed after a successful bind so a failed bind never reads as success.
    println!("Writer agent listening on {base_url}");

    let agent = WriterAgent::new(client_for(&cfg.base_url, &cfg.api_key), cfg.model);
    let app = router(agent, agent_card(&base_url));

    if let Err(e) = axum::serve(listener, app).await {
        eprintln!("server error: {e}");
        std::process::exit(1);
    }
}
