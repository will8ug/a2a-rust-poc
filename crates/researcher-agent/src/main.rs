use researcher_agent::{
    agent::ResearcherAgent,
    server::{DEFAULT_BIND_ADDR, agent_card, router},
    tavily::{TavilyConfig, tavily_client_for},
};

#[tokio::main]
async fn main() {
    dotenvy::dotenv().ok();

    // `TAVILY_API_KEY` is the only required runtime input; nothing here reads
    // `LLM_*`.
    let config = match TavilyConfig::from_lookup(|k| std::env::var(k).ok()) {
        Ok(config) => config,
        Err(msg) => {
            eprintln!("{msg}");
            std::process::exit(1);
        }
    };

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
    println!("Researcher agent listening on {base_url}");

    let agent = ResearcherAgent::new(config, tavily_client_for());
    let app = router(agent, agent_card(&base_url));

    if let Err(e) = axum::serve(listener, app).await {
        eprintln!("server error: {e}");
        std::process::exit(1);
    }
}
