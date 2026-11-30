use std::sync::Arc;

use a2a::*;
use a2a_server::{
    DefaultRequestHandler, InMemoryTaskStore,
    agent_card::{StaticAgentCard, agent_card_router},
    jsonrpc::jsonrpc_router,
    rest::rest_router,
};

use crate::agent::ResearcherAgent;

/// Where the researcher agent listens by default; override with `AGENT_BIND_ADDR`.
pub const DEFAULT_BIND_ADDR: &str = "127.0.0.1:8002";

/// The agent card: who this agent is, what it can do, and where to reach it.
/// Served at `/.well-known/agent-card.json` so clients can discover it.
pub fn agent_card(base_url: &str) -> AgentCard {
    AgentCard {
        name: "Researcher".to_string(),
        description: "Searches the web with Tavily and returns the top results.".to_string(),
        version: "0.1.0".to_string(),
        provider: None,
        capabilities: AgentCapabilities {
            streaming: Some(false),
            push_notifications: Some(false),
            extensions: None,
            extended_agent_card: None,
        },
        skills: vec![AgentSkill {
            id: "search".to_string(),
            name: "Search".to_string(),
            description: "Searches the web for the query in the message.".to_string(),
            tags: vec!["search".to_string()],
            examples: Some(vec!["What's new with the A2A protocol?".to_string()]),
            input_modes: None,
            output_modes: None,
            security_requirements: None,
        }],
        default_input_modes: vec!["text/plain".to_string()],
        default_output_modes: vec!["text/plain".to_string()],
        supported_interfaces: vec![
            AgentInterface::new(format!("{base_url}/jsonrpc"), TRANSPORT_PROTOCOL_JSONRPC),
            AgentInterface::new(format!("{base_url}/rest"), TRANSPORT_PROTOCOL_HTTP_JSON),
        ],
        security_schemes: None,
        security_requirements: None,
        documentation_url: None,
        icon_url: None,
        signatures: None,
    }
}

/// The agent's full HTTP surface: the JSON-RPC and REST bindings, plus the
/// agent card under `/.well-known/agent-card.json`.
pub fn router(agent: ResearcherAgent, card: AgentCard) -> axum::Router {
    let handler = Arc::new(DefaultRequestHandler::new(agent, InMemoryTaskStore::new()));
    let card = Arc::new(StaticAgentCard::new(card));
    axum::Router::new()
        .nest("/jsonrpc", jsonrpc_router(handler.clone()))
        .nest("/rest", rest_router(handler))
        .merge(agent_card_router(card))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn agent_card_points_interfaces_at_base_and_disables_streaming() {
        let card = agent_card("http://127.0.0.1:8002");
        // Pin the port row of the researcher's substitution table.
        assert_eq!(DEFAULT_BIND_ADDR, "127.0.0.1:8002");
        assert_eq!(card.name, "Researcher");
        assert_eq!(card.version, "0.1.0");
        assert_eq!(card.capabilities.streaming, Some(false));
        assert_eq!(card.capabilities.push_notifications, Some(false));
        assert_eq!(
            card.supported_interfaces[0].url,
            "http://127.0.0.1:8002/jsonrpc"
        );
        assert_eq!(
            card.supported_interfaces[1].url,
            "http://127.0.0.1:8002/rest"
        );
        assert_eq!(
            card.supported_interfaces[0].protocol_binding,
            TRANSPORT_PROTOCOL_JSONRPC
        );
        assert_eq!(
            card.supported_interfaces[1].protocol_binding,
            TRANSPORT_PROTOCOL_HTTP_JSON
        );
        // Pin the identity copy the card serves.
        assert_eq!(
            card.description,
            "Searches the web with Tavily and returns the top results."
        );
        assert_eq!(card.skills.len(), 1);
        let skill = &card.skills[0];
        assert_eq!(skill.id, "search");
        assert_eq!(skill.name, "Search");
        assert_eq!(
            skill.description,
            "Searches the web for the query in the message."
        );
        assert_eq!(skill.tags, vec!["search".to_string()]);
        assert_eq!(
            skill.examples,
            Some(vec!["What's new with the A2A protocol?".to_string()])
        );
        assert_eq!(card.default_input_modes, vec!["text/plain".to_string()]);
        assert_eq!(card.default_output_modes, vec!["text/plain".to_string()]);
    }
}
