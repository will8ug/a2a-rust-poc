use std::sync::Arc;

use a2a::*;
use a2a_server::{
    DefaultRequestHandler, InMemoryTaskStore,
    agent_card::{StaticAgentCard, agent_card_router},
    jsonrpc::jsonrpc_router,
    rest::rest_router,
};

use crate::agent::WriterAgent;

/// Where the writer agent listens by default; override with `AGENT_BIND_ADDR`.
pub const DEFAULT_BIND_ADDR: &str = "127.0.0.1:8001";

/// The agent card: who this agent is, what it can do, and where to reach it.
/// Served at `/.well-known/agent-card.json` so clients can discover it.
pub fn agent_card(base_url: &str) -> AgentCard {
    AgentCard {
        name: "Writer".to_string(),
        description: "Drafts a short written piece from your prompt.".to_string(),
        version: "0.1.0".to_string(),
        provider: None,
        capabilities: AgentCapabilities {
            streaming: Some(false),
            push_notifications: Some(false),
            extensions: None,
            extended_agent_card: None,
        },
        skills: vec![AgentSkill {
            id: "write".to_string(),
            name: "Write".to_string(),
            description: "Drafts the short piece asked for by the message.".to_string(),
            tags: vec!["writing".to_string()],
            examples: Some(vec!["A haiku about the sea.".to_string()]),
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
pub fn router(agent: WriterAgent, card: AgentCard) -> axum::Router {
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
        let card = agent_card("http://127.0.0.1:8001");
        // Pin the port row of the writer/editor substitution table.
        assert_eq!(DEFAULT_BIND_ADDR, "127.0.0.1:8001");
        assert_eq!(card.name, "Writer");
        assert_eq!(card.version, "0.1.0");
        assert_eq!(card.capabilities.streaming, Some(false));
        assert_eq!(card.capabilities.push_notifications, Some(false));
        assert_eq!(
            card.supported_interfaces[0].url,
            "http://127.0.0.1:8001/jsonrpc"
        );
        assert_eq!(
            card.supported_interfaces[1].url,
            "http://127.0.0.1:8001/rest"
        );
        assert_eq!(
            card.supported_interfaces[0].protocol_binding,
            TRANSPORT_PROTOCOL_JSONRPC
        );
        assert_eq!(
            card.supported_interfaces[1].protocol_binding,
            TRANSPORT_PROTOCOL_HTTP_JSON
        );
        // Pin the fields the editor mirror's substitution table swaps.
        assert_eq!(
            card.description,
            "Drafts a short written piece from your prompt."
        );
        assert_eq!(card.skills.len(), 1);
        let skill = &card.skills[0];
        assert_eq!(skill.id, "write");
        assert_eq!(skill.name, "Write");
        assert_eq!(
            skill.description,
            "Drafts the short piece asked for by the message."
        );
        assert_eq!(skill.tags, vec!["writing".to_string()]);
        assert_eq!(
            skill.examples,
            Some(vec!["A haiku about the sea.".to_string()])
        );
        assert_eq!(card.default_input_modes, vec!["text/plain".to_string()]);
        assert_eq!(card.default_output_modes, vec!["text/plain".to_string()]);
    }
}
