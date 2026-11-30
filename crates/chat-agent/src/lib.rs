pub mod chat;
pub mod llm;

use a2a::*;
use a2a_client::A2AClientFactory;
use a2a_client::agent_card::AgentCardResolver;

/// The hub flow's output: the writer's draft and the editor's final text.
#[derive(Debug)]
pub struct FlowOutput {
    pub draft: String,
    pub final_text: String,
}

/// The hub flow: the writer drafts from `prompt`, the editor improves the
/// draft, and both texts come back. Each hop is a real A2A round trip —
/// resolve the agent's card, send one non-streaming message, extract the
/// reply.
pub async fn run_flow(
    writer_url: &str,
    editor_url: &str,
    prompt: &str,
) -> Result<FlowOutput, A2AError> {
    let draft = send_text(writer_url, prompt).await?;
    let final_text = send_text(editor_url, &draft).await?;
    Ok(FlowOutput { draft, final_text })
}

/// Send `text` to the agent at `base_url` and return its reply text.
/// `pub(crate)`: this is the A2A hop behind the chat loop's tools.
pub(crate) async fn send_text(base_url: &str, text: &str) -> Result<String, A2AError> {
    let card = AgentCardResolver::new(None).resolve(base_url).await?;
    let client = A2AClientFactory::builder()
        .build()
        .create_from_card(&card)
        .await?;
    let request = SendMessageRequest {
        message: Message::new(Role::User, vec![Part::text(text)]),
        configuration: None,
        metadata: None,
        tenant: None,
    };
    let response = client.send_message(&request).await?;
    response_text(&response).ok_or_else(|| A2AError::internal("agent returned no text"))
}

/// Extract the agent's reply: the first artifact's parts joined (the shape
/// our agents emit), falling back to the task's status message; a direct
/// `Message` response uses its text.
fn response_text(response: &SendMessageResponse) -> Option<String> {
    match response {
        SendMessageResponse::Task(task) => {
            // A task that did not complete has no answer for us - its
            // status message (e.g. a sanitized "Internal error") must
            // never be rendered as the agent's output.
            if task.status.state != TaskState::Completed {
                return None;
            }
            let text: String = task
                .artifacts
                .iter()
                .flatten()
                .take(1)
                .flat_map(|artifact| &artifact.parts)
                .filter_map(Part::as_text)
                .collect();
            if text.is_empty() {
                task.status
                    .message
                    .as_ref()
                    .and_then(Message::text)
                    .map(str::to_string)
            } else {
                Some(text)
            }
        }
        SendMessageResponse::Message(message) => message.text().map(str::to_string),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn task_with(
        state: TaskState,
        artifacts: Option<Vec<Artifact>>,
        status_message: Option<Message>,
    ) -> Task {
        Task {
            id: "t".into(),
            context_id: "c".into(),
            status: TaskStatus {
                state,
                message: status_message,
                timestamp: None,
            },
            artifacts,
            history: None,
            metadata: None,
        }
    }

    #[test]
    fn response_text_reads_artifacts_and_messages() {
        // Task with an artifact: the first artifact's parts are the answer
        // (the shape our agents emit).
        let task = task_with(
            TaskState::Completed,
            Some(vec![Artifact {
                artifact_id: "response".into(),
                name: None,
                description: None,
                parts: vec![Part::text("draft text")],
                metadata: None,
                extensions: None,
            }]),
            None,
        );
        assert_eq!(
            response_text(&SendMessageResponse::Task(task)),
            Some("draft text".to_string())
        );

        // Task with no artifacts but a status message: the message is the answer.
        let task = task_with(
            TaskState::Completed,
            None,
            Some(Message::new(Role::Agent, vec![Part::text("msg text")])),
        );
        assert_eq!(
            response_text(&SendMessageResponse::Task(task)),
            Some("msg text".to_string())
        );

        // A direct Message response: its text is the answer.
        let message = Message::new(Role::Agent, vec![Part::text("hi")]);
        assert_eq!(
            response_text(&SendMessageResponse::Message(message)),
            Some("hi".to_string())
        );

        // Task whose artifact has no text parts: the status message answers.
        let task = task_with(
            TaskState::Completed,
            Some(vec![Artifact {
                artifact_id: "response".into(),
                name: None,
                description: None,
                parts: vec![Part::data(serde_json::json!({"note": "not text"}))],
                metadata: None,
                extensions: None,
            }]),
            Some(Message::new(Role::Agent, vec![Part::text("msg text")])),
        );
        assert_eq!(
            response_text(&SendMessageResponse::Task(task)),
            Some("msg text".to_string())
        );

        // A Message response with no text parts: no answer at all.
        let message = Message::new(
            Role::Agent,
            vec![Part::data(serde_json::json!({"note": "not text"}))],
        );
        assert_eq!(response_text(&SendMessageResponse::Message(message)), None);

        // A task that did NOT complete: its status message is not an answer —
        // a failed task must never be rendered as success.
        let task = task_with(
            TaskState::Failed,
            None,
            Some(Message::new(
                Role::Agent,
                vec![Part::text("Internal error")],
            )),
        );
        assert_eq!(response_text(&SendMessageResponse::Task(task)), None);
    }
}
