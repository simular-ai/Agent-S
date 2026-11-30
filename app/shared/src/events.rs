use serde::{Deserialize, Serialize};

#[derive(Debug, Serialize, Deserialize)]
pub struct EventRequest {
    pub harness: String,
    pub raw_event: serde_json::Value,
}

#[derive(Debug, Serialize, Deserialize, PartialEq)]
#[serde(tag = "type", content = "payload")]
pub enum NormalizedEvent {
    TextDelta { text: String },
    ToolCall { id: String, name: String, arguments: serde_json::Value },
    ApprovalRequired { request_id: String, description: String },
    Error { message: String },
    Completed { exit_code: i32 },
}

pub fn normalize(req: EventRequest) -> Result<NormalizedEvent, String> {
    if let Some(text) = req.raw_event.get("delta").and_then(|v| v.as_str()) {
        return Ok(NormalizedEvent::TextDelta { text: text.to_string() });
    }
    if let Some(tool) = req.raw_event.get("tool_call") {
        let id = tool.get("id").and_then(|v| v.as_str()).unwrap_or("").to_string();
        let name = tool.get("name").and_then(|v| v.as_str()).unwrap_or("").to_string();
        let args = tool.get("arguments").cloned().unwrap_or(serde_json::Value::Null);
        return Ok(NormalizedEvent::ToolCall { id, name, arguments: args });
    }
    if let Some(err) = req.raw_event.get("error").and_then(|v| v.as_str()) {
        return Ok(NormalizedEvent::Error { message: err.to_string() });
    }
    Ok(NormalizedEvent::Completed { exit_code: 0 })
}
