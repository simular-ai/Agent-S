pub mod quotas;
pub mod events;
pub mod group_chat;
pub mod tasks;
pub mod memory;
pub mod harnesses;
pub mod box_tools;
pub mod sai_runtime;
pub mod attachments;

use serde::{Deserialize, Serialize};

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "action", content = "payload")]
pub enum CoreRequest {
    NormalizeQuota(quotas::QuotaRequest),
    NormalizeEvent(events::EventRequest),
    RouteGroupMessage(group_chat::RouteRequest),
    ProcessTaskState(tasks::TaskStateRequest),
    QueryMemory(memory::MemoryQueryRequest),
    HarnessChoices(harnesses::HarnessRequest),
    BoxAgentTools(box_tools::AgentToolsRequest),
    BoxScopeCall(box_tools::ScopeCallRequest),
    SaiRuntimeEvent(sai_runtime::EventRequest),
    SaiRuntimeExit(sai_runtime::ExitRequest),
    AttachmentPrompt(attachments::PromptRequest),
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "status", content = "data")]
pub enum CoreResponse {
    Ok(serde_json::Value),
    Error(String),
}

pub fn handle_request(req: CoreRequest) -> CoreResponse {
    match req {
        CoreRequest::NormalizeQuota(q) => match quotas::normalize(q) {
            Ok(v) => CoreResponse::Ok(serde_json::to_value(v).unwrap()),
            Err(e) => CoreResponse::Error(e),
        },
        CoreRequest::NormalizeEvent(e) => match events::normalize(e) {
            Ok(v) => CoreResponse::Ok(serde_json::to_value(v).unwrap()),
            Err(err) => CoreResponse::Error(err),
        },
        CoreRequest::RouteGroupMessage(r) => match group_chat::route(r) {
            Ok(v) => CoreResponse::Ok(serde_json::to_value(v).unwrap()),
            Err(err) => CoreResponse::Error(err),
        },
        CoreRequest::ProcessTaskState(t) => match tasks::process(t) {
            Ok(v) => CoreResponse::Ok(serde_json::to_value(v).unwrap()),
            Err(err) => CoreResponse::Error(err),
        },
        CoreRequest::QueryMemory(m) => match memory::query(m) {
            Ok(v) => CoreResponse::Ok(serde_json::to_value(v).unwrap()),
            Err(err) => CoreResponse::Error(err),
        },
        CoreRequest::HarnessChoices(h) => match harnesses::choices(h) {
            Ok(v) => CoreResponse::Ok(serde_json::to_value(v).unwrap()),
            Err(err) => CoreResponse::Error(err),
        },
        CoreRequest::BoxAgentTools(b) => match box_tools::agent_tools(b) {
            Ok(v) => CoreResponse::Ok(serde_json::to_value(v).unwrap()),
            Err(err) => CoreResponse::Error(err),
        },
        CoreRequest::BoxScopeCall(c) => match box_tools::scope_call(c) {
            Ok(v) => CoreResponse::Ok(v),
            Err(err) => CoreResponse::Error(err),
        },
        CoreRequest::SaiRuntimeEvent(e) => match sai_runtime::event(e) {
            Ok(v) => CoreResponse::Ok(serde_json::to_value(v).unwrap()),
            Err(err) => CoreResponse::Error(err),
        },
        CoreRequest::SaiRuntimeExit(e) => match sai_runtime::exit(e) {
            Ok(v) => CoreResponse::Ok(serde_json::to_value(v).unwrap()),
            Err(err) => CoreResponse::Error(err),
        },
        CoreRequest::AttachmentPrompt(a) => match attachments::prompt(a) {
            Ok(v) => CoreResponse::Ok(serde_json::Value::String(v)),
            Err(err) => CoreResponse::Error(err),
        },
    }
}
