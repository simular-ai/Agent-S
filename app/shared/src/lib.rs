pub mod quotas;
pub mod events;
pub mod group_chat;
pub mod tasks;
pub mod memory;

use serde::{Deserialize, Serialize};

#[derive(Debug, Serialize, Deserialize)]
#[serde(tag = "action", content = "payload")]
pub enum CoreRequest {
    NormalizeQuota(quotas::QuotaRequest),
    NormalizeEvent(events::EventRequest),
    RouteGroupMessage(group_chat::RouteRequest),
    ProcessTaskState(tasks::TaskStateRequest),
    QueryMemory(memory::MemoryQueryRequest),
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
    }
}
