//! The Sai runtime's process contract (sai-runtime `run`): its stdout events and what each exit code asks the
//! supervising app to do. https://platform.simular.ai/documentation/organisations/runtime

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "event", rename_all = "snake_case")]
pub enum RuntimeEvent {
    Enrolled { machine_id: String },
    /// The dispatcher stream is open: Sai can send this computer work.
    Ready { machine_id: String },
    /// The stream has been down for 30 s; the runtime reconnects by itself.
    Disconnected,
    /// A run is driving the mouse and keyboard.
    Busy,
    Idle,
    /// macOS only.
    PermissionsMissing { missing: Vec<String> },
    /// Not JSON, or a type this app doesn't know (a later runtime may add some): ignored.
    Ignored,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct EventRequest {
    pub line: String,
}

fn machine_id(v: &Value) -> Option<String> {
    v.get("machineId").and_then(Value::as_str).filter(|s| !s.is_empty()).map(str::to_owned)
}

pub fn event(req: EventRequest) -> Result<RuntimeEvent, String> {
    let Ok(v) = serde_json::from_str::<Value>(req.line.trim()) else { return Ok(RuntimeEvent::Ignored) };
    Ok(match v.get("type").and_then(Value::as_str) {
        Some("enrolled") => machine_id(&v).map_or(RuntimeEvent::Ignored, |m| RuntimeEvent::Enrolled { machine_id: m }),
        Some("ready") => machine_id(&v).map_or(RuntimeEvent::Ignored, |m| RuntimeEvent::Ready { machine_id: m }),
        Some("disconnected") => RuntimeEvent::Disconnected,
        Some("busy") => RuntimeEvent::Busy,
        Some("idle") => RuntimeEvent::Idle,
        Some("permissions_missing") => RuntimeEvent::PermissionsMissing {
            missing: v.get("missing").and_then(Value::as_array).map_or_else(Vec::new, |a| {
                a.iter().filter_map(Value::as_str).map(str::to_owned).collect()
            }),
        },
        _ => RuntimeEvent::Ignored,
    })
}

/// What the app does when the runtime exits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "action", rename_all = "snake_case")]
pub enum ExitAction {
    /// Stopped on request (0), or already running for this user (14): keep the running one.
    Nothing,
    /// No credential and no usable enrollment code (10): get a new code, run again with --enroll.
    Enroll,
    /// The machine was revoked (11): stop; re-enroll only if the person asks.
    Stop { reason: String },
    /// Start again after `delay_ms`: 0 for a self-restart (15), backoff after a crash.
    Restart { delay_ms: u64 },
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ExitRequest {
    pub code: i32,
    /// Crashes in a row before this one (0 for the first).
    #[serde(default)]
    pub crashes: u32,
}

pub const MAX_BACKOFF_MS: u64 = 60_000;

pub fn exit(req: ExitRequest) -> Result<ExitAction, String> {
    Ok(match req.code {
        0 | 14 => ExitAction::Nothing,
        10 => ExitAction::Enroll,
        11 => ExitAction::Stop { reason: "This computer was removed from Sai.".into() },
        12 => ExitAction::Stop { reason: "This Sai runtime is too old for Sai. Update Agent S.".into() },
        13 => ExitAction::Stop { reason: "The Sai account for this computer is disabled. Try again later.".into() },
        15 => ExitAction::Restart { delay_ms: 0 },
        _ => ExitAction::Restart { delay_ms: (1_000u64 << req.crashes.min(6)).min(MAX_BACKOFF_MS) },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(line: &str) -> RuntimeEvent {
        event(EventRequest { line: line.into() }).unwrap()
    }

    fn ex(code: i32, crashes: u32) -> ExitAction {
        exit(ExitRequest { code, crashes }).unwrap()
    }

    #[test]
    fn events_follow_the_contract() {
        assert_eq!(ev(r#"{"type":"enrolled","machineId":"tm_1"}"#), RuntimeEvent::Enrolled { machine_id: "tm_1".into() });
        assert_eq!(ev(r#"{"type":"ready","machineId":"tm_1"}"#), RuntimeEvent::Ready { machine_id: "tm_1".into() });
        assert_eq!(ev(r#"{"type":"disconnected"}"#), RuntimeEvent::Disconnected);
        assert_eq!(ev(r#"{"type":"busy"}"#), RuntimeEvent::Busy);
        assert_eq!(ev(r#" {"type":"idle"} "#), RuntimeEvent::Idle);
        assert_eq!(
            ev(r#"{"type":"permissions_missing","missing":["accessibility",1]}"#),
            RuntimeEvent::PermissionsMissing { missing: vec!["accessibility".into()] }
        );
    }

    #[test]
    fn unknown_or_broken_lines_are_ignored() {
        for line in ["", "log line", "[]", r#"{"type":"future"}"#, r#"{"type":"ready"}"#, r#"{"type":"ready","machineId":""}"#] {
            assert_eq!(ev(line), RuntimeEvent::Ignored, "{line}");
        }
    }

    #[test]
    fn exit_codes_follow_the_contract() {
        assert_eq!(ex(0, 3), ExitAction::Nothing);
        assert_eq!(ex(14, 0), ExitAction::Nothing);
        assert_eq!(ex(10, 0), ExitAction::Enroll);
        for code in [11, 12, 13] {
            assert!(matches!(ex(code, 0), ExitAction::Stop { .. }), "{code}");
        }
        assert_eq!(ex(15, 5), ExitAction::Restart { delay_ms: 0 });
    }

    #[test]
    fn crashes_back_off_up_to_a_minute() {
        assert_eq!(ex(1, 0), ExitAction::Restart { delay_ms: 1_000 });
        assert_eq!(ex(-1, 2), ExitAction::Restart { delay_ms: 4_000 });
        assert_eq!(ex(139, 40), ExitAction::Restart { delay_ms: MAX_BACKOFF_MS });
    }

    #[test]
    fn requests_round_trip_through_the_core() {
        let req: crate::CoreRequest =
            serde_json::from_str(r#"{"action":"SaiRuntimeExit","payload":{"code":10}}"#).unwrap();
        assert_eq!(serde_json::to_value(crate::handle_request(req)).unwrap()["data"]["action"], "enroll");
        let req: crate::CoreRequest = serde_json::from_str(
            r#"{"action":"SaiRuntimeEvent","payload":{"line":"{\"type\":\"ready\",\"machineId\":\"tm_9\"}"}}"#,
        )
        .unwrap();
        let data = serde_json::to_value(crate::handle_request(req)).unwrap()["data"].clone();
        assert_eq!((data["event"].as_str(), data["machine_id"].as_str()), (Some("ready"), Some("tm_9")));
    }
}
