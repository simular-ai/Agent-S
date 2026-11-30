//! Which harnesses an agent can use on each computer. Shared by the macOS and Windows apps so the
//! choices stay the same on both.

use serde::{Deserialize, Serialize};

/// The agent program that runs a turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Harness {
    ClaudeCode,
    Codex,
    #[serde(rename = "deepseek")]
    DeepSeek,
    Sai,
}

/// Where the agent does its work.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Computer {
    /// A computer on the user's Sai account.
    Sai,
    /// The app's local sandbox (the VM on macOS, the Private computer on Windows).
    Sandbox,
    /// The user's own computer (This Mac / This PC).
    ThisComputer,
    /// The user's Simular Box.
    Box,
}

/// How the Sai harness reaches its model and tools.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SaiRuntime {
    /// Sai's own agent on a Sai computer, through the Sai API.
    Api,
    /// The Sai SDK in the app, driving the selected computer's tools.
    Sdk,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct HarnessRequest {
    pub computer: Computer,
}

#[derive(Debug, Serialize, Deserialize, PartialEq)]
pub struct HarnessChoices {
    /// In display order; the first is the default.
    pub harnesses: Vec<Harness>,
    /// How Sai runs on this computer; none where Sai isn't offered.
    pub sai_runtime: Option<SaiRuntime>,
    /// The approval mode before the person picks one, as on macOS: the sandbox runs without asking; This
    /// PC asks before each action, and Box and Sai before a task starts.
    pub auto_approves_by_default: bool,
    /// Whether the chat can attach files and images here (as on macOS: not Box), and one file's limit.
    pub accepts_attachments: bool,
    pub max_attachment_bytes: u64,
}

const EVERY_HARNESS: [Harness; 4] = [Harness::ClaudeCode, Harness::Codex, Harness::DeepSeek, Harness::Sai];
/// Box: Sai is left out by decision; the others drive the Box through its tools.
const BOX_HARNESSES: [Harness; 3] = [Harness::ClaudeCode, Harness::Codex, Harness::DeepSeek];

pub fn allowed(computer: Computer) -> HarnessChoices {
    match computer {
        Computer::Sai => HarnessChoices {
            harnesses: vec![Harness::Sai],
            sai_runtime: Some(SaiRuntime::Api),
            auto_approves_by_default: false,
            accepts_attachments: true,
            max_attachment_bytes: crate::attachments::MAX_FILE_BYTES,
        },
        Computer::Sandbox | Computer::ThisComputer => HarnessChoices {
            harnesses: EVERY_HARNESS.to_vec(),
            sai_runtime: Some(SaiRuntime::Sdk),
            auto_approves_by_default: computer == Computer::Sandbox,
            accepts_attachments: true,
            max_attachment_bytes: crate::attachments::MAX_FILE_BYTES,
        },
        Computer::Box => HarnessChoices {
            harnesses: BOX_HARNESSES.to_vec(),
            sai_runtime: None,
            auto_approves_by_default: false,
            accepts_attachments: false,
            max_attachment_bytes: 0,
        },
    }
}

pub fn choices(req: HarnessRequest) -> Result<HarnessChoices, String> {
    Ok(allowed(req.computer))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sai_computer_runs_only_sai_through_the_api() {
        let c = allowed(Computer::Sai);
        assert_eq!(c.harnesses, vec![Harness::Sai]);
        assert_eq!(c.sai_runtime, Some(SaiRuntime::Api));
    }

    #[test]
    fn sandbox_and_this_computer_offer_all_four_with_the_sdk() {
        for computer in [Computer::Sandbox, Computer::ThisComputer] {
            let c = allowed(computer);
            assert_eq!(c.harnesses, EVERY_HARNESS.to_vec(), "{computer:?}");
            assert_eq!(c.sai_runtime, Some(SaiRuntime::Sdk), "{computer:?}");
        }
    }

    #[test]
    fn only_the_sandbox_auto_approves_by_default() {
        for computer in [Computer::Sai, Computer::Sandbox, Computer::ThisComputer, Computer::Box] {
            assert_eq!(allowed(computer).auto_approves_by_default, computer == Computer::Sandbox, "{computer:?}");
        }
    }

    #[test]
    fn every_computer_but_box_takes_attachments() {
        for computer in [Computer::Sai, Computer::Sandbox, Computer::ThisComputer, Computer::Box] {
            let c = allowed(computer);
            assert_eq!(c.accepts_attachments, computer != Computer::Box, "{computer:?}");
            assert_eq!(c.max_attachment_bytes, if computer == Computer::Box { 0 } else { 25_000_000 }, "{computer:?}");
        }
    }

    #[test]
    fn box_offers_every_harness_but_sai() {
        let c = allowed(Computer::Box);
        assert_eq!(c.harnesses, vec![Harness::ClaudeCode, Harness::Codex, Harness::DeepSeek]);
        assert_eq!(c.sai_runtime, None);
    }

    #[test]
    fn names_match_the_apps() {
        let json = serde_json::to_string(&EVERY_HARNESS).unwrap();
        assert_eq!(json, r#"["claude-code","codex","deepseek","sai"]"#);
        let box_request: HarnessRequest = serde_json::from_str(r#"{"computer":"box"}"#).unwrap();
        assert_eq!(box_request.computer, Computer::Box);
        let this_pc: HarnessRequest = serde_json::from_str(r#"{"computer":"this-computer"}"#).unwrap();
        assert_eq!(this_pc.computer, Computer::ThisComputer);
    }

    #[test]
    fn request_round_trips_through_the_core() {
        let req: crate::CoreRequest =
            serde_json::from_str(r#"{"action":"HarnessChoices","payload":{"computer":"box"}}"#).unwrap();
        let resp = serde_json::to_value(crate::handle_request(req)).unwrap();
        assert_eq!(resp["status"], "Ok");
        assert_eq!(resp["data"]["harnesses"][1], "codex");
        assert!(resp["data"]["sai_runtime"].is_null());
    }
}
