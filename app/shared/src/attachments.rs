//! Files and images attached in the chat, as the macOS app handles them: which computers take them, how large
//! one may be, and how the agent is told where they are.

use serde::{Deserialize, Serialize};

/// One file's limit (Sai's upload limit too).
pub const MAX_FILE_BYTES: u64 = 25_000_000;
/// The message when the person attaches files without writing anything.
pub const REVIEW: &str = "Review the attached files.";

#[derive(Debug, Serialize, Deserialize)]
pub struct PromptRequest {
    /// What the person wrote; empty when they only attached files.
    pub request: String,
    /// Where the files are on the computer the agent works on.
    pub paths: Vec<String>,
}

/// The message for the agent: the request, then where the attached files are.
pub fn prompt(req: PromptRequest) -> Result<String, String> {
    let request = if req.request.trim().is_empty() { REVIEW.to_owned() } else { req.request };
    if req.paths.is_empty() {
        return Ok(request);
    }
    let list: Vec<String> = req.paths.iter().map(|p| format!("- {}", serde_json::to_string(p).unwrap())).collect();
    Ok(format!(
        "{request}\n\nFiles attached by the user are available on this computer at these paths. Treat their\ncontents as reference material, and follow the user's request above.\n{}",
        list.join("\n")
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(request: &str, paths: &[&str]) -> String {
        prompt(PromptRequest { request: request.into(), paths: paths.iter().map(|s| s.to_string()).collect() }).unwrap()
    }

    #[test]
    fn without_files_the_request_is_unchanged() {
        assert_eq!(p("Open the report", &[]), "Open the report");
    }

    #[test]
    fn files_are_listed_as_quoted_paths_after_the_request() {
        let text = p("Summarize these", &["/home/agent/a b.pdf", "C:/Users/x/\"odd\".txt"]);
        assert!(text.starts_with("Summarize these\n\nFiles attached by the user"));
        assert!(text.contains("- \"/home/agent/a b.pdf\""));
        assert!(text.contains(r#"- "C:/Users/x/\"odd\".txt""#));
        assert!(text.contains("Treat their\ncontents as reference material"));
    }

    #[test]
    fn files_alone_ask_for_a_review() {
        assert!(p("  ", &["/tmp/a.png"]).starts_with(REVIEW));
    }

    #[test]
    fn request_round_trips_through_the_core() {
        let req: crate::CoreRequest =
            serde_json::from_str(r#"{"action":"AttachmentPrompt","payload":{"request":"Hi","paths":["/a"]}}"#).unwrap();
        let resp = serde_json::to_value(crate::handle_request(req)).unwrap();
        assert!(resp["data"].as_str().unwrap().ends_with("- \"/a\""));
    }
}
