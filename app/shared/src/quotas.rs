use serde::{Deserialize, Serialize};

#[derive(Debug, Serialize, Deserialize)]
pub struct QuotaRequest {
    pub provider: String,
    pub raw_data: serde_json::Value,
}

#[derive(Debug, Serialize, Deserialize, PartialEq)]
pub struct NormalizedQuota {
    pub percent_left: u32,
    pub reset_time: Option<String>,
    pub label: String,
    pub is_shared: bool,
}

pub fn normalize(req: QuotaRequest) -> Result<NormalizedQuota, String> {
    match req.provider.to_lowercase().as_str() {
        "codex" => {
            let pct = req.raw_data.get("percent_left")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as u32;
            let reset = req.raw_data.get("reset_time")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string());
            Ok(NormalizedQuota {
                percent_left: pct,
                reset_time: reset,
                label: format!("Weekly limit · {}% left", pct),
                is_shared: req.raw_data.get("is_shared").and_then(|v| v.as_bool()).unwrap_or(false),
            })
        }
        "claude" | "claude_code" => {
            let pct = req.raw_data.get("weekly_remaining_percent")
                .and_then(|v| v.as_u64())
                .unwrap_or(0) as u32;
            let reset = req.raw_data.get("reset_time")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string());
            Ok(NormalizedQuota {
                percent_left: pct,
                reset_time: reset,
                label: format!("Weekly limit · {}% left", pct),
                is_shared: req.raw_data.get("is_shared").and_then(|v| v.as_bool()).unwrap_or(false),
            })
        }
        _ => Err(format!("Unsupported quota provider: {}", req.provider)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_normalize_codex() {
        let req = QuotaRequest {
            provider: "codex".to_string(),
            raw_data: json!({ "percent_left": 42, "reset_time": "2026-12-05T00:00:00Z" }),
        };
        let res = normalize(req).unwrap();
        assert_eq!(res.percent_left, 42);
        assert_eq!(res.label, "Weekly limit · 42% left");
    }
}
