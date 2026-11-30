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
    pub is_shared: bool,
    pub label: String,
}

pub fn normalize(req: QuotaRequest) -> Result<NormalizedQuota, String> {
    match req.provider.to_lowercase().as_str() {
        "codex" => normalize_codex(&req.raw_data),
        "claude" => normalize_claude(&req.raw_data),
        _ => normalize_fallback(&req.raw_data),
    }
}

fn make_normalized(used_percent: f64, resets_at_raw: f64, is_shared: bool) -> Result<NormalizedQuota, String> {
    if !(0.0..=100.0).contains(&used_percent) || !resets_at_raw.is_finite() || resets_at_raw <= 0.0 {
        return Err("Quota values out of bounds".to_string());
    }
    let remaining = (100.0 - used_percent).round() as u32;
    let label = format!("Weekly limit · {}% left", remaining);
    // Format timestamp preserving fractional seconds if present, matching raw floating-point precision
    let reset_time = Some(if resets_at_raw.fract() == 0.0 {
        format!("{:.0}", resets_at_raw)
    } else {
        format!("{}", resets_at_raw)
    });
    Ok(NormalizedQuota {
        percent_left: remaining,
        reset_time,
        is_shared,
        label,
    })
}

fn normalize_codex(data: &serde_json::Value) -> Result<NormalizedQuota, String> {
    // Both the app-server reply and change notification include the default Codex bucket.
    let buckets = data.get("rateLimitsByLimitId");
    let snapshot = buckets
        .and_then(|b| b.get("codex"))
        .or_else(|| data.get("rateLimits"));

    let snapshot = match snapshot {
        Some(s) => s,
        None => return Err("Missing codex rateLimits snapshot".to_string()),
    };

    let limit_id = snapshot.get("limitId").and_then(|v| v.as_str()).unwrap_or("codex");
    if limit_id != "codex" {
        return Err("Invalid limitId in codex snapshot".to_string());
    }

    for key in &["primary", "secondary"] {
        if let Some(window) = snapshot.get(*key) {
            let duration = window.get("windowDurationMins").and_then(|v| v.as_i64());
            // Codex requires integer usedPercent and resetsAt; reject floating point representations
            let used = window.get("usedPercent").and_then(|v| v.as_i64().map(|i| i as f64));
            let reset = window.get("resetsAt").and_then(|v| v.as_i64().map(|i| i as f64));

            if duration == Some(7 * 24 * 60) {
                if let (Some(used_val), Some(reset_val)) = (used, reset) {
                    return make_normalized(used_val, reset_val, false);
                }
            }
        }
    }

    Err("No weekly codex window found".to_string())
}

fn normalize_claude(data: &serde_json::Value) -> Result<NormalizedQuota, String> {
    let rate_limit_info = if data.get("type").and_then(|v| v.as_str()) == Some("rate_limit_event") {
        data.get("rate_limit_info").unwrap_or(data)
    } else {
        data
    };

    let unified = rate_limit_info.get("unifiedWindows");
    let weekly = unified.and_then(|u| u.get("seven_day"));

    let window = if let Some(w) = weekly {
        Some(w)
    } else if rate_limit_info.get("rateLimitType").and_then(|v| v.as_str()) == Some("seven_day") {
        Some(rate_limit_info)
    } else {
        None
    };

    let window = match window {
        Some(w) => w,
        None => return Err("No weekly window in claude payload".to_string()),
    };

    let util = window.get("utilization").and_then(|v| v.as_f64());
    let reset = window.get("resetsAt").and_then(|v| v.as_f64().or_else(|| v.as_i64().map(|i| i as f64)));

    match (util, reset) {
        (Some(u), Some(r)) => make_normalized(u * 100.0, r, false),
        _ => Err("Invalid or missing utilization/resetsAt in claude payload".to_string()),
    }
}

fn normalize_fallback(data: &serde_json::Value) -> Result<NormalizedQuota, String> {
    if let Some(pct) = data.get("percent_left").and_then(|v| v.as_u64()) {
        let reset = data.get("reset_time").and_then(|v| v.as_str()).map(|s| s.to_string());
        let is_shared = data.get("is_shared").and_then(|v| v.as_bool()).unwrap_or(false);
        Ok(NormalizedQuota {
            percent_left: pct as u32,
            reset_time: reset,
            is_shared,
            label: format!("Weekly limit · {}% left", pct),
        })
    } else {
        Err("Could not normalize quota: unsupported provider or missing percent_left".to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_codex_raw_payload() {
        let req = QuotaRequest {
            provider: "codex".to_string(),
            raw_data: json!({
                "rateLimits": {
                    "secondary": { "windowDurationMins": 10080, "usedPercent": 41, "resetsAt": 2000000000 }
                },
                "rateLimitsByLimitId": {
                    "codex": {
                        "primary": { "windowDurationMins": 300, "usedPercent": 100, "resetsAt": 1999999000 },
                        "secondary": { "windowDurationMins": 10080, "usedPercent": 97, "resetsAt": 2000000000 }
                    }
                }
            }),
        };
        let res = normalize(req).unwrap();
        assert_eq!(res.percent_left, 3);
        assert_eq!(res.label, "Weekly limit · 3% left");
    }

    #[test]
    fn test_codex_rejects_floating_point_resets_at() {
        let req = QuotaRequest {
            provider: "codex".to_string(),
            raw_data: json!({
                "rateLimits": {
                    "limitId": "codex",
                    "primary": { "windowDurationMins": 10080, "usedPercent": 50, "resetsAt": 2000000000.5 }
                }
            }),
        };
        assert!(normalize(req).is_err());
    }

    #[test]
    fn test_codex_rejects_floating_point() {
        let req = QuotaRequest {
            provider: "codex".to_string(),
            raw_data: json!({
                "rateLimits": {
                    "limitId": "codex",
                    "primary": { "windowDurationMins": 10080, "usedPercent": 50.5, "resetsAt": 2000000000 }
                }
            }),
        };
        assert!(normalize(req).is_err());
    }

    #[test]
    fn test_codex_notification() {
        let req = QuotaRequest {
            provider: "codex".to_string(),
            raw_data: json!({
                "rateLimits": {
                    "limitId": "codex",
                    "primary": { "windowDurationMins": 10080, "usedPercent": 100, "resetsAt": 2000000000 }
                }
            }),
        };
        let res = normalize(req).unwrap();
        assert_eq!(res.percent_left, 0);
        assert_eq!(res.label, "Weekly limit · 0% left");
    }

    #[test]
    fn test_claude_unified_windows_fractional() {
        let req = QuotaRequest {
            provider: "claude".to_string(),
            raw_data: json!({
                "type": "rate_limit_event",
                "rate_limit_info": {
                    "rateLimitType": "five_hour",
                    "utilization": 0.45,
                    "resetsAt": 1999999000.125,
                    "unifiedWindows": {
                        "seven_day": { "utilization": 0.97, "resetsAt": 1733000000.75 }
                    }
                }
            }),
        };
        let res = normalize(req).unwrap();
        assert_eq!(res.percent_left, 3);
        assert_eq!(res.reset_time, Some("1733000000.75".to_string()));
        assert_eq!(res.label, "Weekly limit · 3% left");
    }

    #[test]
    fn test_claude_skips_invalid() {
        let req = QuotaRequest {
            provider: "claude".to_string(),
            raw_data: json!({
                "type": "rate_limit_event",
                "rate_limit_info": {
                    "rateLimitType": "seven_day",
                    "utilization": 1.5,
                    "resetsAt": 2000000000
                }
            }),
        };
        assert!(normalize(req).is_err());
    }

    #[test]
    fn test_fallback_precomputed() {
        let req = QuotaRequest {
            provider: "custom".to_string(),
            raw_data: json!({ "percent_left": 42, "reset_time": "2026-12-05T00:00:00Z" }),
        };
        let res = normalize(req).unwrap();
        assert_eq!(res.percent_left, 42);
        assert_eq!(res.label, "Weekly limit · 42% left");
    }
}
