use serde::{Deserialize, Serialize};

#[derive(Debug, Serialize, Deserialize)]
pub struct MemoryQueryRequest {
    pub query: String,
    pub profile_data: serde_json::Value,
}

#[derive(Debug, Serialize, Deserialize, PartialEq)]
pub struct MemoryQueryResult {
    pub matches: Vec<String>,
    pub migration_safe: bool,
}

pub fn query(req: MemoryQueryRequest) -> Result<MemoryQueryResult, String> {
    Ok(MemoryQueryResult {
        matches: vec![],
        migration_safe: true,
    })
}
