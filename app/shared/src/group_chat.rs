use serde::{Deserialize, Serialize};

#[derive(Debug, Serialize, Deserialize)]
pub struct RouteRequest {
    pub message: String,
    pub available_agents: Vec<AgentProfile>,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
pub struct AgentProfile {
    pub id: String,
    pub name: String,
    pub handle: String,
}

#[derive(Debug, Serialize, Deserialize, PartialEq)]
pub struct RouteResult {
    pub target_agent_ids: Vec<String>,
}

pub fn route(req: RouteRequest) -> Result<RouteResult, String> {
    let mut targets = Vec::new();
    let lower_msg = req.message.to_lowercase();
    for agent in req.available_agents {
        let pattern = format!("@{}", agent.handle.to_lowercase());
        if lower_msg.contains(&pattern) {
            targets.push(agent.id);
        }
    }
    Ok(RouteResult { target_agent_ids: targets })
}
