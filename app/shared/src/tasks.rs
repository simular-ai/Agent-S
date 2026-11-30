use serde::{Deserialize, Serialize};

#[derive(Debug, Serialize, Deserialize)]
pub struct TaskStateRequest {
    pub task_id: String,
    pub current_state: String,
    pub action: String,
}

#[derive(Debug, Serialize, Deserialize, PartialEq)]
pub struct TaskStateResult {
    pub task_id: String,
    pub next_state: String,
    pub can_resume: bool,
}

pub fn process(req: TaskStateRequest) -> Result<TaskStateResult, String> {
    let next = match (req.current_state.as_str(), req.action.as_str()) {
        ("pending", "start") => "running",
        ("running", "pause") => "paused",
        ("paused", "resume") => "running",
        ("running", "cancel") => "cancelled",
        ("running", "complete") => "completed",
        (curr, _) => curr,
    };
    Ok(TaskStateResult {
        task_id: req.task_id,
        next_state: next.to_string(),
        can_resume: next == "paused",
    })
}
