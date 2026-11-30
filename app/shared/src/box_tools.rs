//! Which Simular Box tools an agent may use, and how each call is bound to the agent's box. Used when the
//! app routes Box tools to a harness itself (Codex, DeepSeek), so both apps apply the same rule.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use std::collections::BTreeMap;

/// Work on the remote desktop and its files. Tools that change the user's boxes or plan are never exposed.
const WORK_TOOLS: [&str; 15] = [
    "shell", "read_file", "write_file", "edit_file", "list_dir", "desk", "gui_plan", "script_run",
    "computer_act", "computer_state", "screenshot", "box_status", "box_wake", "box_hibernate", "box_save",
];

/// The box selector argument, which the app sets instead of the model.
const BOX_ARGUMENT: &str = "box";

pub fn allows_agent_tool(name: &str) -> bool {
    if WORK_TOOLS.contains(&name) {
        return true;
    }
    match name.strip_prefix("browser_") {
        Some(rest) => {
            !rest.is_empty()
                && name.len() <= 64
                && name.bytes().all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
        }
        None => false,
    }
}

fn box_name(value: &Option<String>) -> Option<&str> {
    value.as_deref().map(str::trim).filter(|s| !s.is_empty())
}

#[derive(Debug, Serialize, Deserialize)]
pub struct AgentToolsRequest {
    /// The tool definitions from Box's tools/list, as received.
    pub tools: Vec<Value>,
    /// The agent's box; none for the user's default box.
    #[serde(default)]
    pub box_name: Option<String>,
}

#[derive(Debug, Serialize, Deserialize, PartialEq)]
pub struct AgentTools {
    /// The tools to give the harness, with the box selector removed from their input.
    pub tools: Vec<Value>,
    /// For each exposed tool, whether it takes the box selector.
    pub accepts_box: BTreeMap<String, bool>,
}

pub fn agent_tools(req: AgentToolsRequest) -> Result<AgentTools, String> {
    let selected = box_name(&req.box_name);
    let mut tools = Vec::new();
    let mut accepts_box = BTreeMap::new();
    for tool in req.tools {
        let Value::Object(mut tool) = tool else { continue };
        let Some(name) = tool.get("name").and_then(Value::as_str).map(str::to_owned) else { continue };
        if !allows_agent_tool(&name) || accepts_box.contains_key(&name) {
            continue;
        }
        let Some(Value::Object(mut schema)) = tool.remove("inputSchema") else { continue };
        if schema.get("type").and_then(Value::as_str) != Some("object") {
            continue;
        }
        let mut properties = match schema.remove("properties") {
            Some(Value::Object(p)) => p,
            _ => Map::new(),
        };
        let takes_box = properties.remove(BOX_ARGUMENT).is_some();
        // A named box needs tools that can be pointed at it.
        if selected.is_some() && !takes_box {
            continue;
        }
        let required: Vec<Value> = match schema.remove("required") {
            Some(Value::Array(r)) => r,
            _ => Vec::new(),
        };
        if selected.is_none() && required.iter().any(|r| r.as_str() == Some(BOX_ARGUMENT)) {
            continue;
        }
        schema.insert("properties".into(), Value::Object(properties));
        schema.insert(
            "required".into(),
            Value::Array(required.into_iter().filter(|r| r.as_str() != Some(BOX_ARGUMENT)).collect()),
        );
        tool.insert("inputSchema".into(), Value::Object(schema));
        accepts_box.insert(name, takes_box);
        tools.push(Value::Object(tool));
    }
    if tools.is_empty() {
        return Err("Simular Box returned no tools for this computer.".into());
    }
    Ok(AgentTools { tools, accepts_box })
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ScopeCallRequest {
    pub name: String,
    /// The harness's arguments for the call.
    pub arguments: Value,
    /// From the exposed tool list: whether this tool takes the box selector.
    pub accepts_box: bool,
    #[serde(default)]
    pub box_name: Option<String>,
}

/// The arguments to send to Box: the model's, with the box selector set by the app (never by the model).
pub fn scope_call(req: ScopeCallRequest) -> Result<Value, String> {
    if !allows_agent_tool(&req.name) {
        return Err("That tool isn't available for this Simular Box.".into());
    }
    let mut arguments = match req.arguments {
        Value::Object(map) => map,
        Value::Null => Map::new(),
        _ => return Err("The tool arguments must be an object.".into()),
    };
    arguments.remove(BOX_ARGUMENT);
    match (box_name(&req.box_name), req.accepts_box) {
        (Some(_), false) => return Err("That tool can't be pointed at the selected Simular Box.".into()),
        (Some(name), true) => {
            arguments.insert(BOX_ARGUMENT.into(), Value::String(name.to_owned()));
        }
        (None, _) => {}
    }
    Ok(Value::Object(arguments))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tool(name: &str, properties: Value, required: Value) -> Value {
        json!({"name": name, "description": name, "inputSchema": {"type": "object", "properties": properties, "required": required}})
    }

    fn scope(name: &str, arguments: Value, accepts_box: bool, b: Option<&str>) -> Result<Value, String> {
        scope_call(ScopeCallRequest { name: name.into(), arguments, accepts_box, box_name: b.map(Into::into) })
    }

    #[test]
    fn only_work_tools_are_allowed() {
        for name in ["shell", "screenshot", "box_wake", "browser_navigate", "browser_tab_2"] {
            assert!(allows_agent_tool(name), "{name}");
        }
        let long = format!("browser_{}", "a".repeat(60));
        for name in ["box_delete", "box_create", "billing", "box_upgrade", "box_restore_paths", "browser_", "browser_Click",
            "browser_a-b", "mcp__box__shell", "Shell", long.as_str()] {
            assert!(!allows_agent_tool(name), "{name}");
        }
    }

    #[test]
    fn default_box_hides_the_selector_and_drops_account_tools() {
        let out = agent_tools(AgentToolsRequest {
            tools: vec![
                tool("shell", json!({"command": {"type": "string"}, "box": {"type": "string"}}), json!(["command"])),
                tool("box_delete", json!({"box": {"type": "string"}}), json!(["box"])),
                tool("screenshot", json!({}), json!([])),
                tool("shell", json!({}), json!([])),
                json!({"name": "list_dir", "inputSchema": {"type": "string"}}),
                tool("box_save", json!({"box": {}}), json!(["box"])),
            ],
            box_name: None,
        })
        .unwrap();
        let names: Vec<_> = out.tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
        assert_eq!(names, ["shell", "screenshot"]);
        assert!(out.tools[0]["inputSchema"]["properties"].get("box").is_none());
        assert!(out.accepts_box["shell"]);
        assert!(!out.accepts_box["screenshot"]);
    }

    #[test]
    fn named_box_keeps_only_tools_that_take_the_selector() {
        let out = agent_tools(AgentToolsRequest {
            tools: vec![
                tool("shell", json!({"box": {}}), json!([])),
                tool("screenshot", json!({}), json!([])),
                tool("box_save", json!({"box": {}}), json!(["box"])),
            ],
            box_name: Some(" dev ".into()),
        })
        .unwrap();
        let names: Vec<_> = out.tools.iter().map(|t| t["name"].as_str().unwrap()).collect();
        assert_eq!(names, ["shell", "box_save"]);
        assert_eq!(out.tools[1]["inputSchema"]["required"], json!([]));
    }

    #[test]
    fn no_usable_tools_is_an_error() {
        assert!(agent_tools(AgentToolsRequest { tools: vec![tool("billing", json!({}), json!([]))], box_name: None }).is_err());
    }

    #[test]
    fn calls_get_the_agents_box_never_the_models() {
        let other = json!({"command": "ls", "box": "someone-else"});
        assert_eq!(scope("shell", other.clone(), true, Some("dev")).unwrap(), json!({"command": "ls", "box": "dev"}));
        assert_eq!(scope("shell", other, true, None).unwrap(), json!({"command": "ls"}));
        assert_eq!(scope("screenshot", Value::Null, false, None).unwrap(), json!({}));
    }

    #[test]
    fn blocked_or_unscoped_calls_are_refused() {
        assert!(scope("box_delete", json!({}), true, None).is_err());
        assert!(scope("screenshot", json!({}), false, Some("dev")).is_err());
        assert!(scope("shell", json!("ls"), true, None).is_err());
    }

    #[test]
    fn requests_round_trip_through_the_core() {
        let req: crate::CoreRequest = serde_json::from_value(json!({"action": "BoxScopeCall",
            "payload": {"name": "shell", "arguments": {"command": "ls"}, "accepts_box": true, "box_name": "dev"}})).unwrap();
        let resp = serde_json::to_value(crate::handle_request(req)).unwrap();
        assert_eq!(resp["status"], "Ok");
        assert_eq!(resp["data"]["box"], "dev");
        let req: crate::CoreRequest = serde_json::from_value(json!({"action": "BoxAgentTools",
            "payload": {"tools": [tool("box_delete", json!({}), json!([]))]}})).unwrap();
        assert_eq!(serde_json::to_value(crate::handle_request(req)).unwrap()["status"], "Error");
    }
}
