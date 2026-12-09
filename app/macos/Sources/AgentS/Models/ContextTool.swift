typealias ContextToolHandler = @MainActor (String, [String: Any]) async -> (text: String, success: Bool)

enum ContextTool {
    static let definitions = SlackTool.definitions + [GitHubContextTool.definition]
    static let labels = [
        SlackTool.context: "Read Slack context",
        SlackTool.send: "Send Slack message",
        GitHubContextTool.name: "Read GitHub context",
    ]

    static func preview(_ name: String, output: String, isError: Bool) -> String {
        guard !isError else { return output }
        switch String(name.trimmingPrefix("mcp__agent_s__")) {
        case SlackTool.context: return "Slack context loaded."
        case GitHubContextTool.name: return "GitHub context loaded."
        default: return output
        }
    }
}
