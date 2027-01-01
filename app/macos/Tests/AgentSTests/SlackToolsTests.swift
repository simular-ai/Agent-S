import AgentSCore
import Foundation
import Testing
@testable import AgentS

@MainActor
struct SlackToolsTests {
    @Test func slackCallsFromAnEndedTurnAreRejectedBeforeAnyApproval() async {
        let session = AgentSession(config: AgentConfig(name: "Synthetic", privacy: .thisMac, harness: .claudeCode,
                                                        provider: .claudeAccount, ollamaModel: "", openRouterModel: ""))
        let directory = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let runtime = SlackRuntime(directory: directory.appendingPathComponent("Slack"),
                                   actionItems: ActionItems(file: directory.appendingPathComponent("action-items.json")))
        let result = await session.runSlackTool(SlackTool.send, arguments: ["channel": "C123", "text": "Example"],
                                                turn: "ended", runtime: runtime)
        #expect(!result.success)
        #expect(result.text == "This turn has ended.")
        #expect(session.pendingMacApprovals.isEmpty)
    }

    @Test func claudeAllowsContextToolsAlongsideTheMacCommand() {
        let command = MacClaudeCommand(prompt: "Example", resume: nil, model: "example", provider: .claudeAccount,
                                       apiKey: "", baseURL: "", macToolPath: "/usr/local/bin/mac")
        let args = command.arguments(mcpConfig: "{}", contextTools: true)
        let allowed = args.drop(while: { $0 != "--allowedTools" }).dropFirst().first
        let contextTools = ContextTool.definitions.compactMap { $0["name"] as? String }
        #expect(contextTools == ["slack_context", "slack_send", "github_context", "list_mcp_tools", "call_mcp_tool"])
        #expect(allowed == ([MacAgent.mcpCommandTool] + contextTools.map { "mcp__agent_s__" + $0 }).joined(separator: ","))
    }

    @Test func validatesDestinationMessageAndThreadBeforeApproval() {
        let args = ["channel": "C123", "text": "Example", "thread_ts": "1735689600.000100"]
        #expect(SlackTool.Post(args)?.thread == args["thread_ts"])
        #expect(SlackTool.Post(args.merging(["thread_ts": "https://example.org"]) { _, new in new }) == nil)
        #expect(SlackTool.Post(args.merging(["channel": "#example"]) { _, new in new }) == nil)
        #expect(SlackTool.Post(args.merging(["text": " "]) { _, new in new }) == nil)
    }
}
