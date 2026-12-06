import Foundation
import Testing
@testable import AgentSCore

@Suite("Claude Code account agents")
struct ClaudeAccountTests {
    @Test func macUsesNativeCredentialsAndOnlyTheApprovalBridge() {
        let command = MacClaudeCommand(prompt: "--help", resume: "session", model: "gemma4", provider: .claudeAccount,
                                       apiKey: "local-proxy-token", baseURL: "http://127.0.0.1:11434", macToolPath: "/mac")
        let env = command.environment(home: "/Users/example", configDir: "/account", path: "/bin",
                                      approvalToken: "approval-token")
        #expect(env["CLAUDE_CONFIG_DIR"] == "/account")
        #expect(env["AGENT_S_APPROVAL_TOKEN"] == "approval-token")
        #expect(env["ENABLE_CLAUDEAI_MCP_SERVERS"] == "false")
        #expect(env["ENABLE_TOOL_SEARCH"] == "false")
        #expect(!env.keys.contains { $0.hasPrefix("ANTHROPIC_") || $0.hasPrefix("CLAUDE_CODE_MAX_") })

        let args = command.arguments(mcpConfig: #"{"mcpServers":{}}"#)
        #expect(args.contains("--strict-mcp-config"))
        #expect(args.contains("--no-chrome"))
        #expect(args.drop(while: { $0 != "--tools" }).dropFirst().first == "")
        #expect(args.drop(while: { $0 != "--allowedTools" }).dropFirst().first == MacAgent.mcpCommandTool)
        #expect(args.drop(while: { $0 != "--mcp-config" }).dropFirst().first == #"{"mcpServers":{}}"#)
        #expect(args.contains("dontAsk"))
        #expect(!args.contains("bypassPermissions"))
        #expect(args.contains("--settings"))
        #expect(args.suffix(4) == ["--resume", "session", "--", "--help"])
    }

    @Test func macProxyUsesItsEndpointAndOnlyTheApprovalBridge() {
        let command = MacClaudeCommand(prompt: "Hi", resume: nil, model: "gemma4", provider: .ollama,
                                       apiKey: "ollama", baseURL: "http://127.0.0.1:11434", macToolPath: "/mac")
        let env = command.environment(home: "/Users/example", configDir: "/agent", path: "/bin",
                                      approvalToken: "approval-token")
        #expect(env["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:11434")
        #expect(env["ANTHROPIC_MODEL"] == "gemma4")
        #expect(env["MCP_TOOL_TIMEOUT"] == "1800000")
        let args = command.arguments(mcpConfig: #"{"mcpServers":{}}"#)
        #expect(args.drop(while: { $0 != "--tools" }).dropFirst().first == "")
        #expect(args.drop(while: { $0 != "--allowedTools" }).dropFirst().first == MacAgent.mcpCommandTool)
        #expect(args.drop(while: { $0 != "--mcp-config" }).dropFirst().first == #"{"mcpServers":{}}"#)
        #expect(args.contains("--strict-mcp-config"))
        #expect(args.contains("dontAsk"))
        #expect(!args.contains("bypassPermissions"))
        #expect(!args.contains("--settings"))
        #expect(args.suffix(2) == ["--", "Hi"])
    }

    @Test func macStreamsImagesInTheUserMessageWhenResuming() throws {
        let command = MacClaudeCommand(prompt: "Compare these.\nWhich is lighter?", resume: "session", model: "claude",
                                       provider: .claudeAccount, apiKey: "", baseURL: "", macToolPath: "/mac")
        let args = command.arguments(mcpConfig: "{}", streamInput: true)
        #expect(args.suffix(5) == ["--resume", "session", "--input-format", "stream-json", "--replay-user-messages"])
        #expect(!args.contains(command.prompt))
        #expect(args.contains("--strict-mcp-config"))
        #expect(args.drop(while: { $0 != "--tools" }).dropFirst().first == "")

        let images = [
            ClaudePromptImage(name: "one.png", mimeType: "image/png", data: Data([1, 2, 3])),
            ClaudePromptImage(name: "two.jpeg", mimeType: "image/jpeg", data: Data([4, 5, 6])),
        ]
        let input = try ClaudePromptImage.streamMessage(prompt: command.prompt, images: images)
        #expect(input.last == 0x0A)
        #expect(input.filter { $0 == 0x0A }.count == 1)
        let event = try #require(JSONSerialization.jsonObject(with: input) as? [String: Any])
        #expect(event["type"] as? String == "user")
        let message = try #require(event["message"] as? [String: Any])
        #expect(message["role"] as? String == "user")
        let content = try #require(message["content"] as? [[String: Any]])
        #expect(content.map { $0["type"] as? String } == ["text", "text", "image", "text", "image"])
        #expect(content.first?["text"] as? String == command.prompt)
        let sources = content.compactMap { $0["source"] as? [String: String] }
        #expect(sources == [
            ["type": "base64", "media_type": "image/png", "data": "AQID"],
            ["type": "base64", "media_type": "image/jpeg", "data": "BAUG"],
        ])
    }

    @Test func steeringUsesClaudeReplayAndDistinguishesInterruptedResponses() throws {
        let packet = try ClaudePromptImage.streamMessage(prompt: "Redirect\nnow", images: [], id: "abc", interrupt: true)
        let event = try #require(JSONSerialization.jsonObject(with: packet) as? [String: Any])
        #expect(packet.filter { $0 == 0x0A }.count == 1)
        #expect(event["uuid"] as? String == "abc")
        #expect(event["priority"] as? String == "now")
        #expect(ClaudeStream.parse(line: #"{"type":"user","isReplay":true,"uuid":"ABC"}"#) ==
            [.steeringResult(id: "abc", accepted: true)])
        #expect(ClaudeStream.parse(line: #"{"type":"user","uuid":"ABC"}"#).isEmpty)
        #expect(ClaudeStream.parse(line: #"{"type":"result","is_error":true,"terminal_reason":"aborted_streaming"}"#) ==
            [.interrupted])
        #expect(ClaudeStream.parse(line: #"{"type":"result","is_error":true,"result":"API error"}"#) ==
            [.finished(result: "API error", isError: true, costUSD: nil)])
    }

    @Test func sandboxClaudeCanTakePromptsOverStandardInput() {
        let command = Harness.claudeCode.remoteShell(prompt: "Keep this out of the shell", resume: "session",
                                                    model: "claude", ollamaURL: "http://localhost:11434",
                                                    provider: .claudeAccount, allowsSteering: true)
        #expect(command.contains("--input-format stream-json --replay-user-messages"))
        #expect(command.contains("--resume 'session'"))
        #expect(!command.contains("Keep this out of the shell"))
    }

    @Test func boxUsesNativeCredentialsAndOnlyBoxTools() {
        let command = BoxClaudeCommand(prompt: "Hi", resume: nil, model: "gemma4", provider: .claudeAccount,
                                       apiKey: "local-proxy-token", boxName: nil, baseURL: "http://127.0.0.1:11434")
        let env = command.environment(home: "/Users/example", configDir: "/account", boxToken: "box-key")
        #expect(env["CLAUDE_CONFIG_DIR"] == "/account")
        #expect(env["BOX_TOKEN"] == "box-key")
        #expect(env["ENABLE_CLAUDEAI_MCP_SERVERS"] == "false")
        #expect(env["ENABLE_TOOL_SEARCH"] == "false")
        #expect(!env.keys.contains { $0.hasPrefix("ANTHROPIC_") || $0.hasPrefix("CLAUDE_CODE_MAX_") })

        let streamed = command.arguments(mcpConfigPath: "/box-mcp.json", streamInput: true)
        #expect(streamed.suffix(3) == ["--input-format", "stream-json", "--replay-user-messages"])
        #expect(!streamed.contains(command.prompt))

        let args = command.arguments(mcpConfigPath: "/box-mcp.json")
        #expect(args.contains("--strict-mcp-config"))
        #expect(args.contains("--no-chrome"))
        #expect(args.contains("/box-mcp.json"))
        #expect(args.contains(Box.blockedTools.joined(separator: ",")))
        #expect(args.drop(while: { $0 != "--permission-mode" }).dropFirst().first == "dontAsk")
        #expect(args.drop(while: { $0 != "--allowedTools" }).dropFirst().first == "mcp__box__*")
        #expect(args.drop(while: { $0 != "--tools" }).dropFirst().first == "")
        #expect(args.drop(while: { $0 != "--setting-sources" }).dropFirst().first == "")
        #expect(Box.onlyBoxAccountTools(["mcp__box__shell", "EndConversation"]))
        #expect(!Box.onlyBoxAccountTools(["mcp__box__box_delete"]))
        #expect(!Box.onlyBoxAccountTools(["mcp__foreign__shell"]))
    }
}
