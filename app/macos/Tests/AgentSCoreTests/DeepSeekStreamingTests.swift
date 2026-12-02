import Testing
@testable import AgentSCore

@Suite("DeepSeek live text")
struct DeepSeekStreamingTests {
    @Test func reconcilesPartialTextWithTheCommittedReply() {
        var stream = DeepSeekStream()
        #expect(stream.consume(line: #"{"type":"agent_s_text_stream","id":"session:1"}"#).isEmpty)
        #expect(stream.consume(line: #"{"type":"agent_s_text_delta","id":"session:1","text":"Hello"}"#) ==
                [.textDelta(id: "session:1", text: "Hello")])
        #expect(stream.consume(line: #"{"type":"agent_s_text_delta","id":"session:1","text":"\n\n"}"#) ==
                [.textDelta(id: "session:1", text: "\n\n")])
        #expect(stream.consume(line: #"{"type":"thinking","text":"Hidden reasoning."}"#).isEmpty)
        #expect(stream.consume(line: #"{"type":"text","text":"Hello\n\n**world**"}"#).isEmpty)
        #expect(stream.consume(line: #"{"type":"agent_s_text_snapshot","id":"session:1","text":"Hello\n\n**world**"}"#) ==
                [.textSnapshot(id: "session:1", text: "Hello\n\n**world**")])
        #expect(stream.consume(line: #"{"type":"text","text":"A message outside any attempt."}"#) ==
                [.text("A message outside any attempt.")])
    }

    @Test func removesFailedAttemptsAndKeepsCanonicalOnlyText() {
        var stream = DeepSeekStream()
        #expect(stream.consume(line: #"{"type":"agent_s_text_stream","id":"session:1"}"#).isEmpty)
        #expect(stream.consume(line: #"{"type":"agent_s_text_delta","id":"session:1","text":"Unfinished"}"#) ==
                [.textDelta(id: "session:1", text: "Unfinished")])
        #expect(stream.consume(line: #"{"type":"agent_s_text_snapshot","id":"session:old","text":""}"#).isEmpty)
        #expect(stream.consume(line: #"{"type":"agent_s_text_snapshot","id":"session:1","text":""}"#) ==
                [.textSnapshot(id: "session:1", text: "")])

        #expect(stream.consume(line: #"{"type":"agent_s_text_stream","id":"session:2"}"#).isEmpty)
        #expect(stream.consume(line: #"{"type":"text","text":"Complete"}"#).isEmpty)
        #expect(stream.consume(line: #"{"type":"agent_s_text_snapshot","id":"session:2","text":"Complete"}"#) ==
                [.textSnapshot(id: "session:2", text: "Complete")])
    }

    @Test func keepsAssistantNarrationBeforeTheDescribedToolCall() {
        var stream = DeepSeekStream()
        let lines = [
            #"{"type":"agent_s_text_stream","id":"session:1"}"#,
            #"{"type":"agent_s_text_delta","id":"session:1","text":"I’ll check the open pull requests."}"#,
            #"{"type":"text","text":"I’ll check the open pull requests."}"#,
            #"{"type":"agent_s_text_snapshot","id":"session:1","text":"I’ll check the open pull requests."}"#,
            #"{"type":"tool_call","callId":"c1","tool":"bash","input":{"command":"gh pr list --state open","description":"List open pull requests"}}"#,
        ]
        #expect(lines.flatMap { stream.consume(line: $0) } == [
            .textDelta(id: "session:1", text: "I’ll check the open pull requests."),
            .textSnapshot(id: "session:1", text: "I’ll check the open pull requests."),
            .toolCall(id: "c1", name: "bash", summary: "gh pr list --state open", detail: "gh pr list --state open",
                      description: "List open pull requests"),
        ])
    }

    @Test func keepsCommandsWhenActivityDescriptionIsMissingOrMalformed() {
        let command = "gh pr list --state open"
        for description in ["", "\n  ", "List requests\nSecond line", String(repeating: "a", count: 121)] {
            var stream = DeepSeekStream()
            #expect(stream.consume(object: ["type": "tool_call", "callId": "c1", "tool": "bash",
                                             "input": ["command": command, "description": description]]) ==
                    [.toolCall(id: "c1", name: "bash", summary: command, detail: command)])
        }
    }

    @Test func bundlesTheSamePluginForExistingGuestsAndBox() {
        let path = "./" + DeepSeekStreamingPlugin.filename
        let guest = DeepSeekCommand(prompt: "Hello", resume: nil, model: "gemma4")
        #expect(guest.patch.contains("name: " + path))
        #expect(GuestTools.installScriptsCommand.contains("> ~/.dsh/" + DeepSeekStreamingPlugin.filename))
        #expect(DeepSeekBoxProfile.patch.contains("name: " + path))
    }

    @Test func asksForShortDescriptionsInTheGuestBashExamples() {
        let instructions = AgentInstructions.text(for: .deepSeek)
        #expect(instructions.contains(AgentInstructions.actionDescription))
        #expect(instructions.contains(#"bash(command: "web snapshot", description: "Inspect the current webpage")"#))
        #expect(AgentInstructions.text(for: .claudeCode).contains(#"Bash(command: "web snapshot", description: "Inspect the current webpage")"#))
    }

    @Test func makesSteeringAnExplicitOptInForGuestCommands() {
        let ordinary = DeepSeekCommand(prompt: "Hello", resume: nil, model: "gemma4")
        let steerable = DeepSeekCommand(prompt: "Hello", resume: nil, model: "gemma4", allowsSteering: true)
        #expect(ordinary.remoteShell.hasSuffix(" </dev/null"))
        #expect(steerable.remoteShell.hasSuffix(" --json 'Hello'"))
        #expect(steerable.remoteShell.contains("AGENT_S_STEERING=1 dsh"))
    }

    @Test func parsesSteeringAcknowledgementsIndependentlyOfTextStreams() {
        var stream = DeepSeekStream()
        #expect(stream.consume(line: #"{"type":"agent_s_steer_ready"}"#) == [.steeringReady])
        #expect(stream.consume(line: #"{"type":"agent_s_text_stream","id":"session:1"}"#).isEmpty)
        #expect(stream.consume(line: #"{"type":"agent_s_steer_result","id":"pending","accepted":true}"#) ==
                [.steeringResult(id: "pending", accepted: true)])
        #expect(stream.consume(line: #"{"type":"agent_s_steer_result","id":"late","accepted":false}"#) ==
                [.steeringResult(id: "late", accepted: false)])
        #expect(stream.consume(line: #"{"type":"agent_s_steer_result","id":"","accepted":true}"#).isEmpty)
        #expect(stream.consume(line: #"{"type":"agent_s_steer_result","id":"invalid","accepted":"true"}"#).isEmpty)
        #expect(stream.consume(line: #"{"type":"agent_s_text_snapshot","id":"session:1","text":"Complete"}"#) ==
                [.textSnapshot(id: "session:1", text: "Complete")])
    }
}
