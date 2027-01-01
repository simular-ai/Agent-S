import Testing
import AgentSCore
@testable import AgentS

struct SlackMCPTests {
    @Test func threadRequiresSupport() throws {
        func catalog(_ keys: [String]) -> [String: Any] {
            ["tools": [["name": "slack_send_message", "inputSchema": [
                "properties": Dictionary(uniqueKeysWithValues: keys.map { ($0, ["type": "string"]) })]]]]
        }
        let fields = ["channel_id", "text"]
        #expect(throws: SlackAPIError.self) {
            try SlackMCP.request(catalog(fields), channel: "C", text: "test", thread: "1.2")
        }
        let (_, args) = try SlackMCP.request(catalog(fields + ["thread_ts"]), channel: "C",
                                             text: "<!here>", thread: "1.2")
        #expect(args["text"] as? String == "&lt;!here&gt;")
        #expect(args["thread_ts"] as? String == "1.2")
        #expect(args.count == 3)
    }

    @Test func nestedMessageContext() throws {
        let result = ["content": [["type": "text", "text": #"{"message_context":{"channel_id":"D","message_ts":"3.4"}}"#]]]
        let sent = try SlackMCP.receipt(result, channel: "D", text: "test", thread: nil)
        #expect(sent.ts == "3.4")
        #expect(throws: SlackAPIError.self) {
            try SlackMCP.receipt(result, channel: "C", text: "test", thread: nil)
        }
    }

    @Test func requiresReceipt() throws {
        let result = ["content": [["type": "text", "text": #"{"channel":"C","ts":"3.4"}"#]]]
        let sent = try SlackMCP.receipt(result, channel: "C", text: "test", thread: nil)
        #expect(sent.ts == "3.4")
        #expect(throws: SlackAPIError.self) {
            try SlackMCP.receipt(result, channel: "D", text: "test", thread: nil)
        }
        #expect(throws: SlackAPIError.self) {
            try SlackMCP.receipt([:], channel: "C", text: "test", thread: nil)
        }
    }
}
