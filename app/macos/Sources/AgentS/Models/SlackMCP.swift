import AgentSCore
import Foundation

enum SlackMCP {
    typealias Object = CustomMCP.Object

    static func send(token: String, channel: String, text: String, thread: String?,
                     authorized: @escaping @MainActor @Sendable () -> Bool) async throws -> SlackMessage {
        var server = MCPServer(name: "Slack", endpoint: "https://mcp.slack.com/mcp",
                               token: token, enabled: true)
        let catalog = try await CustomMCP(server).execute(authorized: authorized)
        let (name, args) = try request(catalog, channel: channel, text: text, thread: thread)
        server.allowed = [name]
        // A transport failure can happen after delivery. Never retry or fall back to Web API.
        let result = try await CustomMCP(server).execute(tool: name, arguments: args, authorized: authorized)
        return try receipt(result, channel: channel, text: text, thread: thread)
    }

    static func request(_ catalog: Object, channel: String, text: String, thread: String?) throws -> (String, Object) {
        let names = ["slack_send_message", "send_message", "slack_post_message"]
        guard let tools = catalog["tools"] as? [Object],
              let tool = tools.first(where: { names.contains($0["name"] as? String ?? "") }),
              let name = tool["name"] as? String,
              let schema = tool["inputSchema"] as? Object, let fields = schema["properties"] as? Object,
              let destination = ["channel_id", "channel"].first(where: { fields[$0] != nil }),
              let body = ["text", "message"].first(where: { fields[$0] != nil })
        else { throw SlackAPIError(code: "slack_mcp_send_unavailable") }
        var args: Object = [destination: channel, body: text.replacingOccurrences(of: "&", with: "&amp;")
            .replacingOccurrences(of: "<", with: "&lt;").replacingOccurrences(of: ">", with: "&gt;")]
        if let thread, !thread.isEmpty {
            guard fields["thread_ts"] != nil else { throw SlackAPIError(code: "slack_mcp_thread_unavailable") }
            args["thread_ts"] = thread
        }
        for key in ["unfurl_links", "unfurl_media", "mrkdwn", "link_names"] where fields[key] != nil {
            args[key] = false
        }
        return (name, args)
    }

    static func receipt(_ result: Object, channel: String, text: String, thread: String?) throws -> SlackMessage {
        guard result["isError"] as? Bool != true else { throw SlackAPIError(code: "slack_mcp_send_failed") }
        var payload = result["structuredContent"] as? Object
        if payload == nil, let blocks = result["content"] as? [Object] {
            for block in blocks where block["type"] as? String == "text" {
                guard let value = block["text"] as? String,
                      let decoded = try? JSONSerialization.jsonObject(with: Data(value.utf8)) as? Object else { continue }
                payload = decoded
                break
            }
        }
        let message = payload?["message"] as? Object
        let context = payload?["message_context"] as? Object
        let target = (payload?["channel"] ?? payload?["channel_id"]) as? String
        guard payload?["ok"] as? Bool != false, target == nil || target == channel,
              context == nil || context?["channel_id"] as? String == channel,
              let ts = (payload?["ts"] ?? payload?["message_ts"] ?? message?["ts"] ?? context?["message_ts"]) as? String,
              ts.range(of: #"^[0-9]+\.[0-9]+$"#, options: .regularExpression) != nil else {
            throw SlackAPIError(code: "delivery_unknown_check_slack_before_retrying")
        }
        return SlackMessage(channel: channel, ts: ts, user: nil, author: "you", text: text,
                            threadTS: thread, isBot: false)
    }
}
