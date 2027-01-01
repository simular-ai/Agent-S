import Foundation

/// Claude Code print-mode metadata and the built-in /usage command.
public enum ClaudeUsageCheck {
    public static let arguments = [
        "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
        "--tools", "", "--no-session-persistence", "--setting-sources", "", "--strict-mcp-config",
        "--no-chrome", "--settings", ModelProvider.claudeAccountSettings,
    ]

    public static let environment = ModelProvider.claudeAccount.claudeEnvironment(
        baseURL: "", apiKey: "", model: "", modelLimits: nil
    ).merging(["TZ": "UTC", "LC_ALL": "C"]) { _, value in value }

    private static let initializationID = "agent-s-usage"
    public static var initialize: Data {
        Data((#"{"type":"control_request","request_id":"\#(initializationID)","request":{"subtype":"initialize"}}"# + "\n").utf8)
    }

    /// Check that this CLI exposes the local command before submitting it. An unknown slash
    /// command can otherwise fall through to an ordinary model prompt.
    public static func canRequestUsage(from line: String) -> Bool? {
        guard let reply = initializationReply(from: line) else { return nil }
        guard let response = accountMetadata(from: reply),
              let commands = response["commands"] as? [[String: Any]] else { return false }
        return commands.contains { $0["name"] as? String == "usage" && $0["builtin"] as? Bool == true }
    }

    public static func modelCatalog(from line: String) -> HarnessModelCatalog? {
        guard let reply = initializationReply(from: line), let response = firstPartyMetadata(from: reply),
              let models = response["models"] as? [[String: Any]] else { return nil }
        return .claude(models)
    }

    private static func initializationReply(from line: String) -> [String: Any]? {
        guard let object = object(from: line), object["type"] as? String == "control_response",
              let reply = object["response"] as? [String: Any],
              reply["request_id"] as? String == initializationID else { return nil }
        return reply
    }

    private static func accountMetadata(from reply: [String: Any]) -> [String: Any]? {
        guard let response = firstPartyMetadata(from: reply),
              let account = response["account"] as? [String: Any],
              let plan = account["subscriptionType"] as? String, !plan.isEmpty else { return nil }
        return response
    }

    private static func firstPartyMetadata(from reply: [String: Any]) -> [String: Any]? {
        guard reply["subtype"] as? String == "success",
              let response = reply["response"] as? [String: Any],
              let account = response["account"] as? [String: Any],
              account["apiProvider"] as? String == "firstParty" else { return nil }
        return response
    }

    public static func weeklyLimit(from line: String, now: Date = .now) -> WeeklySubscriptionLimit? {
        guard let object = object(from: line), object["type"] as? String == "result",
              object["subtype"] as? String == "success", object["is_error"] as? Bool == false,
              let usage = object["usage"] as? [String: Any],
              usage["input_tokens"] as? Int == 0, usage["output_tokens"] as? Int == 0,
              let result = object["result"] as? String else { return nil }
        let prefix = "Current week (all models): "
        let suffix = " (UTC)"
        guard let weekly = result.split(whereSeparator: \.isNewline).first(where: { $0.hasPrefix(prefix) }),
              weekly.hasSuffix(suffix) else { return nil }
        let fields = weekly.dropFirst(prefix.count).dropLast(suffix.count).components(separatedBy: "% used · resets ")
        guard fields.count == 2, let used = Int(fields[0]), (0...100).contains(used) else { return nil }

        let utc = TimeZone(secondsFromGMT: 0)!
        var calendar = Calendar(identifier: .gregorian)
        calendar.timeZone = utc
        let year = calendar.component(.year, from: now)
        let formatter = DateFormatter()
        formatter.locale = Locale(identifier: "en_US_POSIX")
        formatter.calendar = calendar
        formatter.timeZone = utc
        formatter.dateFormat = fields[1].contains(":") ? "yyyy MMM d 'at' h:mma" : "yyyy MMM d 'at' ha"
        let latestReset = now.addingTimeInterval(7 * 24 * 60 * 60)
        for resetYear in [year, year + 1] {
            guard let reset = formatter.date(from: "\(resetYear) \(fields[1])"),
                  reset > now, reset <= latestReset else { continue }
            return WeeklySubscriptionLimit(usedPercent: Double(used), resetsAt: reset.timeIntervalSince1970)
        }
        return nil
    }

    private static func object(from line: String) -> [String: Any]? {
        try? JSONSerialization.jsonObject(with: Data(line.utf8)) as? [String: Any]
    }
}
