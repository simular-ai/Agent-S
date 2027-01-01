import Foundation
import AgentSCore

/// A room-owned record of visible activity, linked to the transcript entry that ended the run.
struct TaskChatRunRecord: Codable {
    enum Outcome: String, Codable {
        case completed, failed, stopped
    }

    struct Step: Codable, Hashable {
        enum Status: String, Codable {
            case finished, failed, unfinished, recorded
        }

        let action: String
        let status: Status

        init?(_ item: ChatItem) {
            switch item.kind {
            case let .step(name, done, failed, _):
                guard name != "EndConversation" else { return nil }
                action = Self.activityLabel(for: name, detail: item.toolInput)
                status = failed ? .failed : done ? .finished : .unfinished
            case let .notice(isError):
                action = isError ? "Error notice" : "Notice"
                status = .recorded
            case let .approval(_, _, _, answer):
                action = "Approval request"
                status = answer == nil ? .unfinished : .recorded
            case .agent, .user:
                return nil
            }
        }

        private static func activityLabel(for tool: String, detail: String?) -> String {
            // Only fixed labels cross into the room history, even when a provider supplies
            // arbitrary tool names, commands, paths or descriptions.
            let boundedDetail = detail.flatMap { $0.utf8.count <= 2_048 ? $0 : nil }
            let candidate = ToolActivity.activityTitle(tool: tool, summary: "", detail: boundedDetail)
            if sharedLabels.contains(candidate) { return candidate }
            return ToolActivity.title(tool: tool, summary: "")
        }

        private static let sharedLabels: Set<String> = [
            "Run Swift tests", "Build a Swift package", "Run Xcode tests", "Build with Xcode",
            "Run JavaScript tests", "Build a JavaScript project", "Run Python tests",
            "Run Rust tests", "Build a Rust project", "Run Go tests", "Build a Go project",
            "Check Git status", "Review Git changes", "Read Git history", "Inspect a Git revision",
            "Check pull request status", "Check a GitHub Actions run", "Search file contents",
            "Read part of a file", "Compare files",
        ]
    }

    static let retainedRuns = 20
    static let retainedSteps = 200
    static let promptRuns = 6

    let messageID: UUID
    let memberID: UUID
    let handle: String
    let originalUserMessageID: UUID
    let requestMessageID: UUID
    let startedAt: Date
    let endedAt: Date
    let outcome: Outcome
    let steps: [Step]
    /// The harness and computer the run used, so a stop is charged to the setup rather than to the
    /// member's skills. Nil on records saved before setups were recorded.
    let setup: String?
    /// What the run reported when it stopped. Read by the health record, never shown as its words.
    let failure: String?
    /// The stop was a missing model key, which the user has to clear before anyone can run.
    let needsOpenRouterKey: Bool?

    init(messageID: UUID, memberID: UUID, handle: String, originalUserMessageID: UUID, requestMessageID: UUID,
         startedAt: Date, endedAt: Date, outcome: Outcome, items: [ChatItem],
         setup: String? = nil, failure: String? = nil, needsOpenRouterKey: Bool? = nil) {
        self.messageID = messageID
        self.memberID = memberID
        self.handle = handle
        self.originalUserMessageID = originalUserMessageID
        self.requestMessageID = requestMessageID
        self.startedAt = startedAt
        self.endedAt = endedAt
        self.outcome = outcome
        self.setup = setup
        self.failure = failure
        self.needsOpenRouterKey = needsOpenRouterKey
        steps = Array(items.reversed().lazy.compactMap(Step.init).prefix(Self.retainedSteps).reversed())
    }

    /// The same run, as the health record reads it.
    var healthSample: TaskChatHealth.Sample {
        TaskChatHealth.Sample(memberID: memberID, setup: setup,
                              outcome: TaskChatHealth.Outcome(rawValue: outcome.rawValue) ?? .failed,
                              failure: failure, needsOpenRouterKey: needsOpenRouterKey == true,
                              endedAt: endedAt)
    }

    var digest: String {
        var seen = Set<Step>()
        let activity = steps.reversed().filter { seen.insert($0).inserted }.prefix(6)
            .reversed().map { "\($0.action) (\($0.status.rawValue))" }.joined(separator: ", ")
        return activity.isEmpty ? outcome.rawValue : "\(outcome.rawValue) — \(activity)"
    }
}
