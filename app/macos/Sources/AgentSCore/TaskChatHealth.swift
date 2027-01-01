import Foundation

/// What recent runs say about a member's setup, and whether it should wait before it is asked again.
///
/// A stop is charged to the harness and computer the member ran on, not to its skills: "workspace
/// routing discovery timed out" says nothing about whether a member writes good code, only that its
/// setup was unhealthy a minute ago. The charge is a short cooldown rather than a demotion, so one
/// bad minute does not brand a member that fits the work best.
public enum TaskChatHealth {
    /// How long a setup waits after it stops. Short on purpose: the same setup usually works again
    /// within minutes, and a long penalty would hide a member the user picked for its skills.
    public static let cooldown: TimeInterval = 10 * 60
    /// A setup that stops twice in a row waits longer, because the first wait did not help.
    public static let repeatCooldown: TimeInterval = 30 * 60
    /// The runs the record is read from. Matches the run records a group already keeps.
    public static let recentRuns = 8

    public enum Outcome: String, Codable, Sendable {
        case completed, failed, stopped
    }

    /// Why a setup stopped, in the few shapes the group can act on. The member's own words are never
    /// shown as a reason: providers supply arbitrary text.
    public enum Failure: String, Codable, Sendable, Equatable {
        case timedOut, lostConnection, crashed, failed

        public init(text: String) {
            let text = text.lowercased()
            if text.contains("timed out") || text.contains("timeout") {
                self = .timedOut
            } else if text.contains("connection") || text.contains("network")
                        || text.contains("unreachable") || text.contains("offline") {
                self = .lostConnection
            } else if text.contains("crash") || text.contains("quit")
                        || text.contains("exited") || text.contains("terminated") {
                self = .crashed
            } else {
                self = .failed
            }
        }

        public var label: String {
            switch self {
            case .timedOut: "timed out"
            case .lostConnection: "lost its connection"
            case .crashed: "crashed"
            case .failed: "failed"
            }
        }
    }

    /// One finished run, as the group recorded it.
    public struct Sample: Equatable, Sendable {
        public let memberID: UUID
        /// The harness and computer the run used. Nil for records saved before setups were recorded.
        public let setup: String?
        public let outcome: Outcome
        /// The stop's message, when the run failed. Nil means the run reported nothing.
        public let failure: String?
        /// The stop was a missing model key, which the user has to clear. It says nothing about the
        /// setup, so it never cools one down.
        public let needsOpenRouterKey: Bool
        public let endedAt: Date

        public init(memberID: UUID, setup: String? = nil, outcome: Outcome,
                    failure: String? = nil, needsOpenRouterKey: Bool = false, endedAt: Date) {
            self.memberID = memberID
            self.setup = setup
            self.outcome = outcome
            self.failure = failure
            self.needsOpenRouterKey = needsOpenRouterKey
            self.endedAt = endedAt
        }
    }

    /// A member's recent record, and the wait its setup is owed. `nil` from `status(of:...)` means
    /// nothing has run, which reads as untested rather than unhealthy.
    public struct Status: Equatable, Sendable {
        public let completed: Int
        public let failed: Int
        public let stopped: Int
        /// The last stop the setup could have avoided. A stop the user has to clear is not one.
        public let lastFailure: Failure?
        public let lastFailureAt: Date?
        /// When the setup stops waiting. Nil means it is not waiting now.
        public let coolingDownUntil: Date?

        public init(completed: Int = 0, failed: Int = 0, stopped: Int = 0, lastFailure: Failure? = nil,
                    lastFailureAt: Date? = nil, coolingDownUntil: Date? = nil) {
            self.completed = completed
            self.failed = failed
            self.stopped = stopped
            self.lastFailure = lastFailure
            self.lastFailureAt = lastFailureAt
            self.coolingDownUntil = coolingDownUntil
        }

        public var runs: Int { completed + failed + stopped }
        public var isCoolingDown: Bool { coolingDownUntil != nil }

        /// The share of runs that could finish and did. An untested setup counts as healthy: nothing
        /// has gone wrong yet, so it should not be held back.
        public var rating: Double {
            let attempted = completed + failed
            return attempted == 0 ? 1 : Double(completed) / Double(attempted)
        }

        /// A short record for the panel, e.g. "4 of 6 finished".
        public var summary: String {
            runs == 0 ? "No runs yet" : "\(completed) of \(runs) finished"
        }

        /// The setup's state as the panel draws it. Being busy is the member's own state, not this.
        public enum State: Sendable { case ready, coolingDown, untested }

        public var state: State {
            if isCoolingDown { return .coolingDown }
            return runs == 0 ? .untested : .ready
        }

        public func remainingCooldown(at now: Date) -> TimeInterval {
            guard let coolingDownUntil else { return 0 }
            return max(0, coolingDownUntil.timeIntervalSince(now))
        }
    }

    /// The record for one member on one setup. Runs from another setup are not charged to this one,
    /// which is why a takeover looks for a different harness or computer.
    public static func status(of memberID: UUID, setup: String?, from samples: [Sample],
                              now: Date = Date()) -> Status {
        let recent = samples.filter { sample in
            sample.memberID == memberID && (sample.setup == nil || setup == nil || sample.setup == setup)
        }.sorted { $0.endedAt < $1.endedAt }.suffix(recentRuns)

        var completed = 0
        var failed = 0
        var stopped = 0
        var lastFailure: Failure?
        var lastFailureAt: Date?
        var streak = 0
        for sample in recent {
            switch sample.outcome {
            case .completed:
                completed += 1
                streak = 0
            case .stopped:
                // The user stopped the run, so the setup did nothing wrong.
                stopped += 1
                streak = 0
            case .failed:
                failed += 1
                guard let text = sample.failure,
                      TaskChatRecovery.canHandOver(after: text,
                                                   needsOpenRouterKey: sample.needsOpenRouterKey) else {
                    streak = 0
                    continue
                }
                lastFailure = Failure(text: text)
                lastFailureAt = sample.endedAt
                streak += 1
            }
        }

        var coolingDownUntil: Date?
        if let lastFailureAt, streak > 0 {
            let wait = streak > 1 ? repeatCooldown : cooldown
            let until = lastFailureAt.addingTimeInterval(wait)
            if until > now { coolingDownUntil = until }
        }
        return Status(completed: completed, failed: failed, stopped: stopped,
                      lastFailure: lastFailure, lastFailureAt: lastFailureAt,
                      coolingDownUntil: coolingDownUntil)
    }

    /// The member and setup a run record belongs to, so the panel and the picker read one record.
    public struct Key: Hashable, Sendable {
        public let memberID: UUID
        public let setup: String?

        public init(memberID: UUID, setup: String?) {
            self.memberID = memberID
            self.setup = setup
        }
    }
}
