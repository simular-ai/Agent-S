import Foundation
import Testing
@testable import AgentSCore

struct TaskChatHealthTests {
    private let now = Date(timeIntervalSince1970: 1_700_000_000)

    private func run(_ memberID: UUID, setup: String?, _ outcome: TaskChatHealth.Outcome,
                     failure: String? = nil, minutesAgo: Double) -> TaskChatHealth.Sample {
        TaskChatHealth.Sample(memberID: memberID, setup: setup, outcome: outcome, failure: failure,
                              endedAt: now.addingTimeInterval(-minutesAgo * 60))
    }

    @Test func aStopCoolsTheSetupDownForAMinute() {
        let member = UUID()
        let status = TaskChatHealth.status(of: member, setup: "codex|thisMac", from: [
            run(member, setup: "codex|thisMac", .completed, minutesAgo: 30),
            run(member, setup: "codex|thisMac", .failed, failure: "workspace routing discovery timed out",
                minutesAgo: 2),
        ], now: now)
        #expect(status.isCoolingDown)
        #expect(status.state == .coolingDown)
        #expect(status.lastFailure == .timedOut)
        #expect(status.completed == 1 && status.failed == 1)
        // The stop was two minutes ago, so two of the ten are already spent.
        #expect(status.remainingCooldown(at: now) == TaskChatHealth.cooldown - 2 * 60)
        // The wait is short on purpose: the same setup is usually fine again in minutes.
        let later = TaskChatHealth.status(of: member, setup: "codex|thisMac", from: [
            run(member, setup: "codex|thisMac", .failed, failure: "workspace routing discovery timed out",
                minutesAgo: 2),
        ], now: now.addingTimeInterval(TaskChatHealth.cooldown + 1))
        #expect(!later.isCoolingDown)
        #expect(later.state == .ready)
    }

    @Test func aSetupThatStopsTwiceWaitsLonger() {
        let member = UUID()
        let status = TaskChatHealth.status(of: member, setup: "sai|box", from: [
            run(member, setup: "sai|box", .failed, failure: "Couldn't reach the computer: the request timed out.",
                minutesAgo: 20),
            run(member, setup: "sai|box", .failed, failure: "Couldn't reach the computer: the request timed out.",
                minutesAgo: 15),
        ], now: now)
        #expect(status.remainingCooldown(at: now) == TaskChatHealth.repeatCooldown - 15 * 60)
    }

    @Test func aFailureTheUserHasToClearSaysNothingAboutTheSetup() {
        let member = UUID()
        let status = TaskChatHealth.status(of: member, setup: "deepseek|thisMac", from: [
            TaskChatHealth.Sample(memberID: member, setup: "deepseek|thisMac", outcome: .failed,
                                  failure: "OpenRouter needs a key.", needsOpenRouterKey: true,
                                  endedAt: now.addingTimeInterval(-60)),
        ], now: now)
        #expect(!status.isCoolingDown)
        #expect(status.failed == 1)
        #expect(status.lastFailure == nil)
    }

    @Test func theUserStoppingARunIsNotTheSetupsFault() {
        let member = UUID()
        let status = TaskChatHealth.status(of: member, setup: "codex|thisMac", from: [
            run(member, setup: "codex|thisMac", .stopped, minutesAgo: 1),
        ], now: now)
        #expect(!status.isCoolingDown)
        #expect(status.stopped == 1)
        #expect(status.rating == 1)
    }

    @Test func aStopIsChargedToTheSetupThatRan() {
        let member = UUID()
        let samples = [
            run(member, setup: "codex|thisMac", .failed, failure: "The harness crashed.", minutesAgo: 1),
        ]
        #expect(TaskChatHealth.status(of: member, setup: "codex|thisMac", from: samples, now: now).isCoolingDown)
        // The same member on another computer has its own record.
        #expect(!TaskChatHealth.status(of: member, setup: "codex|box", from: samples, now: now).isCoolingDown)
        // Records saved before setups were recorded still count against the member.
        #expect(TaskChatHealth.status(of: member, setup: nil, from: samples, now: now).isCoolingDown)
        #expect(TaskChatHealth.status(of: UUID(), setup: "codex|thisMac", from: samples, now: now).runs == 0)
    }

    @Test func anUntestedMemberIsNotHeldBack() {
        let member = UUID()
        let status = TaskChatHealth.status(of: member, setup: "sai|box", from: [], now: now)
        #expect(status.runs == 0)
        #expect(status.state == .untested)
        #expect(status.rating == 1)
        #expect(status.summary == "No runs yet")
    }

    @Test func failuresAreNamedInTheFewShapesTheGroupActsOn() {
        #expect(TaskChatHealth.Failure(text: "workspace routing discovery timed out") == .timedOut)
        #expect(TaskChatHealth.Failure(text: "The Simular Box connection ended.") == .lostConnection)
        #expect(TaskChatHealth.Failure(text: "Codex quit unexpectedly.") == .crashed)
        #expect(TaskChatHealth.Failure(text: "Something else went wrong.") == .failed)
    }

    private func candidate(_ name: String, setup: String, health: TaskChatHealth.Status?) -> TaskChatResponder.Candidate {
        TaskChatResponder.Candidate(id: UUID(), name: name, handle: name.lowercased(),
                                    capabilities: ["code", "repository", "debugging"],
                                    isAvailable: true, setup: setup, health: health)
    }

    @Test func aHealthySetupGoesFirstWhenTwoMembersFitTheSame() throws {
        let cooling = candidate("Codex local", setup: "codex|thisMac",
                                health: TaskChatHealth.Status(completed: 3, failed: 1, lastFailure: .timedOut,
                                                              lastFailureAt: now, coolingDownUntil: now.addingTimeInterval(600)))
        let healthy = candidate("Codex peer", setup: "codex|box",
                                health: TaskChatHealth.Status(completed: 4, failed: 0))
        let context = TaskChatResponder.Context(text: "Fix the repository bug in the debugging tools",
                                               history: [], candidates: [cooling, healthy],
                                               previousResponderID: nil, hasAttachments: false)
        #expect(TaskChatResponder.fallback(for: context) == healthy.id)
        // The same members, both healthy: the first one listed still goes first.
        let first = candidate("Codex local", setup: "codex|thisMac", health: TaskChatHealth.Status(completed: 1))
        let second = candidate("Codex peer", setup: "codex|box", health: TaskChatHealth.Status(completed: 1))
        let tie = TaskChatResponder.Context(text: "Fix the repository bug in the debugging tools",
                                            history: [], candidates: [first, second],
                                            previousResponderID: nil, hasAttachments: false)
        #expect(TaskChatResponder.fallback(for: tie) == first.id)
    }

    @Test func aMemberThatJustStoppedStillRunsWhenItIsTheOnlyOneWhoFits() {
        let only = candidate("Codex local", setup: "codex|thisMac",
                             health: TaskChatHealth.Status(completed: 0, failed: 1, lastFailure: .timedOut,
                                                           lastFailureAt: now, coolingDownUntil: now.addingTimeInterval(600)))
        let context = TaskChatResponder.Context(text: "Fix the repository bug in the debugging tools",
                                               history: [], candidates: [only],
                                               previousResponderID: nil, hasAttachments: false)
        #expect(TaskChatResponder.fallback(for: context) == only.id)
    }

    @Test func healthNeverOverridesFit() {
        // The cooling member is the only one whose skills match the request.
        let cooling = candidate("Codex local", setup: "codex|thisMac",
                                health: TaskChatHealth.Status(completed: 0, failed: 1, lastFailure: .timedOut,
                                                              lastFailureAt: now, coolingDownUntil: now.addingTimeInterval(600)))
        let unrelated = TaskChatResponder.Candidate(id: UUID(), name: "Sai Staging", handle: "sai",
                                                    capabilities: ["browser", "websites"],
                                                    isAvailable: true, setup: "sai|box",
                                                    health: TaskChatHealth.Status(completed: 9, failed: 0))
        let context = TaskChatResponder.Context(text: "Fix the repository bug in the debugging tools",
                                               history: [], candidates: [cooling, unrelated],
                                               previousResponderID: nil, hasAttachments: false)
        #expect(TaskChatResponder.fallback(for: context) == cooling.id)
    }

    @Test func thePickerIsGivenTheRecentRecordAsEvidence() {
        let member = candidate("Codex local", setup: "codex|thisMac",
                               health: TaskChatHealth.Status(completed: 3, failed: 1, stopped: 1, lastFailure: .timedOut,
                                                             lastFailureAt: now, coolingDownUntil: now.addingTimeInterval(600)))
        let context = TaskChatResponder.Context(text: "Fix the repository bug", history: [], candidates: [member],
                                               previousResponderID: nil, hasAttachments: false)
        let prompt = TaskChatResponder.prompt(for: context)
        #expect(prompt.contains("\"recentRuns\""))
        #expect(prompt.contains("\"finished\":3"))
        #expect(prompt.contains("\"coolingDown\":true"))
        #expect(prompt.contains("\"lastFailure\":\"timed out\""))
        #expect(TaskChatResponder.instructions.contains("recentRuns"))
        // An untested member carries no record at all, so the picker reads its profile instead.
        let untested = candidate("Codex peer", setup: "codex|box", health: TaskChatHealth.Status())
        let bare = TaskChatResponder.Context(text: "Fix the repository bug", history: [], candidates: [untested],
                                             previousResponderID: nil, hasAttachments: false)
        #expect(!TaskChatResponder.prompt(for: bare).contains("\"recentRuns\""))
    }
}
