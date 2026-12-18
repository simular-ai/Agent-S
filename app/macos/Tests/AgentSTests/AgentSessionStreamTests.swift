import AgentSCore
import Combine
import Foundation
import Testing
@testable import AgentS

@MainActor
struct AgentSessionStreamTests {
    @Test func concurrentStreamsPublishOneUpdatePerBurstAndKeepTheirOwnText() async throws {
        let sessions = (1...4).map { makeSession(name: "Agent \($0)") }
        var updates = 0
        let observations = sessions.map { $0.$items.dropFirst().sink { _ in updates += 1 } }
        defer { for observation in observations { observation.cancel() } }

        for _ in 0..<250 {
            for (index, session) in sessions.enumerated() {
                session.receiveStreamEvent(.textDelta(id: "reply", text: "\(index)"))
            }
        }
        #expect(updates == 0)

        // The main actor also services UI tests in a parallel run.
        let deadline = ContinuousClock.now + .seconds(15)
        while updates < sessions.count, ContinuousClock.now < deadline {
            try await Task.sleep(for: .milliseconds(10))
        }
        #expect(updates == sessions.count)
        for (index, session) in sessions.enumerated() {
            #expect(session.taskReply == String(repeating: "\(index)", count: 250))
        }
    }

    @Test func snapshotsToolsAndFinishPreserveStreamOrder() {
        let session = makeSession(name: "Agent")
        session.receiveStreamEvent(.textDelta(id: "first", text: "Partial"))
        session.receiveStreamEvent(.textSnapshot(id: "first", text: "First"))
        session.receiveStreamEvent(.toolCall(id: "tool", name: "test", summary: "Run tests"))
        session.receiveStreamEvent(.textDelta(id: "second", text: "Sec"))
        session.receiveStreamEvent(.textDelta(id: "second", text: "ond"))
        session.receiveStreamEvent(.finished(result: nil, isError: false, costUSD: nil))

        #expect(session.items.map(\.text) == ["First", "Run tests", "Second"])
    }

    @Test func cachedTranscriptTracksTextDeltasAndStructuralChanges() {
        let session = makeSession(name: "Agent")
        let cache = ChatTranscriptCache()
        session.receiveStreamEvent(.textSnapshot(id: "first", text: "First"))
        let revision = session.transcriptRevision
        #expect(cache.read(session).lastItem?.text == "First")

        session.receiveStreamEvent(.textDelta(id: "first", text: " reply"))
        session.receiveStreamEvent(.usage(input: 1, output: 1))
        #expect(session.transcriptRevision == revision)
        #expect(cache.read(session).lastItem?.text == "First reply")

        session.receiveStreamEvent(.textSnapshot(id: "first", text: " "))
        #expect(cache.read(session).rows.isEmpty)
        session.receiveStreamEvent(.textDelta(id: "first", text: "Visible"))
        session.receiveStreamEvent(.toolCall(id: "tool", name: "test", summary: "Run tests"))
        #expect(cache.read(session).rows.count == 2)
    }

    @Test func collapsedGroupStateOnlyPublishesVisibleChanges() {
        let session = makeSession(name: "Agent")
        var statuses: [String] = []
        let observation = TaskChatLiveState.updates(for: session).sink { statuses.append($0.status) }
        defer { observation.cancel() }
        let line = String(repeating: "a", count: TaskChatLiveStatus.limit + 1)
        session.receiveStreamEvent(.textSnapshot(id: "reply", text: line))
        session.receiveStreamEvent(.textSnapshot(id: "reply", text: line + " more"))
        session.receiveStreamEvent(.toolCall(id: "tool", name: "test", summary: "Run tests"))
        #expect(statuses.count == 3)
    }

    @Test func saiProgressFlushesBeforeApprovalAndCompletion() {
        let session = makeSession(name: "Agent")
        session.receiveSaiEvent(["type": "tool-input-start", "toolCallId": "step", "toolName": "test"])
        session.receiveSaiEvent(["type": "data-progress", "data": ["text": "first"]])
        session.receiveSaiEvent(["type": "data-progress", "data": ["text": "second"]])
        #expect(session.items.first?.kind == .step(name: "test", done: false, failed: false, output: ""))

        session.receiveSaiEvent(["type": "data-approval-request", "data": ["approvalId": "approval"]])
        #expect(session.items.first?.kind == .step(name: "test", done: false, failed: false, output: "first\nsecond"))
        #expect(session.items.last?.id == "approval/approval")

        session.receiveSaiEvent(["type": "data-progress", "data": ["text": "third"]])
        session.receiveSaiEvent(["type": "finish"])
        #expect(session.items.first?.kind == .step(name: "test", done: true, failed: false, output: "first\nsecond\nthird"))
    }

    @Test func resettingClearsPendingText() async throws {
        let session = makeSession(name: "Agent")
        session.receiveStreamEvent(.textDelta(id: "reply", text: "Old reply"))
        session.reset()
        try await Task.sleep(for: .milliseconds(120))
        #expect(session.items.isEmpty)
    }

    @Test func accountModelSelectionsPersistIndependentlyOfTheActiveHarness() throws {
        let original = AgentConfig(name: "Agent", privacy: .localVM, harness: .codex, provider: .codexAccount,
                                   ollamaModel: "local-model", openRouterModel: "test/model")
        let encoder = JSONEncoder()
        let decoder = JSONDecoder()
        var config = try decoder.decode(AgentConfig.self, from: encoder.encode(original))
        #expect(config.accountModel.isEmpty)
        #expect(config.accountThinkingLevel.isEmpty)
        config.accountModel = "test-codex-model"
        config.accountThinkingLevel = "ultra"

        config.harness = .claudeCode
        config.provider = .claudeAccount
        #expect(config.accountModel.isEmpty)
        config.accountModel = "sonnet"
        #expect(config.accountThinkingLevel.isEmpty)
        config.accountThinkingLevel = "high"
        config = try decoder.decode(AgentConfig.self, from: encoder.encode(config))
        #expect(config.accountModel == "sonnet")

        config.harness = .codex
        config.provider = .codexAccount
        #expect(config.accountModel == "test-codex-model")
        #expect(config.accountThinkingLevel == "ultra")
        config.accountModel = ""
        #expect(config.accountThinkingLevel.isEmpty)
        config.accountModel = "test-codex-model"
        config.accountThinkingLevel = ""
        #expect(config.accountThinkingLevel.isEmpty)
        config.accountModel = ""
        #expect(config.accountModel.isEmpty)
        config.harness = .claudeCode
        config.provider = .claudeAccount
        #expect(config.accountModel == "sonnet")
        #expect(config.accountThinkingLevel == "high")
    }

    private func makeSession(name: String) -> AgentSession {
        AgentSession(config: AgentConfig(name: name, privacy: .thisMac, harness: .deepSeek, provider: .openRouter,
                                        ollamaModel: "", openRouterModel: ""), isTaskRun: true)
    }
}
