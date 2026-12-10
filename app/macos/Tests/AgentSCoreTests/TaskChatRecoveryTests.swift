import Foundation
import Testing
@testable import AgentSCore

struct TaskChatRecoveryTests {
    private func candidate(_ name: String, setup: String, capabilities: [String]) -> TaskChatResponder.Candidate {
        TaskChatResponder.Candidate(id: UUID(), name: name, handle: name.lowercased(), capabilities: capabilities,
                                    isAvailable: true, setup: setup)
    }

    @Test func aStopTheAssignmentDidNotAnticipateGoesToAnotherMember() {
        #expect(TaskChatRecovery.canHandOver(after: "Codex stopped: workspace routing discovery timed out"))
        #expect(TaskChatRecovery.canHandOver(after: "DeepSeek Harness stopped: unknown"))
        #expect(TaskChatRecovery.canHandOver(after: "Couldn't reach the computer: The request timed out."))
    }

    @Test func aFailureTheUserHasToClearKeepsItsOwnMember() {
        #expect(!TaskChatRecovery.canHandOver(after: "OpenRouter needs a key", needsOpenRouterKey: true))
        #expect(!TaskChatRecovery.canHandOver(
            after: "The model route changed. Send the files again to use the new route."))
        #expect(!TaskChatRecovery.canHandOver(
            after: "The Simular Box connection changed. Send the task again to use the current connection."))
        // The work may already be done, so a second member would repeat it.
        #expect(!TaskChatRecovery.canHandOver(
            after: "The sandbox connection ended before Agent S could confirm the turn finished. Check the result before sending again."))
    }

    @Test func theSetupThatStoppedIsNotAskedAgainFirst() throws {
        let codex = candidate("Codex local", setup: "codex|thisMac", capabilities: ["code", "repository", "debugging"])
        let sai = candidate("Sai Staging", setup: "sai|box", capabilities: ["browser", "websites"])
        let context = TaskChatResponder.Context(text: "Fix the repository bug", history: [], candidates: [codex, sai],
                                               previousResponderID: codex.id, hasAttachments: false)
        // The member that stopped is the best fit, which is why it ran first.
        #expect(TaskChatResponder.fallback(for: context) == codex.id)
        let decision = try #require(TaskChatRecovery.handover(for: context, avoiding: "codex|thisMac"))
        #expect(decision.responderID == sai.id)
        // Taking over does not change who a similar request belongs to.
        #expect(decision.assignmentCondition == nil)
    }

    @Test func theOnlyMemberLeftTakesTheRequestEvenOnTheSameSetup() throws {
        let codex = candidate("Codex local", setup: "codex|thisMac", capabilities: ["code"])
        let other = candidate("Codex peer", setup: "codex|thisMac", capabilities: ["code"])
        let context = TaskChatResponder.Context(text: "Fix the repository bug", history: [], candidates: [other],
                                               previousResponderID: codex.id, hasAttachments: false)
        #expect(TaskChatRecovery.handover(for: context, avoiding: "codex|thisMac")?.responderID == other.id)
        let empty = TaskChatResponder.Context(text: "Fix the repository bug", history: [], candidates: [],
                                             previousResponderID: nil, hasAttachments: false)
        #expect(TaskChatRecovery.handover(for: empty, avoiding: nil) == nil)
    }
}
