import Testing
@testable import AgentS

struct HandoffDraftExecutionTests {
    @Test func replayUsesCurrentBackendAndChecksFreshOutput() async throws {
        let first = try await HandoffDraftService.executeDraft("first", using: .onDevice) {
            .init("  draft " + $0)
        }
        #expect(first == "draft first")
        let second = try await HandoffDraftService.executeDraft("second", using: .ollama(model: "fixture")) {
            .init("updated " + $0)
        }
        #expect(second == "updated second")
        await #expect(throws: HandoffDraftService.Failure.invalidResponse) {
            try await HandoffDraftService.executeDraft("third", using: .onDevice) { _ in .init("   ") }
        }
    }
}
