import Foundation
import Testing
@testable import AgentS

struct HandoffDraftExecutionTests {
    @Test func savedPreferenceOverridesLaunchDefaultOnNextRead() throws {
        let suite = UUID().uuidString
        let defaults = try #require(UserDefaults(suiteName: suite))
        defer { defaults.removePersistentDomain(forName: suite) }
        let preference = ExecutionEnginePreference.self
        #expect(!preference.isEnabled(in: defaults, fallback: false))
        #expect(preference.isEnabled(in: defaults, fallback: true))
        defaults.set(true, forKey: preference.key)
        let reopened = try #require(UserDefaults(suiteName: suite))
        #expect(preference.isEnabled(in: reopened, fallback: false))
        defaults.set(false, forKey: preference.key)
        #expect(!preference.isEnabled(in: reopened, fallback: true))
    }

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
