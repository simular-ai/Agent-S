import AgentSCore
import Foundation
import Testing
@testable import AgentS

@MainActor
struct CerebrasSetupTests {
    @Test func startsWithCerebrasDefaultsAndPersistsOnlyTheModelChoice() throws {
        var draft = OpenAICompatibleDraft(provider: .cerebras)
        let defaultConnection = try #require(draft.configuration)
        let expectedDefault = try Cerebras.connection(model: Cerebras.defaultModel)
        #expect(defaultConnection == expectedDefault)
        #expect(draft.enteredKey.isEmpty)

        draft.modelID = " qwen-3.8-27b "
        draft.apiKey = " test-secret "
        let choice = try #require(draft.configuration)
        let config = AgentConfig(name: "Cerebras agent", privacy: .thisMac, harness: .deepSeek,
                                 provider: .cerebras, ollamaModel: "", openRouterModel: "", cerebrasModel: choice.model)
        #expect(draft.enteredKey == "test-secret")
        let data = try JSONEncoder().encode(config)
        #expect(!String(decoding: data, as: UTF8.self).contains(draft.enteredKey))
        let restored = try JSONDecoder().decode(AgentConfig.self, from: data).enforcingPrivacy
        #expect(restored.provider == .cerebras)
        #expect(restored.modelConnection == choice)
    }

    @Test func keepsAnExistingCustomConnectionSeparateFromCerebras() throws {
        let custom = try OpenAICompatibleModel(baseURL: "https://models.example/v1", model: "custom")
        var config = AgentConfig(name: "Agent", privacy: .thisMac, harness: .deepSeek, provider: .openAICompatible,
                                 ollamaModel: "", openRouterModel: "", customModel: custom)
        let oldData = try JSONEncoder().encode(config)
        config = try JSONDecoder().decode(AgentConfig.self, from: oldData)
        #expect(config.modelConnection == custom)

        config.provider = .cerebras
        #expect(config.modelConnection?.baseURL.absoluteString == Cerebras.baseURL)
        config.provider = .openAICompatible
        #expect(config.modelConnection == custom)
    }
}
