import Foundation
import Testing
@testable import AgentSCore

struct HarnessModelCatalogTests {
    @Test func showsSelectableCodexModelsInProviderOrder() {
        let catalog = HarnessModelCatalog.codex([
            ["id": "rpc-id", "model": "first-model", "displayName": "First Model", "description": "General coding"],
            ["model": "internal", "hidden": true, "isDefault": true],
            ["model": "default-model", "isDefault": true, "defaultReasoningEffort": "low",
             "supportedReasoningEfforts": [
                 ["reasoningEffort": "low", "description": "Faster responses"],
                 ["reasoningEffort": "ultra", "description": "Automatic delegation"],
             ]],
            ["model": "first-model"],
            ["id": "missing-launch-id"],
        ])
        #expect(catalog.models.map(\.id) == ["first-model", "default-model"])
        #expect(catalog.models.first?.name == "First Model")
        #expect(catalog.models.first?.description == "General coding")
        #expect(catalog.defaultModel?.id == "default-model")
        #expect(catalog.model(for: "")?.defaultEffort == "low")
        #expect(catalog.model(for: "")?.efforts.map(\.id) == ["low", "ultra"])
        #expect(catalog.model(for: "")?.efforts.last?.description == "Automatic delegation")
        #expect(catalog.model(for: "first-model")?.efforts.isEmpty == true)
    }

    @Test func decodesClaudeAliasesAndOlderModelsFromAccountInitialization() throws {
        let line = #"{"type":"control_response","response":{"subtype":"success","request_id":"agent-s-usage","response":{"account":{"apiProvider":"firstParty","subscriptionType":"team"},"models":[{"value":"default","resolvedModel":"claude-current","displayName":"Default","description":"Current Opus"},{"value":"opus","resolvedModel":"claude-current","displayName":"Current Opus"},{"value":"claude-older","displayName":"Older Opus","overflow":true}]}}}"#
        let catalog = try #require(ClaudeUsageCheck.modelCatalog(from: line))
        #expect(catalog.models.map(\.id) == ["opus", "claude-older"])
        #expect(catalog.models.map(\.modelID) == ["claude-current", "claude-older"])
        #expect(catalog.defaultModel?.description == "Current Opus")
        #expect(ClaudeUsageCheck.modelCatalog(from: line.replacingOccurrences(of: "firstParty", with: "bedrock")) == nil)
        #expect(ClaudeUsageCheck.modelCatalog(from: line.replacingOccurrences(of: "agent-s-usage", with: "other")) == nil)
    }

    @Test func listsClaudeModelsBeforeSignInWithoutEnablingSubscriptionUsage() throws {
        let line = #"{"type":"control_response","response":{"subtype":"success","request_id":"agent-s-usage","response":{"account":{"apiProvider":"firstParty"},"models":[{"value":"default","resolvedModel":"claude-current","displayName":"Default (recommended)","supportsEffort":true,"supportedEffortLevels":["low","high","xhigh","max"]},{"value":"opus","resolvedModel":"claude-current","displayName":"Opus"},{"value":"fable","displayName":"Fable"},{"value":"sonnet","displayName":"Sonnet","supportsEffort":true,"supportedEffortLevels":["medium","high"]},{"value":"haiku","displayName":"Haiku"}],"commands":[{"name":"usage","builtin":true}]}}}"#
        let catalog = try #require(ClaudeUsageCheck.modelCatalog(from: line))
        #expect(catalog.models.map(\.id) == ["opus", "fable", "sonnet", "haiku"])
        #expect(catalog.defaultModel?.modelID == "claude-current")
        #expect(catalog.model(for: "")?.efforts.map(\.id) == ["low", "high", "xhigh", "max"])
        #expect(catalog.model(for: "sonnet")?.efforts.map(\.id) == ["medium", "high"])
        #expect(catalog.model(for: "haiku")?.efforts.isEmpty == true)
        #expect(ClaudeUsageCheck.canRequestUsage(from: line) == false)
    }
}
