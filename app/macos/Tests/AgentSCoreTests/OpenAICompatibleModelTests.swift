import Foundation
import Testing
@testable import AgentSCore

@Suite("OpenAI-compatible models")
struct OpenAICompatibleModelTests {
    @Test func preservesTheAPIBaseAndExactModelID() throws {
        let route = try OpenAICompatibleModel(baseURL: " HTTPS://Models.example:443/team/v1/ ", model: " org/model+quant ")
        #expect(route.baseURL.absoluteString == "https://models.example/team/v1")
        #expect(route.model == "org/model+quant")
        #expect(try JSONDecoder().decode(OpenAICompatibleModel.self, from: JSONEncoder().encode(route)) == route)
    }

    @Test func keepsSavedModelsWithoutManualOverrides() throws {
        let data = Data(#"{"baseURL":"https://models.example/v1","model":"org/model"}"#.utf8)
        let saved = try JSONDecoder().decode(OpenAICompatibleModel.self, from: data)
        #expect(saved.limits == nil)
        let limits = ModelTokenLimits(outputTokens: 40_000)
        let route = try OpenAICompatibleModel(baseURL: saved.baseURL.absoluteString, model: saved.model, limits: limits)
        #expect(try JSONDecoder().decode(OpenAICompatibleModel.self, from: JSONEncoder().encode(route)).limits == limits)
    }

    @Test func resolvesKnownLimitsAndOnlyEstimatesMissingValues() {
        let both = ModelTokenLimits(contextTokens: 100_000, outputTokens: 40_000)
        #expect(ModelTokenLimits.resolve(both, for: .openAICompatible) == (100_000, 40_000))
        let onlyContext = ModelTokenLimits(contextTokens: 4_096)
        #expect(ModelTokenLimits.resolve(onlyContext, for: .openAICompatible) == (4_096, 2_048))
        let onlyOutput = ModelTokenLimits(outputTokens: 40_000)
        let resolved = ModelTokenLimits.resolve(onlyOutput, for: .openAICompatible)
        #expect(resolved.outputTokens == 40_000)
        #expect(resolved.contextTokens > resolved.outputTokens)
        let fullOutput = ModelTokenLimits(contextTokens: 131_072, outputTokens: 131_072)
        #expect(ModelTokenLimits.resolve(fullOutput, for: .openAICompatible) == (131_072, 114_688))
        let unusable = ModelTokenLimits(contextTokens: 1, outputTokens: -20)
        #expect(ModelTokenLimits.resolve(unusable, for: .openAICompatible)
            == (ModelProvider.openAICompatible.contextTokens, ModelProvider.openAICompatible.maxOutputTokens))
    }

    @Test func validatesManualLimits() throws {
        let validOutputOnly = ModelTokenLimits(outputTokens: 40_000)
        try validOutputOnly.validate()
        let invalid = ModelTokenLimits(contextTokens: 8_192, outputTokens: 8_192)
        #expect(throws: (any Error).self) {
            try OpenAICompatibleModel(baseURL: "https://models.example/v1", model: "model", limits: invalid)
        }
    }

    @Test(arguments: ["127.0.0.1", "[::1]", "localhost"])
    func allowsLocalHTTP(_ host: String) throws {
        let route = try OpenAICompatibleModel(baseURL: "http://\(host):8080/v1", model: "model")
        #expect(route.baseURL.scheme == "http")
    }

    @Test(arguments: ["http://models.example/v1", "https://user:pass@models.example/v1",
                      "https://models.example/v1?token=secret", "https://models.example/v1#part",
                      "https://models.example:0/v1", "https://models.example:65536/v1", "models.example/v1"])
    func rejectsUnprotectedOrAmbiguousEndpoints(_ endpoint: String) {
        #expect(throws: (any Error).self) { try OpenAICompatibleModel(baseURL: endpoint, model: "model") }
    }

    @Test(arguments: ["", "  ", "model\nkey", "model\tkey"])
    func rejectsMissingOrMultilineModels(_ model: String) {
        #expect(throws: (any Error).self) { try OpenAICompatibleModel(baseURL: "https://models.example/v1", model: model) }
    }

    @Test(arguments: [Harness.deepSeek, .codex])
    func guestCommandsUseTheLocalProxy(_ harness: Harness) {
        let address = "http://127.0.0.1:21436"
        let shell = harness.remoteShell(prompt: "Hello", resume: nil, model: "org/model+q",
                                        ollamaURL: address, provider: .openAICompatible, apiKey: "turn-token")
        #expect(shell.contains(address + "/v1"))
        #expect(shell.contains("AGENT_S_PROXY_KEY='turn-token'"))
        #expect(shell.contains("org/model+q"))
        if harness == .deepSeek {
            #expect(shell.contains("api: openai-completions"))
            #expect(shell.contains("agent-s-openai-compatible.patch.yml"))
        } else {
            #expect(shell.contains(#"wire_api="responses""#))
        }
    }

    @Test func cerebrasUsesChatCompletionsThroughTheGuestProxy() throws {
        let config = try Cerebras.connection(model: Cerebras.defaultModel)
        #expect(config.baseURL.absoluteString == "https://api.cerebras.ai/v1")
        #expect(config.model == "gpt-oss-120b")
        #expect(ModelProvider.cerebras.displayName == "Cerebras (ZDR)")

        let address = "http://127.0.0.1:21436"
        let shell = Harness.deepSeek.remoteShell(prompt: "Hello", resume: nil, model: config.model,
                                                ollamaURL: address, provider: .cerebras, apiKey: "turn-token")
        #expect(shell.contains(address + "/v1"))
        #expect(shell.contains("api: openai-completions"))
        #expect(shell.contains("AGENT_S_PROXY_KEY='turn-token'"))
        #expect(shell.contains("agent-s-cerebras.patch.yml"))
        for harness in [Harness.codex, .claudeCode] {
            #expect(harness.remoteShell(prompt: "Hello", resume: nil, model: config.model,
                                       ollamaURL: address, provider: .cerebras).isEmpty)
        }
    }

    @Test func usesKnownLimitsForGuestInference() {
        let limits = ModelTokenLimits(contextTokens: 128_000, outputTokens: 32_000)
        let baseURL = "http://127.0.0.1:11436"
        let deepSeek = Harness.deepSeek.remoteShell(prompt: "Hello", resume: nil, model: "org/model", ollamaURL: baseURL,
                                                    provider: .openAICompatible, modelLimits: limits)
        #expect(deepSeek.contains("contextWindow: 128000\n            maxTokens: 32000"))
        #expect(deepSeek.contains("headroomTokens: 11999"))
        let codex = Harness.codex.remoteShell(prompt: "Hello", resume: nil, model: "org/model", ollamaURL: baseURL,
                                              provider: .openAICompatible, modelLimits: limits)
        #expect(codex.contains("model_context_window=128000"))
        #expect(!codex.contains("32000"))
    }

    @Test func suppliesOpenRouterLimitsToClaudeCode() {
        let limits = ModelTokenLimits(contextTokens: 128_000, outputTokens: 32_000)
        let baseURL = "http://127.0.0.1:11435"
        let sandbox = Harness.claudeCode.remoteShell(prompt: "Hello", resume: nil, model: "org/model", ollamaURL: baseURL,
                                                    provider: .openRouter, modelLimits: limits)
        #expect(sandbox.contains("CLAUDE_CODE_MAX_CONTEXT_TOKENS=128000"))
        #expect(sandbox.contains("CLAUDE_CODE_MAX_OUTPUT_TOKENS=32000"))
        let box = BoxClaudeCommand(prompt: "Hello", resume: nil, model: "org/model", provider: .openRouter,
                                   apiKey: "token", boxName: nil, baseURL: baseURL, modelLimits: limits)
        let mac = MacClaudeCommand(prompt: "Hello", resume: nil, model: "org/model", provider: .openRouter,
                                   apiKey: "token", baseURL: baseURL, macToolPath: "/tmp/mac", modelLimits: limits)
        for environment in [
            box.environment(home: "/tmp/home", configDir: "/tmp/claude", boxToken: "box-token"),
            mac.environment(home: "/tmp/home", configDir: "/tmp/claude", path: "/usr/bin",
                            approvalToken: "approval-token"),
        ] {
            #expect(environment["CLAUDE_CODE_MAX_CONTEXT_TOKENS"] == "128000")
            #expect(environment["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] == "32000")
        }
    }
}
