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
}
