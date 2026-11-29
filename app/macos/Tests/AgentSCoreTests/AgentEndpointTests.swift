import AgentSCore
import Foundation
import Testing

struct AgentEndpointTests {
    @Test func normalizesProductionAndCustomEndpoints() throws {
        #expect(try AgentEndpoint.parse("  ", for: .sai) == nil)
        #expect(try AgentEndpoint.parse(" HTTPS://API.SIMULAR.AI:443/ ", for: .sai) == nil)
        #expect(try AgentEndpoint.parse("https://mcp.box.simular.ai", for: .box) == nil)
        #expect(try AgentEndpoint.parse("https://Sai.example.test:8443/staging/", for: .sai)
                == "https://sai.example.test:8443/staging")
        #expect(try AgentEndpoint.parse("https://box.example.test", for: .box) == "https://box.example.test/mcp")
        #expect(try AgentEndpoint.parse("https://box.example.test/edge/mcp", for: .box)
                == "https://box.example.test/edge/mcp")
    }

    @Test(arguments: [
        "http://sai.example.test", "sai.example.test", "https://",
        "https://user:password@sai.example.test", "https://sai.example.test?token=key",
        "https://sai.example.test/#fragment", "https://sai.example.test:65536",
    ])
    func rejectsInvalidEndpoints(_ endpoint: String) {
        #expect(throws: AgentEndpoint.InvalidURL.self) { try AgentEndpoint.parse(endpoint, for: .sai) }
    }

    @Test func customRoutesKeepSeparateContinuations() throws {
        let production = AgentMemoryRoute(privacy: .remote, harness: .sai, provider: nil, saiMachine: "same-machine")
        let staging = AgentMemoryRoute(privacy: .remote, harness: .sai, provider: nil, saiMachine: "same-machine",
                                       endpoint: "https://sai.example.test")
        #expect(staging != production)
        #expect(staging.continuationKey != production.continuationKey)
        let originalRoute = Data("""
            {"privacy":"remote","harness":"sai","computer":"sai","target":"same-machine"}
            """.utf8)
        let decoded = try JSONDecoder().decode(AgentMemoryRoute.self, from: originalRoute)
        #expect(decoded == production)
        #expect(decoded.continuationKey == production.continuationKey)
    }
}
