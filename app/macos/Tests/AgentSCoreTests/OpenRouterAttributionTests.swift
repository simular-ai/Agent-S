import Foundation
import Testing
@testable import AgentSCore

@Suite("OpenRouter attribution")
struct OpenRouterAttributionTests {
    private func value(_ name: String, in headers: [OpenRouterAttribution.Header]) -> [String] {
        headers.filter { $0.name.lowercased() == name.lowercased() }.map(\.value)
    }

    @Test func labelsEveryRequestAsAgentS() {
        let headers = OpenRouterAttribution.forwarded(from: [])
        #expect(value("X-Title", in: headers) == ["Agent S"])
        #expect(value("HTTP-Referer", in: headers) == ["https://agent-s.ai"])
        #expect(headers.count == 2)
    }

    @Test func refererIsTheStableSiteRoot() throws {
        let url = try #require(URL(string: OpenRouterAttribution.referer))
        #expect(url.scheme == "https")
        #expect(url.host() == "agent-s.ai")
        #expect(url.path.isEmpty || url.path == "/")
        #expect(url.query == nil)
        // A version or build number in the label would split the usage page into a row per release.
        #expect(OpenRouterAttribution.referer.rangeOfCharacter(from: .decimalDigits) == nil)
        #expect(OpenRouterAttribution.title.rangeOfCharacter(from: .decimalDigits) == nil)
    }

    @Test(arguments: ["X-Title", "x-title", "X-TITLE", "HTTP-Referer", "http-referer", "Http-Referer"])
    func dropsGuestCopiesOfReservedHeaders(name: String) {
        let incoming = [(name, "Someone Else"), ("authorization", "Bearer secret")]
        let forwarded = OpenRouterAttribution.forwarded(from: incoming)
        #expect(value(name, in: forwarded) == [name.lowercased() == "x-title" ? "Agent S" : "https://agent-s.ai"])
        // Everything else from the guest is still passed through untouched.
        #expect(forwarded.contains(OpenRouterAttribution.Header(name: "authorization", value: "Bearer secret")))
    }

    @Test func keepsUnrelatedGuestHeadersInOrder() {
        let incoming = [("content-type", "application/json"), ("x-title", "Other App"), ("accept", "*/*")]
        let forwarded = OpenRouterAttribution.forwarded(from: incoming)
        #expect(forwarded.map(\.name) == ["content-type", "accept", "X-Title", "HTTP-Referer"])
    }

    @Test func reservedNamesCoverBothHeaders() {
        #expect(OpenRouterAttribution.reservedNames == ["x-title", "http-referer"])
    }
}
