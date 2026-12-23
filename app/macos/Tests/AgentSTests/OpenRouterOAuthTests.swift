import AgentSCore
import Foundation
import Testing
@testable import AgentS

struct OpenRouterOAuthTests {
    @Test @MainActor func connectsThroughLoopbackAndExchangesOnlyTheMatchingCode() async throws {
        let (urls, browser) = AsyncStream.makeStream(of: URL.self)
        let (requests, exchange) = AsyncStream.makeStream(of: URLRequest.self)
        let connection = Task {
            defer {
                browser.finish()
                exchange.finish()
            }
            return try await OpenRouterOAuth.connect(openBrowser: { url in
                browser.yield(url)
                return true
            }, send: { request in
                exchange.yield(request)
                let url = try #require(request.url)
                let response = try #require(HTTPURLResponse(url: url, statusCode: 200,
                                                            httpVersion: nil, headerFields: nil))
                return (Data(#"{"key":"sk-or-test-fixture"}"#.utf8), response)
            })
        }
        defer { connection.cancel() }

        var authURLs = urls.makeAsyncIterator()
        let url = try #require(await authURLs.next())
        let params = try #require(URLComponents(url: url, resolvingAgainstBaseURL: false)?.queryItems)
        func parameter(_ name: String) -> String? { params.first { $0.name == name }?.value }
        #expect(url.host == "openrouter.ai")
        #expect(url.path == "/auth")
        #expect(parameter("key_label") == "Agent S")
        #expect(parameter("code_challenge_method") == "S256")
        let state = try #require(parameter("state"))
        let callbackURL = try #require(parameter("callback_url"))
        var callback = try #require(URLComponents(string: callbackURL))
        #expect(callback.host == "localhost")
        #expect(callback.port != nil)

        for (returnedState, status) in [("mismatched", 400), (state, 200)] {
            callback.queryItems = [
                URLQueryItem(name: "state", value: returnedState),
                URLQueryItem(name: "code", value: returnedState == state ? "fixture-code" : "ignored-code"),
            ]
            let request = URLRequest(url: try #require(callback.url), timeoutInterval: 5)
            let (_, response) = try await URLSession.shared.data(for: request)
            #expect((response as? HTTPURLResponse)?.statusCode == status)
        }

        #expect(try await connection.value == "sk-or-test-fixture")
        var exchanges = requests.makeAsyncIterator()
        let request = try #require(await exchanges.next())
        #expect(request.url?.absoluteString == "https://openrouter.ai/api/v1/auth/keys")
        #expect(request.httpMethod == "POST")
        let data = try #require(request.httpBody)
        let body = try JSONDecoder().decode([String: String].self, from: data)
        let verifier = try #require(body["code_verifier"])
        #expect(BoxOAuthRequest.challenge(for: verifier) == parameter("code_challenge"))
        #expect(body["code"] == "fixture-code")
        #expect(body["code_challenge_method"] == "S256")
    }
}
