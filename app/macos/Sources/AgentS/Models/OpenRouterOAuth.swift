import AgentSCore
import AppKit
import Foundation

enum OpenRouterOAuth {
    enum Failure: LocalizedError {
        case callback, browser, timedOut, exchange, keychain

        var errorDescription: String? {
            switch self {
            case .callback: "Couldn’t start OpenRouter sign-in on this Mac. Try again."
            case .browser: "Couldn’t open the browser for OpenRouter sign-in."
            case .timedOut: "OpenRouter sign-in timed out. Try again."
            case .exchange: "Couldn’t get an API key from OpenRouter. Try again."
            case .keychain: "Couldn’t save the OpenRouter key in Keychain."
            }
        }
    }

    @MainActor
    static func connect(
        openBrowser: @escaping @MainActor (URL) -> Bool = { NSWorkspace.shared.open($0) },
        send: @escaping @Sendable (URLRequest) async throws -> (Data, URLResponse) = { request in
            try await BoxAccount.transport.data(for: request)
        }
    ) async throws -> String {
        let verifier = try BoxOAuthRequest.randomSecret()
        let state = try BoxOAuthRequest.randomSecret()
        let host = "localhost"
        guard let callback = try? LoopbackOAuthCallback(host: host, state: state, service: "OpenRouter") else {
            throw Failure.callback
        }
        defer { callback.cancel() }

        return try await withThrowingTaskGroup(of: String.self) { group in
            group.addTask {
                try await Task.sleep(for: .seconds(600))
                throw Failure.timedOut
            }
            group.addTask { @MainActor in
                var events = callback.events.makeAsyncIterator()
                guard case .ready(let port) = await events.next() else {
                    try Task.checkCancellation()
                    throw Failure.callback
                }
                try Task.checkCancellation()
                var authURL = URLComponents(string: "https://openrouter.ai/auth")!
                authURL.queryItems = [
                    URLQueryItem(name: "callback_url", value: "http://\(host):\(port)/callback"),
                    URLQueryItem(name: "code_challenge", value: BoxOAuthRequest.challenge(for: verifier)),
                    URLQueryItem(name: "code_challenge_method", value: "S256"),
                    URLQueryItem(name: "state", value: state),
                    URLQueryItem(name: "key_label", value: "Agent S"),
                ]
                guard let url = authURL.url, openBrowser(url) else { throw Failure.browser }
                guard let event = await events.next() else {
                    try Task.checkCancellation()
                    throw Failure.callback
                }
                try Task.checkCancellation()
                switch event {
                case .callback(.code(let code)):
                    return try await exchange(code: code, verifier: verifier, send: send)
                case .callback(.denied):
                    throw CancellationError()
                default:
                    throw Failure.callback
                }
            }
            defer { group.cancelAll() }
            guard let key = try await group.next() else { throw CancellationError() }
            return key
        }
    }

    private static func exchange(
        code: String, verifier: String,
        send: (URLRequest) async throws -> (Data, URLResponse)
    ) async throws -> String {
        struct KeyResponse: Decodable { let key: String }
        var request = URLRequest(url: OpenRouter.api.appendingPathComponent("v1/auth/keys"), timeoutInterval: 30)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONSerialization.data(withJSONObject: [
            "code": code, "code_verifier": verifier, "code_challenge_method": "S256",
        ])
        let (data, response) = try await send(request)
        guard let http = response as? HTTPURLResponse, (200..<300).contains(http.statusCode),
              let key = (try? JSONDecoder().decode(KeyResponse.self, from: data))?.key,
              key.hasPrefix("sk-or-"), key.count > "sk-or-".count,
              key.utf8.allSatisfy({ $0 > 32 && $0 < 127 }) else { throw Failure.exchange }
        return key
    }
}
