import AgentSCore
import AppKit
import Foundation
import Network

enum BoxOAuth {
    private static let resource = AgentEndpoint.boxDefault
    // Register the exact URIs so we can reuse a client even when the server compares ports.
    private static let ports: [UInt16] = [48321, 48322, 48323, 48324]
    private static let scope = "boxes connect openid email"
    private static let registrationKey = "BoxOAuthRegistration"

    private struct Metadata: Decodable {
        let issuer: URL
        let authorization_endpoint: URL
        let token_endpoint: URL
        let registration_endpoint: URL?
    }

    private struct ProtectedResource: Decodable {
        let resource: URL
        let authorization_servers: [URL]
    }

    private struct Registration: Codable {
        let endpoint: URL
        let clientID: String
        let redirects: [URL]
    }

    private struct Tokens: Decodable {
        let access_token: String
        let refresh_token: String?
        let expires_in: Double?
        let token_type: String

        func credential(clientID: String, endpoint: URL, replacing previous: BoxCredential? = nil) throws -> BoxCredential {
            guard token_type.lowercased() == "bearer", !access_token.isEmpty,
                  access_token.unicodeScalars.allSatisfy({ $0.value > 32 && $0.value < 127 }),
                  expires_in.map({ $0.isFinite && $0 > 0 }) ?? true else { throw Failure.invalidResponse }
            return BoxCredential(connectionID: previous?.connectionID ?? UUID(), clientID: clientID,
                                 tokenEndpoint: endpoint, accessToken: access_token,
                                 refreshToken: refresh_token.flatMap { $0.isEmpty ? nil : $0 } ?? previous?.refreshToken,
                                 expiresAt: expires_in.map { Date.now.addingTimeInterval($0) })
        }
    }

    private enum Failure: LocalizedError {
        case invalidResponse, rejected, browser, callback, invalidClient, invalidGrant

        var errorDescription: String? {
            switch self {
            case .invalidResponse: "Simular Box returned an invalid sign-in response."
            case .rejected: "Simular Box couldn’t complete sign-in. Try again."
            case .browser: "Couldn’t open the browser for Simular Box sign-in."
            case .callback: "Couldn’t open a local port for Simular Box sign-in."
            case .invalidClient, .invalidGrant: "Reconnect Simular Box to continue."
            }
        }
    }

    @MainActor
    static func signIn() async throws -> BoxCredential {
        let metadata = try await discover()
        let redirects = ports.map(redirectURL)
        let clientID = try await clientID(for: metadata, redirects: redirects)
        do {
            return try await authorize(metadata: metadata, clientID: clientID)
        } catch Failure.invalidClient {
            UserDefaults.standard.removeObject(forKey: registrationKey)
            let replacement = try await BoxOAuth.clientID(for: metadata, redirects: redirects)
            return try await authorize(metadata: metadata, clientID: replacement)
        }
    }

    @MainActor
    private static func authorize(metadata: Metadata, clientID: String) async throws -> BoxCredential {
        let state = try BoxOAuthRequest.randomSecret()
        let verifier = try BoxOAuthRequest.randomSecret()
        return try await withThrowingTaskGroup(of: BoxCredential.self) { group in
            group.addTask {
                try await Task.sleep(for: .seconds(600))
                throw CancellationError()
            }
            group.addTask { @MainActor in
                for port in ports {
                    try Task.checkCancellation()
                    guard let endpointPort = NWEndpoint.Port(rawValue: port),
                          let listener = try? LoopbackOAuthCallback(
                            port: endpointPort, state: state, service: "Simular Box") else { continue }
                    defer { listener.cancel() }
                    var events = listener.events.makeAsyncIterator()
                    // The port can be occupied. Retry with another registered redirect in that case.
                    guard await events.next() == .ready(port) else { continue }
                    try Task.checkCancellation()
                    let redirect = redirectURL(port)
                    guard let url = BoxOAuthRequest.authorizationURL(endpoint: metadata.authorization_endpoint,
                                                                     resource: resource, clientID: clientID,
                                                                     redirect: redirect, state: state,
                                                                     verifier: verifier, scope: scope),
                          NSWorkspace.shared.open(url) else { throw Failure.browser }
                    guard let event = await events.next() else {
                        try Task.checkCancellation()
                        throw Failure.callback
                    }
                    switch event {
                    case .callback(.code(let code)):
                        try Task.checkCancellation()
                        return try await exchange(endpoint: metadata.token_endpoint, clientID: clientID, parameters: [
                            "grant_type": "authorization_code", "code": code, "code_verifier": verifier,
                            "redirect_uri": redirect.absoluteString, "resource": resource.absoluteString,
                        ])
                    case .callback(.denied): throw CancellationError()
                    default: throw Failure.rejected
                    }
                }
                try Task.checkCancellation()
                throw Failure.callback
            }
            defer { group.cancelAll() }
            guard let credential = try await group.next() else { throw CancellationError() }
            return credential
        }
    }

    static func refresh(_ credential: BoxCredential) async -> BoxAuth.RefreshResult {
        guard let refreshToken = credential.refreshToken else { return .reconnect }
        do {
            let updated = try await exchange(endpoint: credential.tokenEndpoint, clientID: credential.clientID,
                                             parameters: ["grant_type": "refresh_token", "refresh_token": refreshToken,
                                                          "resource": resource.absoluteString], replacing: credential)
            return .renewed(updated)
        } catch Failure.invalidGrant {
            return .reconnect
        } catch Failure.invalidClient {
            await MainActor.run {
                let registration = UserDefaults.standard.data(forKey: registrationKey)
                    .flatMap { try? JSONDecoder().decode(Registration.self, from: $0) }
                if registration?.clientID == credential.clientID {
                    UserDefaults.standard.removeObject(forKey: registrationKey)
                }
            }
            return .reconnect
        } catch {
            return .unavailable
        }
    }

    private static func redirectURL(_ port: UInt16) -> URL {
        URL(string: "http://127.0.0.1:\(port)/callback")!
    }

    private static func trusted(_ url: URL) -> Bool {
        guard url.scheme == "https", url.user == nil, url.password == nil, url.fragment == nil,
              url.port == nil || url.port == 443, let host = url.host?.lowercased() else { return false }
        return host == "box.simular.ai" || host.hasSuffix(".box.simular.ai")
    }

    private static func discover() async throws -> Metadata {
        var protectedURL = URLComponents(url: resource, resolvingAgainstBaseURL: false)!
        protectedURL.path = "/.well-known/oauth-protected-resource" + protectedURL.path
        var issuer: URL?
        if let url = protectedURL.url,
           let protected = try await protectedResource(at: url) {
            issuer = protected
        } else {
            var request = URLRequest(url: resource)
            request.httpMethod = "POST"
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")
            request.setValue("application/json, text/event-stream", forHTTPHeaderField: "Accept")
            request.httpBody = Data(#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"Agent S","version":"1"}}}"#.utf8)
            let (_, response) = try await send(request)
            if response.statusCode == 401,
               let challenge = response.value(forHTTPHeaderField: "WWW-Authenticate"),
               let start = challenge.range(of: "resource_metadata=\"")?.upperBound,
               let end = challenge[start...].firstIndex(of: "\""),
               let url = URL(string: String(challenge[start..<end])) {
                issuer = try await protectedResource(at: url)
            }
        }
        var discovery = URLComponents(url: issuer ?? resource, resolvingAgainstBaseURL: false)!
        let issuerPath = issuer == nil || discovery.path == "/" ? "" : discovery.path
        discovery.path = "/.well-known/oauth-authorization-server" + issuerPath
        discovery.query = nil
        guard let url = discovery.url else { throw Failure.invalidResponse }
        var (data, response) = try await send(URLRequest(url: url))
        if response.statusCode == 404, !issuerPath.isEmpty {
            discovery.path = "/.well-known/oauth-authorization-server"
            guard let rootURL = discovery.url else { throw Failure.invalidResponse }
            (data, response) = try await send(URLRequest(url: rootURL))
        }
        guard response.statusCode == 200 else { throw Failure.invalidResponse }
        let metadata = try JSONDecoder().decode(Metadata.self, from: data)
        guard trusted(metadata.issuer), issuer == nil || metadata.issuer == issuer,
              trusted(metadata.authorization_endpoint), trusted(metadata.token_endpoint) else { throw Failure.invalidResponse }
        return metadata
    }

    private static func protectedResource(at url: URL) async throws -> URL? {
        let (data, response) = try await send(URLRequest(url: url))
        guard response.statusCode == 200 else { return nil }
        let metadata = try JSONDecoder().decode(ProtectedResource.self, from: data)
        guard metadata.resource == resource,
              let issuer = metadata.authorization_servers.first(where: trusted),
              URLComponents(url: issuer, resolvingAgainstBaseURL: false)?.query == nil
        else { throw Failure.invalidResponse }
        return issuer
    }

    @MainActor
    private static func clientID(for metadata: Metadata, redirects: [URL]) async throws -> String {
        guard let endpoint = metadata.registration_endpoint, trusted(endpoint) else { throw Failure.invalidResponse }
        let defaults = UserDefaults.standard
        if let data = defaults.data(forKey: registrationKey),
           let registration = try? JSONDecoder().decode(Registration.self, from: data),
           registration.endpoint == endpoint, registration.redirects == redirects {
            return registration.clientID
        }
        var request = URLRequest(url: endpoint)
        request.httpMethod = "POST"
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.httpBody = try JSONSerialization.data(withJSONObject: [
            "client_name": "Agent S", "application_type": "native",
            "redirect_uris": redirects.map(\.absoluteString), "token_endpoint_auth_method": "none",
            "response_types": ["code"], "grant_types": ["authorization_code", "refresh_token"],
        ])
        let (data, response) = try await send(request)
        guard (200..<300).contains(response.statusCode),
              let body = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let id = body["client_id"] as? String, !id.isEmpty else { throw Failure.rejected }
        defaults.set(try JSONEncoder().encode(Registration(endpoint: endpoint, clientID: id, redirects: redirects)),
                     forKey: registrationKey)
        return id
    }

    private static func exchange(endpoint: URL, clientID: String, parameters: [String: String],
                                 replacing previous: BoxCredential? = nil) async throws -> BoxCredential {
        var request = URLRequest(url: endpoint)
        request.httpMethod = "POST"
        request.setValue("application/x-www-form-urlencoded", forHTTPHeaderField: "Content-Type")
        request.httpBody = BoxOAuthRequest.formBody(parameters.merging(["client_id": clientID]) { _, id in id }
            .map { URLQueryItem(name: $0.key, value: $0.value) })
        let (data, response) = try await send(request)
        guard (200..<300).contains(response.statusCode) else {
            if (400..<500).contains(response.statusCode),
               let body = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
                if body["error"] as? String == "invalid_client" { throw Failure.invalidClient }
                if body["error"] as? String == "invalid_grant" { throw Failure.invalidGrant }
            }
            throw Failure.rejected
        }
        return try JSONDecoder().decode(Tokens.self, from: data)
            .credential(clientID: clientID, endpoint: endpoint, replacing: previous)
    }

    private static func send(_ request: URLRequest) async throws -> (Data, HTTPURLResponse) {
        guard let url = request.url, trusted(url) else { throw Failure.invalidResponse }
        var request = request
        request.timeoutInterval = 30
        let (data, response) = try await BoxAccount.transport.data(for: request)
        guard let http = response as? HTTPURLResponse else { throw Failure.invalidResponse }
        return (data, http)
    }
}
