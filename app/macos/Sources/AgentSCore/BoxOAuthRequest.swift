import CryptoKit
import Foundation
import Security

public enum BoxOAuthRequest {
    public enum Callback: Equatable, Sendable {
        case code(String)
        case denied
        case failed
    }

    public static func randomSecret() throws -> String {
        var bytes = [UInt8](repeating: 0, count: 32)
        guard SecRandomCopyBytes(kSecRandomDefault, bytes.count, &bytes) == errSecSuccess else {
            throw CocoaError(.fileReadUnknown)
        }
        return base64URL(Data(bytes))
    }

    public static func challenge(for verifier: String) -> String {
        base64URL(Data(SHA256.hash(data: Data(verifier.utf8))))
    }

    private static func base64URL(_ data: Data) -> String {
        data.base64EncodedString()
            .replacingOccurrences(of: "+", with: "-")
            .replacingOccurrences(of: "/", with: "_")
            .replacingOccurrences(of: "=", with: "")
    }

    public static func authorizationURL(endpoint: URL, resource: URL, clientID: String, redirect: URL,
                                        state: String, verifier: String, scope: String) -> URL? {
        guard var url = URLComponents(url: endpoint, resolvingAgainstBaseURL: false) else { return nil }
        let parameters = [
            URLQueryItem(name: "response_type", value: "code"),
            URLQueryItem(name: "client_id", value: clientID),
            URLQueryItem(name: "redirect_uri", value: redirect.absoluteString),
            URLQueryItem(name: "resource", value: resource.absoluteString),
            URLQueryItem(name: "scope", value: scope),
            URLQueryItem(name: "state", value: state),
            URLQueryItem(name: "code_challenge", value: challenge(for: verifier)),
            URLQueryItem(name: "code_challenge_method", value: "S256"),
        ]
        let names = Set(parameters.map(\.name))
        url.queryItems = (url.queryItems ?? []).filter { !names.contains($0.name) } + parameters
        url.percentEncodedQuery = url.percentEncodedQuery?.replacingOccurrences(of: "+", with: "%2B")
        return url.url
    }

    public static func callback(from request: String, port: UInt16, state: String,
                                host: String = "127.0.0.1") -> Callback? {
        let lines = request.components(separatedBy: "\r\n")
        guard let line = lines.first else { return nil }
        let fields = line.split(separator: " ", omittingEmptySubsequences: false)
        guard fields.count == 3, fields[0] == "GET", ["HTTP/1.0", "HTTP/1.1"].contains(fields[2]),
              fields[1].hasPrefix("/callback?"),
              let target = URLComponents(string: String(fields[1])), target.fragment == nil else { return nil }

        let headers = lines.dropFirst().prefix(while: { !$0.isEmpty }).compactMap { line -> (String, String)? in
            guard let colon = line.firstIndex(of: ":") else { return nil }
            return (String(line[..<colon]).lowercased(), line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces))
        }
        guard headers.filter({ $0.0 == "host" }).map(\.1) == ["\(host):\(port)"],
              headers.contains(where: { $0.0 == "user-agent" && !$0.1.isEmpty }) else { return nil }

        let params = target.queryItems ?? []
        guard params.filter({ $0.name == "state" }).map(\.value) == [state] else { return nil }
        let codes = params.filter { $0.name == "code" }
        let errors = params.filter { $0.name == "error" }
        if errors.count == 1, codes.isEmpty {
            return errors[0].value == "access_denied" ? .denied : .failed
        }
        guard errors.isEmpty, codes.count == 1, let code = codes[0].value, !code.isEmpty else { return nil }
        return .code(code)
    }

    public static func formBody(_ parameters: [URLQueryItem]) -> Data {
        // URLQueryItem permits literal "+" in URLs. Form encoding reserves it for spaces.
        var form = URLComponents()
        form.queryItems = parameters
        return Data((form.percentEncodedQuery ?? "").replacingOccurrences(of: "+", with: "%2B").utf8)
    }
}
