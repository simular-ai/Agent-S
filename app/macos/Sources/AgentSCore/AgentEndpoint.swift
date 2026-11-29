import Foundation

/// An optional override for the computer service. Credentials are stored separately.
public enum AgentEndpoint {
    public static let saiDefault = URL(string: "https://api.simular.ai")!
    public static var boxDefault: URL { URL(string: Box.mcpURL)! }

    public enum InvalidURL: LocalizedError {
        case invalid

        public var errorDescription: String? {
            "Enter an HTTPS endpoint without a username, password, query, or fragment."
        }
    }

    public static func parse(_ text: String, for computer: CloudComputer) throws -> String? {
        let input = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !input.isEmpty else { return nil }
        guard var url = URLComponents(string: input), url.scheme?.lowercased() == "https",
              let host = url.host?.lowercased(), !host.isEmpty,
              !input.contains(where: { $0.isWhitespace || $0.isNewline || $0 == "\\" }),
              url.user == nil, url.password == nil, url.query == nil, url.fragment == nil,
              url.port.map({ (1...65535).contains($0) }) ?? true else { throw InvalidURL.invalid }
        url.scheme = "https"
        url.host = host
        if url.port == 443 { url.port = nil }
        if computer == .sai {
            // Sai paths are appended to the base. Collapse trailing separators.
            while url.percentEncodedPath.hasSuffix("/") { url.percentEncodedPath.removeLast() }
        } else if url.path.isEmpty || url.path == "/" {
            url.path = "/mcp"
        }
        guard let normalized = url.url else { throw InvalidURL.invalid }
        let defaultURL = computer == .sai ? saiDefault : boxDefault
        return normalized == defaultURL ? nil : normalized.absoluteString
    }
}
