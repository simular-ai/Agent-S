import Foundation

/// A model's OpenAI-compatible route. Its credential is stored separately in the Keychain.
public struct OpenAICompatibleModel: Codable, Equatable, Sendable {
    public let baseURL: URL
    public let model: String
    public let limits: ModelTokenLimits?

    public init(baseURL text: String, model: String, limits: ModelTokenLimits? = nil) throws {
        let input = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard var url = URLComponents(string: input),
              let scheme = url.scheme?.lowercased(), let host = url.host?.lowercased(), !host.isEmpty,
              !input.contains(where: { $0.isWhitespace || $0 == "\\" }),
              scheme == "https" || (scheme == "http" && ["127.0.0.1", "[::1]", "localhost"].contains(host)),
              url.user == nil, url.password == nil, url.query == nil, url.fragment == nil,
              url.port.map({ (1...65535).contains($0) }) ?? true else { throw Invalid.endpoint }
        url.scheme = scheme
        url.host = host
        if (scheme == "https" && url.port == 443) || (scheme == "http" && url.port == 80) { url.port = nil }
        while url.percentEncodedPath.hasSuffix("/") { url.percentEncodedPath.removeLast() }
        guard let normalized = url.url else { throw Invalid.endpoint }
        let model = model.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !model.isEmpty, model.utf8.count <= 512,
              !model.unicodeScalars.contains(where: { CharacterSet.controlCharacters.contains($0) || CharacterSet.newlines.contains($0) })
        else { throw Invalid.model }
        try limits?.validate()
        self.baseURL = normalized
        self.model = model
        self.limits = limits?.isEmpty == false ? limits : nil
    }

    private enum CodingKeys: String, CodingKey { case baseURL, model, limits }

    public init(from decoder: Decoder) throws {
        let values = try decoder.container(keyedBy: CodingKeys.self)
        try self.init(baseURL: values.decode(String.self, forKey: .baseURL),
                      model: values.decode(String.self, forKey: .model),
                      limits: values.decodeIfPresent(ModelTokenLimits.self, forKey: .limits))
    }

    private enum Invalid: LocalizedError {
        case endpoint, model

        var errorDescription: String? {
            switch self {
            case .endpoint: "Enter an HTTPS base URL without a username, password, query, or fragment. HTTP is available for localhost."
            case .model: "Enter a model ID on one line."
            }
        }
    }
}
