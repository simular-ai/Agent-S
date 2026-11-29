import Foundation

/// Image input supplied in a DeepSeek Harness session prompt.
public struct DeepSeekPromptImage: Equatable, Sendable {
    /// Leave room below the model proxy's request limit for base64 and the rest of the prompt.
    public static let maximumBatchBytes = 16 << 20

    public let mimeType: String
    public let data: Data
    public let name: String

    public init(mimeType: String, data: Data, name: String) {
        self.mimeType = mimeType
        self.data = data
        self.name = name
    }

    public var contentBlock: [String: String] {
        ["type": "image", "mimeType": mimeType, "data": data.base64EncodedString(), "name": name]
    }
}

/// Lets the guest verify the selected bytes before giving an uploaded image to the model.
public struct DeepSeekGuestImage: Codable, Equatable, Sendable {
    public let path: String
    public let sha256: String

    public init(path: String, sha256: String) {
        self.path = path
        self.sha256 = sha256
    }
}
