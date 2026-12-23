import Foundation

public enum Cerebras {
    public static let baseURL = "https://api.cerebras.ai/v1"
    public static let defaultModel = "gpt-oss-120b"

    public static func connection(model: String) throws -> OpenAICompatibleModel {
        try OpenAICompatibleModel(baseURL: baseURL, model: model)
    }
}
