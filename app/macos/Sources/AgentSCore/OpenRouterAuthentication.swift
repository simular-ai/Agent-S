/// An OpenRouter credential failure reported by the app-owned model proxy.
public enum OpenRouterAuthentication {
    public static let rejectedKey = "OpenRouter couldn’t authenticate the saved API key."
    public static let missingKey = "Add an OpenRouter API key to continue."

    public static func requiresKeySetup(_ diagnostic: String, provider: ModelProvider) -> Bool {
        provider == .openRouter && (diagnostic.contains(rejectedKey) || diagnostic.contains(missingKey))
    }
}
