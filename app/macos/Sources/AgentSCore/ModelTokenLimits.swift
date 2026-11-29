import Foundation

/// Known limits for a particular model. A missing value leaves that limit to the harness fallback.
public struct ModelTokenLimits: Codable, Equatable, Sendable {
    public let contextTokens: Int?
    public let outputTokens: Int?

    // The DeepSeek runtime reads these values as JavaScript numbers.
    private static let maxExactInteger = 9_007_199_254_740_991

    public init(contextTokens: Int? = nil, outputTokens: Int? = nil) {
        self.contextTokens = contextTokens
        self.outputTokens = outputTokens
    }

    public var isEmpty: Bool { contextTokens == nil && outputTokens == nil }
    var knownContextTokens: Int? { contextTokens.flatMap { (2...Self.maxExactInteger).contains($0) ? $0 : nil } }

    public func validate() throws {
        if let contextTokens, !(2...Self.maxExactInteger).contains(contextTokens) { throw Invalid.context }
        if let outputTokens, !(1..<Self.maxExactInteger).contains(outputTokens) { throw Invalid.output }
        if let contextTokens, let outputTokens, contextTokens <= outputTokens { throw Invalid.relationship }
    }

    public static func resolve(_ limits: Self?, for provider: ModelProvider) -> (contextTokens: Int, outputTokens: Int) {
        let fallbackContext = provider.contextTokens
        let fallbackOutput = provider.maxOutputTokens
        let knownContext = limits?.knownContextTokens
        let knownOutput = limits?.outputTokens.flatMap { (1..<maxExactInteger).contains($0) ? $0 : nil }
        if let knownContext {
            // Some catalogs report the full context as the output allowance. Leave space
            // for the instructions, tools and conversation that share the same window.
            let inputReserve = min(16_384, max(1, knownContext / 4))
            let output = knownOutput.map { $0 < knownContext ? $0 : knownContext - inputReserve }
                ?? min(fallbackOutput, knownContext / 2)
            return (knownContext, output)
        }
        if let knownOutput {
            // A default context estimate should never cut down an output limit reported by the model.
            let context = min(maxExactInteger, max(fallbackContext, knownOutput + fallbackContext / 2))
            return (context, knownOutput)
        }
        return (fallbackContext, fallbackOutput)
    }

    private enum Invalid: LocalizedError {
        case context, output, relationship

        var errorDescription: String? {
            switch self {
            case .context: "Enter a context window of at least 2 tokens."
            case .output: "Enter a positive number of output tokens."
            case .relationship: "The output limit must be smaller than the context window."
            }
        }
    }
}
