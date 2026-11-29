import Foundation

public enum ModelInputCapability: Hashable, Sendable {
    case textOnly
    case multimodal

    public var label: String {
        switch self {
        case .textOnly: "Text only"
        case .multimodal: "Multimodal"
        }
    }

    public static func fromInputModalities(_ modalities: [String]?) -> Self? {
        let inputs = normalizedModalities(modalities)
        if inputs == ["text"] { return .textOnly }
        return inputs.count > 1 ? .multimodal : nil
    }

    public static func imageInput(in modalities: [String]?) -> Bool? {
        let inputs = normalizedModalities(modalities)
        return inputs.isEmpty ? nil : inputs.contains("image")
    }

    private static func normalizedModalities(_ modalities: [String]?) -> Set<String> {
        Set((modalities ?? []).map {
            $0.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        }.filter { !$0.isEmpty })
    }
}
