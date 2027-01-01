import Foundation

public struct HarnessModelCatalog: Equatable, Sendable {
    public struct Effort: Equatable, Identifiable, Sendable {
        public let id: String
        public let description: String

        public var name: String { Self.name(for: id) }

        public static func name(for id: String) -> String {
            switch id {
            case "xhigh": "Extra high"
            case "max": "Maximum"
            default: id.capitalized
            }
        }
    }

    public struct Model: Equatable, Identifiable, Sendable {
        /// The value to pass back to the harness, which may be a Claude Code alias.
        public let id: String
        public let modelID: String
        public let name: String
        public let description: String
        public let efforts: [Effort]
        public let defaultEffort: String?
    }

    public let models: [Model]
    public let defaultModel: Model?

    public func model(for selection: String) -> Model? {
        if selection.isEmpty { return defaultModel }
        return models.first { $0.id == selection } ?? models.first { $0.modelID == selection }
    }

    public static func codex(_ rows: [[String: Any]]) -> Self {
        var seen = Set<String>()
        var models: [Model] = []
        var defaultModel: Model?
        for row in rows {
            guard row["hidden"] as? Bool != true,
                  let id = row["model"] as? String, valid(id), seen.insert(id).inserted else { continue }
            let levels = row["supportedReasoningEfforts"] as? [[String: Any]] ?? []
            let efforts = levels.compactMap { level -> Effort? in
                guard let value = level["reasoningEffort"] as? String, valid(value) else { return nil }
                return Effort(id: value, description: level["description"] as? String ?? "")
            }
            let model = Model(id: id, modelID: id, name: row["displayName"] as? String ?? id,
                              description: row["description"] as? String ?? "",
                              efforts: uniqueEfforts(efforts), defaultEffort: row["defaultReasoningEffort"] as? String)
            models.append(model)
            if row["isDefault"] as? Bool == true { defaultModel = model }
        }
        return Self(models: models, defaultModel: defaultModel)
    }

    static func claude(_ rows: [[String: Any]]) -> Self {
        var seen = Set<String>()
        var models: [Model] = []
        var defaultModel: Model?
        for row in rows {
            guard let id = row["value"] as? String, valid(id), seen.insert(id).inserted else { continue }
            let resolved = row["resolvedModel"] as? String
            if id == "default", resolved.map(valid) != true { continue }
            let levels = row["supportsEffort"] as? Bool == false ? [] : row["supportedEffortLevels"] as? [String] ?? []
            let efforts = levels.filter(valid).map { Effort(id: $0, description: "") }
            let model = Model(id: id, modelID: resolved.flatMap { valid($0) ? $0 : nil } ?? id,
                              name: row["displayName"] as? String ?? id, description: row["description"] as? String ?? "",
                              efforts: uniqueEfforts(efforts), defaultEffort: nil)
            if id == "default" {
                defaultModel = model
            } else {
                models.append(model)
            }
        }
        return Self(models: models, defaultModel: defaultModel)
    }

    private static func uniqueEfforts(_ efforts: [Effort]) -> [Effort] {
        var seen = Set<String>()
        return efforts.filter { seen.insert($0.id).inserted }
    }

    private static func valid(_ id: String) -> Bool {
        !id.isEmpty && !id.hasPrefix("-") && !id.contains(where: \.isWhitespace)
            && id.rangeOfCharacter(from: .controlCharacters) == nil
    }
}
