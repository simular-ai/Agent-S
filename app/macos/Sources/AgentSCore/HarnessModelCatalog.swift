import Foundation

public struct HarnessModelCatalog: Equatable, Sendable {
    public struct Model: Equatable, Identifiable, Sendable {
        /// The value to pass back to the harness, which may be a Claude Code alias.
        public let id: String
        public let modelID: String
        public let name: String
        public let description: String
    }

    public let models: [Model]
    public let defaultModel: Model?

    public static func codex(_ rows: [[String: Any]]) -> Self {
        var seen = Set<String>()
        var models: [Model] = []
        var defaultModel: Model?
        for row in rows {
            guard row["hidden"] as? Bool != true,
                  let id = row["model"] as? String, valid(id), seen.insert(id).inserted else { continue }
            let model = Model(id: id, modelID: id, name: row["displayName"] as? String ?? id,
                              description: row["description"] as? String ?? "")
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
            let model = Model(id: id, modelID: resolved.flatMap { valid($0) ? $0 : nil } ?? id,
                              name: row["displayName"] as? String ?? id, description: row["description"] as? String ?? "")
            if id == "default" {
                defaultModel = model
            } else {
                models.append(model)
            }
        }
        return Self(models: models, defaultModel: defaultModel)
    }

    private static func valid(_ id: String) -> Bool {
        !id.isEmpty && !id.hasPrefix("-") && !id.contains(where: \.isWhitespace)
            && id.rangeOfCharacter(from: .controlCharacters) == nil
    }
}
