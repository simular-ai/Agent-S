import Foundation

public struct CodexFilesystemRequest {
    public enum Access: String, Hashable {
        case read, write

        public var label: String { self == .read ? "Read" : "Read and write" }
    }

    public enum Scope: String, Equatable {
        case turn, session

        public var expiryLabel: String {
            switch self {
            case .turn: "Until this turn ends"
            case .session: "Until this Codex session ends"
            }
        }
    }

    public struct Path: Hashable {
        public let path: String
        public let access: Access
    }

    public let paths: [Path]
    public let reason: String?
    private let originalPaths: [String]

    public init?(_ params: [String: Any]) {
        guard let permissions = params["permissions"] as? [String: Any],
              let filesystem = permissions["fileSystem"] as? [String: Any] else { return nil }
        let requested: [(String, Access)]
        if let value = filesystem["entries"], !(value is NSNull) {
            guard let entries = value as? [[String: Any]] else { return nil }
            requested = entries.compactMap { entry in
                guard let path = entry["path"] as? [String: Any], path["type"] as? String == "path",
                      let value = path["path"] as? String, let access = entry["access"] as? String,
                      let mode = Access(rawValue: access) else { return nil }
                return (value, mode)
            }
        } else {
            let reads = filesystem["read"] as? [String] ?? []
            let writes = filesystem["write"] as? [String] ?? []
            requested = reads.map { ($0, .read) } + writes.map { ($0, .write) }
        }
        guard !requested.isEmpty else { return nil }
        var paths: [Path] = []
        var originalPaths: [String] = []
        for (original, access) in requested {
            guard let canonical = Self.canonicalPath(original) else { continue }
            let path = Path(path: canonical, access: access)
            guard !paths.contains(path) else { continue }
            paths.append(path)
            originalPaths.append(original)
        }
        guard !paths.isEmpty else { return nil }
        self.paths = paths
        self.originalPaths = originalPaths
        let text = (params["reason"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines)
        reason = text.flatMap { $0.isEmpty ? nil : String($0.prefix(600)) }
    }

    public var pathsStillMatch: Bool {
        zip(originalPaths, paths).allSatisfy { Self.canonicalPath($0) == $1.path }
    }

    public func response(scope: Scope?) -> [String: Any] {
        guard let scope else { return ["permissions": [:], "scope": Scope.turn.rawValue] }
        // Codex matches the grant against the requested path spelling. Keep the resolved path
        // for display and revalidation, and return the original path after approval.
        let entries = zip(originalPaths, paths).map { original, path -> [String: Any] in
            ["path": ["type": "path", "path": original], "access": path.access.rawValue]
        }
        return ["permissions": ["fileSystem": ["entries": entries]], "scope": scope.rawValue]
    }

    private static func canonicalPath(_ path: String) -> String? {
        guard !path.unicodeScalars.contains(where: CharacterSet.controlCharacters.contains) else { return nil }
        let url: URL
        if path.hasPrefix("/") {
            url = URL(fileURLWithPath: path)
        } else {
            guard let parts = URLComponents(string: path), parts.scheme == "file",
                  parts.host == nil || parts.host == "", parts.user == nil, parts.password == nil,
                  parts.query == nil, parts.fragment == nil, let file = parts.url, file.path.hasPrefix("/") else {
                return nil
            }
            url = file
        }
        let resolved = url.resolvingSymlinksInPath().standardizedFileURL.path
        let home = FileManager.default.homeDirectoryForCurrentUser.resolvingSymlinksInPath().path
        guard resolved != "/", resolved != home,
              !resolved.unicodeScalars.contains(where: CharacterSet.controlCharacters.contains) else { return nil }
        return resolved
    }
}
