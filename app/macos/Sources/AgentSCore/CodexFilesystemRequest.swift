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

    public enum LocalContextRejection: String {
        case thread, turn, environment, item, cwd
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
            guard let native = Self.nativePath(original), let canonical = Self.canonicalPath(native) else { continue }
            let path = Path(path: canonical, access: access)
            guard !paths.contains(path) else { continue }
            paths.append(path)
            originalPaths.append(native)
        }
        guard !paths.isEmpty else { return nil }
        self.paths = paths
        self.originalPaths = originalPaths
        let text = (params["reason"] as? String)?.trimmingCharacters(in: .whitespacesAndNewlines)
        reason = text.flatMap { $0.isEmpty ? nil : String($0.prefix(600)) }
    }

    public static func localContextRejection(_ params: [String: Any], threadID: String, turnID: String,
                                             workspacePath: String) -> LocalContextRejection? {
        guard params["threadId"] as? String == threadID else { return .thread }
        guard params["turnId"] as? String == turnID else { return .turn }
        if let environment = params["environmentId"], !(environment is NSNull), environment as? String != "local" {
            return .environment
        }
        guard let itemID = params["itemId"] as? String, !itemID.isEmpty else { return .item }
        guard let rawCWD = params["cwd"] as? String, let nativeCWD = nativePath(rawCWD),
              let cwd = canonicalPath(nativeCWD),
              cwd == workspacePath || cwd.hasPrefix(workspacePath + "/") else { return .cwd }
        return nil
    }

    public var pathsStillMatch: Bool {
        zip(originalPaths, paths).allSatisfy { Self.canonicalPath($0) == $1.path }
    }

    public func response(scope: Scope?) -> [String: Any] {
        guard let scope else { return ["permissions": [:], "scope": Scope.turn.rawValue] }
        let entries = zip(originalPaths, paths).map { original, path -> [String: Any] in
            // Codex intersects the grant with the requested paths before applying macOS aliases.
            // Keep system aliases where they resolve to the approved path without a custom symlink.
            let equivalent = Self.expandingSystemAlias(original) == Self.expandingSystemAlias(path.path)
            let grantedPath = equivalent ? original : path.path
            return ["path": ["type": "path", "path": grantedPath], "access": path.access.rawValue]
        }
        return ["permissions": ["fileSystem": ["entries": entries]], "scope": scope.rawValue]
    }

    private static func expandingSystemAlias(_ path: String) -> String {
        #if os(macOS)
        let isAlias = ["/tmp", "/var", "/etc"].contains { path == $0 || path.hasPrefix($0 + "/") }
        return isAlias ? "/private" + path : path
        #else
        return path
        #endif
    }

    private static func nativePath(_ path: String) -> String? {
        guard !path.unicodeScalars.contains(where: CharacterSet.controlCharacters.contains) else { return nil }
        if path.hasPrefix("/") { return path }
        guard let parts = URLComponents(string: path), parts.scheme == "file",
              parts.host == nil || parts.host == "", parts.user == nil, parts.password == nil,
              parts.query == nil, parts.fragment == nil, let file = parts.url, file.path.hasPrefix("/"),
              !file.path.unicodeScalars.contains(where: CharacterSet.controlCharacters.contains) else { return nil }
        return file.path
    }

    private static func canonicalPath(_ nativePath: String) -> String? {
        let resolved = URL(fileURLWithPath: nativePath).resolvingSymlinksInPath().standardizedFileURL.path
        let home = FileManager.default.homeDirectoryForCurrentUser.resolvingSymlinksInPath().path
        guard resolved != "/", resolved != home,
              !resolved.unicodeScalars.contains(where: CharacterSet.controlCharacters.contains) else { return nil }
        return resolved
    }
}
