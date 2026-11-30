import Foundation

/// One row in the sandbox drive.
public struct SandboxEntry: Identifiable, Hashable, Sendable {
    /// Where the row sits below the drive's root: "Documents/notes.txt".
    public let path: String
    public let name: String
    public let isDirectory: Bool
    public let isSymbolicLink: Bool
    public let size: Int64
    public let modified: Date?

    public var id: String { path }

    public init(path: String, name: String, isDirectory: Bool, isSymbolicLink: Bool,
                size: Int64, modified: Date?) {
        self.path = path
        self.name = name
        self.isDirectory = isDirectory
        self.isSymbolicLink = isSymbolicLink
        self.size = size
        self.modified = modified
    }

    public var symbol: String {
        if isSymbolicLink { return "link" }
        if isDirectory { return "folder.fill" }
        return Self.symbol(for: name)
    }

    public static func symbol(for name: String) -> String {
        switch (name as NSString).pathExtension.lowercased() {
        case "png", "jpg", "jpeg", "gif", "webp", "heic", "tif", "tiff", "bmp": return "photo"
        case "pdf": return "doc.richtext"
        case "zip", "gz", "tgz", "tar", "xz", "bz2", "7z": return "archivebox"
        case "mp4", "mov", "m4v", "webm", "mkv": return "film"
        case "mp3", "wav", "m4a", "flac", "ogg": return "waveform"
        case "py", "swift", "sh", "js", "ts", "json", "yaml", "yml", "toml", "md", "txt",
             "csv", "log", "html", "css", "xml", "ini", "cfg":
            return "doc.plaintext"
        default: return "doc"
        }
    }
}

/// The two places the drive can look: the folder the Mac and the guest both mount, and the
/// guest's own home folder, read over SSH.
public enum SandboxDriveSource: String, CaseIterable, Identifiable, Sendable {
    case shared
    case home

    public var id: String { rawValue }

    public var title: String {
        switch self {
        case .shared: return "Shared folder"
        case .home: return "Sandbox files"
        }
    }

    /// The guest's own files need a live SSH connection; the shared folder never does.
    public var needsSandbox: Bool { self == .home }
}

/// The file rules the drive follows, away from the window so they can be tested: what a listing
/// looks like, which names are safe, and which paths stay inside the shared folder.
public enum SandboxFiles {
    /// One copy travels as base64 on a single SSH call; past this it stops feeling like a drive.
    public static let maximumTransferBytes: Int64 = 48_000_000
    /// Enough for logs and notes, small enough to read on the main thread.
    public static let maximumPreviewBytes: Int64 = 8_000_000
    public static let previewTextBytes = 256_000

    public struct Failure: LocalizedError, Sendable {
        public let message: String
        public init(_ message: String) { self.message = message }
        public var errorDescription: String? { message }
    }

    // MARK: - Listing

    /// Reads one folder of this Mac's copy of the shared folder, the same directory the guest
    /// sees at `/mnt/sai`. `path` is relative to `base`; empty means the folder itself.
    public static func sharedEntries(inBase base: URL, path: [String]) throws -> [SandboxEntry] {
        let manager = FileManager.default
        if path.isEmpty { try? manager.createDirectory(at: base, withIntermediateDirectories: true) }
        let folder = try url(inBase: base, components: path)
        var isDirectory: ObjCBool = false
        guard manager.fileExists(atPath: folder.path, isDirectory: &isDirectory), isDirectory.boolValue else {
            throw Failure("That folder no longer exists.")
        }
        let keys: [URLResourceKey] = [.isDirectoryKey, .isSymbolicLinkKey, .fileSizeKey, .contentModificationDateKey]
        let contents = try manager.contentsOfDirectory(at: folder, includingPropertiesForKeys: keys,
                                                       options: [.skipsHiddenFiles, .skipsPackageDescendants])
        return contents.compactMap { url in
            let values = try? url.resourceValues(forKeys: Set(keys))
            return SandboxEntry(path: (path + [url.lastPathComponent]).joined(separator: "/"),
                                name: url.lastPathComponent,
                                isDirectory: values?.isDirectory ?? false,
                                isSymbolicLink: values?.isSymbolicLink ?? false,
                                size: Int64(values?.fileSize ?? 0),
                                modified: values?.contentModificationDate)
        }
    }

    /// Folders first, then names the way the Finder orders them.
    public static func sorted(_ entries: [SandboxEntry]) -> [SandboxEntry] {
        entries.sorted { first, second in
            if first.isDirectory != second.isDirectory { return first.isDirectory }
            return first.name.localizedStandardCompare(second.name) == .orderedAscending
        }
    }

    /// Parses the one `find` the drive runs in the guest. `%f` holds the base name and NUL ends
    /// each record, so spaces, tabs and newlines in a name survive the trip.
    public static func entries(fromFind output: String, parent: [String]) -> [SandboxEntry] {
        output.split(separator: "\0", omittingEmptySubsequences: true).compactMap { record in
            let fields = record.split(separator: "\t", maxSplits: 3, omittingEmptySubsequences: false)
            guard fields.count == 4 else { return nil }
            let name = String(fields[3])
            guard isSafeName(name) else { return nil }
            let kind = fields[0].first ?? "-"
            return SandboxEntry(path: (parent + [name]).joined(separator: "/"),
                                name: name,
                                isDirectory: kind == "d",
                                isSymbolicLink: kind == "l",
                                size: Int64(fields[1]) ?? 0,
                                modified: TimeInterval(fields[2]).map(Date.init(timeIntervalSince1970:)))
        }
    }

    // MARK: - Paths

    /// A URL inside the shared folder, refusing anything that resolves outside it — including a
    /// symlink the guest left behind pointing at the Mac's own files.
    public static func url(inBase base: URL, components: [String]) throws -> URL {
        let root = base.standardizedFileURL.resolvingSymlinksInPath()
        var url = base.standardizedFileURL
        for component in components {
            guard isSafeName(component) else {
                throw Failure("“\(component)” is not a folder the drive can open.")
            }
            url.appendPathComponent(component)
        }
        let resolved = url.standardizedFileURL.resolvingSymlinksInPath()
        guard resolved.path == root.path || resolved.path.hasPrefix(root.path + "/") else {
            throw Failure("That path points outside the shared folder.")
        }
        return url.standardizedFileURL
    }

    /// "notes.txt" is free; "notes 2.txt" is the next free name beside it.
    public static func uniqueURL(in folder: URL, named name: String) -> URL {
        let manager = FileManager.default
        var candidate = folder.appendingPathComponent(name)
        guard manager.fileExists(atPath: candidate.path) else { return candidate }
        let base = (name as NSString).deletingPathExtension
        let suffix = (name as NSString).pathExtension
        var index = 2
        while true {
            let numbered = suffix.isEmpty ? "\(base) \(index)" : "\(base) \(index).\(suffix)"
            candidate = folder.appendingPathComponent(numbered)
            if !manager.fileExists(atPath: candidate.path) { return candidate }
            index += 1
        }
    }

    /// A single name the guest's shell can be handed: no separators, no traversal.
    public static func isSafeName(_ name: String) -> Bool {
        !name.isEmpty && name != "." && name != ".." && !name.contains("/") && !name.contains("\0")
    }

    /// One shell word, safe with quotes, spaces and `$` in a file name.
    public static func quote(_ value: String) -> String {
        "'" + value.replacingOccurrences(of: "'", with: "'\\''") + "'"
    }

    public static func formatted(bytes: Int64) -> String {
        ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file)
    }

    public static func message(_ error: any Error) -> String {
        if let described = (error as? any LocalizedError)?.errorDescription, !described.isEmpty {
            return described
        }
        return error.localizedDescription
    }
}
