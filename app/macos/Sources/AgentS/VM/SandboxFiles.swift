import AgentSCore
import AppKit
import Foundation

/// One row in the sandbox drive.
struct SandboxEntry: Identifiable, Hashable {
    /// Where the row sits below the drive's root: "Documents/notes.txt".
    let path: String
    let name: String
    let isDirectory: Bool
    let isSymbolicLink: Bool
    let size: Int64
    let modified: Date?

    var id: String { path }

    var symbol: String {
        if isSymbolicLink { return "link" }
        if isDirectory { return "folder.fill" }
        return Self.symbol(for: name)
    }

    static func symbol(for name: String) -> String {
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
enum SandboxDriveSource: String, CaseIterable, Identifiable {
    case shared
    case home

    var id: String { rawValue }

    var title: String {
        switch self {
        case .shared: return "Shared folder"
        case .home: return "Sandbox files"
        }
    }
}

/// The sandbox's files, for the computer panel: list a folder, open it, copy files in and out, and
/// stage a copy on the Mac to preview.
///
/// The shared folder needs no SSH: it is the same directory on both sides (`/mnt/sai` in the
/// guest), so a copy is instant and works even while the sandbox is off. The guest's home folder
/// is read through `GuestShell`, one file at a time as base64 over the existing connection.
@MainActor
final class SandboxDrive: ObservableObject {
    /// One copy travels as base64 on a single SSH call; past this it stops feeling like a drive.
    static let maximumTransferBytes: Int64 = 48_000_000
    /// Enough for logs and notes, small enough to read on the main thread.
    static let maximumPreviewBytes: Int64 = 8_000_000
    static let previewTextBytes = 256_000

    struct Failure: LocalizedError {
        let message: String
        init(_ message: String) { self.message = message }
        var errorDescription: String? { message }
    }

    @Published var source: SandboxDriveSource = .shared
    @Published private(set) var path: [String] = []
    @Published private(set) var entries: [SandboxEntry] = []
    @Published private(set) var loading = false
    @Published private(set) var activity: String?
    @Published var error: String?

    weak var model: AppModel?

    /// Where the guest sees the current folder.
    var root: String {
        switch source {
        case .shared: return "/mnt/sai"
        case .home: return "/home/\(GuestSetup.user)"
        }
    }

    var displayedPath: String {
        path.isEmpty ? root : root + "/" + path.joined(separator: "/")
    }

    var shareFolder: URL? { model?.files.share }

    /// The guest's own files need a live SSH connection; the shared folder never does.
    var needsSandbox: Bool { source == .home }

    var canWrite: Bool { !needsSandbox || isSandboxReady }

    private var isSandboxReady: Bool {
        guard let model else { return false }
        return model.agent.config.usesLocalComputer && model.phase == .ready
            && model.guestIP != nil && !model.isSavingSandbox
    }

    // MARK: - Browsing

    /// Switches between the shared folder and the guest's files, back at the top.
    func show(_ newSource: SandboxDriveSource) async {
        guard newSource != source else { return }
        source = newSource
        path = []
        error = nil
        await reload()
    }

    func jump(to components: [String]) async {
        guard components.count <= path.count, Array(path.prefix(components.count)) == components else { return }
        path = components
        await reload()
    }

    func open(_ entry: SandboxEntry) async {
        guard entry.isDirectory else { return }
        path = entry.path.split(separator: "/").map(String.init)
        await reload()
    }

    func up() async {
        guard !path.isEmpty else { return }
        path.removeLast()
        await reload()
    }

    func reload() async {
        guard let model, !loading else { return }
        if needsSandbox, model.phase != .ready || model.guestIP == nil || model.isSavingSandbox {
            entries = []
            return
        }
        loading = true
        defer { loading = false }
        do {
            let listing = try await contents()
            entries = listing.sorted { first, second in
                if first.isDirectory != second.isDirectory { return first.isDirectory }
                return first.name.localizedStandardCompare(second.name) == .orderedAscending
            }
            error = nil
        } catch is CancellationError {
            // The panel went away mid-read.
        } catch let failure {
            entries = []
            error = Self.message(failure)
        }
    }

    private func contents() async throws -> [SandboxEntry] {
        switch source {
        case .shared: return try sharedContents()
        case .home:
            guard let ip = model?.guestIP else {
                throw Failure("Turn on the sandbox to browse its files.")
            }
            return try await homeContents(on: ip)
        }
    }

    private func sharedContents() throws -> [SandboxEntry] {
        let manager = FileManager.default
        guard let shareFolder else { throw Failure("This Mac’s shared folder is unavailable.") }
        if path.isEmpty { try? manager.createDirectory(at: shareFolder, withIntermediateDirectories: true) }
        let folder = try shareURL(for: path)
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

    private func homeContents(on ip: String) async throws -> [SandboxEntry] {
        guard let model else { throw Failure("The sandbox is unavailable.") }
        // `%f` is the base name and NUL ends each record, so spaces and newlines survive.
        let command = """
        cd -- \(Self.quote(displayedPath)) 2>/dev/null || exit 3
        LC_ALL=C find . -mindepth 1 -maxdepth 1 -printf '%y\\t%s\\t%T@\\t%f\\0'
        """
        do {
            let output = try await model.shell.run(command, on: ip, timeout: 20)
            return Self.entries(fromFind: output, parent: path)
        } catch let failure as GuestShell.CommandFailure where failure.status == 3 {
            throw Failure("That folder no longer exists.")
        }
    }

    static func entries(fromFind output: String, parent: [String]) -> [SandboxEntry] {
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

    // MARK: - Upload

    /// Copies the chosen files into the open folder. Nothing existing is replaced.
    func upload(_ urls: [URL]) async {
        guard let model else { return }
        let files = urls.filter { $0.isFileURL }
        guard !files.isEmpty else { return }
        error = nil
        defer { activity = nil }
        for url in files {
            do {
                activity = "Uploading \(url.lastPathComponent)…"
                switch source {
                case .shared:
                    try uploadToShare(url)
                case .home:
                    guard let ip = model.guestIP else { throw Failure("Turn on the sandbox first.") }
                    try await uploadToHome(url, on: ip)
                }
            } catch let failure {
                error = Self.message(failure)
                break
            }
        }
        await reload()
    }

    private func uploadToShare(_ url: URL) throws {
        let name = url.lastPathComponent
        guard Self.isSafeName(name) else { throw Failure("“\(name)” is not a file name the sandbox can use.") }
        let destination = try shareURL(for: path + [name])
        guard !FileManager.default.fileExists(atPath: destination.path) else {
            throw Failure("“\(name)” is already in this folder. Rename it on the Mac and try again.")
        }
        let accessed = url.startAccessingSecurityScopedResource()
        defer { if accessed { url.stopAccessingSecurityScopedResource() } }
        try FileManager.default.copyItem(at: url, to: destination)
    }

    private func uploadToHome(_ url: URL, on ip: String) async throws {
        guard let model else { throw Failure("The sandbox is unavailable.") }
        let name = url.lastPathComponent
        guard Self.isSafeName(name) else { throw Failure("“\(name)” is not a file name the sandbox can use.") }
        let accessed = url.startAccessingSecurityScopedResource()
        defer { if accessed { url.stopAccessingSecurityScopedResource() } }
        let values = try url.resourceValues(forKeys: [.fileSizeKey, .isRegularFileKey])
        guard values.isRegularFile == true else {
            throw Failure("“\(name)” is a folder. Drop its files instead, or upload it to the shared folder.")
        }
        let size = Int64(values.fileSize ?? 0)
        guard size <= Self.maximumTransferBytes else {
            throw Failure("“\(name)” is \(Self.formatted(bytes: size)), past the \(Self.formatted(bytes: Self.maximumTransferBytes)) the drive copies over SSH. Put it in the shared folder: the guest sees it at /mnt/sai.")
        }
        let data = try Data(contentsOf: url, options: .mappedIfSafe)
        let remoteName = Self.quote(name)
        // `set -C` refuses to clobber: the file arrives only if the name is free.
        let command = """
        umask 077
        cd -- \(Self.quote(displayedPath)) || exit 1
        test ! -e \(remoteName) && test ! -L \(remoteName) || exit 2
        set -C
        base64 -d > \(remoteName)
        """
        do {
            try await model.shell.run(command, on: ip, input: data.base64EncodedString(), timeout: 180)
        } catch let failure as GuestShell.CommandFailure where failure.status == 2 {
            throw Failure("“\(name)” is already in this folder. Rename it on the Mac and try again.")
        }
    }

    // MARK: - Download

    /// Copies one file off the sandbox into Downloads and reveals it in Finder.
    @discardableResult
    func download(_ entry: SandboxEntry) async -> URL? {
        guard let model else { return nil }
        error = nil
        defer { activity = nil }
        do {
            guard !entry.isDirectory else {
                throw Failure("Folders are copied file by file: open “\(entry.name)” and save what you need.")
            }
            let local: URL
            switch source {
            case .shared:
                local = try shareURL(for: entry.path.split(separator: "/").map(String.init))
            case .home:
                guard let ip = model.guestIP else { throw Failure("Turn on the sandbox first.") }
                activity = "Downloading \(entry.name)…"
                local = try await copyFromHome(entry, on: ip)
            }
            NSWorkspace.shared.activateFileViewerSelecting([local])
            return local
        } catch let failure {
            error = Self.message(failure)
            return nil
        }
    }

    private func copyFromHome(_ entry: SandboxEntry, on ip: String) async throws -> URL {
        guard let model else { throw Failure("The sandbox is unavailable.") }
        guard entry.size <= Self.maximumTransferBytes else {
            throw Failure("“\(entry.name)” is \(Self.formatted(bytes: entry.size)), past the \(Self.formatted(bytes: Self.maximumTransferBytes)) the drive copies over SSH. Ask the agent to copy it into /mnt/sai and open the shared folder here.")
        }
        activity = "Downloading \(entry.name)…"
        let remote = root + "/" + entry.path
        let output = try await model.shell.run("base64 -w0 -- \(Self.quote(remote))", on: ip, timeout: 300)
        guard let data = Data(base64Encoded: output, options: .ignoreUnknownCharacters), !data.isEmpty else {
            throw Failure("“\(entry.name)” came back empty.")
        }
        let folder = try Self.downloadsFolder()
        let destination = Self.uniqueURL(in: folder, named: entry.name)
        try data.write(to: destination, options: .withoutOverwriting)
        return destination
    }

    /// The Mac's copy of a guest file, for preview and for handing Finder a real URL.
    func previewURL(for entry: SandboxEntry) async throws -> URL {
        switch source {
        case .shared:
            return try shareURL(for: entry.path.split(separator: "/").map(String.init))
        case .home:
            guard let model, let ip = model.guestIP else { throw Failure("Turn on the sandbox first.") }
            guard entry.size <= Self.maximumPreviewBytes else {
                throw Failure("“\(entry.name)” is \(Self.formatted(bytes: entry.size)): too large to preview here. Save it to Downloads to open it.")
            }
            let remote = root + "/" + entry.path
            let output = try await model.shell.run("base64 -w0 -- \(Self.quote(remote))", on: ip, timeout: 120)
            guard let data = Data(base64Encoded: output, options: .ignoreUnknownCharacters) else {
                throw Failure("“\(entry.name)” could not be read.")
            }
            let folder = try Self.previewFolder().appendingPathComponent(UUID().uuidString, isDirectory: true)
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            let file = folder.appendingPathComponent(entry.name)
            try data.write(to: file)
            return file
        }
    }

    /// Reveals the shared folder's copy of a row in Finder.
    func reveal(_ entry: SandboxEntry) {
        do {
            let url = try shareURL(for: entry.path.split(separator: "/").map(String.init))
            NSWorkspace.shared.activateFileViewerSelecting([url])
        } catch let failure {
            error = Self.message(failure)
        }
    }

    // MARK: - Paths

    /// A host URL inside the shared folder, refusing anything that resolves outside it.
    private func shareURL(for components: [String]) throws -> URL {
        guard let shareFolder else { throw Failure("This Mac’s shared folder is unavailable.") }
        let base = shareFolder.standardizedFileURL
        var url = base
        for component in components {
            guard Self.isSafeName(component) else { throw Failure("“\(component)” is not a folder the drive can open.") }
            url.appendPathComponent(component)
        }
        let resolved = url.standardizedFileURL
        guard resolved.path == base.path || resolved.path.hasPrefix(base.path + "/") else {
            throw Failure("That path points outside the shared folder.")
        }
        return resolved
    }

    static func downloadsFolder() throws -> URL {
        let base = FileManager.default.urls(for: .downloadsDirectory, in: .userDomainMask)[0]
        let folder = base.appendingPathComponent("Agent S Sandbox", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        return folder
    }

    private static func previewFolder() throws -> URL {
        let base = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
        let folder = base.appendingPathComponent("Agent S/preview", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        return folder
    }

    static func uniqueURL(in folder: URL, named name: String) -> URL {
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

    static func isSafeName(_ name: String) -> Bool {
        !name.isEmpty && name != "." && name != ".." && !name.contains("/") && !name.contains("\0")
    }

    static func quote(_ value: String) -> String {
        "'" + value.replacingOccurrences(of: "'", with: "'\\''") + "'"
    }

    static func formatted(bytes: Int64) -> String {
        ByteCountFormatter.string(fromByteCount: bytes, countStyle: .file)
    }

    static func message(_ error: any Error) -> String {
        if let described = (error as? any LocalizedError)?.errorDescription, !described.isEmpty {
            return described
        }
        return error.localizedDescription
    }
}
