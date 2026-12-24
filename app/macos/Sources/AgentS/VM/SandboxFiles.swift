import AgentSCore
import AppKit
import Foundation

/// The sandbox's files, for the computer panel: list a folder, open it, copy files in and out, and
/// stage a copy on the Mac to preview.
///
/// The shared folder needs no SSH: it is the same directory on both sides (`/mnt/sai` in the
/// guest), so a copy is instant and works even while the sandbox is off. The guest's home folder
/// is read through `GuestShell`, one file at a time as base64 over the existing connection.
/// The file rules themselves live in `SandboxFiles`, so they can be tested without a window.
@MainActor
final class SandboxDrive: ObservableObject {
    static var maximumTransferBytes: Int64 { SandboxFiles.maximumTransferBytes }
    static var maximumPreviewBytes: Int64 { SandboxFiles.maximumPreviewBytes }
    static var previewTextBytes: Int { SandboxFiles.previewTextBytes }

    typealias Failure = SandboxFiles.Failure

    @Published var source: SandboxDriveSource = .shared
    @Published var path: [String] = []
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

    var needsSandbox: Bool { source.needsSandbox }

    var canWrite: Bool { !needsSandbox || isSandboxReady }

    /// The sandbox itself decides this, not the agent whose panel opened it: a group chat can browse
    /// the member sandbox's files while another conversation is selected in the sidebar.
    private var isSandboxReady: Bool {
        guard let model else { return false }
        return model.phase == .ready && model.guestIP != nil && !model.isSavingSandbox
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
            entries = SandboxFiles.sorted(listing)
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
        guard let shareFolder else { throw Failure("This Mac’s shared folder is unavailable.") }
        return try SandboxFiles.sharedEntries(inBase: shareFolder, path: path)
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

    /// Saves a copy of a row into Downloads, so the Mac keeps its own file.
    @discardableResult
    func saveToDownloads(_ entry: SandboxEntry) async -> URL? {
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
                activity = "Copying \(entry.name)…"
                let source = try shareURL(for: entry.path.split(separator: "/").map(String.init))
                let folder = try Self.downloadsFolder()
                local = Self.uniqueURL(in: folder, named: entry.name)
                try FileManager.default.copyItem(at: source, to: local)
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
        return try SandboxFiles.url(inBase: shareFolder, components: components)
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

    // MARK: - Rules (in `SandboxFiles`, tested on their own)

    static func entries(fromFind output: String, parent: [String]) -> [SandboxEntry] {
        SandboxFiles.entries(fromFind: output, parent: parent)
    }

    static func uniqueURL(in folder: URL, named name: String) -> URL {
        SandboxFiles.uniqueURL(in: folder, named: name)
    }

    static func isSafeName(_ name: String) -> Bool { SandboxFiles.isSafeName(name) }

    static func quote(_ value: String) -> String { SandboxFiles.quote(value) }

    static func formatted(bytes: Int64) -> String { SandboxFiles.formatted(bytes: bytes) }

    static func message(_ error: any Error) -> String { SandboxFiles.message(error) }
}
