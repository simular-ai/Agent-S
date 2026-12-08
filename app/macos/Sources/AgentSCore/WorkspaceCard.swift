import Foundation

/// A short note about the project an agent works in, so a fresh agent doesn't guess at commands and
/// doesn't go looking on disk for the notes that are already in its prompt.
///
/// The five values are the whole schema and every one of them is either read from the folder or a
/// standing rule — never learned by an agent. An app-managed folder that holds no project is
/// described as exactly that, so the card can't tell an agent it is working in Agent S.
///
/// Delivery depends on the harness. Codex reads `AGENTS.md` from its working folder, so the card is
/// written there: once, and only if absent, so the repository's own file or one the user edited is
/// never replaced, and two turns racing in the same folder cannot clobber each other. Claude Code and
/// the DeepSeek harness don't read that file (checked: the bundled harness has no reference to it),
/// so they get the same five facts through the system prompt instead — see `promptSection`.
public struct WorkspaceCard: Equatable, Sendable {
    /// The name Codex looks for in its working folder.
    public static let fileName = "AGENTS.md"

    /// The one rule that is not a fact about the folder. There is no setting for it yet, so it is
    /// stated here rather than invented per turn.
    public static let standingMergeRule = "Never merge a pull request without asking the user first."

    /// Empty means "not found in this folder"; the card says so instead of guessing.
    public let repoPath: String
    public let machine: String
    public let buildCommand: String
    public let testCommand: String
    public let mergeRule: String

    public init(repoPath: String, machine: String, buildCommand: String, testCommand: String, mergeRule: String) {
        self.repoPath = repoPath
        self.machine = machine
        self.buildCommand = buildCommand
        self.testCommand = testCommand
        self.mergeRule = mergeRule
    }

    /// This Mac's name and macOS version, so an agent can tell this machine from the others it might
    /// run on.
    public static var thisMachine: String {
        let name = Host.current().localizedName ?? ProcessInfo.processInfo.hostName
        let version = ProcessInfo.processInfo.operatingSystemVersion
        return "\(name) — macOS \(version.majorVersion).\(version.minorVersion).\(version.patchVersion)"
    }

    /// The card for whatever is actually in `folder`: the repository it sits in, and the build and
    /// test commands its own project files imply. Nothing is assumed, so an empty folder produces a
    /// card that says it holds no project.
    public static func discover(in folder: URL) -> WorkspaceCard {
        let folder = folder.standardizedFileURL.resolvingSymlinksInPath()
        let repository = Project.repositoryRoot(from: folder)
        // Commands are only described for a repository that was found: a folder the user picked that
        // merely contains projects is not one of them.
        let commands = repository.flatMap { Project.commands(in: $0) }
        return WorkspaceCard(repoPath: repository?.path ?? "",
                             machine: thisMachine,
                             buildCommand: commands?.build ?? "",
                             testCommand: commands?.test ?? "",
                             mergeRule: standingMergeRule)
    }

    /// The card as markdown, for a workspace file.
    public var markdown: String {
        var lines = ["# This project", "",
                     "Written once by Agent S the first time an agent worked in this folder. Edit it freely: Agent S never replaces it.", ""]
        if repoPath.isEmpty {
            lines.append("- Repository: none — this is the agent's own working folder, not a checked-out project. Ask the user which project to work in.")
        } else {
            lines.append("- Repository: \(repoPath)")
            lines.append("- Notes: start with the notes the repository keeps (`LESSONS.md`, `README.md`) before changing code.")
        }
        lines.append("- Machine: \(machine)")
        lines.append("- Build: \(buildCommand.isEmpty ? "not detected — ask the user" : buildCommand)")
        lines.append("- Test: \(testCommand.isEmpty ? "not detected — ask the user" : testCommand)")
        lines.append("- Merging: \(mergeRule)")
        lines += ["", Self.memoryGuard]
        return lines.joined(separator: "\n") + "\n"
    }

    /// The same five facts, for a harness that takes its instructions in a prompt and does not read
    /// `AGENTS.md` from its folder.
    public var promptSection: String {
        var lines = ["Where you are working:"]
        if repoPath.isEmpty {
            lines.append("- Repository: none — this folder is your own working folder, not a checked-out project. Ask the user which project to work in.")
        } else {
            lines.append("- Repository: \(repoPath)")
            lines.append("- Notes: start with the notes the repository keeps (`LESSONS.md`, `README.md`) before changing code.")
        }
        lines.append("- Machine: \(machine)")
        lines.append("- Build: \(buildCommand.isEmpty ? "not detected — ask the user" : buildCommand)")
        lines.append("- Test: \(testCommand.isEmpty ? "not detected — ask the user" : testCommand)")
        lines.append("- Merging: \(mergeRule)")
        lines.append(Self.memoryGuard)
        return lines.joined(separator: "\n")
    }

    /// The one sentence the card exists to say: notes are in the prompt, not on the disk. A pointer
    /// to the app's data folder would put `private` notes one `cat` away.
    static let memoryGuard = "Your saved notes are already in your prompt. Do not look for them, or for any memory file, on disk: nothing on this machine's filesystem is your memory."

    /// Whether a card is already in `folder`. `lstat`, so a symlink — even a broken one — counts as
    /// present and is left alone.
    public static func exists(in folder: URL) -> Bool {
        var info = stat()
        return lstat(folder.appendingPathComponent(fileName, isDirectory: false).path, &info) == 0
    }

    /// Writes this folder's card unless a file of that name is already there. Never throws: the card
    /// is a convenience, and failing to write one must not stop a turn.
    /// - Returns: `true` when this call created the card.
    @discardableResult
    public static func install(in folder: URL) -> Bool {
        guard !exists(in: folder) else { return false }
        do { return try discover(in: folder).writeIfAbsent(in: folder) }
        catch { return false }
    }

    /// Publishes the card into `folder`, reporting whether it created the file, and never replacing
    /// one that is already there.
    ///
    /// The card is written to a temporary file in the same folder and then published under its real
    /// name in a single step that fails if that name is taken. So a second turn either sees no card
    /// at all or sees a whole one — never the half-written file that `O_CREAT | O_EXCL` leaves behind
    /// while the winner is still writing.
    @discardableResult
    public func writeIfAbsent(in folder: URL) throws -> Bool {
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true,
                                                attributes: [.posixPermissions: 0o700])
        let target = folder.appendingPathComponent(Self.fileName, isDirectory: false).path
        let temporary = folder.appendingPathComponent(".\(Self.fileName).\(getpid())-\(UUID().uuidString).tmp",
                                                      isDirectory: false).path
        let descriptor = open(temporary, O_WRONLY | O_CREAT | O_EXCL, 0o600)
        guard descriptor >= 0 else { throw Self.failure(errno, path: temporary) }
        // Flushed to the disk before it is published, so the name never points at unflushed bytes.
        guard Self.write(Data(markdown.utf8), to: descriptor), fsync(descriptor) == 0 else {
            let code = errno
            close(descriptor)
            unlink(temporary)
            throw Self.failure(code, path: temporary)
        }
        close(descriptor)
        let code = Self.publish(temporary, as: target)
        // Harmless when the rename consumed it; required when it did not.
        unlink(temporary)
        if code == 0 { return true }
        if code == EEXIST { return false }
        throw Self.failure(code, path: target)
    }

    /// Gives `temporary` the name `target` in one step, without ever replacing a name that is taken.
    /// - Returns: 0 on success, otherwise the `errno` that stopped it.
    private static func publish(_ temporary: String, as target: String) -> Int32 {
        if renamex_np(temporary, target, UInt32(RENAME_EXCL)) == 0 { return 0 }
        let code = errno
        // A filesystem without `RENAME_EXCL` still gets the same guarantee from a hard link: it fails
        // with `EEXIST` rather than replacing, and neither call follows a symlink at `target`.
        guard code == ENOTSUP || code == ENOSYS else { return code }
        return link(temporary, target) == 0 ? 0 : errno
    }

    private static func write(_ data: Data, to descriptor: Int32) -> Bool {
        data.withUnsafeBytes { buffer in
            var offset = 0
            while offset < buffer.count {
                let count = Darwin.write(descriptor, buffer.baseAddress!.advanced(by: offset), buffer.count - offset)
                if count < 0 {
                    if errno == EINTR { continue }
                    return false
                }
                offset += count
            }
            return true
        }
    }

    private static func failure(_ code: Int32, path: String) -> Error {
        CocoaError(.fileWriteUnknown, userInfo: [
            NSFilePathErrorKey: path,
            NSUnderlyingErrorKey: POSIXError(POSIXErrorCode(rawValue: code) ?? .EIO),
        ])
    }
}

/// What the folder itself says about the project: the repository it is in, and the build system its
/// own files declare. Both are read, never assumed, so a folder holding no project reports nothing.
enum Project {
    struct Commands: Equatable {
        let build: String
        let test: String
    }

    /// The nearest enclosing folder with a `.git` entry — a directory in a clone, a file in a
    /// worktree. Home is not considered a repository, so an agent's own folder under `~/Library`
    /// never claims the user's whole home.
    static func repositoryRoot(from folder: URL) -> URL? {
        let home = FileManager.default.homeDirectoryForCurrentUser.standardizedFileURL
        var directory = folder
        for _ in 0..<8 {
            if directory == home { return nil }
            if FileManager.default.fileExists(atPath: directory.appendingPathComponent(".git").path) { return directory }
            let parent = directory.deletingLastPathComponent().standardizedFileURL
            if parent == directory { return nil }
            directory = parent
        }
        return nil
    }

    /// The build and test commands of the first project file found at, below, or a couple of folders
    /// under `root`. `nil` when the folder declares no build system this app knows.
    static func commands(in root: URL) -> Commands? {
        for folder in folders(in: root) {
            if isFile(folder, "Package.swift") { return swift(folder, root: root) }
            if isFile(folder, "Cargo.toml") { return commands("cargo build", "cargo test", folder, root) }
            if isFile(folder, "go.mod") { return commands("go build ./...", "go test ./...", folder, root) }
            if isFile(folder, "package.json"), let scripts = nodeScripts(folder) { return scripts }
            if isFile(folder, "Makefile"), let make = makeCommands(folder) { return make }
            if let solution = solutionFile(folder) {
                return commands("dotnet build \(solution)", "dotnet test", folder, root)
            }
        }
        return nil
    }

    private static func swift(_ folder: URL, root: URL) -> Commands {
        commands("swift build", "swift test", folder, root)
    }

    /// A command names the folder it runs in whenever that is not the root the card describes.
    private static func commands(_ build: String, _ test: String, _ folder: URL, _ root: URL) -> Commands {
        guard folder.standardizedFileURL != root.standardizedFileURL else { return Commands(build: build, test: test) }
        let path = folder.standardizedFileURL.path
        let relative = path.hasPrefix(root.standardizedFileURL.path + "/")
            ? String(path.dropFirst(root.standardizedFileURL.path.count + 1)) : path
        return Commands(build: "\(build) (in \(relative))", test: "\(test) (in \(relative))")
    }

    /// Only the scripts `package.json` actually declares, so the card can't send an agent at a
    /// command the project doesn't have.
    private static func nodeScripts(_ folder: URL) -> Commands? {
        guard let data = try? Data(contentsOf: folder.appendingPathComponent("package.json")),
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let scripts = object["scripts"] as? [String: Any] else { return nil }
        let build = scripts["build"] != nil ? "npm run build" : ""
        let test = scripts["test"] != nil ? "npm test" : ""
        guard !build.isEmpty || !test.isEmpty else { return nil }
        return Commands(build: build, test: test)
    }

    /// `make` builds; `make test` is only offered when the Makefile has that target.
    private static func makeCommands(_ folder: URL) -> Commands? {
        let text = (try? String(contentsOf: folder.appendingPathComponent("Makefile"), encoding: .utf8)) ?? ""
        let hasTest = text.split(separator: "\n").contains { line in
            line.hasPrefix("test:") || line.hasPrefix("test :")
        }
        return Commands(build: "make", test: hasTest ? "make test" : "")
    }

    private static func solutionFile(_ folder: URL) -> String? {
        let names = (try? FileManager.default.contentsOfDirectory(atPath: folder.path)) ?? []
        return names.sorted().first { $0.hasSuffix(".sln") || $0.hasSuffix(".csproj") }
    }

    /// The root and its children and grandchildren, breadth first and bounded, skipping folders that
    /// never hold a project's own files. Fewer than a hundred `stat`s, and only when no card exists.
    private static func folders(in root: URL) -> [URL] {
        let skipped: Set<String> = ["node_modules", "build", "dist", "target", "Pods", "vendor", "Library"]
        var found: [URL] = []
        var level = [root]
        for _ in 0..<3 {
            guard found.count < 200 else { break }
            var next: [URL] = []
            for folder in level {
                found.append(folder)
                guard found.count < 200 else { break }
                let names = (try? FileManager.default.contentsOfDirectory(atPath: folder.path)) ?? []
                for name in names.sorted() where !name.hasPrefix(".") && !skipped.contains(name) {
                    var isFolder: ObjCBool = false
                    guard FileManager.default.fileExists(atPath: folder.appendingPathComponent(name).path,
                                                         isDirectory: &isFolder), isFolder.boolValue else { continue }
                    next.append(folder.appendingPathComponent(name, isDirectory: true))
                }
            }
            level = next
            if level.isEmpty { break }
        }
        return found
    }

    private static func isFile(_ folder: URL, _ name: String) -> Bool {
        FileManager.default.fileExists(atPath: folder.appendingPathComponent(name).path)
    }
}
