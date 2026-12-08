import Foundation

/// A short, static note about the project an agent works in, written once as `AGENTS.md` into that
/// folder. Codex and DeepSeek both read a file with that name from their working folder, so the card
/// needs no prompt plumbing, and Claude Code gets the same facts through its system prompt.
///
/// It is written **once, and only if absent**. A file that is already there — the repository's own
/// `AGENTS.md`, or one the user edited — is never replaced, and two turns racing in the same folder
/// cannot clobber each other: `O_CREAT | O_EXCL` lets exactly one of them create it and the other
/// sees `EEXIST`.
///
/// The five values are the whole schema, and they are facts about the project rather than anything
/// an agent learned. Nothing here is derived from memory: notes are injected into the prompt every
/// turn and must never be reachable from the agent's shell, which is also why this file is never
/// rewritten to follow a note change.
public struct WorkspaceCard: Equatable, Sendable {
    /// The name Codex and DeepSeek look for in their working folder.
    public static let fileName = "AGENTS.md"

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

    /// The card the app writes for the project it works in. These are the project's own commands, so
    /// they are constants here rather than anything read from the folder or learned by an agent: the
    /// card must not drift, and a fresh agent must get the same card every time.
    public static func thisMacProject(repoPath: String) -> WorkspaceCard {
        WorkspaceCard(repoPath: repoPath,
                      machine: thisMachine,
                      buildCommand: "swift build, run in app/macos",
                      testCommand: "swift test, run in app/macos",
                      mergeRule: "Never merge a pull request without asking the user first.")
    }

    /// Writes this Mac's card into `folder` unless a file of that name is already there. Never
    /// throws: the card is a convenience, and failing to write one must not stop a turn.
    /// - Returns: `true` when this call created the card.
    @discardableResult
    public static func installThisMacProjectCard(in folder: URL) -> Bool {
        do { return try thisMacProject(repoPath: folder.path).writeIfAbsent(in: folder) }
        catch { return false }
    }

    /// Writes the card into `folder`, reporting whether it created the file. A folder that already
    /// has one is left exactly as it is, so the user's edits or the repository's own card win.
    public var markdown: String {
        """
        # This project

        Written once by Agent S the first time an agent worked in this folder. Edit it freely: Agent S
        never replaces it. Start with the repository's `LESSONS.md` before changing code.

        - Repository: \(repoPath)
        - Machine: \(machine)
        - Build: \(buildCommand)
        - Test: \(testCommand)
        - Merging: \(mergeRule)

        Your saved notes are already in your prompt. Do not look for them, or for any memory file, on
        disk: nothing on this machine's filesystem is your memory.
        """
        + "\n"
    }

    /// Creates the card in `folder` with `O_CREAT | O_EXCL`, so exactly one of several concurrent
    /// runs creates it and none of them overwrites a file that is already there.
    /// - Returns: `true` when this call created the file, `false` when one was already present.
    @discardableResult
    public func writeIfAbsent(in folder: URL) throws -> Bool {
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true,
                                                attributes: [.posixPermissions: 0o700])
        let path = folder.appendingPathComponent(Self.fileName, isDirectory: false).path
        let descriptor = open(path, O_WRONLY | O_CREAT | O_EXCL, 0o600)
        guard descriptor >= 0 else {
            // Already there — including a symlink, which O_EXCL refuses to follow: keep it.
            if errno == EEXIST { return false }
            throw Self.failure(errno, path: path)
        }
        // The file is ours now: a failed write removes it, so the next turn writes a whole card
        // instead of finding a truncated one and leaving it alone.
        guard Self.write(Data(markdown.utf8), to: descriptor) else {
            let code = errno
            close(descriptor)
            unlink(path)
            throw Self.failure(code, path: path)
        }
        close(descriptor)
        return true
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
