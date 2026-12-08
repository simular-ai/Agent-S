import Foundation
#if canImport(Darwin)
import Darwin
#else
import Glibc
#endif

/// The identity of one oversized file that stayed at the user's original path. Recording it when the
/// file is attached is what lets a later turn notice that a different file now sits at that path.
public struct LocalReferenceIdentity: Codable, Equatable, Sendable {
    public let device: Int64
    public let inode: Int64

    public init(device: Int64, inode: Int64) {
        self.device = device
        self.inode = inode
    }
}

/// Stages copies for transport and keeps oversized files on disk when the turn runs on This Mac.
public struct ChatAttachments {
    public static let maximumFileBytes = 25_000_000

    public let folder: URL
    public let files: [URL]
    private let references: [Int: FileIdentity]
    /// A room owns its batch for the room's lifetime, so a turn that hands those files over must not
    /// delete them when the turn ends.
    private let discardable: Bool

    private struct FileIdentity: Equatable {
        let device: dev_t
        let inode: ino_t

        init(_ details: stat) {
            device = details.st_dev
            inode = details.st_ino
        }

        init(_ identity: LocalReferenceIdentity) {
            device = dev_t(identity.device)
            inode = ino_t(identity.inode)
        }

        var recorded: LocalReferenceIdentity {
            LocalReferenceIdentity(device: Int64(device), inode: Int64(inode))
        }
    }

    public var containsLocalReferences: Bool { !references.isEmpty }

    public func isLocalReference(at index: Int) -> Bool { references[index] != nil }

    /// The identities to persist beside a room's copy of the files, so the check survives a reload.
    public var localReferenceIdentities: [Int: LocalReferenceIdentity] {
        references.mapValues(\.recorded)
    }

    /// Adopt files that are already on disk — a batch the room staged earlier — so a later turn can
    /// hand the same files to another destination without copying them again on the Mac side.
    /// `localReferences` marks indices that point at the user's original file rather than a copy.
    /// `identities` are the identities recorded when the files were first attached; passing them is
    /// what makes the later check a real comparison instead of a file against itself.
    public init(adopting folder: URL, files: [URL], localReferences: Set<Int> = [],
                identities: [Int: LocalReferenceIdentity] = [:], discardable: Bool = true) {
        self.folder = folder
        self.files = files
        self.discardable = discardable
        var recorded: [Int: FileIdentity] = [:]
        for index in localReferences where files.indices.contains(index) {
            if let identity = identities[index] {
                recorded[index] = FileIdentity(identity)
                continue
            }
            var details = stat()
            if stat(files[index].path, &details) == 0, details.st_mode & S_IFMT == S_IFREG {
                recorded[index] = FileIdentity(details)
            }
        }
        references = recorded
    }

    /// The memberwise initializer the staging code uses, kept explicit now that another one exists.
    private init(folder: URL, files: [URL], references: [Int: FileIdentity], discardable: Bool = true) {
        self.folder = folder
        self.files = files
        self.references = references
        self.discardable = discardable
    }

    /// Hand these exact files to a turn without copying them again, because they are already on the
    /// computer the turn runs on and the caller owns them. Oversized references are re-checked against
    /// the identity recorded when the user attached them, so a replaced file is refused here.
    public func reusingInPlace() throws -> Self {
        for (index, expected) in references where files.indices.contains(index) {
            var details = stat()
            guard stat(files[index].path, &details) == 0, details.st_mode & S_IFMT == S_IFREG else {
                throw Failure(message: "\(files[index].lastPathComponent) is no longer available. Attach it again.")
            }
            guard FileIdentity(details) == expected else {
                throw Failure(message: "\(files[index].lastPathComponent) changed. Attach it again to share its current version.")
            }
        }
        return Self(folder: folder, files: files, references: references, discardable: false)
    }

    public static func folder(in dataFolder: URL, agentID: UUID) -> URL {
        dataFolder.appendingPathComponent("chat-attachments", isDirectory: true)
            .appendingPathComponent(agentID.uuidString, isDirectory: true)
    }

    public static func stage(_ selections: [URL], in dataFolder: URL, agentID: UUID,
                             allowLocalReferences: Bool = false) throws -> Self {
        try stage(selections, in: dataFolder, agentID: agentID,
                  allowLocalReferences: allowLocalReferences, expectedReferences: [:])
    }

    public func stageForTurn(in dataFolder: URL, agentID: UUID, allowLocalReferences: Bool) throws -> Self {
        guard allowLocalReferences || !containsLocalReferences else {
            throw Failure(message: "Local file references require a This Mac agent.")
        }
        return try Self.stage(files, in: dataFolder, agentID: agentID,
                              allowLocalReferences: false, expectedReferences: references)
    }

    private static func stage(_ selections: [URL], in dataFolder: URL, agentID: UUID,
                              allowLocalReferences: Bool, expectedReferences: [Int: FileIdentity]) throws -> Self {
        let folder = folder(in: dataFolder, agentID: agentID).appendingPathComponent(UUID().uuidString, isDirectory: true)
        let manager = FileManager.default
        var references = expectedReferences
        do {
            let files = try selections.enumerated().map { index, selection in
                let name = selection.lastPathComponent
                guard selection.isFileURL, !name.isEmpty, name != ".", name != ".." else {
                    throw Failure(message: "Choose a file to attach.")
                }
                #if os(macOS)
                let accessed = selection.startAccessingSecurityScopedResource()
                defer { if accessed { selection.stopAccessingSecurityScopedResource() } }
                #endif
                let descriptor = open(selection.path, O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC)
                guard descriptor >= 0 else { throw Failure(message: "Couldn’t open \(name).") }
                let input = FileHandle(fileDescriptor: descriptor, closeOnDealloc: true)
                defer { try? input.close() }
                var details = stat()
                guard fstat(descriptor, &details) == 0, details.st_mode & S_IFMT == S_IFREG else {
                    throw Failure(message: "\(name) isn’t a regular file.")
                }
                if let expected = expectedReferences[index] {
                    guard FileIdentity(details) == expected else {
                        throw Failure(message: "\(name) changed. Attach it again to share its current version.")
                    }
                    return selection
                }
                if details.st_size > maximumFileBytes {
                    guard allowLocalReferences else { throw tooLarge(name) }
                    references[index] = FileIdentity(details)
                    return selection
                }
                var data = Data()
                while let chunk = try input.read(upToCount: min(1_048_576, maximumFileBytes + 1 - data.count)), !chunk.isEmpty {
                    data.append(chunk)
                    guard data.count <= maximumFileBytes else { throw tooLarge(name) }
                }
                let directory = folder.appendingPathComponent(String(index), isDirectory: true)
                let copy = directory.appendingPathComponent(name, isDirectory: false)
                try manager.createDirectory(at: directory, withIntermediateDirectories: true,
                                            attributes: [.posixPermissions: 0o700])
                try data.write(to: copy, options: .withoutOverwriting)
                try manager.setAttributes([.posixPermissions: 0o600], ofItemAtPath: copy.path)
                return copy
            }
            return Self(folder: folder, files: files, references: references)
        } catch {
            try? manager.removeItem(at: folder)
            throw error
        }
    }

    /// Removes the batch this turn created. A batch the caller owns — the room's own copies — is left
    /// alone, because other replies still point at it.
    public func discard() {
        guard discardable else { return }
        try? FileManager.default.removeItem(at: folder)
    }

    private static func tooLarge(_ name: String) -> Failure { Failure(message: "\(name) exceeds the 25 MB attachment limit. A This Mac agent can receive it by path.") }

    package struct Failure: LocalizedError {
        private let message: String

        package init(message: String) { self.message = message }

        package var errorDescription: String? { message }
    }
}
