import Foundation
#if canImport(Darwin)
import Darwin
#else
import Glibc
#endif

/// Stages copies for transport and keeps oversized files on disk when the turn runs on This Mac.
public struct ChatAttachments {
    public static let maximumFileBytes = 25_000_000

    public let folder: URL
    public let files: [URL]
    private let references: [Int: FileIdentity]

    private struct FileIdentity: Equatable {
        let device: dev_t
        let inode: ino_t

        init(_ details: stat) {
            device = details.st_dev
            inode = details.st_ino
        }
    }

    public var containsLocalReferences: Bool { !references.isEmpty }

    public func isLocalReference(at index: Int) -> Bool { references[index] != nil }

    /// Adopt files that are already on disk — a batch the room staged earlier — so a later turn can
    /// hand the same files to another destination without copying them again on the Mac side.
    /// `localReferences` marks indices that point at the user's original file rather than a copy.
    public init(adopting folder: URL, files: [URL], localReferences: Set<Int> = []) {
        self.folder = folder
        self.files = files
        var identities: [Int: FileIdentity] = [:]
        for index in localReferences where files.indices.contains(index) {
            var details = stat()
            if stat(files[index].path, &details) == 0, details.st_mode & S_IFMT == S_IFREG {
                identities[index] = FileIdentity(details)
            }
        }
        references = identities
    }

    /// The memberwise initializer the staging code uses, kept explicit now that another one exists.
    private init(folder: URL, files: [URL], references: [Int: FileIdentity]) {
        self.folder = folder
        self.files = files
        self.references = references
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

    public func discard() { try? FileManager.default.removeItem(at: folder) }

    private static func tooLarge(_ name: String) -> Failure { Failure(message: "\(name) exceeds the 25 MB attachment limit. A This Mac agent can receive it by path.") }

    package struct Failure: LocalizedError {
        private let message: String

        package init(message: String) { self.message = message }

        package var errorDescription: String? { message }
    }
}
