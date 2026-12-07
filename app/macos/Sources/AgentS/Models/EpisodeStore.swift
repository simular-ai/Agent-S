import Foundation
import AgentSCore

/// Append-only evidence, one JSON object per line, per agent. It never leaves the Mac.
///
/// The log is trimmed by count, not time: the miner needs the most recent shapes, and the app must not
/// grow an unbounded record of everything the user has ever done.
struct EpisodeStore {
    static let maxEpisodes = 400
    private static let keepAfterTrim = 300
    private static let maxFileSize = 8 * 1024 * 1024

    private let file: URL

    init(dataFolder: URL, agentID: UUID) {
        file = dataFolder.appendingPathComponent("episodes", isDirectory: true)
            .appendingPathComponent(agentID.uuidString).appendingPathExtension("jsonl")
    }

    func load() throws -> [Episode] {
        guard FileManager.default.fileExists(atPath: file.path) else { return [] }
        let reader = try FileHandle(forReadingFrom: file)
        defer { try? reader.close() }
        let data = try reader.read(upToCount: Self.maxFileSize + 1) ?? Data()
        guard data.count <= Self.maxFileSize else { throw CocoaError(.fileReadTooLarge) }
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return String(decoding: data, as: UTF8.self).split(whereSeparator: \.isNewline).compactMap { line in
            try? decoder.decode(Episode.self, from: Data(line.utf8))
        }
    }

    func append(_ episode: Episode) throws {
        var episodes = (try? load()) ?? []
        episodes.append(episode.redacted())
        if episodes.count > Self.maxEpisodes {
            episodes = Array(episodes.suffix(Self.keepAfterTrim))
            try rewrite(episodes)
            return
        }
        try appendLine(episode.redacted())
    }

    /// Replace the log after a person confirms or rejects a recorded turn.
    func replace(_ episodes: [Episode]) throws {
        try rewrite(episodes.map { $0.redacted() })
    }

    func delete() throws {
        guard FileManager.default.fileExists(atPath: file.path) else { return }
        try FileManager.default.removeItem(at: file)
    }

    private func appendLine(_ episode: Episode) throws {
        let folder = file.deletingLastPathComponent()
        let manager = FileManager.default
        try manager.createDirectory(at: folder, withIntermediateDirectories: true,
                                    attributes: [.posixPermissions: 0o700])
        try manager.setAttributes([.posixPermissions: 0o700], ofItemAtPath: folder.path)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        var line = try encoder.encode(episode)
        line.append(0x0A)
        if manager.fileExists(atPath: file.path) {
            let handle = try FileHandle(forWritingTo: file)
            defer { try? handle.close() }
            _ = try handle.seekToEnd()
            try handle.write(contentsOf: line)
        } else {
            try line.write(to: file, options: .atomic)
        }
        try? manager.setAttributes([.posixPermissions: 0o600], ofItemAtPath: file.path)
    }

    private func rewrite(_ episodes: [Episode]) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        var data = Data()
        for episode in episodes {
            data.append(try encoder.encode(episode))
            data.append(0x0A)
        }
        try data.write(to: file, options: .atomic)
        try? FileManager.default.setAttributes([.posixPermissions: 0o600], ofItemAtPath: file.path)
    }
}
