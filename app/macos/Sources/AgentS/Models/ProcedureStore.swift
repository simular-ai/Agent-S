import Foundation
import AgentSCore

/// Agent S owns the procedure library on the Mac, outside the folder shared with the guest.
///
/// Two documents with two lifetimes:
/// - `procedures/library.json` is shared by every agent and deduplicated by intent + contract.
/// - `procedures/activations/<agentID>.json` is the per-agent lockfile of what may be recalled on
///   which route, pinned to the environment fingerprint the procedure was verified in.
struct ProcedureStore {
    private static let maxLibrarySize = 4 * 1024 * 1024
    private static let maxActivationSize = 256 * 1024

    private let directory: URL

    init(dataFolder: URL) {
        directory = dataFolder.appendingPathComponent("procedures", isDirectory: true)
    }

    private var libraryFile: URL { directory.appendingPathComponent("library.json") }
    private var activationsFolder: URL { directory.appendingPathComponent("activations", isDirectory: true) }

    private func activationFile(agentID: UUID) -> URL {
        activationsFolder.appendingPathComponent(agentID.uuidString).appendingPathExtension("json")
    }

    func loadLibrary() throws -> ProcedureLibrary {
        try read(ProcedureLibrary.self, from: libraryFile, limit: Self.maxLibrarySize,
                 missing: ProcedureLibrary())
    }

    func saveLibrary(_ library: ProcedureLibrary) throws {
        try write(library, to: libraryFile)
    }

    func loadActivations(agentID: UUID) throws -> ProcedureActivationManifest {
        try read(ProcedureActivationManifest.self, from: activationFile(agentID: agentID),
                 limit: Self.maxActivationSize, missing: ProcedureActivationManifest())
    }

    func saveActivations(_ manifest: ProcedureActivationManifest, agentID: UUID) throws {
        try write(manifest, to: activationFile(agentID: agentID))
    }

    func deleteAll() throws {
        guard FileManager.default.fileExists(atPath: directory.path) else { return }
        try FileManager.default.removeItem(at: directory)
    }

    private func read<Value: Decodable>(_ type: Value.Type, from file: URL, limit: Int,
                                        missing: @autoclosure () -> Value) throws -> Value {
        guard FileManager.default.fileExists(atPath: file.path) else { return missing() }
        let reader = try FileHandle(forReadingFrom: file)
        defer { try? reader.close() }
        let data = try reader.read(upToCount: limit + 1) ?? Data()
        guard data.count <= limit else { throw CocoaError(.fileReadTooLarge) }
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        return try decoder.decode(type, from: data)
    }

    private func write<Value: Encodable>(_ value: Value, to file: URL) throws {
        let folder = file.deletingLastPathComponent()
        let manager = FileManager.default
        try manager.createDirectory(at: folder, withIntermediateDirectories: true,
                                    attributes: [.posixPermissions: 0o700])
        try manager.setAttributes([.posixPermissions: 0o700], ofItemAtPath: folder.path)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        encoder.dateEncodingStrategy = .iso8601
        let data = try encoder.encode(value)
        try data.write(to: file, options: .atomic)
        try? manager.setAttributes([.posixPermissions: 0o600], ofItemAtPath: file.path)
    }
}
