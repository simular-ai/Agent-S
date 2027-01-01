import Foundation
import XCTest
@testable import AgentSCore

final class ChatAttachmentsTests: XCTestCase {
    func testOversizedLocalFileStaysAtItsOriginalPath() throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let large = try makeRecording(in: root)
        let small = root.appendingPathComponent("notes.txt")
        let notes = Data("Notes".utf8)
        try notes.write(to: small)

        let batch = try ChatAttachments.stage([large, small], in: root, agentID: UUID(), allowLocalReferences: true)
        XCTAssertEqual(batch.files[0], large)
        XCTAssertTrue(batch.isLocalReference(at: 0))
        XCTAssertFalse(batch.isLocalReference(at: 1))
        XCTAssertEqual(try FileManager.default.contentsOfDirectory(atPath: batch.folder.path), ["1"])
        XCTAssertEqual(try Data(contentsOf: batch.files[1]), notes)

        let turn = try batch.stageForTurn(in: root, agentID: UUID(), allowLocalReferences: true)
        XCTAssertEqual(turn.files[0], large)
        XCTAssertTrue(turn.isLocalReference(at: 0))
        XCTAssertNotEqual(turn.files[1], batch.files[1])
        turn.discard()
        batch.discard()
        XCTAssertTrue(FileManager.default.fileExists(atPath: large.path))
        XCTAssertTrue(FileManager.default.fileExists(atPath: small.path))
    }

    func testOversizedFilesCannotBeStagedForTransfer() throws {
        let root = try makeRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        let large = try makeRecording(in: root)
        let agent = UUID()

        XCTAssertThrowsError(try ChatAttachments.stage([large], in: root, agentID: agent))
        let batch = try ChatAttachments.stage([large], in: root, agentID: UUID(), allowLocalReferences: true)
        XCTAssertThrowsError(try batch.stageForTurn(in: root, agentID: agent, allowLocalReferences: false))
        XCTAssertFalse(FileManager.default.fileExists(atPath: ChatAttachments.folder(in: root, agentID: agent).path))
    }

    func testQueuedLocalReferenceRejectsReplacementAtTheSamePath() throws {
        let root = try makeRoot()
        let manager = FileManager.default
        defer { try? manager.removeItem(at: root) }
        let large = try makeRecording(in: root)
        let batch = try ChatAttachments.stage([large], in: root, agentID: UUID(), allowLocalReferences: true)
        try manager.moveItem(at: large, to: root.appendingPathComponent("moved.mov"))
        try Data("replacement".utf8).write(to: large)

        XCTAssertThrowsError(try batch.stageForTurn(in: root, agentID: UUID(), allowLocalReferences: true))
    }

    private func makeRoot() throws -> URL {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: false)
        return root
    }

    private func makeRecording(in root: URL) throws -> URL {
        let file = root.appendingPathComponent("Screen Recording.mov")
        try Data().write(to: file)
        let handle = try FileHandle(forWritingTo: file)
        defer { try? handle.close() }
        try handle.truncate(atOffset: UInt64(ChatAttachments.maximumFileBytes) + 1)
        return file
    }
}
