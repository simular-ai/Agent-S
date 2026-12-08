import Foundation
import Testing
@testable import AgentSCore

@Suite("Workspace card")
struct WorkspaceCardTests {
    private func folder() throws -> URL {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("wscard-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }

    @Test func theCardCarriesAllFiveFactsAndPointsAtLessons() {
        let card = WorkspaceCard(repoPath: "/Users/me/Workspace/Agent-S", machine: "Ang's Mac — macOS 15.2",
                                 buildCommand: "swift build, run in app/macos",
                                 testCommand: "swift test, run in app/macos",
                                 mergeRule: "Never merge a pull request without asking the user first.")
        let markdown = card.markdown
        for value in [card.repoPath, card.machine, card.buildCommand, card.testCommand, card.mergeRule] {
            #expect(markdown.contains(value))
        }
        #expect(markdown.contains("LESSONS.md"))
        // The one thing the card must never invite: reading memory off the disk.
        #expect(markdown.contains("Do not look for them"))
    }

    @Test func theCardIsWrittenOnceIntoAnEmptyFolder() throws {
        let folder = try folder()
        let card = WorkspaceCard.thisMacProject(repoPath: folder.path)
        #expect(try card.writeIfAbsent(in: folder))
        let text = try String(contentsOf: folder.appendingPathComponent(WorkspaceCard.fileName), encoding: .utf8)
        #expect(text == card.markdown)
        // A second turn finds it and leaves it alone.
        #expect(try card.writeIfAbsent(in: folder) == false)
        #expect(try String(contentsOf: folder.appendingPathComponent(WorkspaceCard.fileName), encoding: .utf8) == text)
    }

    @Test func anEditedCardSurvivesTheNextTurn() throws {
        let folder = try folder()
        let file = folder.appendingPathComponent(WorkspaceCard.fileName)
        try "# Mine\n\nBuilt with make.\n".write(to: file, atomically: true, encoding: .utf8)
        #expect(try WorkspaceCard.thisMacProject(repoPath: folder.path).writeIfAbsent(in: folder) == false)
        #expect(try String(contentsOf: file, encoding: .utf8) == "# Mine\n\nBuilt with make.\n")
    }

    /// The reason for `O_CREAT | O_EXCL`: replies in a group room run at the same time in the same
    /// folder, and a check-then-write would let the later turn replace the earlier turn's card.
    @Test func concurrentTurnsCreateExactlyOneCard() throws {
        let folder = try folder()
        let winners = Locked<[String]>([])
        DispatchQueue.concurrentPerform(iterations: 16) { index in
            let card = WorkspaceCard(repoPath: folder.path, machine: "writer \(index)",
                                     buildCommand: "b", testCommand: "t", mergeRule: "m")
            if (try? card.writeIfAbsent(in: folder)) == true { winners.update { $0.append(card.machine) } }
        }
        #expect(winners.value.count == 1)
        let text = try String(contentsOf: folder.appendingPathComponent(WorkspaceCard.fileName), encoding: .utf8)
        #expect(text.contains("Machine: \(winners.value[0])"))
    }

    /// A symlink is a way to make the app write somewhere else; `O_EXCL` refuses to follow one.
    @Test func aSymlinkIsNotWrittenThrough() throws {
        let folder = try folder()
        let target = folder.appendingPathComponent("target.txt")
        try "untouched\n".write(to: target, atomically: true, encoding: .utf8)
        try FileManager.default.createSymbolicLink(at: folder.appendingPathComponent(WorkspaceCard.fileName),
                                                   withDestinationURL: target)
        #expect(try WorkspaceCard.thisMacProject(repoPath: folder.path).writeIfAbsent(in: folder) == false)
        #expect(try String(contentsOf: target, encoding: .utf8) == "untouched\n")
    }

    @Test func theInstallerNeverThrowsAndReportsWhatItDid() throws {
        let folder = try folder()
        #expect(WorkspaceCard.installThisMacProjectCard(in: folder))
        #expect(WorkspaceCard.installThisMacProjectCard(in: folder) == false)
        let text = try String(contentsOf: folder.appendingPathComponent(WorkspaceCard.fileName), encoding: .utf8)
        #expect(text == WorkspaceCard.thisMacProject(repoPath: folder.path).markdown)
    }
}

/// A value several threads collect into. The card tests write from `concurrentPerform`, where Swift
/// Testing's own isolation cannot help.
final class Locked<Value>: @unchecked Sendable {
    private let lock = NSLock()
    private var stored: Value

    init(_ value: Value) { stored = value }

    var value: Value {
        lock.lock()
        defer { lock.unlock() }
        return stored
    }

    func update(_ body: (inout Value) -> Void) {
        lock.lock()
        defer { lock.unlock() }
        body(&stored)
    }
}
