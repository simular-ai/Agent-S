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

    private func write(_ text: String, to path: String, in folder: URL) throws {
        let url = folder.appendingPathComponent(path)
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        try text.write(to: url, atomically: true, encoding: .utf8)
    }

    private func text(in folder: URL) throws -> String {
        try String(contentsOf: folder.appendingPathComponent(WorkspaceCard.fileName), encoding: .utf8)
    }

    private func card(machine: String) -> WorkspaceCard {
        WorkspaceCard(repoPath: "/Users/me/Workspace/Agent-S", machine: machine,
                      buildCommand: "swift build (in app/macos)", testCommand: "swift test (in app/macos)",
                      mergeRule: WorkspaceCard.standingMergeRule)
    }

    /// The folder an app-managed agent starts in holds no project, and the card must not pretend it
    /// does: naming Agent S's commands and `LESSONS.md` there is how a card becomes wrong instructions.
    @Test func anEmptyWorkingFolderIsNotDescribedAsAProject() throws {
        let folder = try folder()
        let card = WorkspaceCard.discover(in: folder)
        #expect(card.repoPath.isEmpty)
        #expect(card.buildCommand.isEmpty)
        #expect(card.testCommand.isEmpty)
        #expect(card.machine == WorkspaceCard.thisMachine)
        #expect(card.mergeRule == WorkspaceCard.standingMergeRule)
        let markdown = card.markdown
        #expect(markdown.contains("none — this is the agent's own working folder"))
        #expect(!markdown.contains("swift test"))
        #expect(!markdown.contains("LESSONS.md"))
    }

    @Test func aSwiftRepositoryIsDescribedByItsOwnPathAndCommands() throws {
        let root = try folder()
        try FileManager.default.createDirectory(at: root.appendingPathComponent(".git"), withIntermediateDirectories: true)
        try write("", to: "app/macos/Package.swift", in: root)
        try write("# Lessons\n", to: "LESSONS.md", in: root)
        // Discovered from a folder inside the repository, which is where an agent usually starts.
        let card = WorkspaceCard.discover(in: root.appendingPathComponent("app/macos", isDirectory: true))
        #expect(card.repoPath == root.resolvingSymlinksInPath().path)
        #expect(card.buildCommand == "swift build (in app/macos)")
        #expect(card.testCommand == "swift test (in app/macos)")
        #expect(card.markdown.contains("LESSONS.md"))
    }

    /// A project's commands are the ones its own files declare — including which of them it has.
    @Test func aNodeProjectIsDescribedByTheScriptsItDeclares() throws {
        let folder = try folder()
        try FileManager.default.createDirectory(at: folder.appendingPathComponent(".git"), withIntermediateDirectories: true)
        try write(#"{"scripts":{"test":"vitest run"}}"#, to: "package.json", in: folder)
        let card = WorkspaceCard.discover(in: folder)
        #expect(card.testCommand == "npm test")
        #expect(card.buildCommand.isEmpty)
        #expect(card.markdown.contains("Build: not detected"))
    }

    @Test func theCardIsWrittenOnceAndAnEditedOneSurvives() throws {
        let folder = try folder()
        #expect(WorkspaceCard.install(in: folder))
        let first = try text(in: folder)
        #expect(first == WorkspaceCard.discover(in: folder).markdown)
        #expect(try FileManager.default.contentsOfDirectory(atPath: folder.path) == [WorkspaceCard.fileName])
        #expect(WorkspaceCard.install(in: folder) == false)
        try write("# Mine\n\nBuilt with make.\n", to: WorkspaceCard.fileName, in: folder)
        #expect(WorkspaceCard.install(in: folder) == false)
        #expect(try text(in: folder) == "# Mine\n\nBuilt with make.\n")
    }

    /// Replies in a group room run at the same time in one folder. Exactly one turn may create the
    /// card, and every other turn must find a complete one — not the half-written file that an
    /// `O_CREAT | O_EXCL` create leaves visible while the winner is still writing.
    @Test func concurrentTurnsPublishExactlyOneWholeCard() throws {
        let folder = try folder()
        let cards = (0..<16).map { card(machine: "writer \($0)") }
        let winners = Locked<[Int]>([])
        let partial = Locked<[String]>([])
        DispatchQueue.concurrentPerform(iterations: cards.count) { index in
            if (try? cards[index].writeIfAbsent(in: folder)) == true {
                winners.update { $0.append(index) }
            } else {
                let text = (try? String(contentsOf: folder.appendingPathComponent(WorkspaceCard.fileName),
                                        encoding: .utf8)) ?? ""
                if !cards.contains(where: { $0.markdown == text }) { partial.update { $0.append(text) } }
            }
        }
        #expect(winners.value.count == 1)
        #expect(partial.value.isEmpty)
        #expect(try text(in: folder) == cards[winners.value[0]].markdown)
    }

    /// The other half of the guarantee: a turn that finds the name already taken must find a whole
    /// card, not the file the winner is still filling. A card big enough to take real time to write
    /// is what makes the difference visible.
    @Test(.timeLimit(.minutes(1))) func aCardIsNeverVisibleHalfWritten() async throws {
        let folder = try folder()
        let card = WorkspaceCard(repoPath: String(repeating: "a", count: 8_000_000), machine: "m",
                                 buildCommand: "b", testCommand: "t", mergeRule: "r")
        let target = folder.appendingPathComponent(WorkspaceCard.fileName)
        let expected = Data(card.markdown.utf8)
        let finished = Locked(false)
        let writer = Task.detached {
            defer { finished.update { $0 = true } }
            return try card.writeIfAbsent(in: folder)
        }
        var sawPartialCard = false
        while !finished.value {
            if let observed = try? Data(contentsOf: target), observed != expected {
                sawPartialCard = true
                break
            }
            try await Task.sleep(for: .milliseconds(1))
        }
        try #require(await writer.value)
        #expect(!sawPartialCard)
        #expect(try Data(contentsOf: target) == expected)
    }

    @Test func thePublishedCardIsPrivateAndLeavesNoTemporaryFile() throws {
        let folder = try folder()
        #expect(WorkspaceCard.install(in: folder))
        #expect(try FileManager.default.contentsOfDirectory(atPath: folder.path) == [WorkspaceCard.fileName])
        let attributes = try FileManager.default.attributesOfItem(
            atPath: folder.appendingPathComponent(WorkspaceCard.fileName).path)
        #expect((attributes[.posixPermissions] as? NSNumber)?.intValue == 0o600)
    }

    /// A symlink is a way to make the app write somewhere else; publishing refuses to follow one.
    @Test func aSymlinkIsNotWrittenThrough() throws {
        let folder = try folder()
        let target = folder.appendingPathComponent("target.txt")
        try write("untouched\n", to: "target.txt", in: folder)
        try FileManager.default.createSymbolicLink(at: folder.appendingPathComponent(WorkspaceCard.fileName),
                                                   withDestinationURL: target)
        #expect(WorkspaceCard.install(in: folder) == false)
        #expect(try String(contentsOf: target, encoding: .utf8) == "untouched\n")
    }

    /// Claude Code and the DeepSeek harness read no `AGENTS.md`, and Claude's folder is `$HOME` on the
    /// local-model route, so the card has to reach them as text.
    @Test func theFactsReachAPromptThatNeverReadsTheFile() {
        let card = card(machine: "Ang's Mac — macOS 15.2")
        let prompt = MacAgent.instructions(macToolPath: "/tmp/mac", projectCard: card)
        for value in [card.repoPath, card.machine, card.buildCommand, card.testCommand, card.mergeRule] {
            #expect(prompt.contains(value))
        }
        #expect(prompt.contains("Do not look for them"))
        // Callers without a card get exactly the instructions they had before.
        #expect(!MacAgent.instructions(macToolPath: "/tmp/mac").contains("Where you are working:"))
    }

    @Test func aThisMacClaudeTurnLaunchesWithTheCardInItsSystemPrompt() throws {
        let card = card(machine: "Ang's Mac — macOS 15.2")
        let command = MacClaudeCommand(prompt: "Hello", resume: nil, model: "claude", provider: .claudeAccount,
                                       apiKey: "key", baseURL: "http://127.0.0.1:1", macToolPath: "/tmp/mac",
                                       projectCard: card)
        let arguments = command.arguments(mcpConfig: "{}")
        let index = try #require(arguments.firstIndex(of: "--system-prompt"))
        #expect(arguments[index + 1].contains(card.repoPath))
        #expect(arguments[index + 1].contains("Do not look for them"))
    }

    @Test func theInstallerReportsWhatItDidAndNeverThrows() throws {
        let folder = try folder()
        #expect(WorkspaceCard.install(in: folder))
        #expect(WorkspaceCard.install(in: folder) == false)
        #expect(WorkspaceCard.exists(in: folder))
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
