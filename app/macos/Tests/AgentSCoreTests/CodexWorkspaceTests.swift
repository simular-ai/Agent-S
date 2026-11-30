import Foundation
import Testing
@testable import AgentSCore

@Suite("Codex workspace selection")
struct CodexWorkspaceTests {
    @Test func storesTheChosenFolderAndRejectsAReplacementSymlink() throws {
        let files = FileManager.default
        let fixture = files.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try files.createDirectory(at: fixture, withIntermediateDirectories: true)
        defer { try? files.removeItem(at: fixture) }

        let project = fixture.appendingPathComponent("Project with spaces", isDirectory: true)
        let other = fixture.appendingPathComponent("Other Project", isDirectory: true)
        let shortcut = fixture.appendingPathComponent("Shortcut")
        for folder in [project, other] {
            try files.createDirectory(at: folder, withIntermediateDirectories: false)
        }
        try files.createSymbolicLink(at: shortcut, withDestinationURL: project)
        let authorized = try CodexWorkspace.select(shortcut)
        #expect(authorized.path == project.resolvingSymlinksInPath().path)
        #expect(try CodexWorkspace.verify(authorized.path) == authorized)

        try files.moveItem(at: project, to: fixture.appendingPathComponent("Moved Project"))
        try files.createSymbolicLink(at: project, withDestinationURL: other)
        #expect(throws: (any Error).self) { try CodexWorkspace.verify(authorized.path) }
    }

    @Test func scopesWorkspaceToAnExplicitLocalFolder() {
        #expect(throws: (any Error).self) { try CodexWorkspace.select(URL(fileURLWithPath: "/")) }
        #expect(throws: (any Error).self) { try CodexWorkspace.select(FileManager.default.homeDirectoryForCurrentUser) }
        #expect(throws: (any Error).self) { try CodexWorkspace.select(URL(string: "https://example.test/shared")!) }
        #expect(throws: (any Error).self) { try CodexWorkspace.verify("relative/project") }
    }
}
