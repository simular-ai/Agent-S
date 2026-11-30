import Foundation
import Testing
@testable import AgentSCore

struct CodexFilesystemRequestTests {
    @Test func grantsOnlyDisplayedLiteralPathsAndAccessLevels() throws {
        let file = "/Users/Shared/Project Plan.txt"
        let fileURI = "file:///Users/Shared/Project%20Plan.txt"
        let folder = "/Users/Shared/Project"
        let params: [String: Any] = [
            "reason": "Read the plan and save the result.",
            "permissions": [
                "network": ["enabled": true],
                "fileSystem": [
                    "read": ["/Users/Shared/legacy"],
                    "entries": [
                        ["path": ["type": "path", "path": fileURI], "access": "read"],
                        ["path": ["type": "path", "path": folder], "access": "write"],
                        ["path": ["type": "glob_pattern", "pattern": "/Users/Shared/*"], "access": "write"],
                        ["path": ["type": "path", "path": "/"], "access": "read"],
                    ],
                ],
            ],
        ]
        let request = try #require(CodexFilesystemRequest(params))
        #expect(request.paths.map(\.path) == [file, folder])
        #expect(request.paths.map(\.access) == [.read, .write])
        #expect(request.reason == "Read the plan and save the result.")
        #expect(request.pathsStillMatch)

        let result = request.response(scope: .session)
        let granted = try #require(result["permissions"] as? [String: Any])
        let filesystem = try #require(granted["fileSystem"] as? [String: Any])
        let entries = try #require(filesystem["entries"] as? [[String: Any]])
        #expect(result["scope"] as? String == "session")
        #expect(granted["network"] == nil)
        #expect(entries.compactMap { ($0["path"] as? [String: String])?["path"] } == [fileURI, folder])
        #expect(entries.compactMap { $0["access"] as? String } == ["read", "write"])
    }

    @Test func supportsLegacyReadAndWriteListsAndEmptyDenial() throws {
        let request = try #require(CodexFilesystemRequest([
            "permissions": ["fileSystem": ["read": ["/Users/Shared/notes"], "write": ["/Users/Shared/output"]]],
        ]))
        #expect(request.paths.map(\.access) == [.read, .write])
        #expect(request.response(scope: .turn)["scope"] as? String == "turn")
        let denied = try #require(request.response(scope: nil)["permissions"] as? [String: Any])
        #expect(denied.isEmpty)
        #expect(CodexFilesystemRequest(["permissions": ["network": ["enabled": true]]]) == nil)
    }

    @Test func detectsWhenTheDisplayedPathChangesDuringApproval() throws {
        let files = FileManager.default
        let folder = files.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try files.createDirectory(at: folder, withIntermediateDirectories: false)
        defer { try? files.removeItem(at: folder) }
        let original = folder.appendingPathComponent("original", isDirectory: true)
        let replacement = folder.appendingPathComponent("replacement", isDirectory: true)
        let link = folder.appendingPathComponent("link")
        try files.createDirectory(at: original, withIntermediateDirectories: false)
        try files.createDirectory(at: replacement, withIntermediateDirectories: false)
        try files.createSymbolicLink(at: link, withDestinationURL: original)
        let request = try #require(CodexFilesystemRequest(["permissions": ["fileSystem": ["read": [link.path]]]]))
        #expect(request.pathsStillMatch)
        let approvedPath = try #require(request.paths.first)
        #expect(approvedPath.path == original.resolvingSymlinksInPath().standardizedFileURL.path)
        let response = request.response(scope: .turn)
        let permissions = try #require(response["permissions"] as? [String: Any])
        let filesystem = try #require(permissions["fileSystem"] as? [String: Any])
        let entries = try #require(filesystem["entries"] as? [[String: Any]])
        #expect(entries.compactMap { ($0["path"] as? [String: String])?["path"] } == [link.path])
        try files.removeItem(at: link)
        try files.createSymbolicLink(at: link, withDestinationURL: replacement)
        #expect(!request.pathsStillMatch)
    }
}
