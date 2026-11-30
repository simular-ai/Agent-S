import Foundation
import Testing
@testable import AgentSCore

struct CodexFilesystemRequestTests {
    @Test func acceptsOptionalEnvironmentOnlyForTheActiveLocalTurn() {
        let workspace = "/private/tmp/agent-s-workspace"
        let params: [String: Any] = [
            "threadId": "thread", "turnId": "turn", "itemId": "item", "cwd": workspace + "/src",
        ]
        func rejection(overrides: [String: Any] = [:]) -> CodexFilesystemRequest.LocalContextRejection? {
            CodexFilesystemRequest.localContextRejection(params.merging(overrides) { _, new in new },
                                                         threadID: "thread", turnID: "turn", workspacePath: workspace)
        }

        #expect(rejection() == nil)
        #expect(rejection(overrides: ["environmentId": NSNull()]) == nil)
        #expect(rejection(overrides: ["environmentId": "local"]) == nil)
        #expect(rejection(overrides: ["environmentId": "remote"]) == .environment)
        #expect(rejection(overrides: ["environmentId": 1]) == .environment)
        #expect(rejection(overrides: ["threadId": "other"]) == .thread)
        #expect(rejection(overrides: ["turnId": "previous"]) == .turn)
        #expect(rejection(overrides: ["itemId": ""]) == .item)
        #expect(rejection(overrides: ["cwd": workspace + "-other"]) == .cwd)
        #expect(rejection(overrides: ["cwd": "file://" + workspace]) == nil)
        #expect(rejection(overrides: ["cwd": "file://remote" + workspace]) == .cwd)
    }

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
        #expect(entries.compactMap { ($0["path"] as? [String: String])?["path"] } == [file, folder])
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

    #if os(macOS)
    @Test(arguments: ["/tmp", "/private/tmp"])
    func preservesTheMacOSTemporaryDirectorySpellingInTheGrant(_ directory: String) throws {
        let path = "\(directory)/\(UUID().uuidString)"
        let files = FileManager.default
        try files.createDirectory(atPath: path, withIntermediateDirectories: false)
        defer { try? files.removeItem(atPath: path) }
        let request = try #require(CodexFilesystemRequest(["permissions": ["fileSystem": ["write": [path]]]]))
        #expect(request.pathsStillMatch)

        let result = request.response(scope: .session)
        let permissions = try #require(result["permissions"] as? [String: Any])
        let filesystem = try #require(permissions["fileSystem"] as? [String: Any])
        let entries = try #require(filesystem["entries"] as? [[String: Any]])
        #expect(entries.compactMap { ($0["path"] as? [String: String])?["path"] } == [path])
    }
    #endif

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
        #expect(request.paths.map(\.path) == [original.resolvingSymlinksInPath().path])
        let response = request.response(scope: .turn)
        let permissions = try #require(response["permissions"] as? [String: Any])
        let filesystem = try #require(permissions["fileSystem"] as? [String: Any])
        let entries = try #require(filesystem["entries"] as? [[String: Any]])
        #expect(entries.compactMap { ($0["path"] as? [String: String])?["path"] } == request.paths.map(\.path))
        try files.removeItem(at: link)
        try files.createSymbolicLink(at: link, withDestinationURL: replacement)
        #expect(!request.pathsStillMatch)
    }
}
