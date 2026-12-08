import AgentSCore
import Foundation
import Testing
@testable import AgentS

struct SandboxAttachmentPathTests {
    @Test func stagedFilesLiveInTheHarnessWorkingDirectory() {
        #expect(ChatAttachments.sandboxDirectory(guestUser: "sai") == "/home/sai/work/agent-s-attachments")
    }

    @Test func requestWithoutAnyPathsIsUnchanged() {
        #expect(ChatAttachments.prompt("hello", paths: []) == "hello")
        #expect(ChatAttachments.prompt("hello", paths: [], earlierPaths: []) == "hello")
    }

    @Test func currentTurnPathsKeepTheirOriginalWording() {
        let prompt = ChatAttachments.prompt("summarise", paths: ["/home/sai/work/agent-s-attachments/B/0/notes.txt"])
        #expect(prompt.contains("Files attached by the user are available on this computer"))
        #expect(!prompt.contains("earlier in this conversation"))
        #expect(prompt.contains(#"- "/home/sai/work/agent-s-attachments/B/0/notes.txt""#))
    }

    @Test func followUpTurnStillCarriesEarlierAttachmentPaths() {
        let prompt = ChatAttachments.prompt("now run it in the vm", paths: [],
                                            earlierPaths: ["/home/sai/work/agent-s-attachments/A/0/report.pdf"])
        #expect(prompt.hasPrefix("now run it in the vm\n\n"))
        #expect(prompt.contains("attached earlier in this conversation"))
        #expect(prompt.contains(#"- "/home/sai/work/agent-s-attachments/A/0/report.pdf""#))
    }

    @Test func stagedPathsAccumulateWithoutDuplicatesAndStayBounded() {
        var paths: [String] = []
        paths = ChatAttachments.retaining(["/a"], in: paths)
        paths = ChatAttachments.retaining(["/a", "/b"], in: paths)
        #expect(paths == ["/a", "/b"])

        let many = (0 ..< 60).map { "/p\($0)" }
        let bounded = ChatAttachments.retaining(many, in: [])
        #expect(bounded.count == 40)
        #expect(bounded.last == "/p59")
    }

    @Test func theSweepKeepsEveryBatchAConversationStillPointsAt() {
        let keep = UUID()
        let script = ChatAttachments.sweep(parent: ChatAttachments.sandboxDirectory(guestUser: "sai"),
                                           guestUser: "sai", keeping: [keep])
        #expect(script.contains(keep.uuidString))
        #expect(script.contains("-mmin +1440"))
        // Batches written by earlier builds into the guest's home are cleared by age.
        #expect(script.contains("'.agent-s-attachments-*'"))
        #expect(script.contains("-mtime +7"))
    }

    @Test func theGuestPathCheckOnlyPassesWhenEveryFileIsStillThere() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: folder) }
        let present = folder.appendingPathComponent("notes with space.txt")
        let missing = folder.appendingPathComponent("gone.txt")
        try Data("Notes".utf8).write(to: present)

        // The generated command is what runs on the agent's computer, so run that, not a rewrite of it.
        func run(_ paths: [String]) throws -> String {
            let command = try #require(ChatAttachments.guestPathCheckCommand(paths))
            let process = Process()
            process.executableURL = URL(fileURLWithPath: "/bin/sh")
            process.arguments = ["-c", command]
            let pipe = Pipe()
            process.standardOutput = pipe
            try process.run()
            process.waitUntilExit()
            return String(decoding: pipe.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
        }
        #expect(try run([present.path]).contains(ChatAttachments.guestPathCheckMarker))
        #expect(!(try run([present.path, missing.path]).contains(ChatAttachments.guestPathCheckMarker)))
        #expect(ChatAttachments.guestPathCheckCommand([]) == nil)
    }

    @Test func theKeepListCarriesEveryLiveBatch() {
        // Truncating the list would silently drop a conversation's folder from the sweep's keep set.
        let ids = (0..<70).map { _ in UUID() }
        let script = ChatAttachments.sweep(parent: "/p", guestUser: "sai", keeping: ids)
        for id in ids { #expect(script.contains(id.uuidString)) }
    }

    @Test func withoutAListOfLiveBatchesTheSweepOnlyClearsTheOldHiddenFolders() {
        let script = ChatAttachments.sweep(parent: ChatAttachments.sandboxDirectory(guestUser: "sai"),
                                           guestUser: "sai", keeping: nil)
        // Deleting by reference needs a list; deleting by age alone could remove a live batch.
        #expect(!script.contains("-mmin +1440"))
        #expect(script.contains("'.agent-s-attachments-*'"))
    }

    @Test func anEmptyKeepListStillSweepsTheManagedRoot() {
        // An authoritative empty set means no chat points at anything — deleting the last room or
        // chat — so the managed root has to be swept, not skipped until some later turn.
        let script = ChatAttachments.sweep(parent: ChatAttachments.sandboxDirectory(guestUser: "sai"),
                                           guestUser: "sai", keeping: [])
        #expect(script.contains("-mmin +1440"))
    }

    @Test func theGeneratedSweepRemovesAnOldBatchWhenNoChatPointsAtIt() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let orphan = UUID(), fresh = UUID()
        for name in [orphan, fresh] {
            try FileManager.default.createDirectory(at: root.appendingPathComponent(name.uuidString),
                                                    withIntermediateDirectories: true)
        }
        let old = Date().addingTimeInterval(-25 * 60 * 60)
        try FileManager.default.setAttributes([.modificationDate: old],
                                              ofItemAtPath: root.appendingPathComponent(orphan.uuidString).path)

        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/bin/sh")
        process.arguments = ["-c", ChatAttachments.sweep(parent: root.path, guestUser: "sai", keeping: [])]
        process.standardOutput = FileHandle.nullDevice
        process.standardError = FileHandle.nullDevice
        try process.run()
        process.waitUntilExit()

        #expect(process.terminationStatus == 0)
        #expect(Set(try FileManager.default.contentsOfDirectory(atPath: root.path)) == [fresh.uuidString])
    }

    @Test func theGeneratedSweepLeavesTheManagedRootAloneWhenTheListIsUnknown() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let old = UUID()
        try FileManager.default.createDirectory(at: root.appendingPathComponent(old.uuidString),
                                                withIntermediateDirectories: true)
        try FileManager.default.setAttributes([.modificationDate: Date().addingTimeInterval(-25 * 60 * 60)],
                                              ofItemAtPath: root.appendingPathComponent(old.uuidString).path)

        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/bin/sh")
        process.arguments = ["-c", ChatAttachments.sweep(parent: root.path, guestUser: "sai", keeping: nil)]
        process.standardOutput = FileHandle.nullDevice
        process.standardError = FileHandle.nullDevice
        try process.run()
        process.waitUntilExit()

        #expect(Set(try FileManager.default.contentsOfDirectory(atPath: root.path)) == [old.uuidString])
    }

    @Test func theGeneratedSweepRemovesOnlyBatchesNothingPointsAt() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let kept = UUID(), dropped = UUID(), fresh = UUID()
        for name in [kept, dropped, fresh] {
            try FileManager.default.createDirectory(at: root.appendingPathComponent(name.uuidString),
                                                    withIntermediateDirectories: true)
        }
        // Two batches are older than the sweep window; only the unreferenced one may go.
        let old = Date().addingTimeInterval(-25 * 60 * 60)
        for name in [kept, dropped] {
            try FileManager.default.setAttributes([.modificationDate: old],
                                                  ofItemAtPath: root.appendingPathComponent(name.uuidString).path)
        }

        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/bin/sh")
        process.arguments = ["-c", ChatAttachments.sweep(parent: root.path, guestUser: "sai", keeping: [kept])]
        process.standardOutput = FileHandle.nullDevice
        process.standardError = FileHandle.nullDevice
        try process.run()
        process.waitUntilExit()

        let remaining = Set(try FileManager.default.contentsOfDirectory(atPath: root.path))
        #expect(remaining == [kept.uuidString, fresh.uuidString])
    }

    @Test func streamingPluginMatchesTheStagedPathLayout() {
        let source = DeepSeekStreamingPlugin.source
        #expect(source.contains("work\\/agent-s-attachments"))
        #expect(!source.contains("\\.agent-s-attachments"))
    }
}
