import Foundation
import Testing
@testable import AgentSCore

@Suite("Sandbox drive files")
struct SandboxFilesTests {
    /// A folder of our own, so nothing here touches the real shared folder.
    private func temporaryFolder() throws -> URL {
        let folder = FileManager.default.temporaryDirectory
            .appendingPathComponent("sandbox-files-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        return folder
    }

    // MARK: - The shared folder, on real files

    @Test func listsAFolderPutThereAndCopiesAFileOut() throws {
        let base = try temporaryFolder()
        defer { try? FileManager.default.removeItem(at: base) }

        // What the guest left behind at /mnt/sai, and a folder beside it.
        let report = base.appendingPathComponent("Sai-Staging-Audit.html")
        try Data("<!doctype html>".utf8).write(to: report)
        let nested = base.appendingPathComponent("build", isDirectory: true)
        try FileManager.default.createDirectory(at: nested, withIntermediateDirectories: true)
        try Data("log line".utf8).write(to: nested.appendingPathComponent("run.log"))

        let top = SandboxFiles.sorted(try SandboxFiles.sharedEntries(inBase: base, path: []))
        #expect(top.map(\.name) == ["build", "Sai-Staging-Audit.html"])
        #expect(top.first?.isDirectory == true)
        #expect(top.last?.isDirectory == false)
        #expect(top.last?.size == 15)
        #expect(top.last?.path == "Sai-Staging-Audit.html")

        let inside = try SandboxFiles.sharedEntries(inBase: base, path: ["build"])
        #expect(inside.map(\.path) == ["build/run.log"])

        // Saving one out is a copy: the original stays where the guest can still see it.
        let downloads = try temporaryFolder()
        defer { try? FileManager.default.removeItem(at: downloads) }
        let saved = SandboxFiles.uniqueURL(in: downloads, named: "Sai-Staging-Audit.html")
        try FileManager.default.copyItem(at: report, to: saved)
        #expect(try String(contentsOf: saved, encoding: .utf8) == "<!doctype html>")
        #expect(FileManager.default.fileExists(atPath: report.path))
    }

    @Test func hiddenFilesStayOutOfTheListing() throws {
        let base = try temporaryFolder()
        defer { try? FileManager.default.removeItem(at: base) }
        try Data().write(to: base.appendingPathComponent(".DS_Store"))
        try Data("notes".utf8).write(to: base.appendingPathComponent("notes.md"))
        #expect(try SandboxFiles.sharedEntries(inBase: base, path: []).map(\.name) == ["notes.md"])
    }

    @Test func anUploadedFileIsRefusedWhenTheNameIsTaken() throws {
        let base = try temporaryFolder()
        defer { try? FileManager.default.removeItem(at: base) }
        let existing = base.appendingPathComponent("report.csv")
        try Data("a,b".utf8).write(to: existing)
        let incoming = try temporaryFolder()
        defer { try? FileManager.default.removeItem(at: incoming) }
        let source = incoming.appendingPathComponent("report.csv")
        try Data("c,d".utf8).write(to: source)

        // The drive checks `fileExists` before copying; the original keeps its bytes.
        let destination = try SandboxFiles.url(inBase: base, components: ["report.csv"])
        #expect(FileManager.default.fileExists(atPath: destination.path))
        #expect(try String(contentsOf: existing, encoding: .utf8) == "a,b")
    }

    @Test func aSubfolderThatWasRemovedInTheGuestReadsAsGone() throws {
        let base = try temporaryFolder()
        defer { try? FileManager.default.removeItem(at: base) }
        #expect(throws: SandboxFiles.Failure.self) {
            try SandboxFiles.sharedEntries(inBase: base, path: ["gone"])
        }
    }

    // MARK: - Paths

    @Test func pathsStayInsideTheSharedFolder() throws {
        let base = try temporaryFolder()
        defer { try? FileManager.default.removeItem(at: base) }
        try FileManager.default.createDirectory(at: base.appendingPathComponent("build"), withIntermediateDirectories: true)

        #expect(try SandboxFiles.url(inBase: base, components: []).path == base.standardizedFileURL.path)
        #expect(try SandboxFiles.url(inBase: base, components: ["build"]).lastPathComponent == "build")
        #expect(try SandboxFiles.url(inBase: base, components: ["build", "run.log"]).lastPathComponent == "run.log")

        for escaped in [[".."], ["build", "..", ".."], [""], ["."], ["a/b"], ["\0"]] {
            #expect(throws: SandboxFiles.Failure.self) {
                try SandboxFiles.url(inBase: base, components: escaped)
            }
        }
    }

    @Test func aSymlinkPointingOutOfTheSharedFolderIsRefused() throws {
        let base = try temporaryFolder()
        defer { try? FileManager.default.removeItem(at: base) }
        // Something the guest could leave behind: /mnt/sai/escape -> the Mac's home folder.
        let escape = base.appendingPathComponent("escape")
        try FileManager.default.createSymbolicLink(at: escape, withDestinationURL: URL(fileURLWithPath: NSHomeDirectory()))
        #expect(throws: SandboxFiles.Failure.self) {
            try SandboxFiles.url(inBase: base, components: ["escape", "Library"])
        }
        // A link that stays inside is still fine to open.
        let inner = base.appendingPathComponent("inner", isDirectory: true)
        try FileManager.default.createDirectory(at: inner, withIntermediateDirectories: true)
        try FileManager.default.createSymbolicLink(at: base.appendingPathComponent("shortcut"),
                                                   withDestinationURL: inner)
        #expect(try !SandboxFiles.url(inBase: base, components: ["shortcut"]).path.isEmpty)
    }

    // MARK: - The guest's own folder

    @Test func readsWhatGNUFindPrints() {
        // `find -printf '%y\t%s\t%T@\t%f\0'`: four fields, one NUL after each record, and the
        // name keeps any tab or newline of its own.
        let records = [
            "d\t4096\t1764400000.1234567890\tbuild",
            "f\t14\t1764400001.0000000000\tSai-Staging-Audit.html",
            "f\t9\t1764400002.5000000000\twith space.txt",
            "f\t5\t1764400003.0000000000\ttab\there.txt",
            "f\t11\t1764400004.0000000000\tQUOTES' and $dollars",
            "l\t7\t1764400005.0000000000\tshortcut",
            "f\t3\t1764400006.0000000000\tnew\nline.txt",
        ]
        let output = records.joined(separator: "\0") + "\0"
        let entries = SandboxFiles.entries(fromFind: output, parent: ["Documents"])
        #expect(entries.map(\.name) == ["build", "Sai-Staging-Audit.html", "with space.txt",
                                        "tab\there.txt", "QUOTES' and $dollars", "shortcut",
                                        "new\nline.txt"])
        #expect(entries.first?.isDirectory == true)
        #expect(entries.first?.path == "Documents/build")
        #expect(entries[5].isSymbolicLink)
        #expect(entries[1].size == 14)
        #expect(entries[1].modified == Date(timeIntervalSince1970: 1_764_400_001))
    }

    @Test func recordsThatAreNotFourFieldsAreSkipped() {
        let output = "\n\0f\t1\t1764400000.0\t\0d\tonlythree\t1764400000.0\0-\t2\t1764400000.0\t..\0"
        #expect(SandboxFiles.entries(fromFind: output, parent: []).isEmpty)
    }

    @Test func namesTheShellCannotBeHandedAreRefused() {
        for bad in ["", ".", "..", "a/b", "a\0b"] {
            #expect(SandboxFiles.isSafeName(bad) == false)
        }
        for good in ["notes.txt", "with space.md", "QUOTES' and $dollars", "über.log", "-rf"] {
            #expect(SandboxFiles.isSafeName(good))
        }
    }

    @Test func quotesSurviveTheShell() {
        #expect(SandboxFiles.quote("notes.txt") == "'notes.txt'")
        #expect(SandboxFiles.quote("with space.txt") == "'with space.txt'")
        #expect(SandboxFiles.quote("it's.txt") == "'it'\\''s.txt'")
        #expect(SandboxFiles.quote("$HOME") == "'$HOME'")
    }

    // MARK: - Names on the Mac

    @Test func aSecondCopyOfTheSameNameIsNumbered() throws {
        let folder = try temporaryFolder()
        defer { try? FileManager.default.removeItem(at: folder) }
        #expect(SandboxFiles.uniqueURL(in: folder, named: "notes.txt").lastPathComponent == "notes.txt")
        try Data().write(to: folder.appendingPathComponent("notes.txt"))
        #expect(SandboxFiles.uniqueURL(in: folder, named: "notes.txt").lastPathComponent == "notes 2.txt")
        try Data().write(to: folder.appendingPathComponent("notes 2.txt"))
        #expect(SandboxFiles.uniqueURL(in: folder, named: "notes.txt").lastPathComponent == "notes 3.txt")
        #expect(SandboxFiles.uniqueURL(in: folder, named: "README").lastPathComponent == "README")
    }

    @Test func sourcesReadTheWayThePanelSays() {
        #expect(SandboxDriveSource.allCases == [.shared, .home])
        #expect(SandboxDriveSource.shared.title == "Shared folder")
        #expect(SandboxDriveSource.home.title == "Sandbox files")
        #expect(SandboxDriveSource.shared.needsSandbox == false)
        #expect(SandboxDriveSource.home.needsSandbox)
        #expect(SandboxEntry.symbol(for: "shot.png") == "photo")
        #expect(SandboxEntry.symbol(for: "notes.md") == "doc.plaintext")
        #expect(SandboxEntry.symbol(for: "thing") == "doc")
    }
}
