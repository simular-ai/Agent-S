import Foundation
import Testing
@testable import AgentSCore

@Suite("Sandbox disk space")
struct GuestDiskSpaceTests {
    @Test func parsesTheReportAndTheLargestFolders() throws {
        let output = """
            some noise
            AGENT_S_DISK root=400 tmp=900
            AGENT_S_DISK_LARGE 2450 work/simular-pro pr4193
            AGENT_S_DISK_LARGE 800 work/lp
            """
        let report = try #require(GuestDiskSpace.Report.parse(output))
        #expect(report.rootMiB == 400)
        #expect(report.tmpMiB == 900)
        #expect(report.largest == [.init(path: "work/simular-pro pr4193", mib: 2450), .init(path: "work/lp", mib: 800)])
        #expect(report.isCritical)
    }

    @Test func noReportWithoutTheSummaryLine() {
        #expect(GuestDiskSpace.Report.parse("") == nil)
        #expect(GuestDiskSpace.Report.parse("AGENT_S_DISK root=12") == nil)
        #expect(GuestDiskSpace.Report.parse("sudo: a password is required") == nil)
    }

    @Test func staysQuietWithEnoughRoom() {
        let report = GuestDiskSpace.Report(rootMiB: 14_000, tmpMiB: 900)
        #expect(!report.isLow)
        #expect(report.message == nil)
    }

    @Test func warnsWhenLowButStillStartsTheTurn() throws {
        let report = GuestDiskSpace.Report(rootMiB: 2048, tmpMiB: 900,
                                           largest: [.init(path: "work/lp", mib: 1400)])
        #expect(report.isLow && !report.isCritical)
        let message = try #require(report.message)
        #expect(message.contains("2.0 GB free"))
        #expect(message.contains("~/work/lp (1.4 GB)"))
        #expect(!message.contains("wasn’t started"))
    }

    @Test func blocksTheTurnWhenAlmostFull() throws {
        let disk = try #require(GuestDiskSpace.Report(rootMiB: 0, tmpMiB: 900).message)
        #expect(disk.contains("out of disk space (0 MB free)"))
        #expect(disk.contains("wasn’t started"))
        let tmp = try #require(GuestDiskSpace.Report(rootMiB: 14_000, tmpMiB: 4).message)
        #expect(tmp.contains("temporary folder is full"))
        #expect(tmp.contains("off and back on"))
    }

    @Test func installsTheScriptAndItsTimer() {
        let install = GuestTools.installScriptsCommand
        #expect(install.contains("sudo systemctl enable --now agent-s-free-space.timer"))
        #expect(GuestDiskSpace.ensureCommand.hasPrefix("sudo -n /usr/bin/timeout"))
        #expect(GuestDiskSpace.ensureCommand.hasSuffix("free-space ensure 3072 128"))
    }

    @Test func scriptIsValidBash() throws {
        let file = FileManager.default.temporaryDirectory.appendingPathComponent("free-space-\(UUID().uuidString)")
        try GuestDiskSpace.script.write(to: file, atomically: true, encoding: .utf8)
        defer { try? FileManager.default.removeItem(at: file) }
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/bin/bash")
        process.arguments = ["-n", file.path]
        try process.run()
        process.waitUntilExit()
        #expect(process.terminationStatus == 0)
        #expect(GuestDiskSpace.script.contains("user_home=/home/sai"))
    }

    @Test(arguments: [
        "dsh: ENOSPC: no space left on device, write",
        "/bin/bash: line 1: printf: write error: No space left on device",
    ])
    func recognizesAFullDisk(diagnostic: String) {
        #expect(SandboxTurnFailure.isOutOfDisk(diagnostic))
    }

    @Test func ignoresOtherFailures() {
        #expect(!SandboxTurnFailure.isOutOfDisk("ssh: connection reset"))
    }
}
