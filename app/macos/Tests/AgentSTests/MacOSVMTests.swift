import Foundation
import Testing
import Virtualization
@testable import AgentS

@MainActor
struct MacOSVMTests {
    #if arch(arm64)
    @Test func replacesAnInvalidGuestPasswordAndKeepsTheValidatedPassword() throws {
        guard #available(macOS 27, *) else { return }
        let files = FileManager.default
        let folder = files.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try files.createDirectory(at: folder, withIntermediateDirectories: false)
        defer { try? files.removeItem(at: folder) }
        let passwordFile = folder.appendingPathComponent("password")
        // Virtualization caps password size at 511 bytes. Composition rules vary by host.
        let oversizedPassword = String(repeating: "Aa1!", count: 256)
        try oversizedPassword.write(to: passwordFile, atomically: true, encoding: .utf8)

        let options = try MacOSVM.provisioningOptions(passwordFile: passwordFile)
        try options.validate()
        #expect(options.password != oversizedPassword)
        #expect(try String(contentsOf: passwordFile, encoding: .utf8) == options.password)
        #expect(options.logsInAutomatically)
        #expect(try MacOSVM.provisioningOptions(passwordFile: passwordFile).password == options.password)
    }
    #endif

    @Test func failedRestoreLeavesNoGuestAndRetryPublishesTheNewDisk() async throws {
        let files = FileManager.default
        let storage = files.temporaryDirectory.appendingPathComponent(UUID().uuidString, isDirectory: true)
        try files.createDirectory(at: storage, withIntermediateDirectories: false)
        defer { try? files.removeItem(at: storage) }
        let vm = MacOSVM(storage: storage)
        let diskName = "disk.img"

        await #expect(throws: CancellationError.self) {
            try await vm.installGuest { staging in
                try Data("partial disk".utf8).write(to: staging.appendingPathComponent(diskName))
                #expect(!vm.isInstalled)
                throw CancellationError()
            }
        }
        #expect(!vm.isInstalled)
        #expect(!files.fileExists(atPath: storage.appendingPathComponent("Installing").path))

        let completeDisk = Data("complete disk".utf8)
        try await vm.installGuest { staging in
            let disk = staging.appendingPathComponent(diskName)
            #expect(!files.fileExists(atPath: disk.path))
            try completeDisk.write(to: disk)
            #expect(!vm.isInstalled)
        }
        #expect(vm.isInstalled)
        let disk = storage.appendingPathComponent("Guest").appendingPathComponent(diskName)
        #expect(try Data(contentsOf: disk) == completeDisk)
    }
}
