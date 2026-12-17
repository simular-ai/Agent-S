import AppKit
import Virtualization

@MainActor
final class MacOSVM: NSObject, ObservableObject, VZVirtualMachineDelegate {
    enum DownloadProgress: Equatable {
        case waitingForResponse
        case percent(Int)
    }

    @Published private(set) var activity: String?
    @Published private(set) var downloadProgress: DownloadProgress?
    @Published private(set) var error: String?
    @Published private(set) var isRunning = false

    private let storage: URL
    private var machine: VZVirtualMachine?
    private var diskOwner: GuestDiskLock?
    private var window: NSWindow?
    private var operation: Task<Void, Never>?
    private var installProgress: Progress?
    private var downloadTask: URLSessionDownloadTask?

    private var guest: URL { storage.appendingPathComponent("Guest", isDirectory: true) }
    var isInstalled: Bool { FileManager.default.fileExists(atPath: guest.path) }

    var supportsSetup: Bool {
        #if arch(arm64)
        if #available(macOS 27, *) { return VZVirtualMachine.isSupported }
        #endif
        return false
    }

    init(storage: URL = URL.applicationSupportDirectory
        .appendingPathComponent(AppIdentity.displayName, isDirectory: true)
        .appendingPathComponent("macOS VM", isDirectory: true)
        .appendingPathComponent("Virtualization", isDirectory: true)) {
        self.storage = storage
    }

    /// Selecting macOS Sandbox starts setup. Closing the sheet leaves setup running.
    func open() {
        if isRunning {
            window?.makeKeyAndOrderFront(nil)
            return
        }
        #if arch(arm64)
        guard #available(macOS 27, *), supportsSetup, operation == nil else { return }
        error = nil
        activity = isInstalled ? "Starting macOS…" : "Finding a compatible macOS installer…"
        operation = Task {
            defer {
                activity = nil
                operation = nil
            }
            do {
                try await installAndBoot()
            } catch {
                if !Task.isCancelled { self.error = error.localizedDescription }
            }
        }
        #endif
    }

    func cancelSetup() {
        guard let operation else { return }
        operation.cancel()
        downloadTask?.cancel()
        installProgress?.cancel()
        activity = "Cancelling setup…"
    }

    func prepareToQuit() async -> Bool {
        if let operation {
            if !isInstalled { cancelSetup() }
            await operation.value
        }
        guard let vm = machine else { return true }
        do {
            try vm.requestStop()
            let clock = ContinuousClock()
            let deadline = clock.now.advanced(by: .seconds(15))
            while machine === vm && clock.now < deadline {
                try await Task.sleep(for: .milliseconds(100))
            }
            if machine == nil { return true }
        } catch {
            self.error = error.localizedDescription
        }
        let alert = NSAlert()
        alert.messageText = "Shut down the macOS VM before quitting"
        alert.informativeText = "Open the VM and choose Shut Down from its Apple menu."
        alert.addButton(withTitle: "Open macOS VM")
        alert.runModal()
        open()
        return false
    }

    nonisolated func guestDidStop(_ virtualMachine: VZVirtualMachine) {
        Task { @MainActor in didStop(virtualMachine) }
    }

    nonisolated func virtualMachine(_ virtualMachine: VZVirtualMachine, didStopWithError error: Error) {
        Task { @MainActor in
            guard machine === virtualMachine else { return }
            didStop(virtualMachine)
            self.error = error.localizedDescription
        }
    }

    private func didStop(_ vm: VZVirtualMachine) {
        guard machine === vm else { return }
        isRunning = false
        window?.close()
        window = nil
        machine = nil
        diskOwner = nil
    }

    /// Publish the guest only after the restore succeeds. A retry starts with a clean disk.
    func installGuest(prepare: (URL) async throws -> Void) async throws {
        let files = FileManager.default
        let staging = storage.appendingPathComponent("Installing", isDirectory: true)
        if files.fileExists(atPath: staging.path) { try files.removeItem(at: staging) }
        try files.createDirectory(at: staging, withIntermediateDirectories: false,
                                  attributes: [.posixPermissions: 0o700])
        defer { try? files.removeItem(at: staging) }

        try await prepare(staging)
        try Task.checkCancellation()
        try files.moveItem(at: staging, to: guest)
    }

    #if arch(arm64)
    @available(macOS 27, *)
    private func installAndBoot() async throws {
        let files = FileManager.default
        try files.createDirectory(at: storage, withIntermediateDirectories: true,
                                  attributes: [.posixPermissions: 0o700])
        let owner = try GuestDiskLock(url: storage.appendingPathComponent("disk.lock"))
        defer { withExtendedLifetime(owner) {} }
        if !isInstalled {
            try await installGuest(prepare: restoreGuest)
        }
        try Task.checkCancellation()
        activity = "Starting macOS…"

        let settings = try JSONDecoder().decode(GuestSettings.self, from: Data(contentsOf: guest.appendingPathComponent("settings.json")))
        let vm = VZVirtualMachine(configuration: try settings.configuration(in: guest))
        let provisioning = try Self.provisioningOptions(passwordFile: guest.appendingPathComponent("password"))
        let options = VZMacOSVirtualMachineStartOptions()
        // macOS applies provisioning only on the first boot after restore.
        try options.setGuestProvisioning(provisioning)

        vm.delegate = self
        machine = vm
        diskOwner = owner
        do {
            try await vm.start(options: options)
        } catch {
            didStop(vm)
            throw error
        }
        guard machine === vm else { return }
        let view = VZVirtualMachineView(frame: NSRect(x: 0, y: 0, width: 1024, height: 640))
        view.virtualMachine = vm
        view.automaticallyReconfiguresDisplay = true
        let window = NSWindow(contentRect: view.frame, styleMask: [.titled, .closable, .miniaturizable, .resizable],
                              backing: .buffered, defer: false)
        window.isReleasedWhenClosed = false
        window.title = "macOS VM"
        window.contentView = view
        window.center()
        self.window = window
        isRunning = true
        window.makeKeyAndOrderFront(nil)
    }

    @available(macOS 27, *)
    static func provisioningOptions(passwordFile: URL) throws -> VZMacGuestProvisioningOptions {
        let options = VZMacGuestProvisioningOptions()
        options.fullName = "Agent S"
        options.username = "agent"
        options.logsInAutomatically = true

        let files = FileManager.default
        if files.fileExists(atPath: passwordFile.path) {
            options.password = try String(contentsOf: passwordFile, encoding: .utf8)
            if (try? options.validate()) != nil { return options }
        }

        // Alternate character classes to avoid adjacent repeats and sequences.
        let alphabets = ["ABCDEFGHIJKLMNOPQRSTUVWXYZ", "abcdefghijklmnopqrstuvwxyz", "0123456789", "!@#$%^&*?"]
        for _ in 0..<16 {
            options.password = String((0..<6).flatMap { _ in alphabets.compactMap { $0.randomElement() } })
            if (try? options.validate()) != nil { break }
        }
        try options.validate()
        try options.password.write(to: passwordFile, atomically: true, encoding: .utf8)
        try files.setAttributes([.posixPermissions: 0o600], ofItemAtPath: passwordFile.path)
        return options
    }

    @available(macOS 27, *)
    private func restoreGuest(in staging: URL) async throws {
        let files = FileManager.default
        let image = try await VZMacOSRestoreImage.latestSupported
        guard image.operatingSystemVersion.majorVersion >= 27,
              let requirements = image.mostFeaturefulSupportedConfiguration else {
            throw Failure.incompatibleImage
        }
        try Task.checkCancellation()
        let restoreImage = staging.appendingPathComponent("macOS.ipsw")
        try await downloadInstaller(from: image.url, to: restoreImage)
        try Task.checkCancellation()

        let model = requirements.hardwareModel
        let settings = GuestSettings(hardwareModel: model.dataRepresentation,
                                     machineIdentifier: VZMacMachineIdentifier().dataRepresentation,
                                     macAddress: VZMACAddress.randomLocallyAdministered().string,
                                     cpus: max(2, requirements.minimumSupportedCPUCount),
                                     memory: max(4 * 1024 * 1024 * 1024, requirements.minimumSupportedMemorySize))
        try JSONEncoder().encode(settings).write(to: staging.appendingPathComponent("settings.json"))
        _ = try VZMacAuxiliaryStorage(creatingStorageAt: staging.appendingPathComponent("auxiliary"),
                                      hardwareModel: model)
        let disk = staging.appendingPathComponent("disk.img")
        guard files.createFile(atPath: disk.path, contents: nil) else { throw Failure.disk }
        let handle = try FileHandle(forWritingTo: disk)
        defer { try? handle.close() }
        try handle.truncate(atOffset: 50_000_000_000)

        activity = "Installing macOS…"
        let vm = VZVirtualMachine(configuration: try settings.configuration(in: staging))
        let installer = VZMacOSInstaller(virtualMachine: vm, restoringFromImageAt: restoreImage)
        installProgress = installer.progress
        defer { installProgress = nil }
        try await installer.install()
        try files.removeItem(at: restoreImage)
    }

    private func downloadInstaller(from source: URL, to destination: URL) async throws {
        activity = "Downloading macOS from Apple…"
        downloadProgress = .waitingForResponse
        let updates = Task {
            while !Task.isCancelled {
                do { try await Task.sleep(for: .milliseconds(250)) }
                catch { return }
                guard let downloadTask, downloadTask.countOfBytesExpectedToReceive > 0 else { continue }
                let received = Double(downloadTask.countOfBytesReceived)
                let expected = Double(downloadTask.countOfBytesExpectedToReceive)
                let progress = DownloadProgress.percent(Int(min(1, received / expected) * 100))
                if downloadProgress != progress { downloadProgress = progress }
            }
        }
        defer {
            updates.cancel()
            downloadTask = nil
            downloadProgress = nil
        }

        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            let task = URLSession.shared.downloadTask(with: source) { temporaryFile, response, error in
                continuation.resume(with: Result {
                    if let error { throw error }
                    guard let temporaryFile, let http = response as? HTTPURLResponse, http.statusCode == 200 else {
                        throw Failure.download
                    }
                    // URLSession removes its temporary file when this callback returns.
                    try FileManager.default.moveItem(at: temporaryFile, to: destination)
                })
            }
            downloadTask = task
            task.resume()
        }
    }

    private struct GuestSettings: Codable {
        let hardwareModel: Data
        let machineIdentifier: Data
        let macAddress: String
        let cpus: Int
        let memory: UInt64

        func configuration(in folder: URL) throws -> VZVirtualMachineConfiguration {
            guard let model = VZMacHardwareModel(dataRepresentation: hardwareModel),
                  let identifier = VZMacMachineIdentifier(dataRepresentation: machineIdentifier),
                  let address = VZMACAddress(string: macAddress) else { throw Failure.invalidSettings }
            let platform = VZMacPlatformConfiguration()
            platform.hardwareModel = model
            platform.machineIdentifier = identifier
            platform.auxiliaryStorage = VZMacAuxiliaryStorage(contentsOf: folder.appendingPathComponent("auxiliary"))

            let graphics = VZMacGraphicsDeviceConfiguration()
            graphics.displays = [VZMacGraphicsDisplayConfiguration(widthInPixels: 1440, heightInPixels: 900, pixelsPerInch: 110)]
            let network = VZVirtioNetworkDeviceConfiguration()
            network.macAddress = address
            network.attachment = VZNATNetworkDeviceAttachment()
            let disk = try VZDiskImageStorageDeviceAttachment(url: folder.appendingPathComponent("disk.img"), readOnly: false)

            let config = VZVirtualMachineConfiguration()
            config.platform = platform
            config.bootLoader = VZMacOSBootLoader()
            config.cpuCount = cpus
            config.memorySize = memory
            config.graphicsDevices = [graphics]
            config.keyboards = [VZUSBKeyboardConfiguration()]
            config.pointingDevices = [VZMacTrackpadConfiguration()]
            config.networkDevices = [network]
            config.storageDevices = [VZVirtioBlockDeviceConfiguration(attachment: disk)]
            try config.validate()
            return config
        }
    }

    private enum Failure: LocalizedError {
        case incompatibleImage, download, disk, invalidSettings

        var errorDescription: String? {
            switch self {
            case .incompatibleImage: "Apple did not offer a compatible macOS 27 or later restore image."
            case .download: "Couldn’t download macOS from Apple."
            case .disk: "Couldn’t create the macOS VM disk."
            case .invalidSettings: "Couldn’t read the macOS VM settings."
            }
        }
    }
    #endif
}
