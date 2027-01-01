import AgentSCore
import Combine
import Foundation

@MainActor
final class GmailContext: ObservableObject {
    private static let accountKey = "gmailContext.account"
    @Published private(set) var account = UserDefaults.standard.string(forKey: GmailContext.accountKey)
    @Published private(set) var entries: [GmailInbox.Entry] = []
    @Published private(set) var lastSync: Date?
    @Published private(set) var isBusy = false
    @Published private(set) var error: String?
    private var refresh: Task<Void, Never>?

    func start() {
        guard refresh == nil, account != nil else { return }
        refresh = Task { [weak self] in
            if self?.lastSync == nil { await self?.sync() }
            while !Task.isCancelled {
                do { try await Task.sleep(for: .seconds(300)) } catch { return }
                guard let self else { return }
                await self.sync()
            }
        }
    }

    func connect(_ input: String) async {
        guard account == nil, !isBusy, let address = GmailInbox.accountAddress(input) else { return }
        await sync(account: address)
        guard lastSync != nil else { return }
        account = address
        UserDefaults.standard.set(address, forKey: Self.accountKey)
        start()
    }

    func authorize(_ input: String, client: URL?) async {
        guard account == nil, !isBusy, let address = GmailInbox.accountAddress(input),
              !address.hasPrefix("-") else { return }
        isBusy = true
        error = nil
        do {
            try await Task.detached(priority: .userInitiated) {
                if let client {
                    try GmailCLI.setup(["auth", "credentials", "set", client.path])
                }
                try GmailCLI.setup(GmailCLI.authorizationArguments(address))
            }.value
        } catch {
            self.error = (error as? GmailCLI.Failure) == .missing
                ? GmailCLI.Failure.missing.message
                : "Google sign-in didn’t finish. Check your Desktop OAuth file and Gmail API access, then try again."
            isBusy = false
            return
        }
        isBusy = false
        await connect(address)
    }

    func disconnect() {
        guard !isBusy else { return }
        refresh?.cancel()
        refresh = nil
        UserDefaults.standard.removeObject(forKey: Self.accountKey)
        account = nil
        entries = []
        lastSync = nil
        error = nil
    }

    func sync() async {
        guard let account else { return }
        await sync(account: account)
    }

    private func sync(account: String) async {
        guard !isBusy else { return }
        isBusy = true
        error = nil
        defer { isBusy = false }
        do {
            entries = try await Task.detached(priority: .utility) { try GmailCLI.fetch(account: account) }.value
            lastSync = .now
        } catch {
            self.error = (error as? GmailCLI.Failure)?.message ?? "Couldn’t read Gmail sync results. Check that gog is up to date."
        }
    }
}

enum GmailCLI {
    enum Failure: Error {
        case missing, failed, oversized

        var message: String {
            switch self {
            case .missing: "Install gogcli with Homebrew to sync Gmail."
            case .failed: "Gmail sync failed. Check the gog OAuth client and your account’s read-only authorization, then try again."
            case .oversized: "Gmail returned too much data. Open the messages in Gmail."
            }
        }
    }

    static func authorizationArguments(_ address: String) -> [String] {
        ["auth", "add", address, "--services", "gmail", "--gmail-scope", "readonly",
         "--no-include-granted-scopes", "--timeout=3m"]
    }

    static func setup(_ arguments: [String]) throws {
        let paths = ["/opt/homebrew/bin/gog", "/usr/local/bin/gog"]
        guard let path = paths.first(where: FileManager.default.isExecutableFile(atPath:)) else { throw Failure.missing }
        let process = Process()
        process.executableURL = URL(fileURLWithPath: path)
        process.arguments = arguments
        process.environment = ProcessInfo.processInfo.environment.filter { !$0.key.hasPrefix("GOG_") }
        process.standardInput = FileHandle.nullDevice
        process.standardOutput = FileHandle.nullDevice
        process.standardError = FileHandle.nullDevice
        try process.run()
        let timeout = DispatchWorkItem { if process.isRunning { process.terminate() } }
        DispatchQueue.global().asyncAfter(deadline: .now() + 195, execute: timeout)
        defer { timeout.cancel() }
        process.waitUntilExit()
        guard process.terminationStatus == 0 else { throw Failure.failed }
    }

    static func fetch(account: String) throws -> [GmailInbox.Entry] {
        let paths = ["/opt/homebrew/bin/gog", "/usr/local/bin/gog"]
        guard let path = paths.first(where: FileManager.default.isExecutableFile(atPath:)) else { throw Failure.missing }

        let process = Process()
        process.executableURL = URL(fileURLWithPath: path)
        process.arguments = ["--account=\(account)", "--readonly", "--gmail-no-send", "--no-input", "--json",
                             "gmail", "messages", "search", "in:inbox {is:unread is:starred} newer_than:30d -in:sent",
                             "--max", String(GmailInbox.resultLimit), "--include-body", "--body-format", "text"]
        process.environment = ProcessInfo.processInfo.environment.filter { !$0.key.hasPrefix("GOG_") }
        process.standardInput = FileHandle.nullDevice
        process.standardError = FileHandle.nullDevice
        let output = Pipe()
        process.standardOutput = output
        do { try process.run() } catch { throw Failure.failed }

        let timeout = DispatchWorkItem { if process.isRunning { process.terminate() } }
        DispatchQueue.global(qos: .utility).asyncAfter(deadline: .now() + 45, execute: timeout)
        defer { timeout.cancel() }
        let reader = output.fileHandleForReading
        var data = Data()
        let limit = 16 * 1024 * 1024
        while let chunk = try reader.read(upToCount: 64 * 1024), !chunk.isEmpty {
            if data.count + chunk.count > limit {
                if process.isRunning { process.terminate() }
                throw Failure.oversized
            }
            data.append(chunk)
        }
        process.waitUntilExit()
        guard process.terminationStatus == 0 else { throw Failure.failed }
        return try GmailInbox.entries(from: data, account: account)
    }
}
