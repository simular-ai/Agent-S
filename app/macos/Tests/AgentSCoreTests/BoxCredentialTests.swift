import AgentSCore
import Foundation
import Testing

struct BoxCredentialTests {
    private let now = Date(timeIntervalSince1970: 1000)

    @Test func freshOAuthWinsAndLegacyStillWorks() async {
        let disk = Memory(credential(expiresIn: 61), legacy: "cb_legacy")
        let auth = authorize(disk) { _ in
            Issue.record("A fresh credential should not refresh")
            return .unavailable
        }
        #expect(await auth.access(at: now)?.token == "old")
        #expect(await auth.replace(with: nil))
        #expect(await auth.access(at: now)?.token == "cb_legacy")
        #expect(await authorize(Memory(nil, legacy: nil)) { _ in .unavailable }.access(at: now) == nil)
    }

    @Test func refreshWithinExpirySkewIsSharedByTenCallers() async {
        let previous = credential(expiresIn: 60)
        let disk = Memory(previous, legacy: "cb_legacy")
        let renewed = credential(expiresIn: 3600, token: "new", connectionID: previous.connectionID)
        let auth = authorize(disk) { _ in
            disk.lock.withLock { disk.refreshes += 1 }
            try? await Task.sleep(for: .milliseconds(30))
            return .renewed(renewed)
        }
        await withTaskGroup(of: BoxAccess?.self) { group in
            for _ in 0..<10 { group.addTask { await auth.access(at: now) } }
            for await access in group {
                #expect(access?.token == "new")
                #expect(access?.identity == previous.connectionID.uuidString)
            }
        }
        #expect(disk.lock.withLock { disk.refreshes } == 1)
    }

    @Test func revocationClearsCredentialPromptsOnceAndFallsBack() async {
        let disk = Memory(credential(expiresIn: -1), legacy: "cb_legacy")
        let auth = authorize(disk) { _ in .reconnect }
        #expect(await auth.access(at: now)?.token == "cb_legacy")
        #expect(await auth.access(at: now)?.token == "cb_legacy")
        #expect(disk.lock.withLock { disk.credential } == nil)
        #expect(disk.lock.withLock { disk.reconnects } == 1)
    }

    @Test func outageKeepsCredentialForRetry() async {
        let disk = Memory(credential(expiresIn: 15), legacy: nil)
        let auth = authorize(disk) { _ in .unavailable }
        #expect(await auth.access(at: now)?.token == "old")
        #expect(await auth.access(at: now.addingTimeInterval(16)) == nil)
        #expect(disk.lock.withLock { disk.credential } != nil)
        #expect(disk.lock.withLock { disk.reconnects } == 0)
    }

    private func credential(expiresIn seconds: TimeInterval, token: String = "old",
                            connectionID: UUID = UUID()) -> BoxCredential {
        BoxCredential(connectionID: connectionID, clientID: "client", tokenEndpoint: AgentEndpoint.boxDefault,
                      accessToken: token, refreshToken: "refresh", expiresAt: now.addingTimeInterval(seconds))
    }

    private func authorize(_ disk: Memory,
                           refresh: @escaping @Sendable (BoxCredential) async -> BoxAuth.RefreshResult) -> BoxAuth {
        BoxAuth(load: { disk.lock.withLock { disk.credential } },
                store: { value in
                    disk.lock.withLock { disk.credential = value }
                    return true
                },
                legacy: { disk.legacy }, refresh: refresh,
                onReconnect: { disk.lock.withLock { disk.reconnects += 1 } })
    }

    private final class Memory: @unchecked Sendable {
        let lock = NSLock()
        let legacy: String?
        var credential: BoxCredential?
        var refreshes = 0
        var reconnects = 0

        init(_ credential: BoxCredential?, legacy: String?) {
            self.credential = credential
            self.legacy = legacy
        }
    }
}
