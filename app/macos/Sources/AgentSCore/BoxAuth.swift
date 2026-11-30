import Foundation

public struct BoxCredential: Codable, Sendable {
    public let connectionID: UUID
    public let clientID: String
    public let tokenEndpoint: URL
    public let accessToken: String
    public let refreshToken: String?
    public let expiresAt: Date?

    public init(connectionID: UUID = UUID(), clientID: String, tokenEndpoint: URL, accessToken: String,
                refreshToken: String?, expiresAt: Date?) {
        self.connectionID = connectionID
        self.clientID = clientID
        self.tokenEndpoint = tokenEndpoint
        self.accessToken = accessToken
        self.refreshToken = refreshToken
        self.expiresAt = expiresAt
    }

    public func isFresh(at date: Date) -> Bool {
        expiresAt.map { $0.timeIntervalSince(date) > 60 } ?? true
    }
}

public struct BoxAccess: Sendable {
    public let identity: String
    public let token: String

    public init(identity: String, token: String) {
        self.identity = identity
        self.token = token
    }
}

/// Serializes credential writes and lets overlapping callers share one refresh, including its
/// persistence. A disconnect or new sign-in invalidates any outstanding refresh.
public actor BoxAuth {
    public enum RefreshResult: Sendable {
        case renewed(BoxCredential)
        case reconnect
        case unavailable
    }

    private var pendingRefresh: Task<Void, Never>?
    private var refreshID: UUID?
    private let load: @Sendable () -> BoxCredential?
    private let store: @Sendable (BoxCredential?) -> Bool
    private let legacy: @Sendable () -> String?
    private let refresh: @Sendable (BoxCredential) async -> RefreshResult
    private let onReconnect: @Sendable () -> Void

    public init(load: @escaping @Sendable () -> BoxCredential?,
                store: @escaping @Sendable (BoxCredential?) -> Bool,
                legacy: @escaping @Sendable () -> String?,
                refresh: @escaping @Sendable (BoxCredential) async -> RefreshResult,
                onReconnect: @escaping @Sendable () -> Void) {
        self.load = load
        self.store = store
        self.legacy = legacy
        self.refresh = refresh
        self.onReconnect = onReconnect
    }

    public func replace(with credential: BoxCredential?) -> Bool {
        guard !Task.isCancelled, store(credential) else { return false }
        pendingRefresh?.cancel()
        pendingRefresh = nil
        refreshID = nil
        return true
    }

    public func access(at date: Date = .now) async -> BoxAccess? {
        if let credential = load() {
            if credential.isFresh(at: date) { return Self.access(credential) }
            if credential.refreshToken != nil {
                await refreshCredential(credential)
                if let current = load(), current.isFresh(at: date) { return Self.access(current) }
                // Keep using the access token until its actual expiry if the network is down.
                if let current = load(), let expiry = current.expiresAt, expiry > date {
                    return Self.access(current)
                }
            } else if let expiry = credential.expiresAt, expiry > date {
                return Self.access(credential)
            } else {
                if store(nil) { onReconnect() }
            }
        }
        return legacy().map { BoxAccess(identity: $0, token: $0) }
    }

    private func refreshCredential(_ credential: BoxCredential) async {
        if let pendingRefresh {
            await pendingRefresh.value
            return
        }
        let id = UUID()
        refreshID = id
        let pending = Task {
            let result = await refresh(credential)
            guard refreshID == id else { return }
            defer {
                pendingRefresh = nil
                refreshID = nil
            }
            switch result {
            case .renewed(let updated):
                _ = store(updated)
            case .reconnect:
                if store(nil) { onReconnect() }
            case .unavailable:
                break
            }
        }
        pendingRefresh = pending
        await pending.value
    }

    private static func access(_ credential: BoxCredential) -> BoxAccess {
        BoxAccess(identity: credential.connectionID.uuidString, token: credential.accessToken)
    }
}
