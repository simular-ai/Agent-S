import Foundation
import Security

/// One API key in the login Keychain, under a name a person recognizes when macOS asks
/// ("Agent S · Sai API key"). Keys saved by earlier builds under their old names move over.
/// Each key is read from the Keychain once per launch and then kept in memory, so macOS asks
/// at most once per launch rather than on every request.
struct KeychainKey {
    let name: String
    let legacyService: String?

    init(name: String, legacyService: String? = nil) {
        if AppIdentity.isDevelopment {
            let prefix = "Agent S · "
            let label = name.hasPrefix(prefix) ? String(name.dropFirst(prefix.count)) : name
            self.name = "\(AppIdentity.displayName) · \(label)"
            self.legacyService = nil
        } else {
            self.name = name
            self.legacyService = legacyService
        }
    }

    /// What this launch already read: a key, or nil for "there is none".
    private static var cache: [String: String?] = [:]
    private static let lock = NSLock()

    func read() -> String? {
        Self.lock.lock()
        defer { Self.lock.unlock() }
        if let cached = Self.cache[name] { return cached }
        var value = Self.read(service: name)
        if value == nil, let legacyService, let old = Self.read(service: legacyService) {
            if Self.store(name, old) { Self.delete(service: legacyService) }
            value = old
        }
        Self.cache[name] = .some(value)
        return value
    }

    /// Whether a key is saved, without reading it: asking only for the item's attributes doesn't
    /// need the secret, so macOS doesn't ask. The secret is read when a request needs it.
    var exists: Bool {
        Self.lock.lock()
        defer { Self.lock.unlock() }
        if let cached = Self.cache[name] { return cached != nil }
        return Self.exists(service: name) || legacyService.map { Self.exists(service: $0) } == true
    }

    private static func exists(service: String) -> Bool {
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword, kSecAttrService as String: service,
            kSecReturnAttributes as String: true, kSecMatchLimit as String: kSecMatchLimitOne,
            kSecUseAuthenticationUI as String: kSecUseAuthenticationUISkip,
        ]
        var result: AnyObject?
        return SecItemCopyMatching(query as CFDictionary, &result) == errSecSuccess
    }

    @discardableResult
    func save(_ key: String) -> Bool {
        Self.lock.lock()
        defer { Self.lock.unlock() }
        let saved = Self.store(name, key)
        if saved { Self.cache[name] = .some(key) }
        return saved
    }

    private static func store(_ name: String, _ key: String) -> Bool {
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword,
            kSecAttrService as String: name,
            kSecAttrAccount as String: "api-key",
        ]
        let value = Data(key.utf8)
        let status = SecItemUpdate(query as CFDictionary, [kSecValueData as String: value] as CFDictionary)
        guard status == errSecItemNotFound else { return status == errSecSuccess }
        var item = query
        item[kSecAttrLabel as String] = name
        item[kSecValueData as String] = value
        item[kSecAttrAccessible as String] = kSecAttrAccessibleWhenUnlockedThisDeviceOnly
        return SecItemAdd(item as CFDictionary, nil) == errSecSuccess
    }

    @discardableResult
    func delete() -> Bool {
        Self.lock.lock()
        defer { Self.lock.unlock() }
        let current = Self.remove(service: name)
        let legacy = legacyService.map { Self.remove(service: $0) } ?? errSecItemNotFound
        let finished = [current, legacy].allSatisfy { $0 == errSecSuccess || $0 == errSecItemNotFound }
        if finished { Self.cache[name] = .some(nil) }
        return finished
    }

    private static func read(service: String) -> String? {
        let query: [String: Any] = [
            kSecClass as String: kSecClassGenericPassword, kSecAttrService as String: service,
            kSecReturnData as String: true, kSecMatchLimit as String: kSecMatchLimitOne,
        ]
        var result: AnyObject?
        guard SecItemCopyMatching(query as CFDictionary, &result) == errSecSuccess, let data = result as? Data else { return nil }
        return String(data: data, encoding: .utf8)
    }

    @discardableResult
    private static func delete(service: String) -> Bool {
        remove(service: service) == errSecSuccess
    }

    private static func remove(service: String) -> OSStatus {
        SecItemDelete([kSecClass as String: kSecClassGenericPassword, kSecAttrService as String: service] as CFDictionary)
    }
}
