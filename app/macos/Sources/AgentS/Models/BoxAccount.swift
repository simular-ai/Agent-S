import Foundation
import AgentSCore

/// Box credentials are stored in Keychain and scoped to their server.
enum BoxAccount {
    private static let productionKey = KeychainKey(name: "Agent S · Simular Box key", legacyService: "ai.simular.saige.box")

    private static let account = KeychainKey(name: "Agent S · Simular Box account")
    static let reconnectNeeded = Notification.Name("BoxReconnectNeeded")

    private static let authorization = BoxAuth(load: { credential }, store: { credential in
        guard let credential else { return account.delete() }
        guard let data = try? JSONEncoder().encode(credential) else { return false }
        return account.save(String(decoding: data, as: UTF8.self))
    }, legacy: { productionKey.read() }, refresh: { await BoxOAuth.refresh($0) }, onReconnect: {
        NotificationCenter.default.post(name: reconnectNeeded, object: nil)
    })

    private static var credential: BoxCredential? {
        account.read().flatMap { try? JSONDecoder().decode(BoxCredential.self, from: Data($0.utf8)) }
    }

    static var hasAccount: Bool { account.exists }
    static var hasLegacyKey: Bool { productionKey.exists }

    static func save(credential: BoxCredential) async -> Bool {
        await authorization.replace(with: credential)
    }

    static func disconnect() async -> Bool {
        await authorization.replace(with: nil)
    }

    private static func keychain(for endpoint: URL?) -> KeychainKey {
        guard let endpoint else { return productionKey }
        return KeychainKey(name: "Agent S · Simular Box key (\(endpoint.absoluteString))")
    }

    static var hasKey: Bool { hasKey(for: nil) }

    static func hasKey(for endpoint: URL?) -> Bool {
        (endpoint == nil && hasAccount) || keychain(for: endpoint).exists
    }

    static func identity(for endpoint: URL?) -> String? {
        if endpoint == nil, let credential { return credential.connectionID.uuidString }
        return keychain(for: endpoint).read()
    }

    static func access(for endpoint: URL?) async -> BoxAccess? {
        if endpoint == nil { return await authorization.access() }
        return keychain(for: endpoint).read().map { BoxAccess(identity: $0, token: $0) }
    }

    static let connectionRequired = Failure(message: "Connect Simular Box to continue.")

    static func save(key: String, for endpoint: URL? = nil) -> Bool { keychain(for: endpoint).save(key) }

    @discardableResult
    static func delete(for endpoint: URL? = nil) -> Bool { keychain(for: endpoint).delete() }

    @MainActor static var installedHarnesses: [Harness] {
        [claude == nil ? nil : .claudeCode, CodexAccount.executable == nil ? nil : .codex,
         DeepSeekTurn.isAvailable ? .deepSeek : nil].compactMap { $0 }
    }

    /// Claude Code, as installed on this Mac (the app runs it for box agents).
    static var claude: URL? {
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        return ["\(home)/.local/bin/claude", "/opt/homebrew/bin/claude", "/usr/local/bin/claude", "\(home)/.claude/local/claude"]
            .map(URL.init(fileURLWithPath:))
            .first { FileManager.default.isExecutableFile(atPath: $0.path) }
    }
}

/// A few calls to box's MCP server from the app itself (with the user's key), for things the app
/// shows rather than the agent does, like the box's live screen.
extension BoxAccount {
    struct Failure: LocalizedError {
        let message: String
        var errorDescription: String? { message }
    }

    struct Computer: Equatable {
        let name: String
        let state: String?
        let url: URL?
        let creditsRemaining: Int?

        var status: String? {
            guard let state else { return nil }
            if Self.sleepingStates.contains(state) { return "Asleep" }
            if state == "running" || state == "awake" { return "Running" }
            return state.capitalized
        }

        static let sleepingStates = ["hibernated", "hibernating", "stopped", "sleeping", "asleep", "suspended"]
    }

    static func defaultComputer() async throws -> Computer? {
        let status = try await callTool("box_status", arguments: [:])
        let name = (status["name"] ?? status["box_name"]) as? String
        let state = (status["state"] as? String)?.lowercased()
        let url = viewURL(from: status)
        guard name?.isEmpty == false || url != nil ||
              state.map({ Computer.sleepingStates.contains($0) || ["running", "awake", "starting"].contains($0) }) == true
        else { return nil }
        let credits = status["credits_remaining"] as? Int
        return Computer(name: name.flatMap { $0.isEmpty ? nil : $0 } ?? "Simular Box", state: state,
                        url: url, creditsRemaining: credits)
    }

    /// The page that shows the box's screen, signed in with the user's account.
    static func viewURL(box: String?, endpoint: URL? = nil) async throws -> URL? {
        var arguments: [String: Any] = [:]
        if let box, !box.isEmpty { arguments["box"] = box }
        let status = try await callTool("box_status", arguments: arguments, endpoint: endpoint)
        return viewURL(from: status, endpoint: endpoint)
    }

    static func viewURL(from status: [String: Any], endpoint: URL? = nil) -> URL? {
        guard let link = status["view_url"] as? String, let url = URL(string: link),
              url.scheme == "https", url.user == nil, url.password == nil
        else { return nil }
        if let endpoint {
            return url.host?.lowercased() == endpoint.host?.lowercased()
                && (url.port ?? 443) == (endpoint.port ?? 443) ? url : nil
        }
        return url.host == "box.simular.ai" || url.host?.hasSuffix(".simular.ai") == true ? url : nil
    }

    /// Calls `name` and returns its result's JSON text as an object.
    static func callTool(_ name: String, arguments: [String: Any], endpoint: URL? = nil) async throws -> [String: Any] {
        let result = try await BoxMCP.liveClient(for: endpoint).call(name, arguments: arguments)
        if let structured = result["structuredContent"] as? [String: Any], !structured.isEmpty { return structured }
        // The JSON may come as one text item or several, possibly with words around it.
        for text in (result["content"] as? [[String: Any]])?.compactMap({ $0["text"] as? String }) ?? [] {
            if let object = Self.jsonObject(in: text) { return object }
        }
        return [:]
    }

    /// The first JSON object in `text`.
    static func jsonObject(in text: String) -> [String: Any]? {
        if let object = try? JSONSerialization.jsonObject(with: Data(text.utf8)) as? [String: Any] { return object }
        guard let start = text.firstIndex(of: "{"), let end = text.lastIndex(of: "}"), start < end else { return nil }
        return try? JSONSerialization.jsonObject(with: Data(text[start...end].utf8)) as? [String: Any]
    }

    /// One input on the box's screen (computer_act), at x,y in the pixels of a 1280-wide
    /// screenshot. Returns the screenshot box takes after it.
    static func act(_ action: [String: Any], box: String?, endpoint: URL? = nil) async throws -> Data? {
        var arguments = action
        arguments["max_edge"] = 1280
        if let box, !box.isEmpty { arguments["box"] = box }
        let result = try await BoxMCP.liveClient(for: endpoint).call("computer_act", arguments: arguments)
        let image = (result["content"] as? [[String: Any]])?.first { $0["type"] as? String == "image" }
        return (image?["data"] as? String).flatMap { Data(base64Encoded: $0) }
    }

    /// Wakes the box (it then shows its screen).
    static func wake(box: String?, endpoint: URL? = nil) async throws {
        var arguments: [String: Any] = [:]
        if let box, !box.isEmpty { arguments["box"] = box }
        _ = try await BoxMCP.liveClient(for: endpoint).call("box_wake", arguments: arguments)
    }

    /// Whether the box is awake; nil when it can't be told. Asking does not wake it.
    static func isRunning(box: String?, endpoint: URL? = nil) async throws -> Bool {
        var arguments: [String: Any] = [:]
        if let box, !box.isEmpty { arguments["box"] = box }
        let state = (try await callTool("box_status", arguments: arguments, endpoint: endpoint)["state"] as? String)?.lowercased()
        // Only a box that says it is asleep counts as asleep; an answer that can't be read is
        // treated as awake, so the screen is tried rather than hidden.
        return !Computer.sleepingStates.contains(state ?? "")
    }

    /// The box's screen as a PNG or JPEG, read-only.
    static func screenshot(box: String?, endpoint: URL? = nil) async throws -> Data? {
        var arguments: [String: Any] = ["max_edge": 1280]
        if let box, !box.isEmpty { arguments["box"] = box }
        let result = try await BoxMCP.liveClient(for: endpoint).call("screenshot", arguments: arguments)
        let image = (result["content"] as? [[String: Any]])?.first { $0["type"] as? String == "image" }
        return (image?["data"] as? String).flatMap { Data(base64Encoded: $0) }
    }

    /// One JSON-RPC message; the reply may be plain JSON or a server-sent event stream.
    static func post(endpoint: URL?, key: String, session: String?, body: [String: Any]) async throws -> ([String: Any], String?) {
        var request = URLRequest(url: endpoint ?? URL(string: Box.mcpURL)!)
        request.httpMethod = "POST"
        request.timeoutInterval = 30
        request.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization")
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("application/json, text/event-stream", forHTTPHeaderField: "Accept")
        request.setValue("2025-06-18", forHTTPHeaderField: "MCP-Protocol-Version")
        if let session { request.setValue(session, forHTTPHeaderField: "Mcp-Session-Id") }
        request.httpBody = try JSONSerialization.data(withJSONObject: body)
        let (data, response) = try await transport.data(for: request)
        let http = response as? HTTPURLResponse
        let status = http?.statusCode ?? 0
        if status == 401 || status == 403 { throw Failure(message: "Simular Box rejected the key (it may be revoked).") }
        guard (200..<300).contains(status) else { throw Failure(message: "Simular Box: HTTP \(status)") }
        let session = http?.value(forHTTPHeaderField: "Mcp-Session-Id") ?? session
        let text = String(decoding: data, as: UTF8.self)
        let json = text.hasPrefix("{") ? text
            : text.split(separator: "\n").filter { $0.hasPrefix("data:") }.map { $0.dropFirst(5).trimmingCharacters(in: .whitespaces) }.last ?? ""
        return ((try? JSONSerialization.jsonObject(with: Data(json.utf8)) as? [String: Any]) ?? [:], session)
    }

    private final class NoRedirects: NSObject, URLSessionTaskDelegate {
        func urlSession(_ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
                        newRequest request: URLRequest, completionHandler: @escaping (URLRequest?) -> Void) {
            completionHandler(nil)
        }
    }

    static let transport = URLSession(configuration: .ephemeral, delegate: NoRedirects(), delegateQueue: nil)
}

/// Reuse the polling session for each endpoint while isolating it from the agent's tool catalogue.
private actor BoxLiveConnections {
    static let shared = BoxLiveConnections()
    private var clients: [URL?: BoxMCP] = [:]

    func client(for endpoint: URL?) -> BoxMCP {
        if let client = clients[endpoint] { return client }
        let client = BoxMCP(endpoint: endpoint)
        clients[endpoint] = client
        return client
    }
}

/// One MCP session scoped to the selected server and credential.
actor BoxMCP {
    static func liveClient(for endpoint: URL?) async -> BoxMCP {
        await BoxLiveConnections.shared.client(for: endpoint)
    }

    private let endpoint: URL?
    private var session: String?
    private var sessionKey: String?
    private var nextID = 1
    private var catalogueIdentity: String?
    private var agentToolScopes: [String: Bool] = [:]

    init(endpoint: URL?) {
        self.endpoint = endpoint
    }

    func call(_ name: String, arguments: [String: Any]) async throws -> [String: Any] {
        guard let access = await BoxAccount.access(for: endpoint) else { throw BoxAccount.connectionRequired }
        let key = access.token
        do {
            return try await callOnce(name, arguments: arguments, key: key)
        } catch {
            // The server may have ended the session: start a new one and try once more.
            clearSession(for: key)
            return try await callOnce(name, arguments: arguments, key: key)
        }
    }

    /// Get Box's tool schemas and hide the selector, which is bound to the agent's Box by the app.
    func agentTools(box: String? = nil) async throws -> [[String: Any]] {
        guard let access = await BoxAccount.access(for: endpoint) else { throw BoxAccount.connectionRequired }
        let key = access.token
        let definitions: [[String: Any]]
        do {
            definitions = try await listTools(key: key)
        } catch {
            clearSession(for: key)
            definitions = try await listTools(key: key)
        }
        var exposed: [[String: Any]] = []
        var scopes: [String: Bool] = [:]
        for var tool in definitions {
            guard let name = tool["name"] as? String, Box.allowsAgentTool(name), scopes[name] == nil,
                  var schema = tool["inputSchema"] as? [String: Any], schema["type"] as? String == "object" else { continue }
            var properties = schema["properties"] as? [String: Any] ?? [:]
            let acceptsBox = properties.removeValue(forKey: "box") != nil
            scopes[name] = acceptsBox
            guard Box.scopedAgentArguments([:], acceptsBox: acceptsBox, box: box) != nil else { continue }
            let required = schema["required"] as? [String] ?? []
            if required.contains("box"), box?.isEmpty != false { continue }
            schema["properties"] = properties
            schema["required"] = required.filter { $0 != "box" }
            tool["inputSchema"] = schema
            exposed.append(tool)
        }
        catalogueIdentity = access.identity
        agentToolScopes = scopes
        guard !exposed.isEmpty else {
            throw BoxAccount.Failure(message: "Simular Box returned no tools for this computer.")
        }
        return exposed
    }

    /// Run an agent action once. A timeout may happen after the Box acted, so it cannot be replayed.
    func callAgentTool(_ name: String, arguments: [String: Any], box: String?) async throws -> [String: Any] {
        try Task.checkCancellation()
        guard let access = await BoxAccount.access(for: endpoint), catalogueIdentity == access.identity else {
            throw BoxAccount.Failure(message: "The Box connection changed. Start another turn to reconnect.")
        }
        let key = access.token
        guard Box.allowsAgentTool(name), let acceptsBox = agentToolScopes[name],
              let scoped = Box.scopedAgentArguments(arguments, acceptsBox: acceptsBox, box: box) else {
            throw BoxAccount.Failure(message: "That tool isn't available for this Simular Box.")
        }
        do {
            return try await callOnce(name, arguments: scoped, key: key)
        } catch {
            clearSession(for: key)
            throw error
        }
    }

    private func listTools(key: String) async throws -> [[String: Any]] {
        var definitions: [[String: Any]] = []
        var seen = Set<String>()
        var cursor: String?
        repeat {
            let params = cursor.map { ["cursor": $0] } ?? [:]
            let result = try await request("tools/list", params: params, key: key)
            definitions += result["tools"] as? [[String: Any]] ?? []
            cursor = result["nextCursor"] as? String
        } while cursor.map({ seen.insert($0).inserted }) == true
        return definitions
    }

    private func clearSession(for key: String) {
        guard sessionKey == key else { return }
        session = nil
        sessionKey = nil
    }

    private func request(_ method: String, params: [String: Any], key: String) async throws -> [String: Any] {
        let requestSession: String?
        if sessionKey != key {
            let (initialized, id) = try await BoxAccount.post(endpoint: endpoint, key: key, session: nil, body: [
                "jsonrpc": "2.0", "id": take(), "method": "initialize",
                "params": ["protocolVersion": "2025-06-18", "capabilities": [:] as [String: Any],
                           "clientInfo": ["name": "Agent S", "version": "1"]],
            ])
            _ = try Self.result(initialized)
            _ = try? await BoxAccount.post(endpoint: endpoint, key: key, session: id,
                                           body: ["jsonrpc": "2.0", "method": "notifications/initialized"])
            session = id
            sessionKey = key
            requestSession = id
        } else {
            requestSession = session
        }
        try Task.checkCancellation()
        let (reply, _) = try await BoxAccount.post(endpoint: endpoint, key: key, session: requestSession, body: [
            "jsonrpc": "2.0", "id": take(), "method": method, "params": params,
        ])
        return try Self.result(reply)
    }

    private static func result(_ reply: [String: Any]) throws -> [String: Any] {
        if let error = reply["error"] as? [String: Any] {
            throw BoxAccount.Failure(message: "Simular Box: \(error["message"] as? String ?? "error")")
        }
        guard let result = reply["result"] as? [String: Any] else {
            throw BoxAccount.Failure(message: "Simular Box returned an invalid response.")
        }
        return result
    }

    private func callOnce(_ name: String, arguments: [String: Any], key: String) async throws -> [String: Any] {
        let result = try await request("tools/call", params: ["name": name, "arguments": arguments], key: key)
        if result["isError"] as? Bool == true {
            let text = (result["content"] as? [[String: Any]])?.compactMap { $0["text"] as? String }.joined() ?? ""
            throw BoxAccount.Failure(message: "Simular Box: \(text)")
        }
        return result
    }

    private func take() -> Int { defer { nextID += 1 }; return nextID }
}
