import Foundation

struct MCPServer: Codable, Identifiable, Equatable {
    var id = UUID()
    var name = ""
    var local = false
    var endpoint = ""
    var arguments = "[]"
    var token = ""
    var tokenVariable = "MCP_TOKEN"
    var enabled = false
    var allowed = Set<String>()

    static func key(_ agent: UUID) -> KeychainKey {
        KeychainKey(name: "Agent S · MCP · \(agent)")
    }

    static func load(_ agent: UUID) throws -> [Self] {
        let item = key(agent)
        guard let value = item.read() else {
            if item.exists { throw MCPFailure.invalid }
            return []
        }
        return try JSONDecoder().decode([Self].self, from: Data(value.utf8))
    }

    static func save(_ servers: [Self], agent: UUID) throws {
        let item = key(agent)
        let data = try JSONEncoder().encode(servers)
        guard servers.isEmpty ? item.delete() : item.save(String(decoding: data, as: UTF8.self))
        else { throw MCPFailure.invalid }
    }

    var url: URL? {
        guard let url = URL(string: endpoint), let host = url.host, !host.isEmpty,
              url.user == nil, url.password == nil, url.fragment == nil,
              url.scheme == "https" || (url.scheme == "http" && ["127.0.0.1", "[::1]", "localhost"].contains(host))
        else { return nil }
        return url
    }

    var argv: [String]? { try? JSONDecoder().decode([String].self, from: Data(arguments.utf8)) }

    var valid: Bool {
        guard !name.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty, !name.contains(where: \.isNewline), !token.contains(where: \.isNewline) else { return false }
        if !local { return url != nil }
        return endpoint.hasPrefix("/") && FileManager.default.isExecutableFile(atPath: endpoint)
            && argv != nil && (token.isEmpty || tokenVariable.range(of: "^[A-Z][A-Z0-9_]*_(TOKEN|KEY)$", options: .regularExpression) != nil)
    }

    func permits(_ tool: String) -> Bool { enabled && allowed.contains(tool) }
}

enum MCPFailure: Error { case invalid, transport, timeout }

/// A fresh MCP session for each discovery or invocation. No shared cookies, environment or redirects.
private final class MCPRedirects: NSObject, URLSessionTaskDelegate {
    func urlSession(_ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
                    newRequest request: URLRequest, completionHandler: @escaping (URLRequest?) -> Void) {
        completionHandler(nil)
    }
}

final class CustomMCP {
    typealias Object = [String: Any]
    let server: MCPServer
    private let http: URLSession = {
        let config = URLSessionConfiguration.ephemeral
        config.timeoutIntervalForResource = 45
        config.httpCookieStorage = nil
        config.urlCredentialStorage = nil
        return URLSession(configuration: config, delegate: MCPRedirects(), delegateQueue: nil)
    }()
    private var sessionID: String?
    private var version = "2025-06-18"
    private let child = Process()
    private let input = Pipe(), output = Pipe()
    private var buffer = Data()
    private let limit = 2_000_000
    private var deadline = Date()
    private var sequence = 0

    init(_ server: MCPServer) { self.server = server }

    func execute(tool: String? = nil, arguments: Object = [:],
                 authorized: @escaping @MainActor @Sendable () -> Bool = { true }) async throws -> Object {
        defer {
            http.invalidateAndCancel()
            if child.isRunning { child.terminate() }
            try? input.fileHandleForWriting.close()
            try? output.fileHandleForReading.close()
        }
        guard server.valid, tool.map(server.permits) ?? true, await authorized() else { throw MCPFailure.invalid }
        deadline = Date().addingTimeInterval(45)
        if server.local {
            child.executableURL = URL(fileURLWithPath: server.endpoint)
            child.arguments = server.argv
            child.currentDirectoryURL = FileManager.default.temporaryDirectory
            child.environment = ["PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"]
            if !server.token.isEmpty { child.environment?[server.tokenVariable] = server.token }
            child.standardInput = input
            child.standardOutput = output
            child.standardError = FileHandle.nullDevice
            try child.run()
            _ = fcntl(input.fileHandleForWriting.fileDescriptor, F_SETNOSIGPIPE, 1)
            for fd in [input.fileHandleForWriting.fileDescriptor, output.fileHandleForReading.fileDescriptor] {
                guard fcntl(fd, F_SETFL, O_NONBLOCK) != -1 else { throw MCPFailure.transport }
            }
        }
        let hello = try await rpc("initialize", ["protocolVersion": version, "capabilities": Object(),
            "clientInfo": ["name": "Agent S", "version": "1"]])
        guard let negotiated = hello["protocolVersion"] as? String,
              ["2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25"].contains(negotiated)
        else { throw MCPFailure.invalid }
        version = negotiated
        _ = try await rpc("notifications/initialized", [:], notification: true)
        guard await authorized() else { throw MCPFailure.invalid }
        if let tool {
            return try await rpc("tools/call", ["name": tool, "arguments": arguments])
        }
        var tools = [Object](), params = Object()
        for _ in 0..<20 {
            let page = try await rpc("tools/list", params)
            guard let entries = page["tools"] as? [Object] else { throw MCPFailure.invalid }
            tools += entries
            guard let cursor = page["nextCursor"] as? String, !cursor.isEmpty else { return ["tools": tools] }
            params["cursor"] = cursor
        }
        throw MCPFailure.invalid
    }

    private func check() throws {
        try Task.checkCancellation()
        if Date() >= deadline { throw MCPFailure.timeout }
    }

    private func rpc(_ method: String, _ params: Object, notification: Bool = false) async throws -> Object {
        try check()
        sequence += 1
        var message: Object = ["jsonrpc": "2.0", "method": method, "params": params]
        if !notification { message["id"] = sequence }
        let data = try JSONSerialization.data(withJSONObject: message)
        guard data.count <= limit else { throw MCPFailure.invalid }
        if server.local { return try await stdio(data, notification) }
        guard let url = server.url else { throw MCPFailure.invalid }
        var request = URLRequest(url: url, timeoutInterval: max(1, deadline.timeIntervalSinceNow))
        request.httpMethod = "POST"
        request.httpBody = data
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("application/json, text/event-stream", forHTTPHeaderField: "Accept")
        request.setValue(sessionID, forHTTPHeaderField: "Mcp-Session-Id")
        if method != "initialize" { request.setValue(version, forHTTPHeaderField: "MCP-Protocol-Version") }
        if !server.token.isEmpty { request.setValue("Bearer " + server.token, forHTTPHeaderField: "Authorization") }
        let (bytes, response) = try await http.bytes(for: request)
        guard let response = response as? HTTPURLResponse, (200..<300).contains(response.statusCode)
        else { throw MCPFailure.transport }
        if method == "initialize" { sessionID = response.value(forHTTPHeaderField: "Mcp-Session-Id") }
        if notification { return [:] }
        let stream = response.mimeType == "text/event-stream"
        var line = Data(), event = Data(), count = 0
        for try await byte in bytes {
            count += 1
            guard count <= limit else { throw MCPFailure.invalid }
            if count % 1024 == 0 { try check() }
            if stream && byte == 10 {
                if line.last == 13 { line.removeLast() }
                if line.isEmpty && !event.isEmpty {
                    if let result = try decode(event) { return result }
                    event.removeAll()
                } else if line.starts(with: "data:".utf8) {
                    event.append(line.dropFirst(5))
                    event.append(10)
                }
                line.removeAll()
            } else { line.append(byte) }
        }
        guard let result = try decode(stream ? event : line) else { throw MCPFailure.invalid }
        return result
    }

    private func decode(_ data: Data) throws -> Object? {
        guard let reply = try JSONSerialization.jsonObject(with: data) as? Object,
              reply["jsonrpc"] as? String == "2.0" else { throw MCPFailure.invalid }
        guard reply["id"] as? Int == sequence, reply["method"] == nil else { return nil }
        guard let result = reply["result"] as? Object else { throw MCPFailure.transport }
        return result
    }

    private func stdio(_ data: Data, _ notification: Bool) async throws -> Object {
        let payload = data + [10]
        var offset = 0
        while offset < payload.count {
            try check()
            let written = payload.withUnsafeBytes {
                write(input.fileHandleForWriting.fileDescriptor, $0.baseAddress! + offset, payload.count - offset)
            }
            if written > 0 { offset += written }
            else if errno == EAGAIN { try await Task.sleep(for: .milliseconds(10)) }
            else { throw MCPFailure.transport }
        }
        if notification { return [:] }
        var bytes = [UInt8](repeating: 0, count: 16384)
        while true {
            try check()
            while let end = buffer.firstIndex(of: 10) {
                let line = buffer.prefix(upTo: end)
                buffer.removeSubrange(...end)
                if !line.isEmpty, let result = try decode(line) { return result }
            }
            let n = read(output.fileHandleForReading.fileDescriptor, &bytes, bytes.count)
            if n > 0 {
                buffer.append(contentsOf: bytes.prefix(n))
                guard buffer.count <= limit else { throw MCPFailure.invalid }
            } else if n < 0 && errno == EAGAIN { try await Task.sleep(for: .milliseconds(10)) }
            else { throw MCPFailure.transport }
        }
    }
}
