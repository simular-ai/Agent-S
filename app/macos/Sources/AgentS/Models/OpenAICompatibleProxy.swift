import AgentSCore
import Foundation
import Network

/// Keeps a custom provider's API key on the Mac. A harness gets a loopback token tied to its
/// configured endpoint, model, and key for Chat Completions or Responses requests.
final class OpenAICompatibleProxy: @unchecked Sendable {
    static let port: UInt16 = AppIdentity.isDevelopment ? 11438 : 11437

    private struct Route: Equatable {
        let baseURL: URL
        let model: String
        let apiKey: String
        let provider: ModelProvider
        var responsesOutputLimit: Int?
    }

    private struct Authorization {
        let token: String
        var route: Route
    }

    private let lock = NSLock()
    private var authorizations: [UUID: Authorization] = [:]
    private let queue = DispatchQueue(label: "ai.simular.agent-s.openai-compatible-proxy")
    @MainActor private var listener: NWListener?

    func token(for agentID: UUID, baseURL: URL, model: String, apiKey: String, provider: ModelProvider) -> String {
        let route = Route(baseURL: baseURL, model: model, apiKey: apiKey, provider: provider)
        return lock.withLock {
            if let existing = authorizations[agentID], existing.route == route { return existing.token }
            let token = "agent-s-" + UUID().uuidString
            authorizations[agentID] = Authorization(token: token, route: route)
            return token
        }
    }

    func setResponsesOutputLimit(_ limit: Int?, for agentID: UUID, token: String) {
        lock.withLock {
            guard var authorization = authorizations[agentID], authorization.token == token else { return }
            authorization.route.responsesOutputLimit = limit.flatMap { $0 > 0 ? $0 : nil }
            authorizations[agentID] = authorization
        }
    }

    func revokeToken(for agentID: UUID) {
        lock.withLock { authorizations[agentID] = nil }
    }

    @MainActor func start() throws {
        guard listener == nil else { return }
        let parameters = NWParameters.tcp
        parameters.requiredLocalEndpoint = .hostPort(host: "127.0.0.1", port: NWEndpoint.Port(rawValue: Self.port)!)
        let bound = try NWListener(using: parameters)
        bound.newConnectionHandler = { [weak self] connection in
            guard let self else { connection.cancel(); return }
            self.serve(connection)
        }
        bound.stateUpdateHandler = { [weak self, weak bound] state in
            guard case .failed = state else { return }
            Task { @MainActor in
                guard let self, let bound, self.listener === bound else { return }
                self.stop()
            }
        }
        listener = bound
        bound.start(queue: queue)
    }

    @MainActor func stop() {
        listener?.cancel()
        listener = nil
        lock.withLock { authorizations.removeAll() }
    }

    private static let maxHeaderBytes = 32 << 10
    private static let maxBodyBytes = 32 << 20

    private struct Request {
        let method: String
        let path: String
        let route: Route
        let body: Data

        enum Read {
            case more, invalid, forbidden, complete(Request)
        }

        static func parse(_ data: Data, authorize: (String) -> Route?) -> Read {
            guard let end = data.range(of: Data("\r\n\r\n".utf8)) else {
                return data.count <= maxHeaderBytes ? .more : .invalid
            }
            guard end.lowerBound <= maxHeaderBytes,
                  let head = String(data: data.prefix(end.lowerBound), encoding: .utf8) else { return .invalid }
            let lines = head.components(separatedBy: "\r\n")
            let start = lines[0].split(separator: " ", omittingEmptySubsequences: false)
            guard start.count == 3, !start[0].isEmpty, !start[1].isEmpty,
                  start[2] == "HTTP/1.1" || start[2] == "HTTP/1.0" else { return .invalid }

            var authorization: Substring?
            var contentLength: Int?
            for line in lines.dropFirst() {
                guard let colon = line.firstIndex(of: ":"), colon != line.startIndex,
                      !line.prefix(upTo: colon).contains(where: \.isWhitespace) else {
                    return .invalid
                }
                let name = line.prefix(upTo: colon).lowercased()
                let value = line.dropFirst(line.distance(from: line.startIndex, to: colon) + 1)
                switch name {
                case "authorization":
                    guard authorization == nil else { return .invalid }
                    authorization = value
                case "content-length":
                    let length = value.trimmingCharacters(in: .whitespaces)
                    guard contentLength == nil, length.utf8.allSatisfy({ (48...57).contains($0) }),
                          let count = Int(length), count <= maxBodyBytes else { return .invalid }
                    contentLength = count
                case "transfer-encoding": return .invalid
                default: break
                }
            }

            let fields = authorization?.split(whereSeparator: \.isWhitespace) ?? []
            guard fields.count == 2, fields[0].lowercased() == "bearer",
                  let route = authorize(String(fields[1])) else { return .forbidden }
            let body = data[end.upperBound...]
            let count = contentLength ?? 0
            guard body.count >= count else { return .more }
            guard body.count == count else { return .invalid }
            return .complete(Request(method: String(start[0]), path: String(start[1]), route: route, body: Data(body)))
        }
    }

    private func serve(_ connection: NWConnection) {
        let timeout = DispatchWorkItem { connection.cancel() }
        connection.start(queue: queue)
        queue.asyncAfter(deadline: .now() + 30, execute: timeout)
        receive(from: connection, data: Data(), timeout: timeout)
    }

    private func receive(from connection: NWConnection, data: Data, timeout: DispatchWorkItem) {
        connection.receive(minimumIncompleteLength: 1, maximumLength: 64 << 10) { [weak self] bytes, _, ended, error in
            guard let self, error == nil else {
                timeout.cancel()
                connection.cancel()
                return
            }
            var data = data
            if let bytes { data.append(bytes) }
            let read = Request.parse(data) { token in
                self.lock.withLock { self.authorizations.values.first { $0.token == token }?.route }
            }
            switch read {
            case let .complete(request):
                timeout.cancel()
                let forwarding = Task { await self.forward(request, to: connection) }
                connection.stateUpdateHandler = { [weak client = connection] state in
                    switch state {
                    case .failed, .cancelled:
                        forwarding.cancel()
                        client?.stateUpdateHandler = nil
                    default: break
                    }
                }
            case .more where !ended:
                self.receive(from: connection, data: data, timeout: timeout)
            default:
                timeout.cancel()
                let forbidden = if case .forbidden = read { true } else { false }
                Task {
                    await self.respond(connection, status: forbidden ? 403 : 400,
                                       message: forbidden ? "Forbidden." : "Invalid HTTP request.")
                    connection.cancel()
                }
            }
        }
    }

    private func forward(_ request: Request, to connection: NWConnection) async {
        defer { connection.cancel() }
        let route = request.route
        let path: String
        switch (request.method, request.path) {
        case ("POST", "/v1/chat/completions"): path = "chat/completions"
        case ("POST", "/v1/responses") where route.provider != .cerebras: path = "responses"
        default:
            await respond(connection, status: 404, message: "Unknown model API route.")
            return
        }

        guard var body = (try? JSONSerialization.jsonObject(with: request.body)) as? [String: Any] else {
            await respond(connection, status: 400, message: "Expected a JSON model request.")
            return
        }
        body["model"] = route.model
        if route.provider == .cerebras {
            // The harness speaks OpenAI Chat Completions. Cerebras handles usage and its
            // ephemeral cache itself and does not expose OpenAI's storage controls.
            for parameter in ["store", "stream_options", "prompt_cache_key", "prompt_cache_retention"] {
                body.removeValue(forKey: parameter)
            }
        }
        if path == "responses", let limit = route.responsesOutputLimit {
            let requested = body["max_output_tokens"] as? Int ?? limit
            body["max_output_tokens"] = min(requested, limit)
        }
        guard let payload = try? JSONSerialization.data(withJSONObject: body) else {
            await respond(connection, status: 400, message: "Invalid JSON model request.")
            return
        }
        var upstream = URLRequest(url: route.baseURL.appendingPathComponent(path), timeoutInterval: 600)
        upstream.httpMethod = "POST"
        upstream.httpBody = payload
        upstream.setValue("application/json", forHTTPHeaderField: "Content-Type")
        upstream.setValue(body["stream"] as? Bool == true ? "text/event-stream" : "application/json", forHTTPHeaderField: "Accept")
        if !route.apiKey.isEmpty { upstream.setValue("Bearer \(route.apiKey)", forHTTPHeaderField: "Authorization") }

        var startedResponse = false
        do {
            let (bytes, response) = try await Self.transport.bytes(for: upstream)
            guard let http = response as? HTTPURLResponse, http.url == upstream.url,
                  (200...599).contains(http.statusCode), !(300...399).contains(http.statusCode) else {
                await respond(connection, status: 502, message: "The custom model endpoint returned an unexpected response.")
                return
            }
            let streaming = http.mimeType == "text/event-stream"
            let contentType = streaming ? "text/event-stream" : "application/json"
            let header = statusLine(http.statusCode) + "Content-Type: \(contentType)\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
            startedResponse = true
            try await send(Data(header.utf8), to: connection)
            var chunk = Data()
            for try await byte in bytes {
                chunk.append(byte)
                if (streaming && byte == 0x0A) || chunk.count >= 16 << 10 {
                    try await send(Self.chunked(chunk), to: connection)
                    chunk.removeAll(keepingCapacity: true)
                }
            }
            if !chunk.isEmpty { try await send(Self.chunked(chunk), to: connection) }
            try await send(Data("0\r\n\r\n".utf8), to: connection)
        } catch {
            if !startedResponse, !Task.isCancelled {
                await respond(connection, status: 502, message: "Could not reach the custom model endpoint.")
            }
        }
    }

    private static let transport: URLSession = {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.httpShouldSetCookies = false
        configuration.httpCookieStorage = nil
        configuration.urlCredentialStorage = nil
        return URLSession(configuration: configuration, delegate: NoRedirects(), delegateQueue: nil)
    }()

    private final class NoRedirects: NSObject, URLSessionTaskDelegate {
        func urlSession(_ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse,
                        newRequest request: URLRequest, completionHandler: @escaping @Sendable (URLRequest?) -> Void) {
            completionHandler(nil)
        }
    }

    private func respond(_ connection: NWConnection, status: Int, message: String) async {
        guard let body = try? JSONSerialization.data(withJSONObject: ["error": ["message": message]]) else { return }
        let head = statusLine(status) + "Content-Type: application/json\r\nContent-Length: \(body.count)\r\nConnection: close\r\n\r\n"
        try? await send(Data(head.utf8) + body, to: connection)
    }

    private func statusLine(_ status: Int) -> String {
        "HTTP/1.1 \(status) \(HTTPURLResponse.localizedString(forStatusCode: status))\r\n"
    }

    private static func chunked(_ data: Data) -> Data {
        Data("\(String(data.count, radix: 16))\r\n".utf8) + data + Data("\r\n".utf8)
    }

    private func send(_ data: Data, to connection: NWConnection) async throws {
        try await withCheckedThrowingContinuation { (continuation: CheckedContinuation<Void, Error>) in
            connection.send(content: data, completion: .contentProcessed { error in
                if let error { continuation.resume(throwing: error) }
                else { continuation.resume() }
            })
        }
    }
}
