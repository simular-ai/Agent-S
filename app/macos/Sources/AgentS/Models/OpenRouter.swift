import Foundation
import Network
import AgentSCore

/// OpenRouter, bring-your-own-key. The key lives in the Mac's Keychain and is added to requests by
/// a proxy on the Mac's loopback; the computer reaches the proxy through the turn's SSH tunnel and
/// never holds the key, so the agent (or a page that tricks it) cannot read or leak it.
enum OpenRouter {
    static let api = URL(string: "https://openrouter.ai/api")!
    /// Where the proxy listens on the Mac (loopback only).
    static let proxyPort: UInt16 = AppIdentity.isDevelopment ? 11436 : 11435

    /// A few good starting points; any model id from openrouter.ai/models works.
    static let suggested = [
        "anthropic/claude-sonnet-5.5",
        "anthropic/claude-haiku-5.5",
        "anthropic/claude-opus-5.5",
        "qwen/qwen3-coder",
        "openai/gpt-oss-120b",
        "google/gemma-4-31b-it",
    ]

    struct Model: Identifiable, Hashable, Sendable {
        let id: String
        let name: String
        let contextLength: Int?
        let maxCompletionTokens: Int?
        let inputCapability: ModelInputCapability?
        let acceptsImages: Bool?
        let pricing: OpenRouterModelPricing
    }

    /// OpenRouter returns the full text-output model list when pagination is omitted.
    static func models() async -> [Model]? {
        guard let data = await publicCatalogData(at: "v1/models"),
              let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let list = object["data"] as? [[String: Any]] else { return nil }
        return list.compactMap { item in
            guard let id = item["id"] as? String else { return nil }
            let architecture = item["architecture"] as? [String: Any]
            let modalities = architecture?["input_modalities"] as? [String]
            let capability = ModelInputCapability.fromInputModalities(modalities)
            let prices = item["pricing"] as? [String: Any]
            let pricing = OpenRouterModelPricing(modelID: id, prompt: prices?["prompt"] as? String,
                                                 completion: prices?["completion"] as? String)
            let upstream = item["top_provider"] as? [String: Any]
            return Model(id: id, name: item["name"] as? String ?? id,
                         contextLength: (upstream?["context_length"] as? Int) ?? (item["context_length"] as? Int),
                         maxCompletionTokens: upstream?["max_completion_tokens"] as? Int,
                         inputCapability: capability, acceptsImages: ModelInputCapability.imageInput(in: modalities),
                         pricing: pricing)
        }
    }

    static func zdrCatalog() async -> OpenRouterZDRCatalog? {
        guard let data = await publicCatalogData(at: "v1/endpoints/zdr") else { return nil }
        return try? OpenRouterZDRCatalog(data: data)
    }

    private static func publicCatalogData(at path: String) async -> Data? {
        let request = URLRequest(url: api.appendingPathComponent(path), cachePolicy: .reloadIgnoringLocalCacheData,
                                 timeoutInterval: 15)
        guard let (data, response) = try? await URLSession.shared.data(for: request),
              (response as? HTTPURLResponse)?.statusCode == 200 else { return nil }
        return data
    }

    // MARK: Keychain

    private static let keychain = KeychainKey(name: "Agent S · OpenRouter key", legacyService: "ai.simular.saige.openrouter")

    static var hasKey: Bool { keychain.exists }

    static func key() -> String? { keychain.read() }

    static func save(key: String) -> Bool { keychain.save(key) }

    @discardableResult
    static func delete() -> Bool { keychain.delete() }
}

extension OpenRouterModelPricing {
    var label: String {
        switch self {
        case let .rates(input, output) where input == 0 && output == 0:
            "Free text tokens"
        case let .rates(input, output):
            "\(OpenRouter.formattedSpend(input)) in · \(OpenRouter.formattedSpend(output)) out / 1M tokens"
        case .variable:
            "Varies by routed model"
        case .unavailable:
            "Price unavailable"
        }
    }
}

/// A small HTTP proxy on 127.0.0.1:`OpenRouter.proxyPort`: one request per connection, forwarded
/// to https://openrouter.ai/api with the key from the Keychain, the response streamed back (so
/// server-sent events arrive as they are produced). Whatever key the client sent is dropped.
final class OpenRouterProxy: @unchecked Sendable {
    /// Only Agent S's harnesses get these launch-local credentials. The upstream key stays on the Mac.
    private let tokenLock = NSLock()
    private var tokens: [UUID: String] = [:]
    private var responsesLimits: [UUID: (model: String, output: Int)] = [:]
    @MainActor var onCharge: ((UUID, Decimal) -> Void)?
    private var listener: NWListener?
    private let queue = DispatchQueue(label: "ai.simular.agent-s.openrouter-proxy")
    private let requiresZDR: @Sendable () -> Bool

    init(requiresZDR: @escaping @Sendable () -> Bool) {
        self.requiresZDR = requiresZDR
    }

    func token(for agentID: UUID) -> String {
        tokenLock.withLock {
            if let token = tokens[agentID] { return token }
            let token = "agent-s-" + UUID().uuidString
            tokens[agentID] = token
            return token
        }
    }

    func revokeToken(for agentID: UUID) {
        tokenLock.withLock {
            tokens[agentID] = nil
            responsesLimits[agentID] = nil
        }
    }

    func setResponsesOutputLimit(_ limit: Int?, model: String, for agentID: UUID, token: String) {
        tokenLock.withLock {
            guard tokens[agentID] == token else { return }
            responsesLimits[agentID] = limit.flatMap { $0 > 0 ? (model, $0) : nil }
        }
    }

    var isRunning: Bool { listener != nil }

    func start() throws {
        guard listener == nil else { return }
        let parameters = NWParameters.tcp
        parameters.requiredLocalEndpoint = .hostPort(host: "127.0.0.1", port: NWEndpoint.Port(rawValue: OpenRouter.proxyPort)!)
        parameters.allowLocalEndpointReuse = true
        let listener = try NWListener(using: parameters)
        listener.newConnectionHandler = { [weak self] connection in self?.serve(connection) }
        listener.stateUpdateHandler = { state in
            if case let .failed(error) = state { NSLog("Agent S: OpenRouter proxy failed: %@", "\(error)") }
        }
        listener.start(queue: queue)
        self.listener = listener
    }

    func stop() {
        listener?.cancel()
        listener = nil
    }

    // MARK: One request

    private func serve(_ connection: NWConnection) {
        connection.start(queue: queue)
        readRequest(connection, buffer: Data())
    }

    /// Reads until the headers and the whole body (by Content-Length) have arrived.
    private func readRequest(_ connection: NWConnection, buffer: Data) {
        connection.receive(minimumIncompleteLength: 1, maximumLength: 1 << 20) { [weak self] data, _, isComplete, error in
            guard let self else { return }
            var buffer = buffer
            if let data { buffer.append(data) }
            if let request = Self.parse(buffer) {
                Task { await self.forward(request, to: connection) }
            } else if isComplete || error != nil || buffer.count > 32 << 20 {
                connection.cancel()
            } else {
                self.readRequest(connection, buffer: buffer)
            }
        }
    }

    struct Request {
        let method: String
        let path: String
        let headers: [(String, String)]
        let body: Data
    }

    static func parse(_ data: Data) -> Request? {
        guard let end = data.range(of: Data("\r\n\r\n".utf8)) else { return nil }
        let head = String(decoding: data[data.startIndex..<end.lowerBound], as: UTF8.self)
        var lines = head.components(separatedBy: "\r\n")
        let start = lines.removeFirst().split(separator: " ")
        guard start.count >= 2 else { return nil }
        let headers: [(String, String)] = lines.compactMap { line in
            guard let colon = line.firstIndex(of: ":") else { return nil }
            return (String(line[..<colon]), line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces))
        }
        let length = headers.first { $0.0.lowercased() == "content-length" }.flatMap { Int($0.1) } ?? 0
        let body = data[end.upperBound...]
        guard length >= 0, body.count >= length else { return nil }
        return Request(method: String(start[0]), path: String(start[1]), headers: headers, body: Data(body.prefix(length)))
    }

    private func forward(_ request: Request, to connection: NWConnection) async {
        let presented = request.headers.first { ["authorization", "x-api-key"].contains($0.0.lowercased()) }?.1
            .replacingOccurrences(of: "Bearer ", with: "")
        guard let presented, let agentID = tokenLock.withLock({ tokens.first { $0.value == presented }?.key }) else {
            respond(connection, status: 403, body: #"{"error":{"message":"Forbidden"}}"#)
            return
        }
        guard let key = OpenRouter.key() else {
            respondWithKeyError(connection, message: OpenRouterAuthentication.missingKey)
            return
        }
        // Only API paths under /v1; nothing else on openrouter.ai is reachable through the proxy.
        guard request.path.hasPrefix("/v1/"), !request.path.contains(".."), !request.path.contains("%2e"), !request.path.contains("%2E"),
              let url = URL(string: OpenRouter.api.absoluteString + request.path) else {
            respond(connection, status: 404, body: #"{"error":{"message":"Not found"}}"#)
            return
        }
        let enforceZDR = requiresZDR()
        var body: Data
        do {
            body = try OpenRouterRequestPolicy.body(request.body, method: request.method, path: url.path,
                                                    requiresZDR: enforceZDR)
        } catch {
            respond(connection, status: 400, body: #"{"error":{"message":"This request could not be routed with Agent S’s OpenRouter retention setting."}}"#)
            return
        }
        if request.method == "POST", url.path == "/api/v1/responses",
           let limits = tokenLock.withLock({ responsesLimits[agentID] }),
           var json = (try? JSONSerialization.jsonObject(with: body)) as? [String: Any],
           json["model"] as? String == limits.model {
            json["max_output_tokens"] = min(json["max_output_tokens"] as? Int ?? limits.output, limits.output)
            body = (try? JSONSerialization.data(withJSONObject: json)) ?? body
        }
        var upstream = URLRequest(url: url)
        upstream.httpMethod = request.method
        upstream.timeoutInterval = 600
        let dropped: Set<String> = ["host", "authorization", "x-api-key", "content-length", "connection",
                                    "accept-encoding", "transfer-encoding", "keep-alive"]
        // Attribution headers are reserved: the guest's copies are dropped and the app's own are
        // appended, so a request from inside the sandbox cannot relabel the account's spend.
        for header in OpenRouterAttribution.forwarded(from: request.headers)
        where !dropped.contains(header.name.lowercased()) {
            upstream.addValue(header.value, forHTTPHeaderField: header.name)
        }
        upstream.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization")
        if !body.isEmpty {
            if enforceZDR { upstream.setValue("application/json", forHTTPHeaderField: "Content-Type") }
            upstream.httpBody = body
        }

        let tracksUsage = OpenRouterUsage.tracks(method: request.method, path: url.path)
        var usage: OpenRouterUsage?
        var generationID: String?
        do {
            let (bytes, response) = try await URLSession.shared.bytes(for: upstream)
            let http = response as? HTTPURLResponse
            if http?.statusCode == 401 {
                respondWithKeyError(connection, message: OpenRouterAuthentication.rejectedKey)
                return
            }
            if tracksUsage, let http {
                generationID = OpenRouterUsage.generationID(http.value(forHTTPHeaderField: "X-Generation-Id"))
                if (200..<300).contains(http.statusCode) {
                    usage = OpenRouterUsage(isStreaming: http.mimeType == "text/event-stream")
                }
            }
            var head = "HTTP/1.1 \(http?.statusCode ?? 502) \(HTTPURLResponse.localizedString(forStatusCode: http?.statusCode ?? 502))\r\n"
            for (name, value) in http?.allHeaderFields ?? [:] {
                let name = "\(name)"
                if ["content-length", "transfer-encoding", "connection", "content-encoding"].contains(name.lowercased()) { continue }
                head += "\(name): \(value)\r\n"
            }
            head += "Transfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
            send(connection, Data(head.utf8))
            var chunk = Data()
            for try await byte in bytes {
                chunk.append(byte)
                // Flush at line ends so streamed events reach the agent as they arrive.
                if byte == 0x0A || chunk.count >= 16 << 10 {
                    send(connection, Self.chunked(chunk))
                    usage?.receive(chunk)
                    chunk.removeAll(keepingCapacity: true)
                }
            }
            if !chunk.isEmpty {
                send(connection, Self.chunked(chunk))
                usage?.receive(chunk)
            }
            send(connection, Data("0\r\n\r\n".utf8), last: true)
        } catch {
            respond(connection, status: 502, body: #"{"error":{"message":"Could not reach OpenRouter."}}"#)
        }

        // A stream can end before its usage event. Reconcile from OpenRouter's metadata
        // after the response has been sent, using the same upstream key as the request.
        let amount: Decimal?
        if let reported = usage?.cost { amount = reported }
        else if let generationID { amount = await Self.lookupCost(generationID: generationID, key: key) }
        else { amount = nil }
        if let amount {
            await MainActor.run { onCharge?(agentID, amount) }
        }
    }

    private static func lookupCost(generationID: String, key: String) async -> Decimal? {
        var endpoint = URLComponents(url: OpenRouter.api.appendingPathComponent("v1/generation"), resolvingAgainstBaseURL: false)
        endpoint?.queryItems = [URLQueryItem(name: "id", value: generationID)]
        guard let url = endpoint?.url else { return nil }
        var request = URLRequest(url: url, cachePolicy: .reloadIgnoringLocalCacheData, timeoutInterval: 5)
        request.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization")

        for delay in [0, 500, 2_000] {
            do {
                if delay > 0 { try await Task.sleep(for: .milliseconds(delay)) }
                let (body, response) = try await URLSession.shared.data(for: request)
                guard let status = (response as? HTTPURLResponse)?.statusCode else { return nil }
                switch status {
                case 200:
                    if let cost = OpenRouterUsage.generationCost(in: body) { return cost }
                case 404, 429, 500...599: break
                default: return nil
                }
            } catch is CancellationError {
                return nil
            } catch {
                // Transient transport failure. The retry schedule is bounded.
            }
        }
        return nil
    }

    static func chunked(_ data: Data) -> Data {
        Data(String(data.count, radix: 16).utf8) + Data("\r\n".utf8) + data + Data("\r\n".utf8)
    }

    private func respondWithKeyError(_ connection: NWConnection, message: String) {
        respond(connection, status: 401, body: #"{"error":{"message":"\#(message)","code":401}}"#)
    }

    private func respond(_ connection: NWConnection, status: Int, body: String) {
        let head = "HTTP/1.1 \(status) \(HTTPURLResponse.localizedString(forStatusCode: status))\r\n"
            + "Content-Type: application/json\r\nContent-Length: \(body.utf8.count)\r\nConnection: close\r\n\r\n"
        send(connection, Data((head + body).utf8), last: true)
    }

    private func send(_ connection: NWConnection, _ data: Data, last: Bool = false) {
        connection.send(content: data, completion: .contentProcessed { _ in if last { connection.cancel() } })
    }
}
