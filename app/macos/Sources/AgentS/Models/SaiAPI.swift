import AgentSCore
import CryptoKit
import Foundation

/// The Sai API (platform.simular.ai), bring-your-own-key: Simular's Sai agent runs a task on one
/// of the user's Sai computers (a Simular cloud computer, or a Mac/PC enrolled with the Sai
/// runtime). Agent S calls it from the Mac; the key lives in the Keychain and never enters the
/// local computer.
enum SaiAPI {
    static let base = AgentEndpoint.saiDefault
    static let maxAttachmentBytes = 25_000_000
    /// The picker's entry for Agent S’s own computer, until the API can drive it.
    static let localMachine = "saige-local"

    enum ScreenState: Equatable {
        case unknown, asleep, starting, running, offline
    }

    struct Machine: Identifiable, Hashable {
        let id: String
        let name: String
        let kind: String
        let os: String?
        let online: Bool
        let status: String?
        let canWake: Bool

        var screenState: ScreenState {
            if kind == "own" { return online ? .running : .offline }
            // Sai reports a hibernated cloud computer as online because it can receive a task.
            switch status?.lowercased() {
            case "hibernated", "hibernating": return .asleep
            case "provisioning", "wakingup": return .starting
            case "active": return .running
            default: return online ? .running : .offline
            }
        }
    }

    struct Model: Identifiable, Hashable {
        enum CostTier: String {
            case free
            case low = "$"
            case medium = "$$"
            case high = "$$$"

            var label: String { self == .free ? "Free" : rawValue }
        }

        let id: String
        let name: String
        let allowed: Bool
        let costTier: CostTier?

        func optionTitle(recommended: Bool = false) -> String {
            let title = recommended ? "\(name) (recommended)" : name
            return "\(title) · \(costTier?.label ?? "Cost unavailable")"
        }
    }

    struct Failure: LocalizedError {
        let message: String
        let isMachineNotRunning: Bool
        let isSessionUnavailable: Bool
        var errorDescription: String? { message }

        init(message: String, isMachineNotRunning: Bool = false, isSessionUnavailable: Bool = false) {
            self.message = message
            self.isMachineNotRunning = isMachineNotRunning
            self.isSessionUnavailable = isSessionUnavailable
        }
    }

    // MARK: Keychain

    private static func keychain(endpoint: URL) -> KeychainKey {
        if endpoint == base {
            return KeychainKey(name: "Agent S · Sai API key", legacyService: "ai.simular.saige.sai")
        }
        let name = "Agent S · Sai API key · \(endpoint.absoluteString)"
        return KeychainKey(name: name)
    }

    static var hasKey: Bool { hasKey(endpoint: base) }

    static func hasKey(endpoint: URL) -> Bool { keychain(endpoint: endpoint).exists }

    static func key(endpoint: URL = base) -> String? { keychain(endpoint: endpoint).read() }

    static func keyFingerprint(_ key: String) -> String {
        SHA256.hash(data: Data(key.utf8)).map { String(format: "%02x", $0) }.joined()
    }

    static func save(key: String, endpoint: URL = base) -> Bool { keychain(endpoint: endpoint).save(key) }

    @discardableResult
    static func delete(endpoint: URL = base) -> Bool { keychain(endpoint: endpoint).delete() }

    // MARK: Calls

    private static func request(_ path: String, method: String = "GET", body: [String: Any]? = nil,
                                accept: String = "application/json", apiKey: String?, endpoint: URL) throws -> URLRequest {
        let prefix = endpoint.absoluteString.hasSuffix("/") ? String(endpoint.absoluteString.dropLast()) : endpoint.absoluteString
        guard let url = URL(string: prefix + path) else { throw Failure(message: "Sai’s API endpoint is invalid.") }
        guard let key = apiKey ?? key(endpoint: endpoint), !key.isEmpty else {
            throw Failure(message: "Add the API key for this Sai endpoint.")
        }
        var request = URLRequest(url: url)
        request.httpMethod = method
        request.setValue("Bearer \(key)", forHTTPHeaderField: "Authorization")
        request.setValue(accept, forHTTPHeaderField: "Accept")
        request.setValue("Agent S (macOS)", forHTTPHeaderField: "User-Agent")
        if let body {
            request.setValue("application/json", forHTTPHeaderField: "Content-Type")
            request.httpBody = try JSONSerialization.data(withJSONObject: body)
        }
        request.timeoutInterval = 30
        return request
    }

    private static func json(_ path: String, method: String = "GET", body: [String: Any]? = nil,
                             timeout: TimeInterval = 30, apiKey: String?, endpoint: URL) async throws -> [String: Any] {
        var request = try request(path, method: method, body: body, apiKey: apiKey, endpoint: endpoint)
        request.timeoutInterval = timeout
        let direct = apiKey != nil || endpoint != base
        let transport = direct ? directSession : URLSession.shared
        let (data, response) = try await transport.data(for: request)
        if direct, response.url != request.url {
            throw Failure(message: "Sai didn’t confirm the request.")
        }
        let object = (try? JSONSerialization.jsonObject(with: data) as? [String: Any]) ?? [:]
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        guard (200..<300).contains(status) else { throw failure(status: status, body: object) }
        return object
    }

    static func failure(status: Int, body: [String: Any]) -> Failure {
        let code = (body["error"] as? String) ?? (body["code"] as? String)
        let detail = (body["message"] as? String) ?? (body["error"] as? String) ?? "HTTP \(status)"
        let isMachineNotRunning = status == 409 && (code == "machine_not_running" ||
            detail.trimmingCharacters(in: .whitespacesAndNewlines).lowercased().hasPrefix("the computer is not running right now"))
        let isSessionUnavailable = (status == 404 && code == "session_not_found")
            || (status == 400 && code == "session_machine_mismatch")
        return Failure(message: status == 401 ? "Sai rejected the API key (it may be revoked)." : "Sai: \(detail)",
                       isMachineNotRunning: isMachineNotRunning, isSessionUnavailable: isSessionUnavailable)
    }

    static func startSession(machine: String, apiKey: String, endpoint: URL = base) async throws -> String {
        try Task.checkCancellation()
        let response = try await json("/v1/agents/new-session", method: "POST",
                                      body: ["machineId": machine, "channel": "api"], apiKey: apiKey, endpoint: endpoint)
        guard let session = response["sessionId"] as? String,
              !session.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw Failure(message: "Sai didn’t return a session ID.")
        }
        return session
    }

    static func machines(apiKey: String? = nil, endpoint: URL = base) async throws -> [Machine] {
        let list = try await json("/v1/agents/machines", apiKey: apiKey, endpoint: endpoint)["machines"] as? [[String: Any]] ?? []
        return list.compactMap { row in
            guard let id = row["machineId"] as? String else { return nil }
            return Machine(id: id, name: row["name"] as? String ?? id, kind: row["kind"] as? String ?? "cloud",
                           os: row["os"] as? String, online: row["online"] as? Bool ?? false,
                           status: row["status"] as? String, canWake: row["canWake"] as? Bool ?? false)
        }
    }

    static func models(apiKey: String? = nil, endpoint: URL = base) async throws -> [Model] {
        let list = try await json("/v1/agents/models", apiKey: apiKey, endpoint: endpoint)["models"] as? [[String: Any]] ?? []
        return list.compactMap { row in
            guard let id = row["id"] as? String else { return nil }
            let costTier = (row["costTier"] as? String).flatMap(Model.CostTier.init(rawValue:))
            return Model(id: id, name: row["name"] as? String ?? id, allowed: row["allowed"] as? Bool ?? true,
                         costTier: costTier)
        }
    }

    /// Starts a wakeable cloud computer. A successful request can still leave it starting up.
    static func wake(machine: String, apiKey: String? = nil, endpoint: URL = base) async throws {
        let response = try await json("/v1/agents/wake", method: "POST", body: ["machineId": machine],
                                      apiKey: apiKey, endpoint: endpoint)
        let status = (response["status"] as? String)?.lowercased()
        // The reported status is from before the request. An active computer is already awake.
        if response["startingUp"] as? Bool == true || response["waking"] as? Bool == true ||
            status == "active" || status == "wakingup" { return }
        if response["canWake"] as? Bool == false {
            throw Failure(message: "Sai can't wake this computer right now.")
        }
        throw Failure(message: "Sai didn't confirm that the computer is starting.")
    }

    /// A page showing the machine's screen, for a person. It carries a session token: it goes to
    /// the web view only, never to a log or the model. A link stays good for about 30 minutes and
    /// can open many screen sessions, while Sai limits how many links an hour a user may make, so
    /// one is kept per connection and machine and reused until it is about to expire.
    static func liveURL(machine: String, fresh: Bool = false, keyRevision: Int, apiKey: String? = nil,
                        endpoint: URL = base) async throws -> URL? {
        guard let apiKey = apiKey ?? key(endpoint: endpoint), !apiKey.isEmpty else {
            throw Failure(message: "Add the API key for this Sai endpoint.")
        }
        let cacheKey = LiveLinks.Key(endpoint: endpoint, keyFingerprint: keyFingerprint(apiKey),
                                     keyRevision: keyRevision, machine: machine)
        if !fresh, let link = await LiveLinks.shared.link(for: cacheKey) { return link }
        let allowed = CharacterSet(charactersIn: "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_~")
        guard let segment = machine.addingPercentEncoding(withAllowedCharacters: allowed), !segment.isEmpty else {
            throw Failure(message: "Sai didn’t provide a valid computer ID.")
        }
        let object = try await json("/v1/agents/machines/\(segment)/live", method: "POST", apiKey: apiKey, endpoint: endpoint)
        guard let url = (object["liveUrl"] as? String).flatMap(URL.init(string:)),
              url.scheme?.lowercased() == "https", url.host != nil, url.user == nil, url.password == nil else { return nil }
        let expires = (object["expiresAt"] as? Double).map { Date(timeIntervalSince1970: $0 / 1000) }
            ?? Date().addingTimeInterval(25 * 60)
        await LiveLinks.shared.keep(url, until: expires, for: cacheKey)
        return url
    }

    static func approve(_ approvalId: String, response: String, apiKey: String? = nil, endpoint: URL = base) async throws {
        guard let wireResponse = approvalWireResponse(response) else {
            throw Failure(message: "Sai couldn’t use that approval answer.")
        }
        _ = try await json("/v1/agents/approve", method: "POST",
                           body: ["approvalId": approvalId, "response": wireResponse], apiKey: apiKey, endpoint: endpoint)
    }

    static func approvalWireResponse(_ response: String) -> String? {
        switch response {
        case "approve", "yes": "yes"
        case "deny", "no": "no"
        case "approve_for_task", "task": "task"
        default: nil
        }
    }

    static func abort(session: String, apiKey: String? = nil, endpoint: URL = base) async {
        _ = try? await requestAbort(session: session, apiKey: apiKey, endpoint: endpoint)
    }

    /// Wait until Sai reports that this session has no running task.
    static func abortConfirmed(session: String, apiKey: String? = nil, endpoint: URL = base) async throws {
        guard !session.isEmpty else { throw Failure(message: "Sai hasn’t reported a session to stop yet.") }
        let reply = try await requestAbort(session: session, timeout: 5, apiKey: apiKey, endpoint: endpoint)
        let alreadyStopping = ["no active session", "session already idle or aborting"]
        guard reply["ok"] as? Bool == true, let aborted = reply["aborted"] as? Bool,
              aborted || alreadyStopping.contains(reply["reason"] as? String ?? "") else {
            throw Failure(message: "Sai didn’t acknowledge the stop request.")
        }

        // The abort response may say that the task is already aborting. A terminal session
        // status is needed before a new message can be sent without joining the old task.
        let deadline = ContinuousClock.now.advanced(by: .seconds(12))
        let unconfirmed = Failure(message: "Sai didn’t confirm that the task stopped.")
        var cursor: String?
        repeat {
            try Task.checkCancellation()
            var query = [URLQueryItem(name: "sessionId", value: session)]
            if let cursor { query.append(URLQueryItem(name: "since", value: cursor)) }
            var components = URLComponents()
            components.queryItems = query
            guard let encoded = components.percentEncodedQuery else { throw unconfirmed }
            let events = try await json("/v1/agents/events?\(encoded)", timeout: 3, apiKey: apiKey, endpoint: endpoint)
            guard events["sessionId"] as? String == session else { throw unconfirmed }
            switch events["status"] as? String {
            case "idle", "error": return
            case "running", "needs_approval": cursor = events["cursor"] as? String
            default: throw unconfirmed
            }
            try await Task.sleep(for: .milliseconds(500))
        } while ContinuousClock.now < deadline
        throw unconfirmed
    }

    private static func requestAbort(session: String, timeout: TimeInterval = 30,
                                     apiKey: String?, endpoint: URL) async throws -> [String: Any] {
        try await json("/v1/agents/abort", method: "POST", body: ["sessionId": session], timeout: timeout,
                       apiKey: apiKey, endpoint: endpoint)
    }

    struct ChatUpload {
        fileprivate let files: [[String: Any]]
        fileprivate let authorization: String
        fileprivate let endpoint: URL
    }

    /// Uploads staged files for one turn. Sai's message endpoint takes the returned objects unchanged.
    static func uploadChatAttachments(_ files: [URL], apiKey: String? = nil, endpoint: URL = base) async throws -> ChatUpload? {
        guard !files.isEmpty else { return nil }
        let inputs = try files.map(attachmentInput)
        var upload = try request("/v1/agents/upload", method: "POST", apiKey: apiKey, endpoint: endpoint)
        upload.timeoutInterval = 120
        guard let authorization = upload.value(forHTTPHeaderField: "Authorization") else {
            throw Failure(message: "Add your Sai API key in Settings.")
        }
        var attachments: [[String: Any]] = []
        for (file, input) in zip(files, inputs) {
            try Task.checkCancellation()
            guard apiKey != nil || key(endpoint: endpoint).map({ "Bearer \($0)" }) == authorization else {
                throw Failure(message: "The Sai API key changed during attachment upload.")
            }
            upload.setValue(input.name, forHTTPHeaderField: "x-filename")
            let data: Data
            let response: URLResponse
            do {
                (data, response) = try await directSession.upload(for: upload, fromFile: file)
            } catch {
                try Task.checkCancellation()
                throw Failure(message: "Couldn’t upload an attachment to Sai.")
            }
            try Task.checkCancellation()
            guard let response = response as? HTTPURLResponse, response.url == upload.url else {
                throw Failure(message: "Sai didn’t confirm the attachment upload.")
            }
            guard (200..<300).contains(response.statusCode) else {
                throw attachmentUploadFailure(status: response.statusCode)
            }
            attachments.append(try uploadedAttachment(data, expectedSize: input.size))
        }
        guard apiKey != nil || key(endpoint: endpoint).map({ "Bearer \($0)" }) == authorization else {
            throw Failure(message: "The Sai API key changed during attachment upload.")
        }
        return ChatUpload(files: attachments, authorization: authorization, endpoint: endpoint)
    }

    static func attachmentInput(_ file: URL) throws -> (name: String, size: Int) {
        guard file.isFileURL, let properties = try? file.resourceValues(forKeys: [
            .isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey,
        ]), properties.isRegularFile == true, properties.isSymbolicLink != true,
              let size = properties.fileSize else {
            throw Failure(message: "An attachment could not be read.")
        }
        guard size > 0 else { throw Failure(message: "Sai can’t upload empty attachments.") }
        guard size <= maxAttachmentBytes else { throw Failure(message: "Sai attachments must be 25 MB or smaller.") }
        let characters = CharacterSet(charactersIn: "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-._~")
        guard let name = file.lastPathComponent.addingPercentEncoding(withAllowedCharacters: characters),
              !name.isEmpty else { throw Failure(message: "An attachment has an invalid filename.") }
        return (name, size)
    }

    static func uploadedAttachment(_ data: Data, expectedSize: Int) throws -> [String: Any] {
        guard let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let id = object["fileId"] as? String, !id.isEmpty,
              let path = object["path"] as? String, !path.isEmpty,
              let name = object["name"] as? String, !name.isEmpty,
              let mime = object["mime"] as? String, !mime.isEmpty,
              object["size"] as? Int == expectedSize else {
            throw Failure(message: "Sai didn’t confirm a complete attachment upload.")
        }
        return object
    }

    private static func attachmentUploadFailure(status: Int) -> Failure {
        switch status {
        case 401: failure(status: status, body: [:])
        case 402, 409: Failure(message: "Sai’s attachment storage limit was reached.")
        case 413: Failure(message: "Sai attachments must be 25 MB or smaller.")
        case 429: Failure(message: "Sai’s attachment upload limit was reached. Try again later.")
        default: Failure(message: "Sai couldn’t accept an attachment (HTTP \(status)).")
        }
    }

    private static let directSession: URLSession = {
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

    static func messageBody(message: String, machine: String, session: String, model: String?,
                            autonomous: Bool, attachments: [[String: Any]]) -> [String: Any] {
        var body: [String: Any] = ["message": message, "machineId": machine, "sessionId": session]
        // Sai retains the previous session model unless we send the new choice, including "auto".
        if let model { body["model"] = model }
        if autonomous { body["autonomous"] = true }
        if !attachments.isEmpty { body["attachments"] = attachments }
        return body
    }

    /// Runs one message as a task and hands each stream event (a JSON object) to `event`.
    static func run(message: String, machine: String, session: String, model: String?, apiKey: String,
                    autonomous: Bool = false, approvalKey: String? = nil, attachments: ChatUpload? = nil,
                    endpoint: URL = base,
                    event: @escaping @MainActor ([String: Any]) -> Void) async throws {
        guard !session.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
            throw Failure(message: "Sai needs a session before sending a message.")
        }
        let body = messageBody(message: message, machine: machine, session: session, model: model,
                               autonomous: autonomous, attachments: attachments?.files ?? [])
        var request = try request("/v1/agents/message", method: "POST", body: body,
                                  accept: "text/event-stream", apiKey: apiKey, endpoint: endpoint)
        let authorization = request.value(forHTTPHeaderField: "Authorization")
        if autonomous {
            guard let approvalKey, authorization == "Bearer \(approvalKey)" else {
                throw Failure(message: "The Sai API key changed. Choose the approval mode for the new connection and send the task again.")
            }
        }
        if let attachments, authorization != attachments.authorization || endpoint != attachments.endpoint {
            throw Failure(message: "The Sai connection changed after attachment upload.")
        }
        try Task.checkCancellation()
        request.timeoutInterval = 60 * 60
        let (bytes, response) = try await directSession.bytes(for: request)
        guard response.url == request.url else { throw Failure(message: "Sai didn’t confirm the message request.") }
        let status = (response as? HTTPURLResponse)?.statusCode ?? 0
        guard (200..<300).contains(status) else {
            var data = Data()
            for try await byte in bytes { data.append(byte) }
            throw failure(status: status, body: (try? JSONSerialization.jsonObject(with: data) as? [String: Any]) ?? [:])
        }
        for try await line in bytes.lines {
            guard line.hasPrefix("data:") else { continue }
            let payload = line.dropFirst(5).trimmingCharacters(in: .whitespaces)
            if payload == "[DONE]" { break }
            guard let object = try? JSONSerialization.jsonObject(with: Data(payload.utf8)) as? [String: Any] else { continue }
            try verifySessionEvent(object, session: session)
            await event(object)
        }
    }

    static func verifySessionEvent(_ object: [String: Any], session: String) throws {
        guard object["type"] as? String == "data-session" else { return }
        guard let data = object["data"] as? [String: Any], data["sessionId"] as? String == session else {
            throw Failure(message: "Sai returned a different session for this message.")
        }
    }

    /// The link a person opens to answer a link-only approval (a sign-in, a phone check).
    static func approvalURL(_ approval: [String: Any]) -> URL? {
        // Only web links: the stream carries text a page or the model can influence.
        (approval["approvalUrl"] as? String).flatMap(URL.init(string:)).flatMap { $0.scheme?.lowercased() == "https" ? $0 : nil }
    }
}

/// The live links made this launch, by endpoint, credential and machine.
actor LiveLinks {
    struct Key: Hashable {
        let endpoint: URL
        let keyFingerprint: String
        let keyRevision: Int
        let machine: String
    }

    static let shared = LiveLinks()
    private var links: [Key: (url: URL, expires: Date)] = [:]

    /// A kept link with at least two minutes left.
    func link(for key: Key) -> URL? {
        guard let kept = links[key], kept.expires.timeIntervalSinceNow > 120 else { return nil }
        return kept.url
    }

    func keep(_ url: URL, until expires: Date, for key: Key) {
        links[key] = (url, expires)
    }
}
