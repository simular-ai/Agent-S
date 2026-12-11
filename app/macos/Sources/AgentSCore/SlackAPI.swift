import Foundation

/// A Slack Web API failure: either Slack's own `error` string (`invalid_auth`, `ratelimited`, …)
/// or a failure we name ourselves (`missing_token`, `http_503`, `malformed_response`).
public struct SlackAPIError: Error, Equatable, Sendable, CustomStringConvertible {
    public let code: String
    public let missingUserScopes: [String]

    public init(code: String, missingUserScopes: [String] = []) {
        self.code = code
        self.missingUserScopes = missingUserScopes
    }

    public var description: String { code }

    public var channelUnavailable: Bool {
        code == "not_in_channel" || code == "channel_not_found"
    }

    /// True when Slack access requires a new token or scope.
    public var needsReconnect: Bool {
        ["missing_token", "invalid_auth", "not_authed", "token_revoked", "account_inactive",
         "missing_scope", "no_permission"].contains(code)
    }
}

/// One Slack Web API call. Every method takes its arguments as a form body, so a call is just a
/// method name and its string parameters.
public struct SlackRequest: Equatable, Sendable {
    public let method: String
    public let parameters: [String: String]

    public init(method: String, parameters: [String: String] = [:]) {
        self.method = method
        self.parameters = parameters
    }
}

public struct SlackChannel: Codable, Equatable, Sendable, Identifiable {
    public let id: String
    public let name: String
    public let isPrivate: Bool

    public init(id: String, name: String, isPrivate: Bool = false) {
        self.id = id
        self.name = name
        self.isPrivate = isPrivate
    }

    /// What the transcript shows: `#general`, or `#private-thing` for a private channel.
    public var label: String { "#\(name)" }
}

public struct SlackIdentity: Equatable, Sendable {
    public let team: String
    public let user: String
    public let userID: String
    public let teamID: String?

    public init(team: String, user: String, userID: String, teamID: String? = nil) {
        self.team = team
        self.user = user
        self.userID = userID
        self.teamID = teamID
    }
}

/// One person in the workspace. Slack stores an author as `U09Q41419DY`; a card should show the
/// name the person set, which is why this app asks `users.list` who is who.
public struct SlackUser: Codable, Equatable, Sendable, Identifiable {
    public let id: String
    public let name: String
    public let displayName: String
    public let avatarURL: URL?

    public init(id: String, name: String, displayName: String, avatarURL: URL? = nil) {
        self.id = id
        self.name = name
        self.displayName = displayName
        self.avatarURL = avatarURL
    }

    /// What a card and a prompt show: the display name when the person set one.
    public var label: String { displayName.isEmpty ? name : displayName }
}

/// One message, already normalised: which channel it came from, when (Slack's `ts`, seconds since
/// the epoch with a microsecond suffix), who, and what it says.
public struct SlackMessage: Codable, Equatable, Sendable, Identifiable {
    public struct Reaction: Codable, Equatable, Sendable {
        public let name: String
        public let users: [String]

        public init(name: String, users: [String]) {
            self.name = name
            self.users = users
        }

        var acknowledges: Bool {
            ["white_check_mark", "heavy_check_mark", "eyes", "thumbsup", "+1"].contains(name)
                || name.hasPrefix("+1::skin-tone-") || name.hasPrefix("thumbsup::skin-tone-")
        }
    }

    public let channel: String
    public let ts: String
    public let user: String?
    public let author: String?
    public let text: String
    public let threadTS: String?
    public let isBot: Bool
    public let reactions: [Reaction]?

    public init(channel: String, ts: String, user: String?, author: String?, text: String,
                threadTS: String? = nil, isBot: Bool = false, reactions: [Reaction]? = nil) {
        self.channel = channel
        self.ts = ts
        self.user = user
        self.author = author
        self.text = text
        self.threadTS = threadTS
        self.isBot = isBot
        self.reactions = reactions
    }

    /// Slack orders messages by `ts`, which sorts correctly as a number, not as a string.
    public static func time(_ ts: String) -> Double { Double(ts) ?? 0 }

    public static func before(_ a: SlackMessage, _ b: SlackMessage) -> Bool {
        (time(a.ts), a.ts) < (time(b.ts), b.ts)
    }

    public var threadRoot: String { threadTS ?? ts }
    public var id: String { "\(channel)|\(ts)" }

    public func asReply(to thread: String, by user: String) -> SlackMessage {
        SlackMessage(channel: channel, ts: ts, user: self.user ?? user, author: author, text: text,
                     threadTS: thread, isBot: isBot, reactions: reactions)
    }

    public func acknowledged(by user: String) -> Bool {
        reactions?.contains { $0.acknowledges && $0.users.contains(user) } == true
    }

    /// A thread reply is marked so a digest read out of context still shows the reply's place.
    public var isReply: Bool { threadTS != nil && threadTS != ts }

    /// The line one transcript entry gets: who said it, and what.
    public var display: String {
        let who = author ?? user ?? (isBot ? "bot" : "someone")
        let said = text.split(whereSeparator: \.isNewline).joined(separator: " ")
        return "\(isReply ? "↳ " : "")\(who): \(said)"
    }
}

public enum SlackAPI {
    public static let base = "https://slack.com/api/"

    /// What the Slack app has to be allowed to do: read the channels the person is in and post as
    /// them. Nothing here reads channels they are not a member of.
    public static let userScopes = ["channels:read", "channels:history", "groups:read",
                                    "groups:history", "chat:write", "users:read"]

    /// Slack's JSON envelope carries `ok` on every reply; the rest differs per method.
    public static func request(_ call: SlackRequest, token: String) -> URLRequest? {
        let allowed = call.method.allSatisfy { $0.isLetter && $0.isASCII || $0.isNumber || $0 == "." }
        guard !call.method.isEmpty, allowed, let url = URL(string: base + call.method) else { return nil }
        var request = URLRequest(url: url)
        request.httpMethod = "POST"
        request.timeoutInterval = 30
        request.setValue("Bearer \(token)", forHTTPHeaderField: "Authorization")
        request.setValue("application/x-www-form-urlencoded; charset=utf-8", forHTTPHeaderField: "Content-Type")
        request.httpBody = formBody(call.parameters)
        return request
    }

    /// Sorted so the body is stable, and `+` is escaped because a form decoder reads it as a space.
    public static func formBody(_ parameters: [String: String]) -> Data {
        var form = URLComponents()
        form.queryItems = parameters.keys.sorted().map { URLQueryItem(name: $0, value: parameters[$0]) }
        let encoded = (form.percentEncodedQuery ?? "").replacingOccurrences(of: "+", with: "%2B")
        return Data(encoded.utf8)
    }

    /// Throws Slack's own `error` when `ok` is false, so callers see `invalid_auth`, not "empty".
    public static func check(_ data: Data) throws {
        struct Envelope: Decodable {
            let ok: Bool
            let error: String?
        }
        guard let envelope = try? JSONDecoder().decode(Envelope.self, from: data) else {
            throw SlackAPIError(code: "malformed_response")
        }
        guard !envelope.ok else { return }
        let code = envelope.error ?? "unknown_error"
        guard code == "missing_scope" else { throw SlackAPIError(code: code) }

        struct ScopeDetails: Decodable {
            let needed: String?
            let provided: String?
        }
        let details = try? JSONDecoder().decode(ScopeDetails.self, from: data)
        let needed = scopes(in: details?.needed)
        let provided = scopes(in: details?.provided)
        // Report only the scopes this failure is about: the ones Slack named, plus the history
        // scope that always travels with a read scope, and never one the token already has.
        let relevant = needed.map { $0.intersection(Set(userScopes)) } ?? Set(userScopes)
        let wanted = Set(relevant.flatMap { [$0] + historyPartner(of: $0) })
        let missing = userScopes.filter { scope in
            guard wanted.contains(scope) else { return false }
            if let provided { return !provided.contains(scope) }
            return needed?.contains(scope) == true
        }
        throw SlackAPIError(code: code, missingUserScopes: missing)
    }

    /// Reading a channel's messages needs its history scope as well as its read scope.
    private static func historyPartner(of scope: String) -> [String] {
        switch scope {
        case "channels:read": return ["channels:history"]
        case "groups:read": return ["groups:history"]
        default: return []
        }
    }

    private static func scopes(in value: String?) -> Set<String>? {
        value.map { Set($0.split(separator: ",").map { $0.trimmingCharacters(in: .whitespaces) }) }
    }

    public static func identity(from data: Data) throws -> SlackIdentity {
        try check(data)
        struct Envelope: Decodable {
            let team: String?
            let user: String?
            let user_id: String?
            let team_id: String?
        }
        let envelope = try? JSONDecoder().decode(Envelope.self, from: data)
        return SlackIdentity(team: envelope?.team ?? "Slack", user: envelope?.user ?? "you",
                             userID: envelope?.user_id ?? "", teamID: envelope?.team_id)
    }

    /// Channels the token's user is actually in — a channel we can't read is not worth tracking.
    public static func channels(from data: Data) throws -> [SlackChannel] {
        try check(data)
        struct Envelope: Decodable { let channels: [RawChannel] }
        guard let raw = try? JSONDecoder().decode(Envelope.self, from: data).channels else {
            throw SlackAPIError(code: "malformed_response")
        }
        return raw.compactMap { channel in
            guard channel.is_member == true, let id = channel.id, let name = channel.name else { return nil }
            return SlackChannel(id: id, name: name, isPrivate: channel.is_private ?? false)
        }.sorted { $0.name.localizedStandardCompare($1.name) == .orderedAscending }
    }

    /// `users.list` members, dropping deleted accounts and anyone with no usable name.
    public static func users(from data: Data) throws -> [SlackUser] {
        try check(data)
        struct Envelope: Decodable { let members: [RawUser] }
        guard let raw = try? JSONDecoder().decode(Envelope.self, from: data).members else {
            throw SlackAPIError(code: "malformed_response")
        }
        return raw.compactMap { user in
            guard let id = user.id, user.deleted != true else { return nil }
            let display = (user.profile?.display_name ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            let real = (user.profile?.real_name ?? user.real_name ?? "")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            let handle = (user.name ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            let label = [display, real, handle].first { !$0.isEmpty }
            guard let label else { return nil }
            let avatar = [user.profile?.image_48, user.profile?.image_72]
                .compactMap { $0 }.compactMap { URL(string: $0) }
                .first { $0.scheme == "https" && $0.host != nil && $0.user == nil && $0.password == nil }
            return SlackUser(id: id, name: handle.isEmpty ? label : handle, displayName: label, avatarURL: avatar)
        }
    }

    /// `users.list` as the lookup a card needs: Slack user ID to the name to show.
    public static func names(of users: [SlackUser]) -> [String: String] {
        Dictionary(users.map { ($0.id, $0.label) }, uniquingKeysWith: { first, _ in first })
    }

    public static func nextCursor(from data: Data) -> String? {
        struct Envelope: Decodable {
            struct Metadata: Decodable { let next_cursor: String? }
            let response_metadata: Metadata?
        }
        guard let cursor = (try? JSONDecoder().decode(Envelope.self, from: data))?.response_metadata?.next_cursor,
              !cursor.isEmpty else { return nil }
        return cursor
    }

    public static func messages(from data: Data, channel: String) throws -> [SlackMessage] {
        try check(data)
        struct Envelope: Decodable { let messages: [RawMessage] }
        guard let raw = try? JSONDecoder().decode(Envelope.self, from: data).messages else {
            throw SlackAPIError(code: "malformed_response")
        }
        return raw.compactMap { normalise($0, channel: channel) }.sorted(by: SlackMessage.before)
    }

    /// `chat.postMessage` answers with the stored message; fall back to the echoed fields.
    public static func posted(from data: Data, channel: String, text: String) throws -> SlackMessage {
        try check(data)
        struct Envelope: Decodable { let ts: String?; let message: RawMessage? }
        let envelope = try? JSONDecoder().decode(Envelope.self, from: data)
        if let raw = envelope?.message, let message = normalise(raw, channel: channel) { return message }
        guard let ts = envelope?.ts, !ts.isEmpty else { throw SlackAPIError(code: "malformed_response") }
        return SlackMessage(channel: channel, ts: ts, user: nil, author: "you", text: text,
                            threadTS: nil, isBot: false)
    }

    /// Subtypes that carry no content worth feeding an agent: joins, leaves, renames, deletions.
    static let noiseSubtypes: Set<String> = [
        "channel_join", "channel_leave", "channel_topic", "channel_purpose", "channel_name",
        "channel_archive", "channel_unarchive", "group_join", "group_leave", "bot_add",
        "bot_remove", "pinned_item", "unpinned_item", "message_deleted", "message_changed",
        "message_replied", "thread_broadcast_placeholder",
    ]

    struct RawMessage: Decodable {
        let ts: String?
        let user: String?
        let username: String?
        let text: String?
        let subtype: String?
        let thread_ts: String?
        let bot_id: String?
        let reactions: [SlackMessage.Reaction]?
    }

    struct RawUser: Decodable {
        struct Profile: Decodable {
            let display_name: String?
            let image_48: String?
            let image_72: String?
            let real_name: String?
        }

        let id: String?
        let name: String?
        let real_name: String?
        let deleted: Bool?
        let profile: Profile?
    }

    struct RawChannel: Decodable {
        let id: String?
        let name: String?
        let is_private: Bool?
        let is_member: Bool?
    }

    static func normalise(_ raw: RawMessage, channel: String) -> SlackMessage? {
        guard let ts = raw.ts, !ts.isEmpty else { return nil }
        if let subtype = raw.subtype, noiseSubtypes.contains(subtype) { return nil }
        let body = (raw.text ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
        let text = body.isEmpty ? placeholder(for: raw.subtype) : body
        guard !text.isEmpty else { return nil }
        return SlackMessage(channel: channel, ts: ts, user: raw.user,
                            author: raw.username ?? raw.user,
                            text: text, threadTS: raw.thread_ts,
                            isBot: raw.bot_id != nil || raw.username != nil, reactions: raw.reactions)
    }

    private static func placeholder(for subtype: String?) -> String {
        switch subtype {
        case "file_share": return "[shared a file]"
        case "me_message": return "[action]"
        case "bot_message": return "[bot message]"
        default: return ""
        }
    }
}

/// How the client reaches Slack. Tests pass their own, so nothing here needs the network.
public protocol SlackTransport: Sendable {
    func data(for call: SlackRequest, token: String) async throws -> Data
}

public struct SlackURLSessionTransport: SlackTransport {
    public init() {}

    public func data(for call: SlackRequest, token: String) async throws -> Data {
        guard let request = SlackAPI.request(call, token: token) else {
            throw SlackAPIError(code: "invalid_request")
        }
        let (data, response) = try await URLSession.shared.data(for: request)
        if let http = response as? HTTPURLResponse, http.statusCode == 429 {
            let seconds = http.value(forHTTPHeaderField: "Retry-After").flatMap(Double.init) ?? 60
            throw SlackRateLimit(seconds: seconds.isFinite ? max(1, seconds) : 60)
        }
        if let http = response as? HTTPURLResponse, !(200..<300).contains(http.statusCode), data.isEmpty {
            throw SlackAPIError(code: "http_\(http.statusCode)")
        }
        return data
    }
}

private struct SlackRateLimit: Error { let seconds: Double }

/// The calls this app makes. The token is read per call so a sign-out takes effect immediately.
public actor SlackClient {
    private let token: @Sendable () -> String?
    private let transport: SlackTransport
    private var retryAfter: [String: Date] = [:]

    public init(token: @escaping @Sendable () -> String?,
                transport: SlackTransport = SlackURLSessionTransport()) {
        self.token = token
        self.transport = transport
    }

    private func send(_ call: SlackRequest) async throws -> Data {
        try Task.checkCancellation()
        guard retryAfter[call.method, default: .distantPast] <= .now else {
            throw SlackAPIError(code: "ratelimited")
        }
        guard let token = token(), !token.isEmpty else { throw SlackAPIError(code: "missing_token") }
        do {
            return try await transport.data(for: call, token: token)
        } catch let error as SlackRateLimit {
            retryAfter[call.method] = .now.addingTimeInterval(error.seconds)
            throw SlackAPIError(code: "ratelimited")
        }
    }

    public func authTest() async throws -> SlackIdentity {
        try SlackAPI.identity(from: await send(SlackRequest(method: "auth.test")))
    }

    /// Every channel the signed-in user is a member of, paging through `conversations.list`.
    public func memberChannels() async throws -> [SlackChannel] {
        var found: [SlackChannel] = []
        var cursor: String?
        var cursors = Set<String>()
        repeat {
            var parameters = ["limit": "200", "exclude_archived": "true",
                              "types": "public_channel,private_channel"]
            if let cursor { parameters["cursor"] = cursor }
            let data = try await send(SlackRequest(method: "conversations.list", parameters: parameters))
            found += try SlackAPI.channels(from: data)
            guard let next = SlackAPI.nextCursor(from: data) else { break }
            guard cursors.insert(next).inserted else { throw SlackAPIError(code: "invalid_cursor") }
            cursor = next
        } while cursor != nil
        return found.sorted { $0.name.localizedStandardCompare($1.name) == .orderedAscending }
    }

    /// The workspace's people, paging through `users.list`, so a card can show `Ana` where Slack
    /// stores `U09Q41419DY`. Needs `users:read`; a token that lacks it still syncs messages.
    public func users() async throws -> [SlackUser] {
        var found: [SlackUser] = []
        var cursor: String?
        var cursors = Set<String>()
        repeat {
            var parameters = ["limit": "200"]
            if let cursor { parameters["cursor"] = cursor }
            let data = try await send(SlackRequest(method: "users.list", parameters: parameters))
            found += try SlackAPI.users(from: data)
            guard let next = SlackAPI.nextCursor(from: data) else { break }
            guard cursors.insert(next).inserted else { throw SlackAPIError(code: "invalid_cursor") }
            cursor = next
        } while cursor != nil
        return found
    }

    struct HistoryFetch: Sendable {
        let channel: String
        let oldest: String?
        var parameters: [String: String]
        var messages: [SlackMessage] = []
        var visited = Set<String>()

        init(channel: String, oldest: String?, limit: Int) {
            self.channel = channel
            self.oldest = oldest
            parameters = ["channel": channel, "limit": String(max(1, min(limit, 200)))]
            if let oldest, !oldest.isEmpty { parameters["oldest"] = oldest }
        }
    }

    var historyRetryAfter: Date? { retryAfter["conversations.history"] }

    /// Messages newer than `oldest` (a `ts`), oldest first.
    public func history(channel: String, oldest: String?, limit: Int = 50) async throws -> [SlackMessage] {
        var fetch = HistoryFetch(channel: channel, oldest: oldest, limit: limit)
        return try await history(&fetch)
    }

    /// Keeps successfully fetched pages and the next request when Slack throttles a catch-up.
    func history(_ fetch: inout HistoryFetch) async throws -> [SlackMessage] {
        struct Page: Decodable {
            struct Message: Decodable { let ts: String? }
            let has_more: Bool?
            let messages: [Message]
        }
        while true {
            let data = try await send(SlackRequest(method: "conversations.history", parameters: fetch.parameters))
            fetch.messages += try SlackAPI.messages(from: data, channel: fetch.channel)
            // An initial sync takes the latest page. Once there is a saved cursor, read the
            // full interval before returning so advancing it cannot skip older unseen messages.
            guard fetch.oldest != nil else { break }
            if let cursor = SlackAPI.nextCursor(from: data) {
                guard fetch.visited.insert("cursor:\(cursor)").inserted else {
                    throw SlackAPIError(code: "invalid_cursor")
                }
                fetch.parameters["cursor"] = cursor
            } else if let page = try? JSONDecoder().decode(Page.self, from: data), page.has_more == true {
                guard let latest = page.messages.compactMap(\.ts).min(by: { SlackMessage.time($0) < SlackMessage.time($1) }),
                      fetch.visited.insert("latest:\(latest)").inserted else {
                    throw SlackAPIError(code: "invalid_cursor")
                }
                fetch.parameters["cursor"] = nil
                fetch.parameters["latest"] = latest
            } else {
                break
            }
        }
        return fetch.messages.sorted(by: SlackMessage.before)
    }

    struct RepliesFetch {
        let channel: String
        let thread: String
        var parameters: [String: String]
        var messages: [SlackMessage] = []
        var visited = Set<String>()

        init(channel: String, thread: String) {
            self.channel = channel
            self.thread = thread
            parameters = ["channel": channel, "ts": thread, "limit": "15"]
        }
    }

    /// The parent and replies for a tracked thread, including current reactions.
    public func replies(channel: String, thread: String, timeout: Duration) async throws -> [SlackMessage] {
        try await withThrowingTaskGroup(of: [SlackMessage].self) { group in
            group.addTask {
                var fetch = RepliesFetch(channel: channel, thread: thread)
                return try await self.replies(&fetch)
            }
            group.addTask {
                try await Task.sleep(for: timeout)
                throw SlackAPIError(code: "thread_refresh_timed_out")
            }
            defer { group.cancelAll() }
            return try await group.next() ?? []
        }
    }

    func replies(_ fetch: inout RepliesFetch) async throws -> [SlackMessage] {
        struct Page: Decodable {
            struct Message: Decodable { let ts: String? }
            let has_more: Bool?
            let messages: [Message]
        }
        while true {
            let data = try await send(SlackRequest(method: "conversations.replies", parameters: fetch.parameters))
            let page = try SlackAPI.messages(from: data, channel: fetch.channel)
            fetch.messages += page
            if let cursor = SlackAPI.nextCursor(from: data) {
                guard fetch.visited.insert("cursor:\(cursor)").inserted else { throw SlackAPIError(code: "invalid_cursor") }
                fetch.parameters["cursor"] = cursor
            } else {
                let raw = try JSONDecoder().decode(Page.self, from: data)
                guard raw.has_more == true else { return fetch.messages }
                guard let latest = raw.messages.compactMap(\.ts).last, latest != fetch.thread,
                      fetch.visited.insert("oldest:\(latest)").inserted else {
                    throw SlackAPIError(code: "invalid_cursor")
                }
                fetch.parameters["cursor"] = nil
                fetch.parameters["oldest"] = latest
            }
        }
    }

    public func post(channel: String, text: String, threadTS: String? = nil) async throws -> SlackMessage {
        let escaped = text.replacingOccurrences(of: "&", with: "&amp;")
            .replacingOccurrences(of: "<", with: "&lt;")
            .replacingOccurrences(of: ">", with: "&gt;")
        var parameters = ["channel": channel, "text": escaped, "mrkdwn": "false", "link_names": "false",
                          "parse": "none", "unfurl_links": "false", "unfurl_media": "false"]
        if let threadTS, !threadTS.isEmpty { parameters["thread_ts"] = threadTS }
        let data = try await send(SlackRequest(method: "chat.postMessage", parameters: parameters))
        return try SlackAPI.posted(from: data, channel: channel, text: escaped)
    }
}
